//! From-scratch Hierarchical Navigable Small World (HNSW) approximate nearest
//! neighbor index.
//!
//! Design highlights:
//! - Vectors are stored in one contiguous `Vec<f32>`.
//! - Layer-0 neighbor edges live in one flat contiguous `Vec<u32>` buffer
//!   (stride `2 * m`); upper layers (`>= 1`) store `u32` edge lists separately.
//! - Level assignment uses an inline deterministic `SplitMix64` PRNG.
//! - Neighbor selection uses Algorithm 4 heuristic diversity selection with
//!   `keep_pruned_connections = true`. Outgoing edges per insert select `M`
//!   neighbors on every layer; `2 * M` is the layer-0 reverse-edge prune cap.
//! - Deletions use tombstones: deleted nodes remain routing hops to preserve
//!   graph connectivity, while being excluded from returned results.
//! - Search and insert reuse a generation-stamped `VisitedSet`, heaps, and
//!   working `Vec`s via [`SearchScratch`] (internal scratch on writes;
//!   `thread_local!` on reads) while keeping [`HnswIndex`] `Send + Sync`.

use std::cell::RefCell;
use std::cmp::{Ordering, Reverse};
use std::collections::{BinaryHeap, HashMap};

use crate::distance::{validate_vector, DistanceMetric};
use crate::error::VecDbError;
use crate::flat::SearchResult;

/// Default deterministic seed used by [`HnswIndex::new`].
const DEFAULT_SEED: u64 = 0x5EED_CAFE_1234_5678;

/// Upper bound on sampled layer height to prevent pathological allocations.
const MAX_ALLOWED_LEVEL: usize = 32;

/// Configuration parameters for an [`HnswIndex`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HnswConfig {
    /// Vector dimensionality (must be `>= 1`).
    pub dim: usize,
    /// Distance metric used for graph construction and search.
    pub metric: DistanceMetric,
    /// Maximum number of bi-directional links per node on layers `>= 1` (must be `>= 2`).
    /// Layer 0 allows up to `2 * m` links.
    pub m: usize,
    /// Beam width used during insertion (must be `>= 1`).
    pub ef_construction: usize,
    /// Default beam width used during search (must be `>= 1`).
    pub ef_search: usize,
}

impl HnswConfig {
    /// Creates a new [`HnswConfig`].
    pub fn new(
        dim: usize,
        metric: DistanceMetric,
        m: usize,
        ef_construction: usize,
        ef_search: usize,
    ) -> Self {
        Self {
            dim,
            metric,
            m,
            ef_construction,
            ef_search,
        }
    }

    /// Validates all configuration parameters.
    pub fn validate(&self) -> Result<(), VecDbError> {
        if self.dim == 0 {
            return Err(VecDbError::InvalidDimension(self.dim));
        }
        if self.m < 2 {
            return Err(VecDbError::InvalidConfig {
                param: "m",
                reason: "must be at least 2 so ln(m) > 0",
            });
        }
        if self.m.checked_mul(2).is_none() {
            return Err(VecDbError::InvalidConfig {
                param: "m",
                reason: "2 * m overflows usize",
            });
        }
        if self.ef_construction == 0 {
            return Err(VecDbError::InvalidConfig {
                param: "ef_construction",
                reason: "must be at least 1",
            });
        }
        if self.ef_search == 0 {
            return Err(VecDbError::InvalidConfig {
                param: "ef_search",
                reason: "must be at least 1",
            });
        }
        Ok(())
    }
}

/// Internal `(distance, slot)` pair ordered by ascending distance, then slot.
#[derive(Debug, Clone, Copy)]
struct Candidate {
    distance: f32,
    slot: u32,
}

impl PartialEq for Candidate {
    fn eq(&self, other: &Self) -> bool {
        self.slot == other.slot && self.distance.to_bits() == other.distance.to_bits()
    }
}

impl Eq for Candidate {}

impl PartialOrd for Candidate {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Candidate {
    fn cmp(&self, other: &Self) -> Ordering {
        self.distance
            .total_cmp(&other.distance)
            .then_with(|| self.slot.cmp(&other.slot))
    }
}

/// Generation-stamped visited tracker avoiding per-search allocation and zeroing.
#[derive(Debug, Default, Clone)]
struct VisitedSet {
    marks: Vec<u32>,
    generation: u32,
}

impl VisitedSet {
    /// Prepares the set for a traversal over up to `len` slots in O(1) amortized time.
    #[inline]
    fn reset(&mut self, len: usize) {
        if self.marks.len() < len {
            self.marks.resize(len, 0);
        }
        self.generation = self.generation.wrapping_add(1);
        if self.generation == 0 {
            // Generation wrapped around after u32::MAX searches; clear marks safely.
            self.marks.fill(0);
            self.generation = 1;
        }
    }

    /// Marks `slot` as visited. Returns `true` if it was not yet visited.
    #[inline]
    fn visit(&mut self, slot: u32) -> bool {
        let idx = slot as usize;
        if self.marks[idx] == self.generation {
            false
        } else {
            self.marks[idx] = self.generation;
            true
        }
    }
}

/// Reusable scratch buffers for HNSW beam search and insertion.
///
/// Passing a [`SearchScratch`] to [`HnswIndex::search_with_scratch`] eliminates
/// per-query heap allocations. [`HnswIndex::search`] automatically reuses a
/// thread-local instance, and [`HnswIndex::insert`] reuses an internal instance.
#[derive(Debug, Default, Clone)]
pub struct SearchScratch {
    visited: VisitedSet,
    candidates: BinaryHeap<Reverse<Candidate>>,
    results: BinaryHeap<Candidate>,
    layer_candidates: Vec<Candidate>,
    selected: Vec<u32>,
    discarded: Vec<u32>,
    rev_scored: Vec<Candidate>,
    rev_selected: Vec<u32>,
}

impl SearchScratch {
    /// Creates an empty [`SearchScratch`].
    pub fn new() -> Self {
        Self::default()
    }
}

thread_local! {
    static SEARCH_SCRATCH: RefCell<SearchScratch> = RefCell::new(SearchScratch::new());
}

/// Compact deterministic PRNG (`SplitMix64`) for level sampling.
#[derive(Debug, Clone, Copy)]
struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Returns a uniform `f64` strictly inside `(0.0, 1.0]`.
    fn next_unit_f64(&mut self) -> f64 {
        // Use top 53 bits for IEEE-754 mantissa precision, +1 so value is never 0.0.
        let bits = (self.next_u64() >> 11) + 1;
        (bits as f64) / ((1u64 << 53) as f64)
    }
}

/// Hierarchical Navigable Small World (HNSW) vector index.
#[derive(Debug, Clone)]
pub struct HnswIndex {
    config: HnswConfig,
    m_max: usize,
    m_max0: usize,
    level_mult: f64,
    vectors: Vec<f32>,
    ids: Vec<u64>,
    deleted: Vec<bool>,
    id_to_slot: HashMap<u64, u32>,
    /// Flat contiguous layer-0 neighbor buffer (`ids.len() * m_max0`).
    layer0: Vec<u32>,
    /// Number of active edges stored in `layer0` for each slot (`<= m_max0`).
    layer0_len: Vec<u32>,
    /// Upper-layer edges (`level >= 1`) indexed as `upper_neighbors[slot][level - 1]`.
    /// Empty for nodes whose assigned height is 0.
    upper_neighbors: Vec<Vec<Vec<u32>>>,
    entry_point: Option<u32>,
    max_level: usize,
    rng: SplitMix64,
    write_scratch: SearchScratch,
}

impl HnswIndex {
    /// Creates an empty [`HnswIndex`] with the default deterministic RNG seed.
    pub fn new(config: HnswConfig) -> Result<Self, VecDbError> {
        Self::with_seed(config, DEFAULT_SEED)
    }

    /// Creates an empty [`HnswIndex`] with an explicit RNG seed for level sampling.
    pub fn with_seed(config: HnswConfig, seed: u64) -> Result<Self, VecDbError> {
        config.validate()?;
        let m_max = config.m;
        let m_max0 = config.m * 2;
        let level_mult = 1.0 / (config.m as f64).ln();

        Ok(Self {
            config,
            m_max,
            m_max0,
            level_mult,
            vectors: Vec::new(),
            ids: Vec::new(),
            deleted: Vec::new(),
            id_to_slot: HashMap::new(),
            layer0: Vec::new(),
            layer0_len: Vec::new(),
            upper_neighbors: Vec::new(),
            entry_point: None,
            max_level: 0,
            rng: SplitMix64::new(seed),
            write_scratch: SearchScratch::new(),
        })
    }

    /// Returns the configuration used to create this index.
    #[inline]
    pub fn config(&self) -> HnswConfig {
        self.config
    }

    /// Returns the vector dimensionality of this index.
    #[inline]
    pub fn dim(&self) -> usize {
        self.config.dim
    }

    /// Returns the distance metric used by this index.
    #[inline]
    pub fn metric(&self) -> DistanceMetric {
        self.config.metric
    }

    /// Returns the number of live (non-deleted) vectors in this index.
    #[inline]
    pub fn len(&self) -> usize {
        self.id_to_slot.len()
    }

    /// Returns `true` if the index contains no live vectors.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.id_to_slot.is_empty()
    }

    /// Returns the number of tombstoned (deleted) slots retained in the graph.
    #[inline]
    pub fn deleted_count(&self) -> usize {
        self.ids.len().saturating_sub(self.id_to_slot.len())
    }

    /// Returns total allocated internal slots (live + deleted tombstones).
    #[inline]
    pub fn total_slots(&self) -> usize {
        self.ids.len()
    }

    /// Returns `true` if a live vector with `id` is present in the index.
    #[inline]
    pub fn contains(&self, id: u64) -> bool {
        self.id_to_slot.contains_key(&id)
    }

    /// Returns the stored vector slice for a live `id`, or `None` if missing/deleted.
    pub fn get(&self, id: u64) -> Option<&[f32]> {
        let &slot = self.id_to_slot.get(&id)?;
        Some(self.vector_slice(slot))
    }

    /// Returns the highest layer currently present in the graph (`0` if empty).
    #[inline]
    pub fn max_level(&self) -> usize {
        self.max_level
    }

    /// Marks the live vector with `id` as deleted (tombstone).
    ///
    /// Deleted nodes stay in the graph as routing hops to preserve connectivity,
    /// but are never returned by search and their ID may be re-inserted later.
    /// Returns `true` if a live vector was deleted, or `false` if not found.
    pub fn delete(&mut self, id: u64) -> bool {
        if let Some(slot) = self.id_to_slot.remove(&id) {
            self.deleted[slot as usize] = true;
            true
        } else {
            false
        }
    }

    /// Inserts a vector into the HNSW graph under `id`.
    ///
    /// Rejects dimension mismatches, non-finite values (`NaN`/`inf`), and
    /// duplicate *live* IDs. Previously deleted IDs may be re-inserted.
    pub fn insert(&mut self, id: u64, vector: &[f32]) -> Result<(), VecDbError> {
        validate_vector(vector, self.config.dim)?;
        if self.id_to_slot.contains_key(&id) {
            return Err(VecDbError::DuplicateId(id));
        }
        let new_slot = u32::try_from(self.ids.len()).map_err(|_| VecDbError::CapacityExceeded)?;
        let level = self.sample_level();

        self.vectors.extend_from_slice(vector);
        self.ids.push(id);
        self.deleted.push(false);
        self.id_to_slot.insert(id, new_slot);
        self.layer0
            .resize(self.layer0.len() + self.m_max0, u32::MAX);
        self.layer0_len.push(0);
        if level == 0 {
            self.upper_neighbors.push(Vec::new());
        } else {
            self.upper_neighbors.push(vec![Vec::new(); level]);
        }

        // First node ever, or all previous nodes were tombstones: promote immediately.
        let Some(mut curr_ep) = self.entry_point else {
            self.entry_point = Some(new_slot);
            self.max_level = level;
            return Ok(());
        };
        if self.id_to_slot.len() == 1 {
            self.entry_point = Some(new_slot);
            self.max_level = level;
            return Ok(());
        }

        let top_level = self.max_level;
        // Phase 1: greedy descent from top_level down to (level + 1).
        for lc in (level.saturating_add(1)..=top_level).rev() {
            curr_ep = self.greedy_search_layer(vector, curr_ep, lc).slot;
        }

        // Phase 2: beam search and bi-directional heuristic linking with reused scratch.
        let mut scratch = std::mem::take(&mut self.write_scratch);
        let connect_top = level.min(top_level);
        for lc in (0..=connect_top).rev() {
            self.search_layer(
                vector,
                curr_ep,
                self.config.ef_construction,
                lc,
                &mut scratch,
            );
            if let Some(best) = scratch.layer_candidates.first() {
                curr_ep = best.slot;
            }
            let max_m = if lc == 0 { self.m_max0 } else { self.m_max };
            // HNSW Algorithm 1 selects M outgoing neighbors on every layer;
            // M_max0 = 2 * M is only the reverse-edge capacity cap on layer 0.
            select_neighbors_heuristic_into(
                &self.vectors,
                self.config.dim,
                self.config.metric,
                &scratch.layer_candidates,
                self.m_max,
                &mut scratch.selected,
                &mut scratch.discarded,
            );

            self.set_neighbors_at(new_slot, lc, &scratch.selected);

            let selected_len = scratch.selected.len();
            for i in 0..selected_len {
                let nb = scratch.selected[i];
                self.add_reverse_edge(
                    nb,
                    new_slot,
                    lc,
                    max_m,
                    &mut scratch.rev_scored,
                    &mut scratch.rev_selected,
                    &mut scratch.discarded,
                );
            }
        }
        self.write_scratch = scratch;

        if level > self.max_level {
            self.entry_point = Some(new_slot);
            self.max_level = level;
        }

        Ok(())
    }

    /// Searches for up to `k` approximate nearest live neighbors using the
    /// configured default `ef_search` and a thread-local [`SearchScratch`].
    pub fn search(&self, query: &[f32], k: usize) -> Result<Vec<SearchResult>, VecDbError> {
        self.search_with_ef(query, k, self.config.ef_search)
    }

    /// Searches for up to `k` approximate nearest live neighbors with an explicit
    /// `ef_search` beam width (`ef = ef_search.max(k)`) and a thread-local scratch.
    pub fn search_with_ef(
        &self,
        query: &[f32],
        k: usize,
        ef_search: usize,
    ) -> Result<Vec<SearchResult>, VecDbError> {
        SEARCH_SCRATCH.with(|cell| {
            let mut scratch = cell.borrow_mut();
            self.search_with_scratch(query, k, ef_search, &mut scratch)
        })
    }

    /// Searches using caller-owned [`SearchScratch`] buffers (zero internal allocations).
    pub fn search_with_scratch(
        &self,
        query: &[f32],
        k: usize,
        ef_search: usize,
        scratch: &mut SearchScratch,
    ) -> Result<Vec<SearchResult>, VecDbError> {
        if ef_search == 0 {
            return Err(VecDbError::InvalidConfig {
                param: "ef_search",
                reason: "must be at least 1",
            });
        }
        validate_vector(query, self.config.dim)?;
        if k == 0 || self.is_empty() {
            return Ok(Vec::new());
        }
        let Some(mut curr_ep) = self.entry_point else {
            return Ok(Vec::new());
        };

        for lc in (1..=self.max_level).rev() {
            curr_ep = self.greedy_search_layer(query, curr_ep, lc).slot;
        }

        let ef = ef_search.max(k);
        self.search_layer(query, curr_ep, ef, 0, scratch);

        let mut results: Vec<SearchResult> = scratch
            .layer_candidates
            .iter()
            .map(|c| SearchResult {
                id: self.ids[c.slot as usize],
                distance: c.distance,
            })
            .collect();
        results.sort_unstable_by(|a, b| {
            a.distance
                .total_cmp(&b.distance)
                .then_with(|| a.id.cmp(&b.id))
        });
        results.truncate(k);
        Ok(results)
    }

    #[inline]
    fn vector_slice(&self, slot: u32) -> &[f32] {
        let start = (slot as usize) * self.config.dim;
        let end = start + self.config.dim;
        &self.vectors[start..end]
    }

    #[inline]
    fn dist_to_slot(&self, query: &[f32], slot: u32) -> f32 {
        self.config
            .metric
            .distance_unchecked(query, self.vector_slice(slot))
    }

    #[inline]
    fn neighbors_at(&self, slot: u32, level: usize) -> &[u32] {
        let idx = slot as usize;
        if level == 0 {
            let start = idx * self.m_max0;
            let len = self.layer0_len[idx] as usize;
            &self.layer0[start..start + len]
        } else {
            &self.upper_neighbors[idx][level - 1]
        }
    }

    #[inline]
    fn set_neighbors_at(&mut self, slot: u32, level: usize, edges: &[u32]) {
        let idx = slot as usize;
        if level == 0 {
            let start = idx * self.m_max0;
            debug_assert!(edges.len() <= self.m_max0);
            self.layer0[start..start + edges.len()].copy_from_slice(edges);
            self.layer0_len[idx] = edges.len() as u32;
        } else {
            let target = &mut self.upper_neighbors[idx][level - 1];
            target.clear();
            target.extend_from_slice(edges);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn add_reverse_edge(
        &mut self,
        node: u32,
        new_slot: u32,
        level: usize,
        max_m: usize,
        scored: &mut Vec<Candidate>,
        selected: &mut Vec<u32>,
        discarded: &mut Vec<u32>,
    ) {
        let existing = self.neighbors_at(node, level);
        if existing.contains(&new_slot) {
            return;
        }
        if existing.len() < max_m {
            let idx = node as usize;
            if level == 0 {
                let len = self.layer0_len[idx] as usize;
                self.layer0[idx * self.m_max0 + len] = new_slot;
                self.layer0_len[idx] = (len + 1) as u32;
            } else {
                self.upper_neighbors[idx][level - 1].push(new_slot);
            }
            return;
        }

        // Adjacency list is full: score existing edges + new_slot relative to `node`
        // and prune via Algorithm 4 heuristic selection using reused scratch buffers.
        let dim = self.config.dim;
        let metric = self.config.metric;
        let node_start = (node as usize) * dim;
        let node_vec = &self.vectors[node_start..node_start + dim];

        scored.clear();
        for &nb in existing {
            let nb_start = (nb as usize) * dim;
            let nb_vec = &self.vectors[nb_start..nb_start + dim];
            scored.push(Candidate {
                distance: metric.distance_unchecked(node_vec, nb_vec),
                slot: nb,
            });
        }
        let new_start = (new_slot as usize) * dim;
        let new_vec = &self.vectors[new_start..new_start + dim];
        scored.push(Candidate {
            distance: metric.distance_unchecked(node_vec, new_vec),
            slot: new_slot,
        });
        scored.sort_unstable();

        select_neighbors_heuristic_into(
            &self.vectors,
            dim,
            metric,
            scored,
            max_m,
            selected,
            discarded,
        );

        let idx = node as usize;
        if level == 0 {
            let start = idx * self.m_max0;
            debug_assert!(selected.len() <= self.m_max0);
            self.layer0[start..start + selected.len()].copy_from_slice(selected);
            self.layer0_len[idx] = selected.len() as u32;
        } else {
            let target = &mut self.upper_neighbors[idx][level - 1];
            target.clear();
            target.extend_from_slice(selected);
        }
    }

    fn sample_level(&mut self) -> usize {
        let u = self.rng.next_unit_f64();
        let raw = (-u.ln() * self.level_mult).floor();
        (raw as usize).min(MAX_ALLOWED_LEVEL)
    }

    fn greedy_search_layer(&self, query: &[f32], entry: u32, level: usize) -> Candidate {
        let mut best = Candidate {
            distance: self.dist_to_slot(query, entry),
            slot: entry,
        };

        loop {
            let mut improved = false;
            for &nb in self.neighbors_at(best.slot, level) {
                let d = self.dist_to_slot(query, nb);
                if d < best.distance {
                    best = Candidate {
                        distance: d,
                        slot: nb,
                    };
                    improved = true;
                }
            }
            if !improved {
                break;
            }
        }

        best
    }

    /// Algorithm 2 beam search on a single layer, writing sorted results into
    /// `scratch.layer_candidates` with zero allocations after warmup.
    fn search_layer(
        &self,
        query: &[f32],
        entry: u32,
        ef: usize,
        level: usize,
        scratch: &mut SearchScratch,
    ) {
        scratch.visited.reset(self.ids.len());
        scratch.candidates.clear();
        scratch.results.clear();

        scratch.visited.visit(entry);
        let entry_cand = Candidate {
            distance: self.dist_to_slot(query, entry),
            slot: entry,
        };
        scratch.candidates.push(Reverse(entry_cand));
        let mut worst_dist = f32::INFINITY;
        if !self.deleted[entry as usize] {
            scratch.results.push(entry_cand);
            worst_dist = entry_cand.distance;
        }

        while let Some(Reverse(curr)) = scratch.candidates.pop() {
            if curr.distance > worst_dist && scratch.results.len() >= ef {
                break;
            }

            for &nb in self.neighbors_at(curr.slot, level) {
                if !scratch.visited.visit(nb) {
                    continue;
                }

                let d = self.dist_to_slot(query, nb);
                if scratch.results.len() < ef || d < worst_dist {
                    let cand = Candidate {
                        distance: d,
                        slot: nb,
                    };
                    scratch.candidates.push(Reverse(cand));
                    if !self.deleted[nb as usize] {
                        scratch.results.push(cand);
                        if scratch.results.len() > ef {
                            scratch.results.pop();
                        }
                        if scratch.results.len() >= ef {
                            worst_dist =
                                scratch.results.peek().map_or(f32::INFINITY, |w| w.distance);
                        }
                    }
                }
            }
        }

        scratch.layer_candidates.clear();
        scratch
            .layer_candidates
            .extend(scratch.results.iter().copied());
        scratch.layer_candidates.sort_unstable();
    }
}

/// Algorithm 4 heuristic neighbor selection with `keep_pruned_connections = true`,
/// writing directly into caller-provided `selected` and `discarded` buffers.
fn select_neighbors_heuristic_into(
    vectors: &[f32],
    dim: usize,
    metric: DistanceMetric,
    candidates: &[Candidate],
    max_m: usize,
    selected: &mut Vec<u32>,
    discarded: &mut Vec<u32>,
) {
    selected.clear();
    discarded.clear();

    for cand in candidates {
        if selected.len() >= max_m {
            break;
        }
        let cand_start = (cand.slot as usize) * dim;
        let cand_vec = &vectors[cand_start..cand_start + dim];
        let mut closer_to_existing = false;
        for &sel in selected.iter() {
            let sel_start = (sel as usize) * dim;
            let sel_vec = &vectors[sel_start..sel_start + dim];
            if metric.distance_unchecked(cand_vec, sel_vec) < cand.distance {
                closer_to_existing = true;
                break;
            }
        }
        if closer_to_existing {
            discarded.push(cand.slot);
        } else {
            selected.push(cand.slot);
        }
    }

    // keep_pruned_connections = true: fill remaining slots with closest discarded nodes.
    if selected.len() < max_m {
        let remaining = max_m - selected.len();
        selected.extend(discarded.iter().copied().take(remaining));
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use proptest::prelude::*;
    use std::collections::HashSet;

    fn default_config(dim: usize, metric: DistanceMetric) -> HnswConfig {
        HnswConfig::new(dim, metric, 16, 64, 32)
    }

    #[test]
    fn config_validation_rejects_invalid_parameters() {
        assert_eq!(
            HnswIndex::new(HnswConfig::new(0, DistanceMetric::L2, 16, 64, 32)).unwrap_err(),
            VecDbError::InvalidDimension(0)
        );
        assert!(matches!(
            HnswIndex::new(HnswConfig::new(4, DistanceMetric::L2, 1, 64, 32)),
            Err(VecDbError::InvalidConfig { param: "m", .. })
        ));
        assert!(matches!(
            HnswIndex::new(HnswConfig::new(4, DistanceMetric::L2, 16, 0, 32)),
            Err(VecDbError::InvalidConfig {
                param: "ef_construction",
                ..
            })
        ));
        assert!(matches!(
            HnswIndex::new(HnswConfig::new(4, DistanceMetric::L2, 16, 64, 0)),
            Err(VecDbError::InvalidConfig {
                param: "ef_search",
                ..
            })
        ));
        assert!(matches!(
            HnswIndex::new(HnswConfig::new(4, DistanceMetric::L2, usize::MAX, 64, 32)),
            Err(VecDbError::InvalidConfig { param: "m", .. })
        ));
    }

    #[test]
    fn empty_index_and_single_vector() {
        let mut index = HnswIndex::new(default_config(3, DistanceMetric::L2)).unwrap();
        assert_eq!(index.dim(), 3);
        assert_eq!(index.metric(), DistanceMetric::L2);
        assert_eq!(index.config().m, 16);
        assert!(index.is_empty());
        assert_eq!(index.len(), 0);
        assert_eq!(index.deleted_count(), 0);
        assert_eq!(index.total_slots(), 0);
        assert_eq!(index.max_level(), 0);
        assert!(!index.contains(1));
        assert_eq!(index.get(1), None);
        assert_eq!(index.search(&[0.0, 0.0, 0.0], 5).unwrap(), vec![]);
        assert_eq!(index.search(&[0.0, 0.0, 0.0], 0).unwrap(), vec![]);

        index.insert(7, &[1.0, 2.0, 3.0]).unwrap();
        assert!(!index.is_empty());
        assert_eq!(index.len(), 1);
        assert_eq!(index.total_slots(), 1);
        assert!(index.contains(7));
        assert_eq!(index.get(7), Some(&[1.0, 2.0, 3.0][..]));

        let hits = index.search(&[1.0, 2.0, 3.0], 10).unwrap();
        assert_eq!(
            hits,
            vec![SearchResult {
                id: 7,
                distance: 0.0
            }]
        );
    }

    #[test]
    fn rejects_duplicate_id_dim_mismatch_non_finite_and_zero_ef() {
        let mut index = HnswIndex::new(default_config(2, DistanceMetric::L2)).unwrap();
        index.insert(1, &[1.0, 2.0]).unwrap();

        assert_eq!(
            index.insert(1, &[3.0, 4.0]),
            Err(VecDbError::DuplicateId(1))
        );
        assert_eq!(
            index.insert(2, &[1.0]),
            Err(VecDbError::DimensionMismatch {
                expected: 2,
                actual: 1
            })
        );
        assert!(matches!(
            index.insert(3, &[f32::NAN, 0.0]),
            Err(VecDbError::NonFiniteValue { index: 0, .. })
        ));
        assert!(matches!(
            index.search(&[f32::INFINITY, 0.0], 1),
            Err(VecDbError::NonFiniteValue { index: 0, .. })
        ));
        assert_eq!(
            index.search(&[1.0, 2.0, 3.0], 1),
            Err(VecDbError::DimensionMismatch {
                expected: 2,
                actual: 3
            })
        );
        assert!(matches!(
            index.search_with_ef(&[1.0, 2.0], 1, 0),
            Err(VecDbError::InvalidConfig {
                param: "ef_search",
                ..
            })
        ));
    }

    #[test]
    fn delete_missing_double_delete_entry_point_and_reinsert() {
        let mut index =
            HnswIndex::with_seed(HnswConfig::new(2, DistanceMetric::L2, 4, 16, 16), 3).unwrap();
        assert!(!index.delete(123));

        for id in 0..20u64 {
            index.insert(id, &[id as f32, (id % 3) as f32]).unwrap();
        }
        let ep_slot = index.entry_point.unwrap();
        let ep_id = index.ids[ep_slot as usize];

        assert!(index.delete(ep_id));
        assert!(!index.delete(ep_id));
        assert_eq!(index.len(), 19);
        assert_eq!(index.deleted_count(), 1);
        assert_eq!(index.total_slots(), 20);
        assert!(!index.contains(ep_id));
        assert_eq!(index.get(ep_id), None);

        let hits = index
            .search(&[ep_id as f32, (ep_id % 3) as f32], 20)
            .unwrap();
        assert_eq!(hits.len(), 19);
        assert!(hits.iter().all(|r| r.id != ep_id));

        index.insert(ep_id, &[100.0, 100.0]).unwrap();
        assert_eq!(index.len(), 20);
        assert_eq!(index.deleted_count(), 1);
        let top = index.search(&[100.0, 100.0], 1).unwrap();
        assert_eq!(top[0].id, ep_id);
        assert_eq!(top[0].distance, 0.0);
    }

    #[test]
    fn delete_all_vectors_then_reinsert() {
        let mut index = HnswIndex::new(HnswConfig::new(2, DistanceMetric::L2, 4, 16, 16)).unwrap();
        index.insert(1, &[0.0, 0.0]).unwrap();
        index.insert(2, &[1.0, 1.0]).unwrap();
        assert!(index.delete(1));
        assert!(index.delete(2));
        assert!(index.is_empty());
        assert_eq!(index.deleted_count(), 2);
        assert_eq!(index.search(&[0.0, 0.0], 5).unwrap(), vec![]);

        index.insert(3, &[5.0, 5.0]).unwrap();
        assert_eq!(index.len(), 1);
        let hits = index.search(&[5.0, 5.0], 5).unwrap();
        assert_eq!(
            hits,
            vec![SearchResult {
                id: 3,
                distance: 0.0
            }]
        );
    }

    #[test]
    fn visited_set_handles_generation_wraparound() {
        let mut visited = VisitedSet {
            marks: vec![u32::MAX; 4],
            generation: u32::MAX,
        };
        visited.reset(4);
        assert_eq!(visited.generation, 1);
        assert!(visited.visit(0));
        assert!(!visited.visit(0));
        assert!(visited.visit(3));
    }

    #[test]
    fn search_with_scratch_matches_default_search() {
        let mut index =
            HnswIndex::with_seed(HnswConfig::new(4, DistanceMetric::L2, 8, 32, 32), 11).unwrap();
        let mut rng = SplitMix64::new(77);
        for id in 0..50u64 {
            let v: Vec<f32> = (0..4).map(|_| rng.next_unit_f64() as f32).collect();
            index.insert(id, &v).unwrap();
        }
        let q = [0.5, 0.5, 0.5, 0.5];
        let mut scratch = SearchScratch::new();
        let a = index.search(&q, 10).unwrap();
        let b = index.search_with_scratch(&q, 10, 32, &mut scratch).unwrap();
        assert_eq!(a, b);
    }

    #[test]
    fn k_larger_than_ef_search_and_larger_than_len() {
        let mut index = HnswIndex::new(HnswConfig::new(2, DistanceMetric::L2, 4, 16, 2)).unwrap();
        for i in 0..10u64 {
            index.insert(i, &[i as f32, 0.0]).unwrap();
        }
        let hits = index.search(&[0.0, 0.0], 8).unwrap();
        assert_eq!(hits.len(), 8);
        let all = index.search(&[0.0, 0.0], 20).unwrap();
        assert_eq!(all.len(), 10);
    }

    #[test]
    fn cosine_with_zero_vectors_and_dot_metric_work() {
        let mut cos = HnswIndex::new(default_config(2, DistanceMetric::Cosine)).unwrap();
        cos.insert(1, &[0.0, 0.0]).unwrap();
        cos.insert(2, &[1.0, 0.0]).unwrap();
        cos.insert(3, &[-1.0, 0.0]).unwrap();
        let hits = cos.search(&[1.0, 0.0], 3).unwrap();
        assert_eq!(hits[0].id, 2);
        assert_eq!(hits[1].id, 1);
        assert_eq!(hits[1].distance, 1.0);
        assert_eq!(hits[2].id, 3);

        let mut dot = HnswIndex::new(default_config(2, DistanceMetric::Dot)).unwrap();
        dot.insert(1, &[1.0, 1.0]).unwrap();
        dot.insert(2, &[4.0, 0.0]).unwrap();
        dot.insert(3, &[-2.0, 0.0]).unwrap();
        let dot_hits = dot.search(&[2.0, 0.0], 3).unwrap();
        assert_eq!(
            dot_hits.iter().map(|h| h.id).collect::<Vec<_>>(),
            vec![2, 1, 3]
        );
    }

    #[test]
    fn heuristic_prefers_diverse_directions_over_cluster() {
        let mut index = HnswIndex::new(HnswConfig::new(2, DistanceMetric::L2, 2, 16, 16)).unwrap();
        index.insert(0, &[0.0, 0.0]).unwrap();
        index.insert(1, &[1.0, 0.0]).unwrap();
        index.insert(2, &[1.05, 0.0]).unwrap();
        index.insert(3, &[-1.5, 0.0]).unwrap();

        let cands = vec![
            Candidate {
                distance: 1.0,
                slot: 1,
            },
            Candidate {
                distance: 1.1025,
                slot: 2,
            },
            Candidate {
                distance: 2.25,
                slot: 3,
            },
        ];
        let mut picked = Vec::new();
        let mut disc = Vec::new();
        select_neighbors_heuristic_into(
            &index.vectors,
            index.config.dim,
            index.config.metric,
            &cands,
            2,
            &mut picked,
            &mut disc,
        );
        assert_eq!(picked, vec![1, 3]);
    }

    #[test]
    fn level_sampling_is_deterministic_for_same_seed() {
        let mut a = HnswIndex::with_seed(default_config(2, DistanceMetric::L2), 42).unwrap();
        let mut b = HnswIndex::with_seed(default_config(2, DistanceMetric::L2), 42).unwrap();
        let levels_a: Vec<usize> = (0..100).map(|_| a.sample_level()).collect();
        let levels_b: Vec<usize> = (0..100).map(|_| b.sample_level()).collect();
        assert_eq!(levels_a, levels_b);
        assert!(levels_a.iter().any(|&l| l > 0));
    }

    #[test]
    fn pruning_caps_neighbor_degrees() {
        let m = 4;
        let mut index =
            HnswIndex::with_seed(HnswConfig::new(4, DistanceMetric::L2, m, 32, 32), 7).unwrap();
        let mut rng = SplitMix64::new(99);
        for id in 0..80u64 {
            let v: Vec<f32> = (0..4).map(|_| rng.next_unit_f64() as f32).collect();
            index.insert(id, &v).unwrap();
        }
        for slot in 0..index.total_slots() as u32 {
            let l0 = index.neighbors_at(slot, 0);
            assert!(l0.len() <= m * 2);
            let unique_l0: HashSet<u32> = l0.iter().copied().collect();
            assert_eq!(unique_l0.len(), l0.len());

            for level in 1..=index.upper_neighbors[slot as usize].len() {
                let edges = index.neighbors_at(slot, level);
                assert!(edges.len() <= m);
                let unique: HashSet<u32> = edges.iter().copied().collect();
                assert_eq!(unique.len(), edges.len());
            }
        }
    }

    proptest! {
        #[test]
        fn search_invariants_hold(
            dim in 1usize..=8,
            count in 1usize..=30,
            k in 0usize..=40,
            vecs_flat in proptest::collection::vec(-50.0f32..=50.0f32, 1..=240),
            query in proptest::collection::vec(-50.0f32..=50.0f32, 8),
        ) {
            let usable = (vecs_flat.len() / dim).min(count);
            prop_assume!(usable > 0);
            let q = &query[..dim];

            let mut index = HnswIndex::new(HnswConfig::new(dim, DistanceMetric::L2, 8, 32, 16)).unwrap();
            for i in 0..usable {
                let start = i * dim;
                let v = &vecs_flat[start..start + dim];
                index.insert(i as u64, v).unwrap();
                prop_assert_eq!(index.get(i as u64), Some(v));
            }

            let results = index.search(q, k).unwrap();
            prop_assert_eq!(results.len(), k.min(usable));

            let mut seen = HashSet::new();
            for r in &results {
                prop_assert!(r.distance.is_finite());
                prop_assert!(seen.insert(r.id));
            }
            for pair in results.windows(2) {
                let ord = pair[0]
                    .distance
                    .total_cmp(&pair[1].distance)
                    .then_with(|| pair[0].id.cmp(&pair[1].id));
                prop_assert!(ord.is_le());
            }

            let target = index.get(0).unwrap().to_vec();
            let self_hit = index.search(&target, 1).unwrap();
            prop_assert_eq!(self_hit.len(), 1);
            prop_assert_eq!(self_hit[0].distance, 0.0);
        }
    }
}
