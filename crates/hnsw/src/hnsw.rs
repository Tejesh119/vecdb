//! From-scratch Hierarchical Navigable Small World (HNSW) approximate nearest
//! neighbor index.
//!
//! Design highlights:
//! - Vectors are stored in one contiguous `Vec<f32>`.
//! - Graph edges are stored as `u32` internal slot indices (no pointers).
//! - Level assignment uses an inline deterministic `SplitMix64` PRNG.
//! - M2 uses simple neighbor selection (Algorithm 3 from Malkov & Yashunin);
//!   heuristic selection (Algorithm 4), tombstones, and a reused visited-set
//!   land in M3.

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
        // Use the top 53 bits to match IEEE-754 f64 mantissa precision,
        // and shift by +1 so the value is never 0.0 (safe for ln()).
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
    id_to_slot: HashMap<u64, u32>,
    /// `neighbors[slot][level]` stores neighbor `u32` slot indices.
    neighbors: Vec<Vec<Vec<u32>>>,
    entry_point: Option<u32>,
    max_level: usize,
    rng: SplitMix64,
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
            id_to_slot: HashMap::new(),
            neighbors: Vec::new(),
            entry_point: None,
            max_level: 0,
            rng: SplitMix64::new(seed),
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

    /// Returns the number of vectors stored in this index.
    #[inline]
    pub fn len(&self) -> usize {
        self.id_to_slot.len()
    }

    /// Returns `true` if the index contains no vectors.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.id_to_slot.is_empty()
    }

    /// Returns `true` if a vector with `id` is present in the index.
    #[inline]
    pub fn contains(&self, id: u64) -> bool {
        self.id_to_slot.contains_key(&id)
    }

    /// Returns the stored vector slice for `id`, or `None` if not present.
    pub fn get(&self, id: u64) -> Option<&[f32]> {
        let &slot = self.id_to_slot.get(&id)?;
        Some(self.vector_slice(slot))
    }

    /// Returns the highest layer currently present in the graph (`0` if empty).
    #[inline]
    pub fn max_level(&self) -> usize {
        self.max_level
    }

    /// Inserts a vector into the HNSW graph under `id`.
    ///
    /// Rejects dimension mismatches, non-finite values (`NaN`/`inf`), and
    /// duplicate IDs.
    pub fn insert(&mut self, id: u64, vector: &[f32]) -> Result<(), VecDbError> {
        validate_vector(vector, self.config.dim)?;
        if self.id_to_slot.contains_key(&id) {
            return Err(VecDbError::DuplicateId(id));
        }
        let new_slot = u32::try_from(self.ids.len()).map_err(|_| VecDbError::CapacityExceeded)?;
        let level = self.sample_level();

        self.vectors.extend_from_slice(vector);
        self.ids.push(id);
        self.id_to_slot.insert(id, new_slot);
        self.neighbors.push(vec![Vec::new(); level + 1]);

        let Some(mut curr_ep) = self.entry_point else {
            self.entry_point = Some(new_slot);
            self.max_level = level;
            return Ok(());
        };

        let top_level = self.max_level;
        // Phase 1: greedy descent from top_level down to (level + 1).
        for lc in (level.saturating_add(1)..=top_level).rev() {
            curr_ep = self.greedy_search_layer(vector, curr_ep, lc).slot;
        }

        // Phase 2: beam search and bi-directional linking on layers min(level, top_level)..=0.
        let connect_top = level.min(top_level);
        for lc in (0..=connect_top).rev() {
            let candidates = self.search_layer(vector, curr_ep, self.config.ef_construction, lc);
            if let Some(best) = candidates.first() {
                curr_ep = best.slot;
            }
            let max_m = if lc == 0 { self.m_max0 } else { self.m_max };
            let selected = select_neighbors_simple(&candidates, max_m);

            self.neighbors[new_slot as usize][lc] = selected.clone();

            for nb in selected {
                let needs_prune = {
                    let nb_edges = &mut self.neighbors[nb as usize][lc];
                    if !nb_edges.contains(&new_slot) {
                        nb_edges.push(new_slot);
                    }
                    nb_edges.len() > max_m
                };
                if needs_prune {
                    self.prune_neighbors_simple(nb, lc, max_m);
                }
            }
        }

        if level > self.max_level {
            self.entry_point = Some(new_slot);
            self.max_level = level;
        }

        Ok(())
    }

    /// Searches for up to `k` approximate nearest neighbors using the
    /// configured default `ef_search`.
    pub fn search(&self, query: &[f32], k: usize) -> Result<Vec<SearchResult>, VecDbError> {
        self.search_with_ef(query, k, self.config.ef_search)
    }

    /// Searches for up to `k` approximate nearest neighbors with an explicit
    /// `ef_search` beam width (`ef = ef_search.max(k)`).
    pub fn search_with_ef(
        &self,
        query: &[f32],
        k: usize,
        ef_search: usize,
    ) -> Result<Vec<SearchResult>, VecDbError> {
        if ef_search == 0 {
            return Err(VecDbError::InvalidConfig {
                param: "ef_search",
                reason: "must be at least 1",
            });
        }
        validate_vector(query, self.config.dim)?;
        if k == 0 {
            return Ok(Vec::new());
        }
        let Some(mut curr_ep) = self.entry_point else {
            return Ok(Vec::new());
        };

        for lc in (1..=self.max_level).rev() {
            curr_ep = self.greedy_search_layer(query, curr_ep, lc).slot;
        }

        let ef = ef_search.max(k);
        let candidates = self.search_layer(query, curr_ep, ef, 0);

        let mut results: Vec<SearchResult> = candidates
            .into_iter()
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
            for &nb in &self.neighbors[best.slot as usize][level] {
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

    /// Algorithm 2 from the HNSW paper: beam search on a single layer.
    fn search_layer(&self, query: &[f32], entry: u32, ef: usize, level: usize) -> Vec<Candidate> {
        let mut visited = vec![false; self.ids.len()];
        visited[entry as usize] = true;

        let entry_cand = Candidate {
            distance: self.dist_to_slot(query, entry),
            slot: entry,
        };

        let mut candidates: BinaryHeap<Reverse<Candidate>> = BinaryHeap::new();
        let mut results: BinaryHeap<Candidate> = BinaryHeap::new();
        candidates.push(Reverse(entry_cand));
        results.push(entry_cand);

        while let Some(Reverse(curr)) = candidates.pop() {
            let worst_dist = results.peek().map_or(f32::INFINITY, |w| w.distance);
            if curr.distance > worst_dist && results.len() >= ef {
                break;
            }

            for &nb in &self.neighbors[curr.slot as usize][level] {
                let nb_idx = nb as usize;
                if visited[nb_idx] {
                    continue;
                }
                visited[nb_idx] = true;

                let d = self.dist_to_slot(query, nb);
                let worst_dist = results.peek().map_or(f32::INFINITY, |w| w.distance);
                if results.len() < ef || d < worst_dist {
                    let cand = Candidate {
                        distance: d,
                        slot: nb,
                    };
                    candidates.push(Reverse(cand));
                    results.push(cand);
                    if results.len() > ef {
                        results.pop();
                    }
                }
            }
        }

        let mut sorted: Vec<Candidate> = results.into_vec();
        sorted.sort_unstable();
        sorted
    }

    /// Shrinks `node`'s adjacency list at `level` to the `max_m` closest neighbors.
    fn prune_neighbors_simple(&mut self, node: u32, level: usize, max_m: usize) {
        let node_vec = self.vector_slice(node);
        let mut scored: Vec<Candidate> = self.neighbors[node as usize][level]
            .iter()
            .map(|&nb| Candidate {
                distance: self
                    .config
                    .metric
                    .distance_unchecked(node_vec, self.vector_slice(nb)),
                slot: nb,
            })
            .collect();
        scored.sort_unstable();
        self.neighbors[node as usize][level] = select_neighbors_simple(&scored, max_m);
    }
}

/// Algorithm 3 from the HNSW paper: selects up to `max_m` closest candidates.
/// Expects `candidates` to be sorted by ascending distance.
#[inline]
fn select_neighbors_simple(candidates: &[Candidate], max_m: usize) -> Vec<u32> {
    candidates.iter().take(max_m).map(|c| c.slot).collect()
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
        assert_eq!(index.max_level(), 0);
        assert!(!index.contains(1));
        assert_eq!(index.get(1), None);
        assert_eq!(index.search(&[0.0, 0.0, 0.0], 5).unwrap(), vec![]);
        assert_eq!(index.search(&[0.0, 0.0, 0.0], 0).unwrap(), vec![]);

        index.insert(7, &[1.0, 2.0, 3.0]).unwrap();
        assert!(!index.is_empty());
        assert_eq!(index.len(), 1);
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
    fn k_larger_than_ef_search_and_larger_than_len() {
        let mut index = HnswIndex::new(HnswConfig::new(2, DistanceMetric::L2, 4, 16, 2)).unwrap();
        for i in 0..10u64 {
            index.insert(i, &[i as f32, 0.0]).unwrap();
        }
        // k (8) > ef_search (2): effective ef is 8, returns 8 results.
        let hits = index.search(&[0.0, 0.0], 8).unwrap();
        assert_eq!(hits.len(), 8);
        // k (20) > len (10): returns all 10 results.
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
        for node_layers in &index.neighbors {
            for (level, edges) in node_layers.iter().enumerate() {
                let limit = if level == 0 { m * 2 } else { m };
                assert!(edges.len() <= limit);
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

            // Self-search should return distance 0.0.
            let target = index.get(0).unwrap().to_vec();
            let self_hit = index.search(&target, 1).unwrap();
            prop_assert_eq!(self_hit.len(), 1);
            prop_assert_eq!(self_hit[0].distance, 0.0);
        }
    }
}
