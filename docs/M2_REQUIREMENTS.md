# Milestone 2 — Core HNSW Index: Requirements & Design

## Goal
Implement a from-scratch Hierarchical Navigable Small World (`HnswIndex`) in
`crates/hnsw` (no external HNSW crate, no I/O) supporting `insert` and `search`
with simple neighbor selection (Algorithm 3 from Malkov & Yashunin), and verify
recall@10 >= 0.95 against `FlatIndex` on a deterministic seeded dataset.

## Acceptance Criteria
- [x] `VecDbError::InvalidConfig { param, reason }` validates `dim > 0`,
      `m >= 2`, `ef_construction >= 1`, `ef_search >= 1`, and checked `m * 2`.
- [x] `HnswConfig` captures `(dim, metric, m, ef_construction, ef_search)`.
- [x] `HnswIndex` stores all vectors in one contiguous `Vec<f32>` and represents
      graph edges as `u32` internal node indices (no pointers).
- [x] Level sampling uses an inline deterministic `SplitMix64` PRNG with
      `level_mult = 1.0 / ln(m)` and a configurable seed (`with_seed`).
- [x] `insert(id, vector)` validates dimension/finiteness, rejects duplicate IDs
      with `DuplicateId`, performs greedy upper-layer descent, `search_layer`
      beam search, and bidirectional connections using simple neighbor selection
      (`select_neighbors_simple`).
- [x] `search(query, k)` and `search_with_ef(query, k, ef_search)` use
      `ef = ef_search.max(k)`, skip nothing yet (deletion/tombstones land in M3),
      and return up to `min(k, len)` results sorted deterministically by
      `(distance asc, id asc)`.
- [x] Zero `unwrap()` calls in library code (`#![deny(clippy::unwrap_used)]`).
- [x] Unit tests cover edge cases: invalid config, empty index, single vector,
      duplicate ID, dim mismatch, `NaN`/`inf`, `k == 0`, `k > len`,
      `ef_search < k`, zero vectors with cosine, and `L2`/`Cosine`/`Dot` metrics.
- [x] Property-based tests (`proptest`) verify `HnswIndex` search invariants
      (sorted results, unique IDs, exact self-match, retrievability via `get`).
- [x] Integration test `crates/hnsw/tests/recall.rs` asserts **recall@10 >= 0.95**
      against `FlatIndex` on a seeded random dataset (actual: **1.0000** for both
      `L2` and `Cosine`).
- [x] Concurrency test runs parallel searches while inserts occur via
      `Arc<RwLock<HnswIndex>>` with no panics and no deadlocks.
- [x] Line coverage on `vecdb-hnsw` remains **>= 80%** (actual: **98.82%** via
      `cargo llvm-cov`).
- [x] Quality gate passes; merged to `main`, tagged `v0.2.0`, and pushed.

## API Sketch
```rust
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HnswConfig {
    pub dim: usize,
    pub metric: DistanceMetric,
    pub m: usize,
    pub ef_construction: usize,
    pub ef_search: usize,
}

pub struct HnswIndex { /* contiguous Vec<f32>, u32 adjacency lists, SplitMix64 rng */ }

impl HnswIndex {
    pub fn new(config: HnswConfig) -> Result<Self, VecDbError>;
    pub fn with_seed(config: HnswConfig, seed: u64) -> Result<Self, VecDbError>;
    pub fn config(&self) -> HnswConfig;
    pub fn dim(&self) -> usize;
    pub fn metric(&self) -> DistanceMetric;
    pub fn len(&self) -> usize;
    pub fn is_empty(&self) -> bool;
    pub fn contains(&self, id: u64) -> bool;
    pub fn get(&self, id: u64) -> Option<&[f32]>;
    pub fn max_level(&self) -> usize;
    pub fn insert(&mut self, id: u64, vector: &[f32]) -> Result<(), VecDbError>;
    pub fn search(&self, query: &[f32], k: usize) -> Result<Vec<SearchResult>, VecDbError>;
    pub fn search_with_ef(&self, query: &[f32], k: usize, ef_search: usize) -> Result<Vec<SearchResult>, VecDbError>;
}
```
