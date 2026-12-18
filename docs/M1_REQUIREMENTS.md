# Milestone 1 — Distance Metrics & Flat Index: Requirements & Design

## Goal
Implement the foundational error types, distance metrics (`L2`, `Cosine`, `Dot`),
and a brute-force `FlatIndex` backed by contiguous `Vec<f32>` storage inside
`crates/hnsw` (no I/O). `FlatIndex` will serve as the exact ground-truth oracle
for HNSW recall testing in M2+.

## Acceptance Criteria
- [x] `VecDbError` implemented with `thiserror` covering:
  - `InvalidDimension(usize)` (e.g., `dim == 0`)
  - `DimensionMismatch { expected: usize, actual: usize }`
  - `NonFiniteValue { index: usize, value: f32 }`
  - `DuplicateId(u64)`
  - `CapacityExceeded` (slot count exceeds `u32::MAX`)
- [x] `DistanceMetric` enum (`L2`, `Cosine`, `Dot`):
  - Lower distance always means closer/more similar across all metrics.
  - `L2`: squared Euclidean distance (matches FAISS / hnswlib; avoids `sqrt`).
  - `Cosine`: `1.0 - dot / (||a|| * ||b||)` clamped to `[0.0, 2.0]`; returns
    `1.0` (finite, never `NaN`) when either vector has zero norm.
  - `Dot`: negative inner product (`-dot(a, b)`).
  - `distance(a, b)` validates matching length and finite values.
  - `validate_vector(v, expected_dim)` rejects length mismatch and `NaN`/`inf`.
- [x] `FlatIndex`:
  - Stores all vectors in one contiguous `Vec<f32>`; internal slot IDs are `u32`.
  - Public API: `new`, `dim`, `metric`, `len`, `is_empty`, `contains`,
    `insert`, `get`, `delete`, `search`.
  - Rejects duplicate *live* IDs with `DuplicateId`; allows re-inserting an ID
    after it has been deleted (tombstone keeps existing slot indices stable).
  - `search(query, k)` validates query dimension/finiteness, skips deleted
    entries, returns at most `min(k, len)` results sorted deterministically by
    `(distance asc, id asc)`.
- [x] Zero `unwrap()` calls in library code (`#![deny(clippy::unwrap_used)]`).
- [x] All public items documented (`#![warn(missing_docs)]`).
- [x] Edge cases tested: empty index, single vector, duplicate IDs, dim
      mismatch, `k == 0`, `k > len`, `NaN`/`+inf`/`-inf`, cosine with zero
      vectors, delete missing/double-delete/re-insert.
- [x] Property-based tests (`proptest`) verify distance and `FlatIndex`
      invariants.
- [x] Line coverage on `vecdb-hnsw` is **>= 80%** (actual: **99.14%** via
      `cargo llvm-cov`).
- [x] Quality gate passes; merged to `main`, tagged `v0.1.0`, and pushed.

## API Sketch
```rust
#[derive(Debug, Error, Clone, PartialEq)]
pub enum VecDbError { ... }

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DistanceMetric { L2, Cosine, Dot }

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SearchResult { pub id: u64, pub distance: f32 }

impl DistanceMetric {
    pub fn distance(self, a: &[f32], b: &[f32]) -> Result<f32, VecDbError>;
    pub fn distance_unchecked(self, a: &[f32], b: &[f32]) -> f32;
}

pub fn validate_vector(vector: &[f32], expected_dim: usize) -> Result<(), VecDbError>;

pub struct FlatIndex { /* dim, metric, vectors: Vec<f32>, ids: Vec<u64>, deleted: Vec<bool>, id_to_slot: HashMap<u64, u32> */ }
```
