//! Brute-force flat vector index backed by contiguous `Vec<f32>` storage.
//!
//! Serves both as a simple exact search baseline and as the ground-truth
//! oracle for verifying HNSW recall in tests.

use std::collections::HashMap;

use crate::distance::{validate_vector, DistanceMetric};
use crate::error::VecDbError;

/// A single nearest-neighbor search hit returned by an index.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SearchResult {
    /// External vector identifier.
    pub id: u64,
    /// Distance from the query vector (lower is closer).
    pub distance: f32,
}

/// Exact brute-force vector index storing all vectors contiguously in memory.
///
/// Internal slots are indexed by `u32`. Deletions mark tombstones so existing
/// slot indices stay stable while freeing the external ID for re-insertion.
#[derive(Debug, Clone)]
pub struct FlatIndex {
    dim: usize,
    metric: DistanceMetric,
    vectors: Vec<f32>,
    ids: Vec<u64>,
    deleted: Vec<bool>,
    id_to_slot: HashMap<u64, u32>,
}

impl FlatIndex {
    /// Creates an empty [`FlatIndex`] for vectors of length `dim` using `metric`.
    pub fn new(dim: usize, metric: DistanceMetric) -> Result<Self, VecDbError> {
        if dim == 0 {
            return Err(VecDbError::InvalidDimension(dim));
        }
        Ok(Self {
            dim,
            metric,
            vectors: Vec::new(),
            ids: Vec::new(),
            deleted: Vec::new(),
            id_to_slot: HashMap::new(),
        })
    }

    /// Returns the vector dimensionality of this index.
    #[inline]
    pub fn dim(&self) -> usize {
        self.dim
    }

    /// Returns the distance metric used by this index.
    #[inline]
    pub fn metric(&self) -> DistanceMetric {
        self.metric
    }

    /// Returns the number of live (non-deleted) vectors in the index.
    #[inline]
    pub fn len(&self) -> usize {
        self.id_to_slot.len()
    }

    /// Returns `true` if the index contains no live vectors.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.id_to_slot.is_empty()
    }

    /// Returns `true` if a live vector with `id` exists in the index.
    #[inline]
    pub fn contains(&self, id: u64) -> bool {
        self.id_to_slot.contains_key(&id)
    }

    /// Inserts a vector under `id`.
    ///
    /// Rejects dimension mismatches, non-finite values (`NaN`/`inf`), and
    /// duplicate *live* IDs. Previously deleted IDs may be re-inserted.
    pub fn insert(&mut self, id: u64, vector: &[f32]) -> Result<(), VecDbError> {
        validate_vector(vector, self.dim)?;
        if self.id_to_slot.contains_key(&id) {
            return Err(VecDbError::DuplicateId(id));
        }
        let slot = u32::try_from(self.ids.len()).map_err(|_| VecDbError::CapacityExceeded)?;
        self.vectors.extend_from_slice(vector);
        self.ids.push(id);
        self.deleted.push(false);
        self.id_to_slot.insert(id, slot);
        Ok(())
    }

    /// Returns the stored vector slice for a live `id`, or `None` if missing/deleted.
    pub fn get(&self, id: u64) -> Option<&[f32]> {
        let &slot = self.id_to_slot.get(&id)?;
        let start = (slot as usize) * self.dim;
        let end = start + self.dim;
        self.vectors.get(start..end)
    }

    /// Marks the live vector with `id` as deleted (tombstone).
    ///
    /// Returns `true` if a live vector was deleted, or `false` if `id` was not found.
    pub fn delete(&mut self, id: u64) -> bool {
        if let Some(slot) = self.id_to_slot.remove(&id) {
            if let Some(flag) = self.deleted.get_mut(slot as usize) {
                *flag = true;
            }
            true
        } else {
            false
        }
    }

    /// Performs an exact scan returning up to `k` nearest live vectors to `query`,
    /// sorted deterministically by `(distance ascending, id ascending)`.
    pub fn search(&self, query: &[f32], k: usize) -> Result<Vec<SearchResult>, VecDbError> {
        validate_vector(query, self.dim)?;
        if k == 0 || self.is_empty() {
            return Ok(Vec::new());
        }

        let mut results = Vec::with_capacity(self.len());
        for (slot, (&id, &is_deleted)) in self.ids.iter().zip(self.deleted.iter()).enumerate() {
            if is_deleted {
                continue;
            }
            let start = slot * self.dim;
            let end = start + self.dim;
            let vec_slice = &self.vectors[start..end];
            let distance = self.metric.distance_unchecked(query, vec_slice);
            results.push(SearchResult { id, distance });
        }

        results.sort_unstable_by(|a, b| {
            a.distance
                .total_cmp(&b.distance)
                .then_with(|| a.id.cmp(&b.id))
        });
        results.truncate(k);
        Ok(results)
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    #[test]
    fn new_rejects_zero_dimension() {
        assert_eq!(
            FlatIndex::new(0, DistanceMetric::L2).unwrap_err(),
            VecDbError::InvalidDimension(0)
        );
    }

    #[test]
    fn empty_index_invariants_and_search() {
        let index = FlatIndex::new(3, DistanceMetric::L2).unwrap();
        assert_eq!(index.dim(), 3);
        assert_eq!(index.metric(), DistanceMetric::L2);
        assert!(index.is_empty());
        assert_eq!(index.len(), 0);
        assert!(!index.contains(1));
        assert_eq!(index.get(1), None);
        assert_eq!(index.search(&[1.0, 2.0, 3.0], 5).unwrap(), vec![]);
        assert_eq!(index.search(&[1.0, 2.0, 3.0], 0).unwrap(), vec![]);
    }

    #[test]
    fn single_vector_insert_get_search() {
        let mut index = FlatIndex::new(2, DistanceMetric::L2).unwrap();
        index.insert(42, &[3.0, 4.0]).unwrap();
        assert!(!index.is_empty());
        assert_eq!(index.len(), 1);
        assert!(index.contains(42));
        assert_eq!(index.get(42), Some(&[3.0, 4.0][..]));

        let hits = index.search(&[3.0, 4.0], 10).unwrap();
        assert_eq!(
            hits,
            vec![SearchResult {
                id: 42,
                distance: 0.0
            }]
        );
        assert_eq!(index.search(&[3.0, 4.0], 0).unwrap(), vec![]);
    }

    #[test]
    fn rejects_duplicate_id_dim_mismatch_and_non_finite() {
        let mut index = FlatIndex::new(2, DistanceMetric::L2).unwrap();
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
            index.insert(4, &[0.0, f32::INFINITY]),
            Err(VecDbError::NonFiniteValue { index: 1, .. })
        ));
        assert_eq!(
            index.search(&[1.0, 2.0, 3.0], 1),
            Err(VecDbError::DimensionMismatch {
                expected: 2,
                actual: 3
            })
        );
        assert!(matches!(
            index.search(&[f32::NEG_INFINITY, 0.0], 1),
            Err(VecDbError::NonFiniteValue { index: 0, .. })
        ));
    }

    #[test]
    fn delete_missing_double_delete_and_reinsert() {
        let mut index = FlatIndex::new(2, DistanceMetric::L2).unwrap();
        assert!(!index.delete(99));

        index.insert(10, &[0.0, 0.0]).unwrap();
        index.insert(20, &[5.0, 0.0]).unwrap();
        assert!(index.delete(10));
        assert!(!index.delete(10));
        assert_eq!(index.len(), 1);
        assert!(!index.contains(10));
        assert_eq!(index.get(10), None);

        let hits = index.search(&[0.0, 0.0], 5).unwrap();
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].id, 20);

        // Re-inserting a previously deleted ID is allowed.
        index.insert(10, &[1.0, 0.0]).unwrap();
        assert_eq!(index.len(), 2);
        assert_eq!(index.get(10), Some(&[1.0, 0.0][..]));
        let hits_after = index.search(&[0.0, 0.0], 2).unwrap();
        assert_eq!(hits_after[0].id, 10);
        assert_eq!(hits_after[1].id, 20);
    }

    #[test]
    fn cosine_handles_zero_vectors_and_dot_orders_descending_inner_product() {
        let mut cos = FlatIndex::new(2, DistanceMetric::Cosine).unwrap();
        cos.insert(1, &[0.0, 0.0]).unwrap();
        cos.insert(2, &[1.0, 0.0]).unwrap();
        cos.insert(3, &[-1.0, 0.0]).unwrap();

        let hits = cos.search(&[1.0, 0.0], 3).unwrap();
        assert_eq!(hits[0].id, 2);
        assert!((hits[0].distance - 0.0).abs() < 1e-5);
        assert_eq!(hits[1].id, 1);
        assert_eq!(hits[1].distance, 1.0);
        assert_eq!(hits[2].id, 3);
        assert!((hits[2].distance - 2.0).abs() < 1e-5);

        let mut dot = FlatIndex::new(2, DistanceMetric::Dot).unwrap();
        dot.insert(1, &[1.0, 1.0]).unwrap(); // dot with [2, 0] = 2 => -2
        dot.insert(2, &[3.0, 0.0]).unwrap(); // dot with [2, 0] = 6 => -6
        dot.insert(3, &[-1.0, 0.0]).unwrap(); // dot with [2, 0] = -2 => 2
        let dot_hits = dot.search(&[2.0, 0.0], 3).unwrap();
        assert_eq!(
            dot_hits.iter().map(|h| h.id).collect::<Vec<_>>(),
            vec![2, 1, 3]
        );
    }

    #[test]
    fn tie_breaking_is_deterministic_by_id() {
        let mut index = FlatIndex::new(2, DistanceMetric::L2).unwrap();
        index.insert(30, &[1.0, 0.0]).unwrap();
        index.insert(10, &[1.0, 0.0]).unwrap();
        index.insert(20, &[1.0, 0.0]).unwrap();
        let hits = index.search(&[1.0, 0.0], 3).unwrap();
        assert_eq!(
            hits.iter().map(|h| h.id).collect::<Vec<_>>(),
            vec![10, 20, 30]
        );
    }

    proptest! {
        #[test]
        fn search_invariants_hold(
            dim in 1usize..=16,
            count in 1usize..=40,
            k in 0usize..=50,
            vecs_flat in proptest::collection::vec(-1e2f32..=1e2f32, 1..=640),
            query in proptest::collection::vec(-1e2f32..=1e2f32, 16),
        ) {
            let usable = (vecs_flat.len() / dim).min(count);
            prop_assume!(usable > 0);
            let q = &query[..dim];

            let mut index = FlatIndex::new(dim, DistanceMetric::L2).unwrap();
            for i in 0..usable {
                let start = i * dim;
                let v = &vecs_flat[start..start + dim];
                index.insert(i as u64, v).unwrap();
                prop_assert_eq!(index.get(i as u64), Some(v));
            }

            let results = index.search(q, k).unwrap();
            prop_assert_eq!(results.len(), k.min(usable));

            // Results must be sorted by (distance asc, id asc) with unique IDs.
            let mut seen = std::collections::HashSet::new();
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

            // Every inserted vector matches itself at distance 0.0.
            let target = index.get(0).unwrap().to_vec();
            let self_hit = index.search(&target, 1).unwrap();
            prop_assert_eq!(self_hit.len(), 1);
            prop_assert_eq!(self_hit[0].distance, 0.0);
        }
    }
}
