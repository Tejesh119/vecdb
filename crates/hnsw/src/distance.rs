//! Vector validation and distance metrics.
//!
//! All metrics follow a **lower is closer** convention so index traversal and
//! sorting logic remain uniform:
//! - [`DistanceMetric::L2`]: squared Euclidean distance (`sum((a - b)^2)`).
//! - [`DistanceMetric::Cosine`]: `1.0 - cosine_similarity`, clamped to
//!   `[0.0, 2.0]`; returns `1.0` if either vector has zero norm.
//! - [`DistanceMetric::Dot`]: negative dot product (`-sum(a * b)`).

use crate::error::VecDbError;

/// Supported vector distance metrics.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DistanceMetric {
    /// Squared Euclidean (L2) distance. Matches FAISS `IndexHNSWFlat` and `hnswlib`.
    L2,
    /// Cosine distance: `1.0 - cos_sim`, clamped to `[0.0, 2.0]`.
    /// Zero-norm vectors produce distance `1.0` (finite, never `NaN`).
    Cosine,
    /// Negative dot product (`-dot(a, b)`), so lower values indicate higher similarity.
    Dot,
}

/// Validates that `vector` has length `expected_dim` and contains only finite values.
pub fn validate_vector(vector: &[f32], expected_dim: usize) -> Result<(), VecDbError> {
    if vector.len() != expected_dim {
        return Err(VecDbError::DimensionMismatch {
            expected: expected_dim,
            actual: vector.len(),
        });
    }
    for (index, &value) in vector.iter().enumerate() {
        if !value.is_finite() {
            return Err(VecDbError::NonFiniteValue { index, value });
        }
    }
    Ok(())
}

impl DistanceMetric {
    /// Computes the distance between `a` and `b` after validating matching
    /// dimensions and finite values.
    pub fn distance(self, a: &[f32], b: &[f32]) -> Result<f32, VecDbError> {
        validate_vector(a, a.len())?;
        validate_vector(b, a.len())?;
        Ok(self.distance_unchecked(a, b))
    }

    /// Computes the distance between `a` and `b` without validation.
    ///
    /// Callers must ensure `a.len() == b.len()` and that elements are finite.
    /// On mismatched lengths in debug builds, `debug_assert_eq!` will fire.
    #[inline]
    pub fn distance_unchecked(self, a: &[f32], b: &[f32]) -> f32 {
        debug_assert_eq!(a.len(), b.len(), "vector dimensions must match");
        match self {
            DistanceMetric::L2 => l2_squared(a, b),
            DistanceMetric::Cosine => cosine_distance(a, b),
            DistanceMetric::Dot => -dot_product(a, b),
        }
    }
}

#[inline]
fn l2_squared(a: &[f32], b: &[f32]) -> f32 {
    let mut sum = 0.0f32;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let diff = x - y;
        sum += diff * diff;
    }
    sum
}

#[inline]
fn dot_product(a: &[f32], b: &[f32]) -> f32 {
    let mut sum = 0.0f32;
    for (&x, &y) in a.iter().zip(b.iter()) {
        sum += x * y;
    }
    sum
}

#[inline]
fn cosine_distance(a: &[f32], b: &[f32]) -> f32 {
    let mut dot = 0.0f32;
    let mut norm_a_sq = 0.0f32;
    let mut norm_b_sq = 0.0f32;

    for (&x, &y) in a.iter().zip(b.iter()) {
        dot += x * y;
        norm_a_sq += x * x;
        norm_b_sq += y * y;
    }

    if norm_a_sq == 0.0 || norm_b_sq == 0.0 {
        return 1.0;
    }

    let denom = norm_a_sq.sqrt() * norm_b_sq.sqrt();
    if denom == 0.0 {
        return 1.0;
    }

    (1.0 - dot / denom).clamp(0.0, 2.0)
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    const EPS: f32 = 1e-5;

    #[test]
    fn validate_vector_accepts_valid_and_zero_vectors() {
        assert!(validate_vector(&[1.0, -2.5, 0.0], 3).is_ok());
        assert!(validate_vector(&[0.0, 0.0, 0.0], 3).is_ok());
    }

    #[test]
    fn validate_vector_rejects_dimension_mismatch() {
        assert_eq!(
            validate_vector(&[1.0, 2.0], 3),
            Err(VecDbError::DimensionMismatch {
                expected: 3,
                actual: 2
            })
        );
    }

    #[test]
    fn validate_vector_rejects_nan_and_infinities() {
        let nan_err = validate_vector(&[1.0, f32::NAN, 3.0], 3).unwrap_err();
        assert!(matches!(
            nan_err,
            VecDbError::NonFiniteValue { index: 1, value } if value.is_nan()
        ));
        assert_eq!(
            validate_vector(&[f32::INFINITY, 0.0], 2),
            Err(VecDbError::NonFiniteValue {
                index: 0,
                value: f32::INFINITY
            })
        );
        assert_eq!(
            validate_vector(&[0.0, f32::NEG_INFINITY], 2),
            Err(VecDbError::NonFiniteValue {
                index: 1,
                value: f32::NEG_INFINITY
            })
        );
    }

    #[test]
    fn l2_known_values() {
        let d = DistanceMetric::L2
            .distance(&[1.0, 2.0, 3.0], &[4.0, 6.0, 3.0])
            .unwrap();
        assert!((d - 25.0).abs() < EPS);

        let same = DistanceMetric::L2
            .distance(&[1.0, -2.0], &[1.0, -2.0])
            .unwrap();
        assert_eq!(same, 0.0);
    }

    #[test]
    fn cosine_known_values_and_zero_vectors() {
        let same = DistanceMetric::Cosine
            .distance(&[1.0, 2.0, 3.0], &[2.0, 4.0, 6.0])
            .unwrap();
        assert!(same.abs() < EPS);

        let ortho = DistanceMetric::Cosine
            .distance(&[1.0, 0.0], &[0.0, 1.0])
            .unwrap();
        assert!((ortho - 1.0).abs() < EPS);

        let opposite = DistanceMetric::Cosine
            .distance(&[1.0, 2.0], &[-1.0, -2.0])
            .unwrap();
        assert!((opposite - 2.0).abs() < EPS);

        // Zero vectors must never produce NaN; they return 1.0.
        assert_eq!(
            DistanceMetric::Cosine
                .distance(&[0.0, 0.0], &[1.0, 2.0])
                .unwrap(),
            1.0
        );
        assert_eq!(
            DistanceMetric::Cosine
                .distance(&[1.0, 2.0], &[0.0, 0.0])
                .unwrap(),
            1.0
        );
        assert_eq!(
            DistanceMetric::Cosine
                .distance(&[0.0, 0.0], &[0.0, 0.0])
                .unwrap(),
            1.0
        );
    }

    #[test]
    fn dot_known_values() {
        let d = DistanceMetric::Dot
            .distance(&[1.0, 2.0, 3.0], &[4.0, -5.0, 6.0])
            .unwrap();
        // dot = 4 - 10 + 18 = 12 => -12
        assert!((d - (-12.0)).abs() < EPS);
    }

    #[test]
    fn distance_rejects_mismatched_and_non_finite() {
        for metric in [
            DistanceMetric::L2,
            DistanceMetric::Cosine,
            DistanceMetric::Dot,
        ] {
            assert_eq!(
                metric.distance(&[1.0, 2.0], &[1.0]),
                Err(VecDbError::DimensionMismatch {
                    expected: 2,
                    actual: 1
                })
            );
            assert!(matches!(
                metric.distance(&[f32::NAN, 1.0], &[1.0, 1.0]),
                Err(VecDbError::NonFiniteValue { index: 0, .. })
            ));
            assert!(matches!(
                metric.distance(&[1.0, 1.0], &[1.0, f32::INFINITY]),
                Err(VecDbError::NonFiniteValue { index: 1, .. })
            ));
        }
    }

    fn vec_pair_strategy() -> impl Strategy<Value = (Vec<f32>, Vec<f32>)> {
        (1usize..=64).prop_flat_map(|dim| {
            let elem = -1e3f32..=1e3f32;
            (
                proptest::collection::vec(elem.clone(), dim),
                proptest::collection::vec(elem, dim),
            )
        })
    }

    proptest! {
        #[test]
        fn l2_is_non_negative_symmetric_and_zero_on_identity((a, b) in vec_pair_strategy()) {
            let d_ab = DistanceMetric::L2.distance(&a, &b).unwrap();
            let d_ba = DistanceMetric::L2.distance(&b, &a).unwrap();
            let d_aa = DistanceMetric::L2.distance(&a, &a).unwrap();
            prop_assert!(d_ab >= 0.0 && d_ab.is_finite());
            prop_assert!((d_ab - d_ba).abs() <= 1e-3 * d_ab.max(1.0));
            prop_assert_eq!(d_aa, 0.0);
        }

        #[test]
        fn cosine_is_bounded_symmetric_and_finite((a, b) in vec_pair_strategy()) {
            let d_ab = DistanceMetric::Cosine.distance(&a, &b).unwrap();
            let d_ba = DistanceMetric::Cosine.distance(&b, &a).unwrap();
            prop_assert!(d_ab.is_finite());
            prop_assert!((0.0..=2.0).contains(&d_ab));
            prop_assert!((d_ab - d_ba).abs() <= 1e-4);

            let norm_a_sq: f32 = a.iter().map(|x| x * x).sum();
            let d_aa = DistanceMetric::Cosine.distance(&a, &a).unwrap();
            if norm_a_sq > 0.0 {
                prop_assert!(d_aa <= 1e-4);
            } else {
                prop_assert_eq!(d_aa, 1.0);
            }
        }

        #[test]
        fn dot_is_symmetric_and_finite((a, b) in vec_pair_strategy()) {
            let d_ab = DistanceMetric::Dot.distance(&a, &b).unwrap();
            let d_ba = DistanceMetric::Dot.distance(&b, &a).unwrap();
            prop_assert!(d_ab.is_finite());
            prop_assert!((d_ab - d_ba).abs() <= 1e-3 * d_ab.abs().max(1.0));
        }
    }
}
