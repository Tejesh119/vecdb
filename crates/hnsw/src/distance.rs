//! Vector validation and distance metrics with runtime AVX2+FMA dispatch.
//!
//! All metrics follow a **lower is closer** convention so index traversal and
//! sorting logic remain uniform:
//! - [`DistanceMetric::L2`]: squared Euclidean distance (`sum((a - b)^2)`).
//! - [`DistanceMetric::Cosine`]: `1.0 - cosine_similarity`, clamped to
//!   `[0.0, 2.0]`; returns `1.0` if either vector has zero norm.
//! - [`DistanceMetric::Dot`]: negative dot product (`-sum(a * b)`).
//!
//! On x86/x86_64 CPUs exposing `avx2` and `fma`, kernels dispatch at runtime
//! via `is_x86_feature_detected!` and fall back cleanly to scalar loops.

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
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        if a.len() >= 8
            && std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma")
        {
            // SAFETY: runtime check confirmed AVX2 + FMA support and slices have equal length.
            return unsafe { l2_squared_avx2_fma(a, b) };
        }
    }
    l2_squared_scalar(a, b)
}

#[inline]
fn dot_product(a: &[f32], b: &[f32]) -> f32 {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        if a.len() >= 8
            && std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma")
        {
            // SAFETY: runtime check confirmed AVX2 + FMA support and slices have equal length.
            return unsafe { dot_product_avx2_fma(a, b) };
        }
    }
    dot_product_scalar(a, b)
}

#[inline]
fn cosine_distance(a: &[f32], b: &[f32]) -> f32 {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        if a.len() >= 8
            && std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma")
        {
            // SAFETY: runtime check confirmed AVX2 + FMA support and slices have equal length.
            return unsafe { cosine_distance_avx2_fma(a, b) };
        }
    }
    cosine_distance_scalar(a, b)
}

#[inline]
fn l2_squared_scalar(a: &[f32], b: &[f32]) -> f32 {
    let mut sum = 0.0f32;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let diff = x - y;
        sum += diff * diff;
    }
    sum
}

#[inline]
fn dot_product_scalar(a: &[f32], b: &[f32]) -> f32 {
    let mut sum = 0.0f32;
    for (&x, &y) in a.iter().zip(b.iter()) {
        sum += x * y;
    }
    sum
}

#[inline]
fn cosine_distance_scalar(a: &[f32], b: &[f32]) -> f32 {
    let mut dot = 0.0f32;
    let mut norm_a_sq = 0.0f32;
    let mut norm_b_sq = 0.0f32;

    for (&x, &y) in a.iter().zip(b.iter()) {
        dot += x * y;
        norm_a_sq += x * x;
        norm_b_sq += y * y;
    }

    finalize_cosine(dot, norm_a_sq, norm_b_sq)
}

#[inline]
fn finalize_cosine(dot: f32, norm_a_sq: f32, norm_b_sq: f32) -> f32 {
    if norm_a_sq == 0.0 || norm_b_sq == 0.0 {
        return 1.0;
    }
    let denom = norm_a_sq.sqrt() * norm_b_sq.sqrt();
    if denom == 0.0 {
        return 1.0;
    }
    (1.0 - dot / denom).clamp(0.0, 2.0)
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
unsafe fn hsum256_ps(v: std::arch::x86_64::__m256) -> f32 {
    use std::arch::x86_64::*;
    let hi = _mm256_extractf128_ps::<1>(v);
    let lo = _mm256_castps256_ps128(v);
    let sum128 = _mm_add_ps(lo, hi);
    let shuf = _mm_movehdup_ps(sum128);
    let sums = _mm_add_ps(sum128, shuf);
    let shuf2 = _mm_movehl_ps(sums, sums);
    _mm_cvtss_f32(_mm_add_ss(sums, shuf2))
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
unsafe fn l2_squared_avx2_fma(a: &[f32], b: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let len = a.len().min(b.len());
    let pa = a.as_ptr();
    let pb = b.as_ptr();

    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut i = 0usize;

    // Process 16 floats per iteration across two independent FMA accumulators.
    while i + 16 <= len {
        let va0 = _mm256_loadu_ps(pa.add(i));
        let vb0 = _mm256_loadu_ps(pb.add(i));
        let d0 = _mm256_sub_ps(va0, vb0);
        acc0 = _mm256_fmadd_ps(d0, d0, acc0);

        let va1 = _mm256_loadu_ps(pa.add(i + 8));
        let vb1 = _mm256_loadu_ps(pb.add(i + 8));
        let d1 = _mm256_sub_ps(va1, vb1);
        acc1 = _mm256_fmadd_ps(d1, d1, acc1);
        i += 16;
    }

    while i + 8 <= len {
        let va = _mm256_loadu_ps(pa.add(i));
        let vb = _mm256_loadu_ps(pb.add(i));
        let d = _mm256_sub_ps(va, vb);
        acc0 = _mm256_fmadd_ps(d, d, acc0);
        i += 8;
    }

    let mut sum = hsum256_ps(_mm256_add_ps(acc0, acc1));
    while i < len {
        let d = *pa.add(i) - *pb.add(i);
        sum += d * d;
        i += 1;
    }
    sum
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_product_avx2_fma(a: &[f32], b: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let len = a.len().min(b.len());
    let pa = a.as_ptr();
    let pb = b.as_ptr();

    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut i = 0usize;

    while i + 16 <= len {
        let va0 = _mm256_loadu_ps(pa.add(i));
        let vb0 = _mm256_loadu_ps(pb.add(i));
        acc0 = _mm256_fmadd_ps(va0, vb0, acc0);

        let va1 = _mm256_loadu_ps(pa.add(i + 8));
        let vb1 = _mm256_loadu_ps(pb.add(i + 8));
        acc1 = _mm256_fmadd_ps(va1, vb1, acc1);
        i += 16;
    }

    while i + 8 <= len {
        let va = _mm256_loadu_ps(pa.add(i));
        let vb = _mm256_loadu_ps(pb.add(i));
        acc0 = _mm256_fmadd_ps(va, vb, acc0);
        i += 8;
    }

    let mut sum = hsum256_ps(_mm256_add_ps(acc0, acc1));
    while i < len {
        sum += *pa.add(i) * *pb.add(i);
        i += 1;
    }
    sum
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
unsafe fn cosine_distance_avx2_fma(a: &[f32], b: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let len = a.len().min(b.len());
    let pa = a.as_ptr();
    let pb = b.as_ptr();

    let mut dot_acc = _mm256_setzero_ps();
    let mut na_acc = _mm256_setzero_ps();
    let mut nb_acc = _mm256_setzero_ps();
    let mut i = 0usize;

    while i + 8 <= len {
        let va = _mm256_loadu_ps(pa.add(i));
        let vb = _mm256_loadu_ps(pb.add(i));
        dot_acc = _mm256_fmadd_ps(va, vb, dot_acc);
        na_acc = _mm256_fmadd_ps(va, va, na_acc);
        nb_acc = _mm256_fmadd_ps(vb, vb, nb_acc);
        i += 8;
    }

    let mut dot = hsum256_ps(dot_acc);
    let mut norm_a_sq = hsum256_ps(na_acc);
    let mut norm_b_sq = hsum256_ps(nb_acc);
    while i < len {
        let x = *pa.add(i);
        let y = *pb.add(i);
        dot += x * y;
        norm_a_sq += x * x;
        norm_b_sq += y * y;
        i += 1;
    }

    finalize_cosine(dot, norm_a_sq, norm_b_sq)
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

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[test]
    fn avx2_fma_matches_scalar_on_edge_cases() {
        if !(std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma"))
        {
            return;
        }

        let dims = [8, 9, 13, 15, 16, 17, 23, 31, 32, 63, 64, 100, 127, 128, 137];
        let scales = [1e-3f32, 1.0, 1e3];

        for &dim in &dims {
            // Zero vectors.
            let zeros = vec![0.0f32; dim];
            let ones = vec![1.0f32; dim];
            unsafe {
                assert_eq!(
                    l2_squared_avx2_fma(&zeros, &zeros),
                    l2_squared_scalar(&zeros, &zeros)
                );
                assert_eq!(
                    dot_product_avx2_fma(&zeros, &ones),
                    dot_product_scalar(&zeros, &ones)
                );
                assert_eq!(cosine_distance_avx2_fma(&zeros, &ones), 1.0);
                assert_eq!(cosine_distance_avx2_fma(&zeros, &zeros), 1.0);
            }

            // Large and small magnitudes.
            for &scale in &scales {
                let a: Vec<f32> = (0..dim)
                    .map(|i| ((i as f32) * 0.37).sin() * scale)
                    .collect();
                let b: Vec<f32> = (0..dim)
                    .map(|i| ((i as f32) * 0.71).cos() * scale)
                    .collect();
                unsafe {
                    let l2_simd = l2_squared_avx2_fma(&a, &b);
                    let l2_ref = l2_squared_scalar(&a, &b);
                    assert!(
                        (l2_simd - l2_ref).abs() <= 1e-4 * l2_ref.abs().max(1e-6),
                        "L2 mismatch dim={dim} scale={scale}: simd={l2_simd} ref={l2_ref}"
                    );

                    let dot_simd = dot_product_avx2_fma(&a, &b);
                    let dot_ref = dot_product_scalar(&a, &b);
                    assert!(
                        (dot_simd - dot_ref).abs() <= 1e-4 * dot_ref.abs().max(1e-6),
                        "Dot mismatch dim={dim} scale={scale}: simd={dot_simd} ref={dot_ref}"
                    );

                    let cos_simd = cosine_distance_avx2_fma(&a, &b);
                    let cos_ref = cosine_distance_scalar(&a, &b);
                    assert!(
                        (cos_simd - cos_ref).abs() <= 1e-4 * cos_ref.abs().max(1e-4),
                        "Cosine mismatch dim={dim} scale={scale}: simd={cos_simd} ref={cos_ref}"
                    );
                }
            }
        }
    }

    fn vec_pair_strategy() -> impl Strategy<Value = (Vec<f32>, Vec<f32>)> {
        (1usize..=137).prop_flat_map(|dim| {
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

        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        #[test]
        fn avx2_fma_matches_scalar_oracle((a, b) in vec_pair_strategy()) {
            if !(std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("fma"))
            {
                return Ok(());
            }
            unsafe {
                let l2_s = l2_squared_avx2_fma(&a, &b);
                let l2_r = l2_squared_scalar(&a, &b);
                prop_assert!((l2_s - l2_r).abs() <= 1e-4 * l2_r.abs().max(1.0));

                let dot_s = dot_product_avx2_fma(&a, &b);
                let dot_r = dot_product_scalar(&a, &b);
                prop_assert!((dot_s - dot_r).abs() <= 1e-4 * dot_r.abs().max(1.0));

                let cos_s = cosine_distance_avx2_fma(&a, &b);
                let cos_r = cosine_distance_scalar(&a, &b);
                prop_assert!((cos_s - cos_r).abs() <= 1e-4 * cos_r.abs().max(1.0));
            }
        }
    }
}
