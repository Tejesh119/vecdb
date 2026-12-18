//! Error types returned by `vecdb-hnsw` operations.

use thiserror::Error;

/// Errors produced by distance calculations and vector index operations.
#[derive(Debug, Error, Clone, PartialEq)]
pub enum VecDbError {
    /// Index was initialized with an invalid dimension (for example `0`).
    #[error("invalid vector dimension: {0} (must be greater than 0)")]
    InvalidDimension(usize),

    /// Input vector length does not match the expected dimension.
    #[error("dimension mismatch: expected {expected}, got {actual}")]
    DimensionMismatch {
        /// Dimension required by the index or left-hand operand.
        expected: usize,
        /// Dimension actually supplied.
        actual: usize,
    },

    /// Input vector contains `NaN`, `+inf`, or `-inf`.
    #[error("non-finite value at index {index}: {value}")]
    NonFiniteValue {
        /// Element position in the vector.
        index: usize,
        /// Offending non-finite value.
        value: f32,
    },

    /// Attempted to insert a vector with an ID that is already live in the index.
    #[error("duplicate vector id: {0}")]
    DuplicateId(u64),

    /// Internal slot count exceeded `u32::MAX`.
    #[error("index capacity exceeded (maximum u32::MAX slots)")]
    CapacityExceeded,

    /// Invalid index or search configuration parameter.
    #[error("invalid configuration parameter '{param}': {reason}")]
    InvalidConfig {
        /// Parameter name.
        param: &'static str,
        /// Explanation of why the value is invalid.
        reason: &'static str,
    },
}
