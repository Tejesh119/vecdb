//! Error types for `vecdb-storage`.

use thiserror::Error;

/// Errors produced by WAL, snapshot, and storage engine operations.
#[derive(Debug, Error)]
pub enum StorageError {
    /// Underlying filesystem I/O failure.
    #[error("storage I/O error: {0}")]
    Io(#[from] std::io::Error),

    /// JSON serialization or deserialization failure.
    #[error("storage serialization error: {0}")]
    Serialization(#[from] serde_json::Error),

    /// Snapshot file failed magic, truncation, or CRC32 validation.
    #[error("corrupt snapshot: {0}")]
    CorruptSnapshot(String),

    /// Snapshot schema version is not supported by this binary.
    #[error("unsupported snapshot version: {0}")]
    UnsupportedVersion(u32),

    /// Encoded record payload exceeds `u32::MAX` bytes.
    #[error("record payload too large: {0} bytes")]
    PayloadTooLarge(usize),
}
