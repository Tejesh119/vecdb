//! Serializable record types stored in the WAL and snapshots.

use serde::{Deserialize, Serialize};
use serde_json::Value;

/// Persisted distance metric identifier.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MetricKind {
    /// Squared Euclidean (L2) distance.
    L2,
    /// Cosine distance (`1.0 - cos_sim`).
    Cosine,
    /// Negative dot product (`-dot(a, b)`).
    Dot,
}

/// Persisted collection configuration metadata.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CollectionMeta {
    /// Collection name.
    pub name: String,
    /// Vector dimensionality.
    pub dim: usize,
    /// Distance metric.
    pub metric: MetricKind,
    /// HNSW `M` parameter.
    pub m: usize,
    /// HNSW `ef_construction` parameter.
    pub ef_construction: usize,
    /// Default HNSW `ef_search` parameter.
    pub ef_search: usize,
}

/// Persisted live vector record (embedding + optional JSON payload).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VectorRecord {
    /// External vector ID.
    pub id: u64,
    /// Embedding values.
    pub vector: Vec<f32>,
    /// Optional arbitrary JSON metadata payload.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub payload: Option<Value>,
}

/// Mutation operations appended to the write-ahead log.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum WalOp {
    /// Create a new collection.
    CreateCollection {
        /// Collection metadata.
        meta: CollectionMeta,
    },
    /// Insert a vector into a collection.
    Insert {
        /// Target collection name.
        collection: String,
        /// Inserted vector record.
        record: VectorRecord,
    },
    /// Delete a vector from a collection.
    Delete {
        /// Target collection name.
        collection: String,
        /// Deleted vector ID.
        id: u64,
    },
}

/// A sequenced entry recovered from the write-ahead log.
#[derive(Debug, Clone, PartialEq)]
pub struct WalRecord {
    /// Monotonically increasing sequence number (starts at `1`).
    pub seq: u64,
    /// Logged mutation operation.
    pub op: WalOp,
}

/// Snapshot of a single collection's metadata and live vectors.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CollectionSnapshot {
    /// Collection metadata.
    pub meta: CollectionMeta,
    /// All live vectors in the collection.
    pub vectors: Vec<VectorRecord>,
}

/// Complete database snapshot written atomically to disk.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SnapshotData {
    /// Snapshot schema version.
    pub version: u32,
    /// Highest WAL sequence number included in this snapshot.
    pub last_seq: u64,
    /// Snapshotted collections.
    pub collections: Vec<CollectionSnapshot>,
}
