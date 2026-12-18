//! Persistence layer for `vecdb`.
//!
//! Provides a CRC32-checksummed write-ahead log (WAL) and atomic snapshots
//! so collections and indexed vectors survive process restarts and torn writes.

#![deny(clippy::unwrap_used)]
#![warn(missing_docs)]

pub mod engine;
pub mod error;
pub mod snapshot;
pub mod types;
pub mod wal;

pub use engine::{RecoveryState, StorageEngine};
pub use error::StorageError;
pub use snapshot::{load_snapshot, save_snapshot, SNAPSHOT_MAGIC, SNAPSHOT_VERSION};
pub use types::{
    CollectionMeta, CollectionSnapshot, MetricKind, SnapshotData, VectorRecord, WalOp, WalRecord,
};
pub use wal::{ReplayReport, Wal, WAL_HEADER_LEN, WAL_MAGIC};
