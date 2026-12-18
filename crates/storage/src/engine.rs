//! High-level storage engine coordinating snapshots and WAL replay/compaction.

use std::fs;
use std::path::{Path, PathBuf};

use crate::error::StorageError;
use crate::snapshot::{load_snapshot, save_snapshot, SNAPSHOT_VERSION};
use crate::types::{CollectionSnapshot, SnapshotData, WalOp, WalRecord};
use crate::wal::Wal;

const WAL_FILENAME: &str = "wal.log";
const SNAPSHOT_FILENAME: &str = "snapshot.snap";

/// State recovered when opening a [`StorageEngine`] directory.
#[derive(Debug, Clone, PartialEq)]
pub struct RecoveryState {
    /// Loaded snapshot if one existed on disk.
    pub snapshot: Option<SnapshotData>,
    /// WAL entries with `seq > snapshot.last_seq` to replay on top of the snapshot.
    pub trailing_ops: Vec<WalRecord>,
    /// Highest sequence number observed across snapshot and valid WAL records.
    pub last_seq: u64,
    /// Trailing WAL bytes truncated due to crash/corruption.
    pub discarded_wal_bytes: u64,
}

/// Manages `snapshot.snap` and `wal.log` inside a single data directory.
#[derive(Debug)]
pub struct StorageEngine {
    dir: PathBuf,
    snapshot_path: PathBuf,
    wal: Wal,
    next_seq: u64,
    ops_since_snapshot: usize,
}

impl StorageEngine {
    /// Opens `dir`, loads any snapshot, replays newer WAL records, and repairs
    /// any torn WAL tail before returning `(engine, recovery_state)`.
    pub fn open(dir: impl Into<PathBuf>) -> Result<(Self, RecoveryState), StorageError> {
        let dir = dir.into();
        fs::create_dir_all(&dir)?;

        let snapshot_path = dir.join(SNAPSHOT_FILENAME);
        let wal_path = dir.join(WAL_FILENAME);

        let snapshot = load_snapshot(&snapshot_path)?;
        let base_seq = snapshot.as_ref().map_or(0, |s| s.last_seq);

        let report = Wal::replay(&wal_path)?;
        let mut last_seq = base_seq;
        let mut trailing_ops = Vec::new();
        for rec in report.records {
            if rec.seq > base_seq {
                if rec.seq > last_seq {
                    last_seq = rec.seq;
                }
                trailing_ops.push(rec);
            }
        }

        let mut wal = Wal::open(&wal_path)?;
        if report.discarded_bytes > 0 {
            wal.truncate_to(report.valid_bytes)?;
        }

        let ops_since_snapshot = trailing_ops.len();
        let engine = Self {
            dir,
            snapshot_path,
            wal,
            next_seq: last_seq + 1,
            ops_since_snapshot,
        };
        let state = RecoveryState {
            snapshot,
            trailing_ops,
            last_seq,
            discarded_wal_bytes: report.discarded_bytes,
        };
        Ok((engine, state))
    }

    /// Returns the storage data directory path.
    pub fn dir(&self) -> &Path {
        &self.dir
    }

    /// Returns the number of WAL operations appended since the last snapshot.
    pub fn ops_since_snapshot(&self) -> usize {
        self.ops_since_snapshot
    }

    /// Returns the highest sequence number persisted so far.
    pub fn last_seq(&self) -> u64 {
        self.next_seq.saturating_sub(1)
    }

    /// Durably appends `op` to the WAL and returns its assigned sequence number.
    pub fn append(&mut self, op: &WalOp) -> Result<u64, StorageError> {
        let seq = self.next_seq;
        self.wal.append(seq, op)?;
        self.next_seq = seq + 1;
        self.ops_since_snapshot += 1;
        Ok(seq)
    }

    /// Atomically writes a full snapshot at `last_seq()` and then compacts the WAL.
    pub fn save_snapshot(
        &mut self,
        collections: Vec<CollectionSnapshot>,
    ) -> Result<u64, StorageError> {
        let last_seq = self.last_seq();
        let snap = SnapshotData {
            version: SNAPSHOT_VERSION,
            last_seq,
            collections,
        };
        // Durable commit point: atomic rename happens strictly BEFORE WAL truncation.
        save_snapshot(&self.snapshot_path, &snap)?;
        self.wal.truncate_to(0)?;
        self.ops_since_snapshot = 0;
        Ok(last_seq)
    }
}
