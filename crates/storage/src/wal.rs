//! Checksummed binary-framed write-ahead log (WAL).
//!
//! Record layout (little-endian):
//! - `magic`:       4 bytes (`b"VWL1"`)
//! - `payload_len`: 4 bytes (`u32`)
//! - `crc32`:       4 bytes (`u32`, checksum over `seq || payload`)
//! - `seq`:         8 bytes (`u64`)
//! - `payload`:     `payload_len` bytes (UTF-8 JSON [`WalOp`])

use std::fs::{File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

use crc32fast::Hasher;

use crate::error::StorageError;
use crate::types::{WalOp, WalRecord};

/// Magic prefix identifying a `vecdb` WAL v1 record.
pub const WAL_MAGIC: &[u8; 4] = b"VWL1";

/// Fixed record header size in bytes (`magic + payload_len + crc32 + seq`).
pub const WAL_HEADER_LEN: usize = 20;

/// Outcome of replaying a WAL file from offset `0`.
#[derive(Debug, Clone, PartialEq)]
pub struct ReplayReport {
    /// Valid records recovered in file order.
    pub records: Vec<WalRecord>,
    /// Byte offset immediately after the last valid record.
    pub valid_bytes: u64,
    /// Number of trailing bytes skipped due to truncation or corruption.
    pub discarded_bytes: u64,
    /// Whether replay stopped due to a truncated record tail.
    pub truncated: bool,
    /// Whether replay stopped due to invalid magic, CRC mismatch, or invalid JSON.
    pub corrupted: bool,
}

/// Append-only WAL handle backed by a local file.
#[derive(Debug)]
pub struct Wal {
    path: PathBuf,
    file: File,
}

impl Wal {
    /// Opens (or creates) a WAL file at `path` positioned at the end for appending.
    pub fn open(path: impl Into<PathBuf>) -> Result<Self, StorageError> {
        let path = path.into();
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }
        let mut file = OpenOptions::new()
            .create(true)
            .read(true)
            .write(true)
            .truncate(false)
            .open(&path)?;
        file.seek(SeekFrom::End(0))?;
        Ok(Self { path, file })
    }

    /// Returns the filesystem path of this WAL file.
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Appends a record to the WAL, flushes, and calls `sync_data()`.
    pub fn append(&mut self, seq: u64, op: &WalOp) -> Result<(), StorageError> {
        let frame = encode_record(seq, op)?;
        self.file.write_all(&frame)?;
        self.file.flush()?;
        self.file.sync_data()?;
        Ok(())
    }

    /// Replays all valid leading records from `path`.
    ///
    /// Stops cleanly at the first truncated tail, bad magic, CRC32 mismatch,
    /// or malformed JSON payload without discarding prior valid records.
    pub fn replay(path: &Path) -> Result<ReplayReport, StorageError> {
        if !path.exists() {
            return Ok(ReplayReport {
                records: Vec::new(),
                valid_bytes: 0,
                discarded_bytes: 0,
                truncated: false,
                corrupted: false,
            });
        }

        let mut file = File::open(path)?;
        let file_len = file.metadata()?.len();
        let mut offset = 0u64;
        let mut records = Vec::new();
        let mut truncated = false;
        let mut corrupted = false;

        let mut header = [0u8; WAL_HEADER_LEN];
        while offset < file_len {
            let remaining = file_len - offset;
            if remaining < WAL_HEADER_LEN as u64 {
                truncated = true;
                break;
            }
            file.read_exact(&mut header)?;

            if &header[0..4] != WAL_MAGIC {
                corrupted = true;
                break;
            }
            let payload_len =
                u32::from_le_bytes([header[4], header[5], header[6], header[7]]) as usize;
            let expected_crc = u32::from_le_bytes([header[8], header[9], header[10], header[11]]);
            let seq_bytes = [
                header[12], header[13], header[14], header[15], header[16], header[17], header[18],
                header[19],
            ];
            let seq = u64::from_le_bytes(seq_bytes);

            let record_len = (WAL_HEADER_LEN as u64) + (payload_len as u64);
            if remaining < record_len {
                truncated = true;
                break;
            }

            let mut payload = vec![0u8; payload_len];
            file.read_exact(&mut payload)?;

            if compute_crc(&seq_bytes, &payload) != expected_crc {
                corrupted = true;
                break;
            }

            let op: WalOp = match serde_json::from_slice(&payload) {
                Ok(op) => op,
                Err(_) => {
                    corrupted = true;
                    break;
                }
            };

            records.push(WalRecord { seq, op });
            offset += record_len;
        }

        Ok(ReplayReport {
            records,
            valid_bytes: offset,
            discarded_bytes: file_len.saturating_sub(offset),
            truncated,
            corrupted,
        })
    }

    /// Truncates the WAL file to `valid_bytes` and seeks to the end.
    pub fn truncate_to(&mut self, valid_bytes: u64) -> Result<(), StorageError> {
        self.file.set_len(valid_bytes)?;
        self.file.seek(SeekFrom::Start(valid_bytes))?;
        self.file.sync_data()?;
        Ok(())
    }
}

fn compute_crc(seq_bytes: &[u8; 8], payload: &[u8]) -> u32 {
    let mut hasher = Hasher::new();
    hasher.update(seq_bytes);
    hasher.update(payload);
    hasher.finalize()
}

fn encode_record(seq: u64, op: &WalOp) -> Result<Vec<u8>, StorageError> {
    let payload = serde_json::to_vec(op)?;
    let payload_len =
        u32::try_from(payload.len()).map_err(|_| StorageError::PayloadTooLarge(payload.len()))?;
    let seq_bytes = seq.to_le_bytes();
    let crc = compute_crc(&seq_bytes, &payload);

    let mut frame = Vec::with_capacity(WAL_HEADER_LEN + payload.len());
    frame.extend_from_slice(WAL_MAGIC);
    frame.extend_from_slice(&payload_len.to_le_bytes());
    frame.extend_from_slice(&crc.to_le_bytes());
    frame.extend_from_slice(&seq_bytes);
    frame.extend_from_slice(&payload);
    Ok(frame)
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use crate::types::{CollectionMeta, MetricKind, VectorRecord};
    use tempfile::tempdir;

    fn sample_meta() -> CollectionMeta {
        CollectionMeta {
            name: "docs".to_string(),
            dim: 3,
            metric: MetricKind::L2,
            m: 16,
            ef_construction: 128,
            ef_search: 64,
        }
    }

    #[test]
    fn replay_missing_file_returns_empty_report() {
        let dir = tempdir().unwrap();
        let report = Wal::replay(&dir.path().join("missing.wal")).unwrap();
        assert!(report.records.is_empty());
        assert_eq!(report.valid_bytes, 0);
        assert_eq!(report.discarded_bytes, 0);
        assert!(!report.truncated);
        assert!(!report.corrupted);
    }

    #[test]
    fn append_and_replay_roundtrip() {
        let dir = tempdir().unwrap();
        let wal_path = dir.path().join("wal.log");
        let mut wal = Wal::open(&wal_path).unwrap();
        assert_eq!(wal.path(), wal_path.as_path());

        let op1 = WalOp::CreateCollection {
            meta: sample_meta(),
        };
        let op2 = WalOp::Insert {
            collection: "docs".to_string(),
            record: VectorRecord {
                id: 7,
                vector: vec![1.0, 2.0, 3.0],
                payload: Some(serde_json::json!({"tag": "rust"})),
            },
        };
        let op3 = WalOp::Delete {
            collection: "docs".to_string(),
            id: 7,
        };

        wal.append(1, &op1).unwrap();
        wal.append(2, &op2).unwrap();
        wal.append(3, &op3).unwrap();
        drop(wal);

        let report = Wal::replay(&wal_path).unwrap();
        assert_eq!(report.records.len(), 3);
        assert!(!report.truncated);
        assert!(!report.corrupted);
        assert_eq!(report.discarded_bytes, 0);
        assert_eq!(report.records[0], WalRecord { seq: 1, op: op1 });
        assert_eq!(report.records[1], WalRecord { seq: 2, op: op2 });
        assert_eq!(report.records[2], WalRecord { seq: 3, op: op3 });
    }
}
