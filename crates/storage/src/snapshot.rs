//! Atomic CRC32-verified snapshots.
//!
//! File layout (little-endian):
//! - `magic`:       4 bytes (`b"VSN1"`)
//! - `payload_len`: 4 bytes (`u32`)
//! - `crc32`:       4 bytes (`u32`, checksum over `payload`)
//! - `payload`:     `payload_len` bytes (UTF-8 JSON [`SnapshotData`])

use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::Path;

use crc32fast::Hasher;

use crate::error::StorageError;
use crate::types::SnapshotData;

/// Magic prefix identifying a `vecdb` snapshot v1 file.
pub const SNAPSHOT_MAGIC: &[u8; 4] = b"VSN1";

/// Current snapshot schema version.
pub const SNAPSHOT_VERSION: u32 = 1;

const SNAPSHOT_HEADER_LEN: usize = 12;

/// Atomically writes `snapshot` to `path` via a sibling `.tmp` file + `sync_data()` + rename.
pub fn save_snapshot(path: &Path, snapshot: &SnapshotData) -> Result<(), StorageError> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }

    let payload = serde_json::to_vec(snapshot)?;
    let payload_len =
        u32::try_from(payload.len()).map_err(|_| StorageError::PayloadTooLarge(payload.len()))?;
    let mut hasher = Hasher::new();
    hasher.update(&payload);
    let crc = hasher.finalize();

    let tmp_path = path.with_extension("snap.tmp");
    {
        let mut tmp_file = File::create(&tmp_path)?;
        tmp_file.write_all(SNAPSHOT_MAGIC)?;
        tmp_file.write_all(&payload_len.to_le_bytes())?;
        tmp_file.write_all(&crc.to_le_bytes())?;
        tmp_file.write_all(&payload)?;
        tmp_file.flush()?;
        tmp_file.sync_data()?;
    }

    fs::rename(&tmp_path, path)?;
    Ok(())
}

/// Loads and verifies a snapshot from `path`, returning `Ok(None)` if it does not exist.
pub fn load_snapshot(path: &Path) -> Result<Option<SnapshotData>, StorageError> {
    if !path.exists() {
        return Ok(None);
    }

    let mut file = File::open(path)?;
    let file_len = file.metadata()?.len();
    if file_len < SNAPSHOT_HEADER_LEN as u64 {
        return Err(StorageError::CorruptSnapshot(
            "snapshot shorter than header".to_string(),
        ));
    }

    let mut header = [0u8; SNAPSHOT_HEADER_LEN];
    file.read_exact(&mut header)?;
    if &header[0..4] != SNAPSHOT_MAGIC {
        return Err(StorageError::CorruptSnapshot(
            "invalid snapshot magic bytes".to_string(),
        ));
    }

    let payload_len = u32::from_le_bytes([header[4], header[5], header[6], header[7]]) as usize;
    let expected_crc = u32::from_le_bytes([header[8], header[9], header[10], header[11]]);

    if file_len != (SNAPSHOT_HEADER_LEN as u64) + (payload_len as u64) {
        return Err(StorageError::CorruptSnapshot(
            "snapshot length does not match header".to_string(),
        ));
    }

    let mut payload = vec![0u8; payload_len];
    file.read_exact(&mut payload)?;

    let mut hasher = Hasher::new();
    hasher.update(&payload);
    if hasher.finalize() != expected_crc {
        return Err(StorageError::CorruptSnapshot(
            "snapshot CRC32 checksum mismatch".to_string(),
        ));
    }

    let snapshot: SnapshotData = serde_json::from_slice(&payload)?;
    if snapshot.version != SNAPSHOT_VERSION {
        return Err(StorageError::UnsupportedVersion(snapshot.version));
    }
    Ok(Some(snapshot))
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use crate::types::{CollectionMeta, CollectionSnapshot, MetricKind, VectorRecord};
    use tempfile::tempdir;

    #[test]
    fn load_missing_returns_none() {
        let dir = tempdir().unwrap();
        assert!(load_snapshot(&dir.path().join("snapshot.snap"))
            .unwrap()
            .is_none());
    }

    #[test]
    fn save_and_load_roundtrip() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("snapshot.snap");
        let snap = SnapshotData {
            version: SNAPSHOT_VERSION,
            last_seq: 42,
            collections: vec![CollectionSnapshot {
                meta: CollectionMeta {
                    name: "items".to_string(),
                    dim: 2,
                    metric: MetricKind::Cosine,
                    m: 16,
                    ef_construction: 128,
                    ef_search: 64,
                },
                vectors: vec![VectorRecord {
                    id: 1,
                    vector: vec![0.5, 0.5],
                    payload: None,
                }],
            }],
        };

        save_snapshot(&path, &snap).unwrap();
        assert!(!path.with_extension("snap.tmp").exists());
        let loaded = load_snapshot(&path).unwrap().unwrap();
        assert_eq!(loaded, snap);
    }

    #[test]
    fn load_rejects_corrupt_and_unsupported_snapshots() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("snapshot.snap");

        fs::write(&path, b"short").unwrap();
        assert!(matches!(
            load_snapshot(&path),
            Err(StorageError::CorruptSnapshot(_))
        ));

        fs::write(&path, b"BAD!00000000").unwrap();
        assert!(matches!(
            load_snapshot(&path),
            Err(StorageError::CorruptSnapshot(_))
        ));

        let snap = SnapshotData {
            version: 99,
            last_seq: 0,
            collections: vec![],
        };
        save_snapshot(&path, &snap).unwrap();
        assert!(matches!(
            load_snapshot(&path),
            Err(StorageError::UnsupportedVersion(99))
        ));

        // Flip a byte in the payload to trigger CRC failure.
        let mut bytes = fs::read(&path).unwrap();
        let last = bytes.len() - 1;
        bytes[last] ^= 0xFF;
        fs::write(&path, bytes).unwrap();
        assert!(matches!(
            load_snapshot(&path),
            Err(StorageError::CorruptSnapshot(_))
        ));

        // Truncate payload to trigger length mismatch.
        let mut truncated = fs::read(&path).unwrap();
        truncated.pop();
        fs::write(&path, truncated).unwrap();
        assert!(matches!(
            load_snapshot(&path),
            Err(StorageError::CorruptSnapshot(_))
        ));
    }
}
