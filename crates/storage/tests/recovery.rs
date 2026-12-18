//! Integration tests for WAL crash recovery, CRC validation, and snapshot replay.

use std::fs::{self, OpenOptions};
use std::io::Write;

use crc32fast::Hasher;
use tempfile::tempdir;
use vecdb_storage::{
    CollectionMeta, CollectionSnapshot, MetricKind, StorageEngine, VectorRecord, Wal, WalOp,
    WAL_HEADER_LEN, WAL_MAGIC,
};

fn sample_meta(name: &str) -> CollectionMeta {
    CollectionMeta {
        name: name.to_string(),
        dim: 3,
        metric: MetricKind::L2,
        m: 16,
        ef_construction: 128,
        ef_search: 64,
    }
}

fn insert_op(collection: &str, id: u64, val: f32) -> WalOp {
    WalOp::Insert {
        collection: collection.to_string(),
        record: VectorRecord {
            id,
            vector: vec![val, val + 1.0, val + 2.0],
            payload: Some(serde_json::json!({ "id": id })),
        },
    }
}

#[test]
fn empty_dir_initializes_cleanly() {
    let dir = tempdir().expect("tempdir");
    let (engine, state) = StorageEngine::open(dir.path()).expect("open");
    assert_eq!(engine.dir(), dir.path());
    assert_eq!(engine.last_seq(), 0);
    assert_eq!(engine.ops_since_snapshot(), 0);
    assert!(state.snapshot.is_none());
    assert!(state.trailing_ops.is_empty());
    assert_eq!(state.last_seq, 0);
    assert_eq!(state.discarded_wal_bytes, 0);
}

#[test]
fn replay_recovers_before_truncated_header_and_payload() {
    let dir = tempdir().expect("tempdir");
    let wal_path = dir.path().join("wal.log");

    {
        let mut wal = Wal::open(&wal_path).expect("open wal");
        wal.append(
            1,
            &WalOp::CreateCollection {
                meta: sample_meta("c"),
            },
        )
        .expect("append 1");
        wal.append(2, &insert_op("c", 1, 1.0)).expect("append 2");
    }
    let valid_len = fs::metadata(&wal_path).expect("meta").len();

    // Case 1: Truncated header appended after valid records.
    {
        let mut f = OpenOptions::new()
            .append(true)
            .open(&wal_path)
            .expect("open append");
        f.write_all(&WAL_MAGIC[..2]).expect("partial header");
    }
    let rep = Wal::replay(&wal_path).expect("replay");
    assert_eq!(rep.records.len(), 2);
    assert!(rep.truncated);
    assert!(!rep.corrupted);
    assert_eq!(rep.valid_bytes, valid_len);
    assert_eq!(rep.discarded_bytes, 2);

    // Case 2: StorageEngine repairs tail and continues cleanly with seq 3.
    {
        let (mut engine, state) = StorageEngine::open(dir.path()).expect("reopen");
        assert_eq!(state.trailing_ops.len(), 2);
        assert_eq!(state.discarded_wal_bytes, 2);
        assert_eq!(engine.append(&insert_op("c", 2, 2.0)).expect("append 3"), 3);
    }

    // Case 3: Append a full record then chop off the last 5 bytes (truncated payload).
    {
        let mut wal = Wal::open(&wal_path).expect("open wal");
        wal.append(4, &insert_op("c", 3, 3.0)).expect("append 4");
    }
    let full_len = fs::metadata(&wal_path).expect("meta").len();
    fs::OpenOptions::new()
        .write(true)
        .open(&wal_path)
        .expect("open truncate")
        .set_len(full_len - 5)
        .expect("set_len");

    let rep2 = Wal::replay(&wal_path).expect("replay 2");
    assert_eq!(rep2.records.len(), 3);
    assert!(rep2.truncated);
    assert!(!rep2.corrupted);
    assert!(rep2.discarded_bytes > 0);
}

#[test]
fn replay_stops_on_bad_magic_crc_mismatch_and_invalid_json() {
    let dir = tempdir().expect("tempdir");
    let wal_path = dir.path().join("wal.log");

    let write_valid_prefix = || {
        let _ = fs::remove_file(&wal_path);
        let mut wal = Wal::open(&wal_path).expect("open wal");
        wal.append(1, &insert_op("c", 1, 1.0)).expect("append 1");
        fs::metadata(&wal_path).expect("meta").len()
    };

    // 1. Bad magic bytes.
    let prefix = write_valid_prefix();
    {
        let mut f = OpenOptions::new()
            .append(true)
            .open(&wal_path)
            .expect("open");
        f.write_all(&[b'X'; WAL_HEADER_LEN]).expect("bad magic");
    }
    let r = Wal::replay(&wal_path).expect("replay");
    assert_eq!(r.records.len(), 1);
    assert!(r.corrupted);
    assert!(!r.truncated);
    assert_eq!(r.valid_bytes, prefix);

    // 2. Flip a byte inside second record payload -> CRC mismatch.
    let prefix = write_valid_prefix();
    {
        let mut wal = Wal::open(&wal_path).expect("open wal");
        wal.append(2, &insert_op("c", 2, 2.0)).expect("append 2");
    }
    let mut bytes = fs::read(&wal_path).expect("read");
    let last = bytes.len() - 1;
    bytes[last] ^= 0x5A;
    fs::write(&wal_path, bytes).expect("write");
    let r = Wal::replay(&wal_path).expect("replay");
    assert_eq!(r.records.len(), 1);
    assert!(r.corrupted);
    assert_eq!(r.valid_bytes, prefix);

    // 3. Valid CRC32 over malformed JSON payload.
    let prefix = write_valid_prefix();
    {
        let payload = b"{not-json";
        let seq = 2u64.to_le_bytes();
        let mut hasher = Hasher::new();
        hasher.update(&seq);
        hasher.update(payload);
        let crc = hasher.finalize();

        let mut f = OpenOptions::new()
            .append(true)
            .open(&wal_path)
            .expect("open");
        f.write_all(WAL_MAGIC).expect("magic");
        f.write_all(&(payload.len() as u32).to_le_bytes())
            .expect("len");
        f.write_all(&crc.to_le_bytes()).expect("crc");
        f.write_all(&seq).expect("seq");
        f.write_all(payload).expect("payload");
    }
    let r = Wal::replay(&wal_path).expect("replay");
    assert_eq!(r.records.len(), 1);
    assert!(r.corrupted);
    assert_eq!(r.valid_bytes, prefix);
}

#[test]
fn snapshot_compacts_wal_and_replays_only_newer_records() {
    let dir = tempdir().expect("tempdir");

    {
        let (mut engine, _) = StorageEngine::open(dir.path()).expect("open");
        let meta = sample_meta("vecs");
        assert_eq!(
            engine
                .append(&WalOp::CreateCollection { meta: meta.clone() })
                .expect("create"),
            1
        );
        assert_eq!(engine.append(&insert_op("vecs", 10, 1.0)).expect("ins1"), 2);
        assert_eq!(engine.ops_since_snapshot(), 2);

        let snap_seq = engine
            .save_snapshot(vec![CollectionSnapshot {
                meta,
                vectors: vec![VectorRecord {
                    id: 10,
                    vector: vec![1.0, 2.0, 3.0],
                    payload: Some(serde_json::json!({"id": 10})),
                }],
            }])
            .expect("snapshot");
        assert_eq!(snap_seq, 2);
        assert_eq!(engine.ops_since_snapshot(), 0);
        assert_eq!(
            fs::metadata(dir.path().join("wal.log"))
                .expect("wal meta")
                .len(),
            0
        );

        // Append trailing operations after the snapshot.
        assert_eq!(engine.append(&insert_op("vecs", 20, 4.0)).expect("ins2"), 3);
        assert_eq!(
            engine
                .append(&WalOp::Delete {
                    collection: "vecs".to_string(),
                    id: 10,
                })
                .expect("del"),
            4
        );
    }

    // Inject a stale seq=1 record manually into WAL to verify base_seq filtering.
    {
        let mut wal = Wal::open(dir.path().join("wal.log")).expect("wal open");
        wal.append(1, &insert_op("vecs", 99, 9.0))
            .expect("stale append");
    }

    let (engine, state) = StorageEngine::open(dir.path()).expect("reopen");
    let snap = state.snapshot.expect("snapshot present");
    assert_eq!(snap.last_seq, 2);
    assert_eq!(snap.collections.len(), 1);
    assert_eq!(state.trailing_ops.len(), 2);
    assert_eq!(state.trailing_ops[0].seq, 3);
    assert_eq!(state.trailing_ops[1].seq, 4);
    assert_eq!(state.last_seq, 4);
    assert_eq!(engine.last_seq(), 4);
    assert_eq!(engine.ops_since_snapshot(), 2);
}
