# Milestone 4 — Persistence (WAL + Snapshots): Requirements & Design

## Goal
Implement crash-safe persistence in `crates/storage` (`vecdb-storage`) using a
checksummed write-ahead log (WAL) and atomic periodic snapshots so collections,
vectors, payloads, and deletions survive restarts and torn writes.

## Acceptance Criteria
- [x] `StorageError` implemented with `thiserror` (I/O, serialization,
      corrupt snapshot, invalid magic/CRC).
- [x] Binary WAL (`wal.log`):
  - Header: `b"VWL1"` (4B) + `payload_len` (u32 LE) + `crc32` (u32 LE over
    `seq || payload`) + `seq` (u64 LE).
  - Operations: `CreateCollection`, `Insert`, `Delete`.
  - Every `append` flushes and calls `sync_data()`.
  - Replay stops cleanly on truncated tail or corrupt magic/CRC and returns all
    valid preceding records along with `valid_bytes` and corruption metadata.
  - Tail repair truncates `wal.log` to `valid_bytes` before new appends.
- [x] Atomic snapshots (`snapshot.snap`):
  - Envelope: `b"VSN1"` (4B) + `payload_len` (u32 LE) + `crc32` (u32 LE) +
    JSON `SnapshotData { version, last_seq, collections }`.
  - Writes to `snapshot.snap.tmp`, calls `sync_data()`, atomically renames to
    `snapshot.snap`.
- [x] `StorageEngine` combines snapshot + WAL:
  - `open(dir)` loads snapshot (if any), replays WAL entries with
    `seq > snapshot.last_seq`, repairs any torn WAL tail.
  - `save_snapshot` atomically writes snapshot then truncates `wal.log`.
- [x] Zero `unwrap()` calls in production library code.
- [x] Unit tests + crash-recovery integration tests (`crates/storage/tests/recovery.rs`):
      empty boot, truncated header, truncated payload, bit-flip CRC corruption,
      snapshot + trailing WAL replay, restart equivalence, duplicate-seq skipping.
- [x] Line coverage on `vecdb-storage` **>= 80%** (actual: **98.04%** via `cargo llvm-cov`).
- [x] Quality gate passes; merged to `main`, tagged `v0.4.0`, and pushed.
