# Progress Log
_Last updated: 2026-12-18 by Antigravity_

## Finished
- [x] Initialize git repository on `main`, add `.gitignore`, and make initial commit (commit `26835d5`, 2026-12-18)
- [x] Create private GitHub remote `https://github.com/Tejesh119/vecdb` and set `origin` (2026-12-18)
- [x] M0: Scaffold Cargo workspace (`vecdb-hnsw`, `vecdb-storage`, `vecdb-server`), `.gitattributes`, and `bench/README.md` (commit `e5fdc09`, 2026-12-18)
- [x] M0: Add quality gate scripts `scripts/check.sh` and `scripts/check.ps1` and verify both pass (commit `ecc4389`, 2026-12-18)
- [x] M0: Add `docs/M0_REQUIREMENTS.md`, `docs/DECISIONS.md`, `README.md`, `PROGRESS.md`, and `HANDOFF.md`; tag `v0.0.0` and push to `origin` (2026-12-18)

## In Progress (currently working on)
- (None — M0 released; awaiting start of M1.)

## To Do
- [ ] M1: Write `docs/M1_REQUIREMENTS.md` (acceptance criteria & API sketch for distance metrics and flat index)
- [ ] M1: Add `thiserror` and `proptest` to `crates/hnsw` and implement `DistanceMetric` (`L2`, `Cosine`, `Dot`) + `VecDbError` with validation (NaN/inf, dim mismatch, zero-vector cosine)
- [ ] M1: Implement `FlatIndex` backed by contiguous `Vec<f32>` storage with insert, get, delete, search, len, and unit + property-based tests (target 80%+ line coverage)
- [ ] M1: Release M1 (coverage report via `cargo-llvm-cov`, review, merge, update logs, tag `v0.1.0`, push)
- [ ] M2: HNSW insert and search with simple neighbor selection; seeded recall@10 >= 0.95 test against `FlatIndex`; concurrency test; tag `v0.2.0`
- [ ] M3: HNSW heuristic neighbor selection (Algorithm 4), delete (tombstones), parameter tuning, reused visited-set optimization, criterion micro-benchmarks; tag `v0.3.0`
- [ ] M4: Persistence (`crates/storage`): WAL format + fsync + replay, periodic snapshots, crash-recovery tests with truncated logs, 80%+ coverage; tag `v0.4.0`
- [ ] M5: REST API (`crates/server`): `axum` + `tokio` implementing all 6 endpoints, `Arc<RwLock<...>>` shared state, integration tests for every endpoint; tag `v0.5.0`
- [ ] M6: Benchmarks vs FAISS (`IndexHNSWFlat`) and `hnswlib` in Python on SIFT1M or GloVe-100; recall-vs-QPS curve, latency percentiles, memory, build time, charts in `README.md`; tag `v0.6.0`
- [ ] M7: Polish: README, docs, flamegraph profiling, final cleanup, tag `v1.0.0`

## Future Scope
- Metadata filtering during HNSW graph traversal
- Scalar quantization (`int8` / `sq8`) and product quantization (PQ)
- Tombstone compaction / background graph rebuild
- gRPC API alongside REST
- Explicit SIMD tuning (AVX2/AVX-512/NEON) for distance kernels
- Multi-collection sharding and memory-mapped (`mmap`) snapshots
