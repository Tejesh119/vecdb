# Progress Log
_Last updated: 2026-12-18 by Antigravity_

## Finished
- [x] Initialize git repository on `main`, add `.gitignore`, and make initial commit (commit `26835d5`, 2026-12-18)
- [x] Create private GitHub remote `https://github.com/Tejesh119/vecdb` and set `origin` (2026-12-18)
- [x] M0: Scaffold Cargo workspace (`vecdb-hnsw`, `vecdb-storage`, `vecdb-server`), `.gitattributes`, and `bench/README.md` (commit `e5fdc09`, 2026-12-18)
- [x] M0: Add quality gate scripts `scripts/check.sh` and `scripts/check.ps1` and verify both pass (commit `ecc4389`, 2026-12-18)
- [x] M0: Add `docs/M0_REQUIREMENTS.md`, `docs/DECISIONS.md`, `README.md`, `PROGRESS.md`, and `HANDOFF.md`; tag `v0.0.0` and push to `origin` (commit `b531024`, 2026-12-18)
- [x] M1: Write `docs/M1_REQUIREMENTS.md` and record ADR-008..ADR-010 (squared L2, zero-vector cosine, duplicate-ID/tombstone policy) (commit `088b038`, 2026-12-18)
- [x] M1: Implement `VecDbError` (`thiserror`), `validate_vector`, and `DistanceMetric` (`L2`, `Cosine`, `Dot`) with unit + `proptest` tests (commit `178ca53`, 2026-12-18)
- [x] M1: Implement `FlatIndex` (contiguous `Vec<f32>`, `u32` slots, tombstones) and `SearchResult` with unit + `proptest` tests; **99.14%** line coverage on `vecdb-hnsw` (`distance.rs` 99.37%, `flat.rs` 98.94%) via `cargo llvm-cov` (commit `00c5b50`, 2026-12-18)
- [x] M2: Write `docs/M2_REQUIREMENTS.md` and record ADR-011..ADR-012 (inline `SplitMix64` RNG, `m >= 2` and `ef = ef_search.max(k)`) (commit `cf88d58`, 2026-12-18)
- [x] M2: Add `VecDbError::InvalidConfig` variant (commit `108db4e`, 2026-12-18)
- [x] M2: Implement `HnswConfig` and `HnswIndex` (contiguous `Vec<f32>`, `u32` graph edges, simple neighbor selection Algorithm 3) with unit + `proptest` tests (commit `a9c238c`, 2026-12-18)
- [x] M2: Add recall@10 integration tests (`L2`: **1.0000**, `Cosine`: **1.0000** vs `FlatIndex` at `n=1000, d=32, M=16, efc=200, efs=128`) and `Arc<RwLock<HnswIndex>>` concurrency test; **98.82%** line coverage on `vecdb-hnsw` (`distance.rs` 99.37%, `flat.rs` 98.94%, `hnsw.rs` 98.55%) (commit `cdd8331`, 2026-12-18)

## In Progress (currently working on)
- (None — M2 released and tagged `v0.2.0`; awaiting start of M3.)

## To Do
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
