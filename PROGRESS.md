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
- [x] M3: Write `docs/M3_REQUIREMENTS.md` and record ADR-013..ADR-015 (heuristic selection with `keep_pruned_connections`, flat layer-0 buffer, generation-stamped `VisitedSet`) (commit `9ca80cc`, 2026-12-18)
- [x] M3: Implement Algorithm 4 heuristic selection, tombstone deletion (`delete`, `deleted_count`, `total_slots`, entry-point & all-deleted edge cases), flat contiguous `layer0` buffer, and `SearchScratch`/`VisitedSet` (commit `c844850`, 2026-12-18)
- [x] M3: Add 50%-tombstone (`recall@10 = 1.0000`, 0 deleted IDs returned) and clustered dataset (`recall@10 = 1.0000`) integration tests; **98.99%** line coverage on `vecdb-hnsw` (`distance.rs` 99.37%, `flat.rs` 98.94%, `hnsw.rs` 98.92%) (commit `5794635`, 2026-12-18)
- [x] M3: Add `vecdb-bench` criterion harness (`n=5000, d=64, k=10, M=16, efc=128` L2 release): `flat_exact` **422.6 µs**, `hnsw_ef32_scratch` **76.1 µs** (5.6x faster), `hnsw_ef64_scratch` **115.6 µs** (3.7x), `hnsw_ef128_scratch` **200.1 µs** (2.1x) (commit `766ab3a`, 2026-12-18)
- [x] M4: Implement `vecdb-storage` (`Wal`, `snapshot`, `StorageEngine`) with CRC32 framing, atomic temp+rename snapshots, crash-recovery tests; **98.04%** line coverage (`engine.rs` 98.55%, `snapshot.rs` 97.60%, `wal.rs` 98.17%) via `cargo llvm-cov` (commit `1fbd5e2`, 2026-12-18)
- [x] M5: Implement `vecdb-server` (`axum 0.8` + `tokio`) with all 6 REST endpoints + `/health`, atomic batch validation, `Arc<RwLock<Database>>`, WAL/auto-snapshot persistence, and restart recovery integration tests; 47/47 workspace tests pass (commit `ca3df04`, 2026-12-18)
- [x] M6: Benchmark `vecdb` vs `FAISS (IndexHNSWFlat)` and `hnswlib` on SIFT1M prefix (`N=50,000, d=128, Q=1,000, M=16, efC=100`); `vecdb` hits **0.9932 recall@10 @ 4,789 QPS** (ef=64), ~1.7–2.1x slower query and ~9x slower build than SIMD C++; charts saved to `docs/bench_recall_qps.png` and `docs/bench_latency.png` (commit `49c7a9b`, tag `v0.6.0`, 2026-12-18)
- [x] M7: Polish `README.md` with architecture, REST examples, benchmark table & charts; add `docs/M7_PROFILING.md`; bump workspace version to `1.0.0`; run final quality gate and tag `v1.0.0` (commit `00bafb7`, 2026-12-18)
- [x] Repo visibility switched to PUBLIC on GitHub (commit `4105274`, 2026-12-19)
- [x] B0: Verified native Windows environment, AC power + High Performance scheme, exact P/E-core topology (`EfficiencyClass=1` CPUs `0..=11`, `EfficiencyClass=0` CPUs `12..=15`); added `scripts/get_data.sh`/`ps1`, `bench/python/dataset.py`, `bench/python/env_check.py`, Python unit tests (3/3 pass), `validate-gt` binary; verified SIFT1M SHA256, `FlatIndex` vs SIFT1M ground truth = **1.000000** (50 queries × 1M), computed `data/sift100k` exact ground truth (2026-12-19)

## In Progress (currently working on)
- (None — B0 complete and pushed on `feat/benchmarks`; awaiting start of B1.)

## To Do
- [ ] B1: Level A harnesses for `vecdb`, `faiss-cpu`, `hnswlib` on `sift100k` (`ef=[10,20,40,80,160,320]`, 3 repeats, median/min/max, `results/level_a.csv`, sanity checks, unit tests)
- [ ] B2: Full SIFT1M Level A runs (`1t` P-core 0, `6t` P-cores `0x555`, `16t` all threads `0xFFFF`) with 60s cooldowns
- [ ] B3: Level B HTTP servers (`vecdb` axum, `bench/python/faiss_server.py`, Chroma server mode) and `oha` load tests (concurrency 1, 8, 16, 64 -> `results/level_b.csv`)
- [ ] B4: `bench/python/plot.py` generating markdown tables from CSVs and 4 charts in `report/`
- [ ] B5: `REPORT.md` + `README.md` update, PR to `main`, merge when green, tag `v0.7.0`, push

## Future Scope
- Metadata filtering during HNSW graph traversal
- Scalar quantization (`int8` / `sq8`) and product quantization (PQ)
- Tombstone compaction / background graph rebuild
- gRPC API alongside REST
- Explicit SIMD tuning (AVX2/AVX-512/NEON) for distance kernels
- Multi-collection sharding and memory-mapped (`mmap`) snapshots
