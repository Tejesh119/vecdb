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
- [x] C0 (Hygiene): Verified `v1.0.0` tag exists locally & on `origin`; added `.github/workflows/ci.yml` (Ubuntu + Windows matrix: `fmt`, `clippy -D warnings`, `test`); re-measured `cargo llvm-cov` (`vecdb-hnsw` **98.99%**, `vecdb-storage` **98.04%**, `vecdb-server` **85.65%**, total **95.49%**); added Linux/macOS command equivalents in `README.md` (commit `96b0fdf`, 2026-12-19)
- [x] C1 (Fair memory): Fresh subprocess per engine with identical `rss_before_build`/`rss_after_build` delta and separate `peak_rss_mb`; on SIFT 50k: `vecdb` **34.3 MB delta / 68.2 MB peak** vs FAISS **46.2 / 134.2 MB** vs hnswlib **45.5 / 133.3 MB**; build dropped to **29.25s** with `lto=fat`, `target-cpu=native` (commit `bffb2be`, 2026-12-19)
- [x] C2 (Build-time investigation): Profiled 20k SIFT1M (`add_reverse_edge` was **73.1%**, 106.2M dist calls, 659k prunes); Fix #1 selected `M` outgoing neighbors on layer 0 per Algorithm 1 (**29.25s → 12.83s**, 2.28× faster, recall Δ ≤ 0.0027 at ef≥32); Fix #2 reused all scratch buffers (**33.9 MB** RSS Δ, +7–8% QPS at ef=64/256, identical recall) (commits `e9ee6da`, `752dd91`, `8d44457`, 2026-12-19)
- [x] C3 (AVX2+FMA SIMD): Added runtime-dispatched `std::arch::x86_64` AVX2+FMA kernels for L2/Dot/Cosine with scalar fallback & oracle tests (`1e-4` rel error across dims `1..=137`, zeros, `1e-3..=1e3` scales); SIFT 50k build **`13.05s → 5.07s`** (**2.57×**), query QPS **`1.6–2.7×`**, recall bit-for-bit identical; recorded ADR-019 (2026-12-19)

## In Progress (currently working on)
- [ ] B0–B5 on `feat/v1.1-perf-and-report` (target tag `v1.1.0`): integrate B0 loader/checks, run Level A 100k & full SIFT1M (1t/6t/16t, 3 repeats, median/min/max), Level B HTTP servers (`vecdb`, FAISS+FastAPI, Chroma) + `oha`, `plot.py`, `REPORT.md`, README matched-recall summary, PR, merge, tag `v1.1.0`.

## To Do
- [ ] B1: Level A harnesses on `sift100k` (`ef=[10,20,40,80,160,320]`, 3 repeats, median/min/max, `results/level_a.csv`, sanity checks, unit tests)

## Future Scope
- Metadata filtering during HNSW graph traversal
- Scalar quantization (`int8` / `sq8`) and product quantization (PQ)
- Tombstone compaction / background graph rebuild
- gRPC API alongside REST
- Explicit SIMD tuning (AVX2/AVX-512/NEON) for distance kernels
- Multi-collection sharding and memory-mapped (`mmap`) snapshots
