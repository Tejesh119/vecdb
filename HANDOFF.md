# AI & Engineer Handoff

## 1. Project Summary
`vecdb` is a vector database written in Rust for fast approximate k-nearest-neighbor search over high-dimensional `f32` vectors.
Its core is a from-scratch HNSW (Hierarchical Navigable Small World) index with L2, cosine, and dot-product metrics.
Vectors live in one contiguous `Vec<f32>` and graph edges use `u32` internal indices instead of pointers.
Persistence uses a write-ahead log (WAL) plus periodic snapshots, and the server exposes a REST API via `axum` + `tokio`.
The project follows a strict SDLC with short-lived branches, Conventional Commits, automated quality gates, and M0–M7 milestones.

## 2. Current Status
- **Milestone:** M1 (Distance metrics & `FlatIndex`) — **complete**, tagged `v0.1.0`
- **Branch:** `main` (fast-forward merged from `feat/m1-metrics-and-flat-index`)
- **Last commit hash:** `00c5b50` (followed by the M1 docs commit carrying tag `v0.1.0`)
- **Is `main` green?** Yes — 18/18 tests pass, `clippy -D warnings` clean, **99.14%** line coverage on `vecdb-hnsw` (`distance.rs` 99.37%, `flat.rs` 98.94%).

## 3. Architecture
Workspace crates:
- `crates/hnsw` (`vecdb-hnsw`): pure index library with **no I/O**. Will contain distance metrics, `FlatIndex` (oracle), and `HnswIndex` (contiguous `Vec<f32>`, `u32` neighbor indices, reused visited-set).
- `crates/storage` (`vecdb-storage`): persistence layer for WAL append/replay and periodic snapshots.
- `crates/server` (`vecdb-server`): binary hosting the `axum` + `tokio` REST API over shared `Arc<RwLock<...>>` collection state.
- `bench/`: Rust `criterion` benchmarks and Python scripts comparing against `faiss` (`IndexHNSWFlat`) and `hnswlib`.
- `docs/`: milestone acceptance criteria (`M0_REQUIREMENTS.md`, ...) and ADR log (`DECISIONS.md`).
- `scripts/`: quality gate scripts (`check.sh` for POSIX/CI, `check.ps1` for native Windows PowerShell).

Planned request flow (M5):
`HTTP request -> axum handler -> Arc<RwLock<CollectionManager>> -> HNSW index (read/write lock) + WAL/snapshot storage -> JSON response`.

## 4. Key Decisions and Why
See [docs/DECISIONS.md](docs/DECISIONS.md) for the full log:
- **ADR-001:** GitHub repo `vecdb` created as private by default (safer until owner decides to make it public).
- **ADR-002:** Rust edition `2021` for broad ecosystem/tool compatibility on `rustc 1.100.1`.
- **ADR-003:** Contiguous `Vec<f32>` + `u32` indices instead of `Vec<Vec<f32>>`/pointers for cache locality, compact edge memory, and easy snapshot serialization.
- **ADR-004:** `#![deny(clippy::unwrap_used)]` and `#![warn(missing_docs)]` in library crates (`hnsw`, `storage`) to enforce `thiserror` error handling and doc comments.
- **ADR-005:** Both `scripts/check.sh` and `scripts/check.ps1` provided because `bash` resolves to WSL on this Windows host while native builds use MSVC.
- **ADR-006:** `cargo-llvm-cov` (`0.9.4`) used for coverage because `cargo-tarpaulin` is Linux-only.
- **ADR-007:** `.gitattributes` enforces LF line endings so shell scripts remain valid under Git Bash/WSL.
- **ADR-008:** Uniform lower-is-closer distance convention; `L2` is squared Euclidean (matches FAISS/hnswlib), `Cosine` is `1 - cos_sim` clamped to `[0, 2]`, `Dot` is `-dot(a, b)`.
- **ADR-009:** Finite zero vectors are valid and yield `1.0` cosine distance (never `NaN`); `NaN`/`inf` are strictly rejected.
- **ADR-010:** `FlatIndex::insert` rejects duplicate live IDs (`DuplicateId`) and uses tombstones on `delete` so `u32` slot indices stay stable while freed IDs can be re-inserted.

## 5. Conventions
- **Errors:** Use `thiserror` in libraries; no `unwrap()` in library code (`#![deny(clippy::unwrap_used)]`).
- **Naming:** Crate packages `vecdb-hnsw`, `vecdb-storage`, `vecdb-server`; branches `feat/<topic>`, `fix/<topic>`, `test/<topic>`, `docs/<topic>`, `chore/<topic>`.
- **Commits:** Small, atomic Conventional Commits (`feat(hnsw): ...`, `test(hnsw): ...`, `fix(storage): ...`, `docs: ...`). Never commit on red.
- **Pushing & tags:** Push only at milestone boundaries; tag each completed milestone `v0.<n>.0`.
- **Testing:** Unit tests in `#[cfg(test)] mod tests`, integration tests in `tests/`, `proptest` for distance/index invariants, `FlatIndex` as recall@10 >= 0.95 oracle (fixed RNG seed), 80%+ line coverage target on `hnsw` and `storage`.

## 6. How to Build, Test, Run, and Benchmark
```powershell
# Quality gate (Windows PowerShell)
.\scripts\check.ps1

# Quality gate (Git Bash / WSL / Linux)
"C:\Program Files\Git\bin\bash.exe" scripts/check.sh

# Build and run server skeleton
cargo run -p vecdb-server

# Line coverage (from M1 onward)
cargo llvm-cov --package vecdb-hnsw --package vecdb-storage --summary-only

# Python benchmark environment (M6)
bench\.venv\Scripts\python.exe -c "import numpy, matplotlib, faiss, hnswlib; print('OK')"
```

## 7. Known Issues, Hacks, and Gotchas
- On this Windows machine, bare `bash` points to `C:\Windows\system32\bash.exe` (WSL launcher), not Git Bash (`C:\Program Files\Git\bin\bash.exe`). Use `.\scripts\check.ps1` in PowerShell or invoke Git Bash explicitly.
- An already-open terminal may need `PATH` refreshed to include `C:\Users\user\.cargo\bin`.
- `bench/.venv` uses Python 3.12 (not default 3.13) because `faiss-cpu` and `hnswlib` wheels/builds work cleanly on 3.12 without `cmake`.
- `cargo-flamegraph` on Windows uses ETW/`blondie` and may require an elevated shell or WSL for full symbols (M7).

## 8. Immediate Next Steps
1. Create `docs/M2_REQUIREMENTS.md` defining acceptance criteria and API sketch for `HnswIndex` (`m`, `ef_construction`, `ef_search`, deterministic seeded RNG level sampling, simple neighbor selection Algorithm 3).
2. Create branch `feat/m2-hnsw-core`, implement `crates/hnsw/src/hnsw.rs` (contiguous `Vec<f32>`, `u32` adjacency lists per layer, greedy upper-layer descent, `search_layer` with min/max `BinaryHeap`), and re-export from `crates/hnsw/src/lib.rs`.
3. Add unit tests, `proptest` invariants, an integration test in `crates/hnsw/tests/recall.rs` asserting `recall@10 >= 0.95` vs `FlatIndex` on a seeded random dataset, and a concurrency test (`Arc<RwLock<HnswIndex>>` with parallel searches + inserts); verify 80%+ coverage, update docs, merge, tag `v0.2.0`, and push.

## 9. Open Questions
- Should the GitHub repository `https://github.com/Tejesh119/vecdb` stay **private** or be changed to **public**?
- For M6 benchmarks, do you prefer **SIFT1M** (128-dim L2) or **GloVe-100** (100-dim cosine), or both?
- Should duplicate vector IDs on insert **upsert/overwrite** or return an **error**? (Default plan for M1/M2: document explicit choice in `docs/DECISIONS.md` — overwrite with tombstone or reject with `DuplicateId`; will pick rejecting with `DuplicateId` in `FlatIndex` unless instructed otherwise, or clarify before M5 REST upsert semantics.)

## 10. Prompt-for-Next-AI
> Read `HANDOFF.md`, `PROGRESS.md`, and `docs/DECISIONS.md`. Run `.\scripts\check.ps1` (or `scripts/check.sh` on POSIX) to confirm `main` is green. Then start the next milestone listed under `To Do` in `PROGRESS.md` following the SDLC phases (Requirements -> Design -> Implementation -> Testing -> Review -> Release), keeping commits atomic on a short-lived branch and updating `PROGRESS.md` and `HANDOFF.md` before finishing.
