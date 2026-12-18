# Architecture Decision Log

Lightweight record of non-obvious technical and workflow decisions.
Format: Date, Decision, Alternatives considered, Reason.

---

## ADR-001: Private GitHub repository by default (superseded 2026-12-19: now public)
- **Date:** 2026-12-18 (updated 2026-12-19)
- **Decision:** Created `https://github.com/Tejesh119/vecdb` as **private** initially; switched to **public** on 2026-12-19 per owner instruction.
- **Alternatives considered:** Public repository immediately.
- **Reason:** Safer default when visibility was not specified; owner subsequently requested making it public after `v1.0.0`.

## ADR-002: Rust edition 2021 for workspace crates
- **Date:** 2026-12-18
- **Decision:** Use `edition = "2021"` across the workspace (installed toolchain is `rustc 1.100.1`).
- **Alternatives considered:** Edition 2024.
- **Reason:** Broad compatibility with tooling (`cargo-llvm-cov`, IDEs, crates) and familiar idioms; can upgrade later if needed.

## ADR-003: Contiguous `Vec<f32>` storage and `u32` graph indices
- **Date:** 2026-12-18
- **Decision:** In `crates/hnsw`, store all vectors in a single contiguous `Vec<f32>` and represent HNSW graph neighbor edges as `u32` internal node indices.
- **Alternatives considered:** `Vec<Vec<f32>>`, heap-allocated nodes with `Arc`/`Rc` pointers, or `usize` indices.
- **Reason:** Eliminates pointer chasing and per-vector heap allocations, improves CPU cache locality during distance scans, halves edge memory vs `usize` on 64-bit targets, and simplifies serialization for snapshots. Supports up to ~4 billion vectors per collection.

## ADR-004: Strict lints with no `unwrap()` in library code
- **Date:** 2026-12-18
- **Decision:** Enforce `#![deny(clippy::unwrap_used)]` and `#![warn(missing_docs)]` in library crates (`hnsw`, `storage`), while allowing `unwrap()` in `#[cfg(test)]` modules where appropriate.
- **Alternatives considered:** Convention only without compiler enforcement.
- **Reason:** Makes error handling via `thiserror` and explicit propagation non-negotiable in production library paths and keeps public APIs documented.

## ADR-005: Provide `scripts/check.ps1` alongside `scripts/check.sh`
- **Date:** 2026-12-18
- **Decision:** Keep `scripts/check.sh` as the canonical POSIX/CI quality gate script and include `scripts/check.ps1` as a thin PowerShell mirror for Windows development.
- **Alternatives considered:** Only `scripts/check.sh`.
- **Reason:** On this Windows host, `bash` on `PATH` points to WSL (`C:\Windows\system32\bash.exe`) while native builds use MSVC; `scripts/check.ps1` lets Windows engineers run the exact same gate natively, while `scripts/check.sh` works under Git Bash, WSL, and Linux CI.

## ADR-006: Line coverage via `cargo-llvm-cov` on Windows
- **Date:** 2026-12-18
- **Decision:** Use `cargo-llvm-cov` (`0.9.4`) with `llvm-tools-preview` to measure line coverage on `hnsw` and `storage`.
- **Alternatives considered:** `cargo-tarpaulin`.
- **Reason:** `cargo-tarpaulin` is Linux-only; `cargo-llvm-cov` works natively on Windows MSVC and Linux/macOS.

## ADR-007: Enforce LF line endings via `.gitattributes`
- **Date:** 2026-12-18
- **Decision:** Track source, config, docs, and `.sh` scripts with LF endings (`*.ps1` with CRLF).
- **Alternatives considered:** Rely on per-machine `core.autocrlf`.
- **Reason:** Prevents CRLF breakage in `scripts/check.sh` when executed via Git Bash or WSL.

## ADR-008: Lower-is-closer distance convention and squared L2
- **Date:** 2026-12-18
- **Decision:** Across all metrics, lower returned distance means closer/more similar: `L2` computes **squared Euclidean** distance, `Cosine` computes `1.0 - cosine_similarity` clamped to `[0.0, 2.0]`, and `Dot` computes `-dot(a, b)`.
- **Alternatives considered:** Euclidean `sqrt` for L2; returning raw similarity for Cosine/Dot with metric-specific heap ordering.
- **Reason:** Squared L2 avoids `sqrt` in hot loops and matches FAISS (`IndexHNSWFlat`) and `hnswlib` (`l2` space) for apples-to-apples M6 benchmarks. A single min-distance convention keeps HNSW traversal heaps uniform without branching.

## ADR-009: Zero vectors with Cosine return distance `1.0`
- **Date:** 2026-12-18
- **Decision:** Finite vectors containing all zeros are accepted by `validate_vector`. When computing `Cosine` distance and either vector has zero norm, return `1.0` (orthogonal/neutral distance) instead of `NaN` or an error.
- **Alternatives considered:** Rejecting zero vectors on insert/search; returning `NaN`.
- **Reason:** Rejecting zero vectors is overly rigid for sparse/uninitialized embeddings, while `NaN` breaks total ordering and corrupts HNSW heaps. Returning `1.0` keeps distances finite, bounded in `[0.0, 2.0]`, and deterministic. `NaN`/`inf` inputs are still strictly rejected.

## ADR-010: Reject duplicate live IDs in `FlatIndex` and use tombstones on delete
- **Date:** 2026-12-18
- **Decision:** `FlatIndex::insert` rejects duplicate *live* IDs with `VecDbError::DuplicateId`. `FlatIndex::delete` marks the slot as a tombstone (`deleted[slot] = true`) and removes the ID from `id_to_slot`, allowing future re-insertion under that ID while keeping existing `u32` slot indices stable.
- **Alternatives considered:** Swap-remove deletion; silent overwrite.
- **Reason:** Tombstones match the planned HNSW deletion model in M3 and preserve stable `u32` slot indices. Explicit `DuplicateId` prevents accidental silent overwrites at the index layer; upsert semantics can still be layered at the REST API level if requested later.

## ADR-011: Inline deterministic `SplitMix64` PRNG for HNSW level sampling
- **Date:** 2026-12-18
- **Decision:** Implement a small `SplitMix64` PRNG inline in `crates/hnsw/src/hnsw.rs` (default fixed seed, customizable via `HnswIndex::with_seed`) rather than adding `rand` as a runtime dependency.
- **Alternatives considered:** Adding the `rand` crate (`thread_rng` / `StdRng`).
- **Reason:** Keeps `vecdb-hnsw` dependency-minimal (only `thiserror` at runtime), guarantees deterministic reproducible graph construction across runs and platforms, and simplifies recall testing and debugging.

## ADR-012: Effective beam width `ef = ef_search.max(k)` and `m >= 2`
- **Date:** 2026-12-18
- **Decision:** Require `m >= 2` (so `ln(m) > 0` for `level_mult = 1.0 / ln(m)`), `ef_construction >= 1`, and `ef_search >= 1`. During search, use `ef = ef_search.max(k)`.
- **Alternatives considered:** Allowing `m == 1` with a special-case constant; capping returned results at `ef_search` when `k > ef_search`.
- **Reason:** Matches standard HNSW behavior (`hnswlib`, FAISS) and ensures queries asking for `k > ef_search` (or `k > len`) still return up to `min(k, len)` results instead of silently truncating at `ef_search`.

## ADR-013: Heuristic neighbor selection with `keep_pruned_connections = true`
- **Date:** 2026-12-18
- **Decision:** Replace Algorithm 3 (simple closest-M) with Algorithm 4 (heuristic diversity selection) with `keep_pruned_connections = true`, filling unused slots from discarded candidates in ascending distance order.
- **Alternatives considered:** Keeping simple selection; heuristic without keeping pruned connections.
- **Reason:** Heuristic selection maintains long-range bridges across distinct clusters (improving recall on clustered/real-world data like SIFT/GloVe), while keeping pruned connections prevents low-degree disconnected nodes.

## ADR-014: Flat contiguous layer-0 adjacency buffer
- **Date:** 2026-12-18
- **Decision:** Store layer-0 neighbor edges in a single flat `Vec<u32>` with fixed stride `m_max0` and a companion `layer0_len: Vec<u32>`. Store upper layers (`>= 1`) separately in `upper_neighbors: Vec<Vec<Vec<u32>>>` (empty for level-0 nodes).
- **Alternatives considered:** Keeping `Vec<Vec<Vec<u32>>>` for all layers.
- **Reason:** Layer 0 contains 100% of nodes and dominates traversal time. Flattening it removes `N` per-node heap allocations, improves cache locality, and matches contiguous `Vec<f32>` vector storage.

## ADR-015: Generation-stamped `VisitedSet` with `thread_local!` reader scratch
- **Date:** 2026-12-18
- **Decision:** Use a generation-stamped `VisitedSet` (`marks: Vec<u32>`, `generation: u32`) and reusable `BinaryHeap`s inside `SearchScratch`. Writers reuse an internal `write_scratch`; readers reuse a `thread_local!` `RefCell<SearchScratch>` (and callers can also pass `&mut SearchScratch` to `search_with_scratch`).
- **Alternatives considered:** Allocating `vec![false; n]` per search; storing `Mutex<SearchScratch>` on `HnswIndex`; `RefCell` on `HnswIndex` (breaks `Sync`).
- **Reason:** Eliminates per-search allocation and clearing while keeping `HnswIndex: Send + Sync` with zero lock contention across concurrent readers.

## ADR-016: Binary-framed WAL with CRC32 and JSON payload
- **Date:** 2026-12-18
- **Decision:** Frame each WAL record as `b"VWL1" (4B) | payload_len (u32 LE) | crc32 (u32 LE) | seq (u64 LE) | json_payload`, where `crc32` covers `seq || json_payload`. Flush and call `sync_data()` on every append. On replay, stop cleanly at the first truncated tail or CRC/magic mismatch and truncate back to `valid_bytes`.
- **Alternatives considered:** Pure JSON-lines without checksums; custom binary encoding for everything including arbitrary JSON payloads.
- **Reason:** Length+CRC32 framing guarantees torn writes are detected without corrupting prior committed records, while JSON inside the frame handles optional arbitrary metadata payloads cleanly and stays debuggable.

## ADR-017: Atomic temp-file-rename snapshots before WAL compaction
- **Date:** 2026-12-18
- **Decision:** Save snapshots (`b"VSN1"` + length + CRC32 + JSON `SnapshotData`) by writing `snapshot.snap.tmp`, calling `sync_data()`, atomically renaming to `snapshot.snap`, and only then truncating `wal.log`. Replay ignores WAL records with `seq <= snapshot.last_seq`.
- **Alternatives considered:** Overwriting `snapshot.snap` in place; truncating WAL before snapshot rename.
- **Reason:** Guarantees zero data loss across crashes at any point during snapshot creation (pre-rename preserves old snapshot + full WAL; post-rename skips already-snapshotted `seq` numbers).

## ADR-018: Atomic batch validation and `Arc<RwLock<Database>>` in `vecdb-server`
- **Date:** 2026-12-18
- **Decision:** Wrap `Database` (collections map + `StorageEngine`) in `Arc<RwLock<Database>>`. In `POST /collections/{name}/vectors` batch mode, validate all items (dimensions, finiteness, duplicates against existing live IDs and within the batch itself) before logging to WAL or mutating the index.
- **Alternatives considered:** Best-effort partial batch inserts; per-collection locks plus separate WAL mutex.
- **Reason:** Keeps WAL and in-memory HNSW state strictly consistent under concurrent writes with simple lock ordering (impossible to deadlock) while allowing parallel read-only searches and gets.

## ADR-019: Runtime-dispatched AVX2+FMA SIMD distance kernels
- **Date:** 2026-12-19
- **Decision:** Add AVX2+FMA kernels (`l2_squared_avx2_fma`, `dot_product_avx2_fma`, `cosine_distance_avx2_fma`) via `std::arch::x86_64` with two independent 256-bit accumulators for L2/Dot, selected at runtime via `is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma")`. Retain scalar loops as the fallback and as the exact test oracle (verified within `1e-4` relative error across dims `1..=137`, zero vectors, and `1e-3..=1e3` scales).
- **Alternatives considered:** Pure scalar auto-vectorization; nightly `portable_simd`.
- **Reason:** Stable Rust `std::arch` gives deterministic vectorization with safe fallback. Measured on the same i7-12650H machine, same `data/bench_export` SIFT 50k prefix (`M=16, efC=100, lto="fat", codegen-units=1, target-cpu=native`, single-run pre-B2 check):
  - **Build time:** `13.05 s` (C2 scalar) → **`5.07 s`** (C3 AVX2+FMA, **2.57× faster**; **5.77× faster** than pre-C2 `29.25 s`)
  - **QPS @ `ef=16`:** `16,850` → **`32,737`** (**1.94×**)
  - **QPS @ `ef=32`:** `10,715` → **`18,218`** (**1.70×**)
  - **QPS @ `ef=64`:** `6,813` → **`18,230`** (**2.68×**)
  - **QPS @ `ef=128`:** `3,837` → **`10,051`** (**2.62×**)
  - **QPS @ `ef=256`:** `2,444` → **`3,878`** (**1.59×**)
  - **Recall@10:** bit-for-bit identical (`0.9211`, `0.9704`, `0.9921`, `0.9960`, `0.9968`).
  - *Note:* Unpinned single run showed slight wobble at `ef=32` vs `ef=64`; final numbers will use P-core pinning and 3 repeats (median/min/max) in B1/B2.

## ADR-020: Native Windows benchmark environment and verified P/E-core masks
- **Date:** 2026-12-19
- **Decision:** Run all Level A and Level B benchmarks natively on Windows (`Microsoft Windows NT 10.0.26300.0`) with AC power and `High performance` plan enforced before every run. Pin `1t` runs to logical CPU `0` (`0x1`), `6t` P-core-only runs to `[0, 2, 4, 6, 8, 10]` (`0x555`, verified via `GetLogicalProcessorInformationEx`), and `16t` runs to `0xFFFF`. Log `% Processor Performance` and `Processor Frequency` counters since raw ACPI temperature requires elevation on Windows.
- **Alternatives considered:** Running benchmarks inside WSL2; moving `bench/Cargo.toml` into `bench/rust/`.
- **Reason:** Zero virtualization overhead; all Rust tools and Python wheels (`faiss-cpu`, `hnswlib`, `chromadb`, `fastapi`) run natively on Windows.





