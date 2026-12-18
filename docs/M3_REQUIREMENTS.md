# Milestone 3 — HNSW Heuristic Selection, Delete & Performance: Requirements & Design

## Goal
Upgrade `HnswIndex` with heuristic neighbor selection (Algorithm 4 with
`keep_pruned_connections = true`), tombstone deletion (`delete`, `deleted_count`,
`total_slots`, re-insertion), a reused generation-stamped `VisitedSet` inside
`SearchScratch`, contiguous flat layer-0 adjacency storage, and Rust `criterion`
micro-benchmarks in `bench/`.

## Acceptance Criteria
- [x] **Heuristic neighbor selection (Algorithm 4):**
  - Diverse selection keeps candidate `e` when `dist(e, base) <= dist(e, r)` for
    all already-selected neighbors `r`.
  - `keep_pruned_connections = true` fills remaining slots up to `max_m` from
    discarded candidates in ascending distance order.
  - Applied during both insertion linking and reverse-edge pruning.
- [x] **Tombstone deletion:**
  - `delete(&mut self, id: u64) -> bool` marks the slot as deleted and removes
    `id` from `id_to_slot` (returns `false` if missing or already deleted).
  - `deleted_count(&self) -> usize` and `total_slots(&self) -> usize` expose
    tombstone statistics.
  - Deleted nodes remain routing hops during traversal so connectivity is
    preserved, but are never included in `results` (both search and insert).
  - Handles deleting the entry point, deleting every vector, and re-inserting
    a previously deleted ID.
- [x] **Performance pass:**
  - Layer-0 adjacency lists stored in one contiguous `Vec<u32>` buffer (stride
    `m_max0`) + `layer0_len: Vec<u32>` (eliminates per-node heap allocations).
  - Upper layers (`>= 1`) stored in `upper_neighbors` (empty `Vec` for layer-0
    nodes).
  - `SearchScratch` holds a generation-stamped `VisitedSet` (`Vec<u32>` +
    `generation: u32`) and reusable `BinaryHeap`s.
  - `HnswIndex` stays `Send + Sync`: writes reuse an internal `write_scratch`,
    reads reuse a `thread_local!` `RefCell<SearchScratch>` (or caller-passed
    scratch via `search_with_scratch`).
- [x] Zero `unwrap()` calls in production library code.
- [x] Tests cover: delete missing/double-delete, delete entry point, delete all
      vectors + re-insert, heavy tombstone recall (50% deleted, recall@10 = **1.0000**),
      clustered dataset recall@10 = **1.0000** with heuristic selection, `VisitedSet`
      generation wrap-around, and `search_with_scratch` equivalence.
- [x] `bench/` criterion benchmark builds and runs cleanly; real baseline
      numbers recorded in `PROGRESS.md`.
- [x] Line coverage on `vecdb-hnsw` remains **>= 80%** (actual: **98.99%** via
      `cargo llvm-cov`).
- [x] Quality gate passes; merged to `main`, tagged `v0.3.0`, and pushed.
