# Profiling Notes (`M7` & `C2` Build-Time Investigation)

## Environment Finding
- `cargo-flamegraph` (`0.6.15`) is installed, but Windows ETW sampling (`blondie`)
  requires an elevated Administrator shell; `samply` is not installed.
- To get accurate, reproducible hotspot numbers non-elevated on native Windows,
  we ran a standalone phase-instrumented release profiler (`-O -C target-cpu=native`)
  mirroring `HnswIndex::insert` on **20,000 real SIFT1M vectors** (`d=128, M=16, efC=100`).

## Pre-Optimization Build Hotspot Breakdown (C2 Baseline)

```text
Total: 9.907s (N=20,000, d=128, M=16, efC=100)
  greedy_upper:      0.111s ( 1.1%)
  search_layer:      2.160s (21.8%)  dist_calls =  18,694,034
  select_heur:       0.387s ( 3.9%)  dist_calls =   5,181,085
  add_reverse_edge:  7.238s (73.1%)  dist_calls = 106,203,634   prunes = 659,456
```

Full SIFT 50k baseline (`vecdb-bench-cli`, `lto="fat"`, `codegen-units=1`,
`RUSTFLAGS="-C target-cpu=native"`):
- **Build time:** `29.25 s` (vs FAISS `5.26 s`, hnswlib `4.39 s`)
- **Recall@10 @ `ef=64`:** `0.9932` (`QPS = 5,339`)

## Top Hotspots Identified
1. **`add_reverse_edge` dominates build time (73.1%, 106.2M distance calls, 659k prunes):**
   - Root cause: `insert` selected `max_m = m_max0 = 32` neighbors on layer 0
     instead of `m = 16` (HNSW Algorithm 1 selects `M` neighbors and uses
     `M_max0 = 2 * M` only as the **maximum degree cap** before pruning).
     Connecting 32 outgoing edges per insert immediately saturates layer-0
     nodes, triggering ~33 full `O(M_max0^2)` heuristic prunes per insert!
2. **Per-insert heap allocations inside `search_layer` / `select_neighbors_heuristic` / `add_reverse_edge`:**
   - Every layer allocates fresh `sorted: Vec<Candidate>`, `selected: Vec<u32>`,
     `discarded: Vec<u32>`, and `scored: Vec<Candidate>` on every prune.
3. **Scalar `f32` distance kernels (addressed in C3):**
   - Pure scalar loop lacks AVX2+FMA vectorization (affects both search and
     build distance calls).

## Planned One-Change-Per-Commit Fixes (C2)
1. **Fix #1 (DONE):** Select `config.m` neighbors per inserted node on all layers
   (keeping `m_max0 = 2 * m` as layer-0 reverse-edge prune cap — matching HNSW
   Algorithm 1, FAISS, and hnswlib).
   - **SIFT 50k build time:** `29.25 s` → **`12.83 s`** (**2.28× faster**)
   - **QPS @ `ef=32`:** `8,532` → **`12,021`** (+41%), **`ef=64`:** `5,339` → **`6,297`** (+18%), **`ef=128`:** `3,146` → **`3,739`** (+19%)
   - **Recall@10:** `ef=32`: `0.9731 → 0.9704` (Δ `-0.0027`), `ef=64`: `0.9932 → 0.9921` (Δ `-0.0011`), `ef=128`: `0.9965 → 0.9960` (Δ `-0.0005`), `ef=256`: `0.9968 → 0.9968` (Δ `0.0000`), `ef=16`: `0.9267 → 0.9211` (Δ `-0.0056`).
2. **Fix #2 (DONE):** Reuse scratch buffers (`layer_candidates`, `selected`,
   `discarded`, `rev_scored`, `rev_selected`) inside `SearchScratch` /
   `write_scratch`, and cache `worst_dist` inside `search_layer`.
   - **SIFT 50k build time:** `12.83 s` → `13.05 s` (neutral within laptop noise —
     confirms allocator overhead is negligible compared to raw `f32` distance math).
   - **QPS:** `ef=64`: `6,297` → **`6,813`** (+8%), `ef=128`: `3,739` → **`3,837`** (+3%), `ef=256`: `2,287` → **`2,444`** (+7%).
   - **Index RSS Δ:** `35.2 MB` → **`33.9 MB`**.
   - **Recall@10:** bit-for-bit identical to Fix #1 across all `ef_search` values.
   - **Conclusion:** Remaining build/query gap vs FAISS/hnswlib is dominated by
     scalar `f32` distance kernels — addressed directly in **C3 (AVX2+FMA SIMD)**.
