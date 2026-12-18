# Profiling Notes (`M7`)

## Environment Finding
`cargo-flamegraph` (`0.6.15`) is installed on this Windows host, but Windows
ETW sampling (`blondie`) requires an elevated Administrator shell. Because this
session ran non-elevated, a live flamegraph SVG was not generated automatically.

## How to Capture a Flamegraph Locally

### Windows (elevated PowerShell / Administrator)
```powershell
cargo flamegraph --bin vecdb-bench-cli -- --dir data/bench_export --n 20000 --q 500 --dim 128 --k 10 --m 16 --efc 100 --ef-list 64
```

### WSL / Linux (`perf`)
```bash
cargo flamegraph --bin vecdb-bench-cli -- --dir data/bench_export --n 20000 --q 500 --dim 128 --k 10 --m 16 --efc 100 --ef-list 64
```

## Observed Bottlenecks (from M6 Benchmarks)
From comparing `vecdb` against SIMD-tuned C++ `FAISS` (`IndexHNSWFlat`) and
`hnswlib` on `N=50,000, dim=128, M=16, efC=100`:
- **Query latency (~1.7–2.1x slower than C++):** Scalar `f32` loop in
  `crates/hnsw/src/distance.rs` lacks explicit AVX2/FMA intrinsics.
- **Build time (~9x slower than C++):** `select_neighbors_heuristic` runs
  repeated pairwise distance calls without SIMD and reallocates temporary
  `Vec`s on each node insertion (`std::vec::Vec` inside
  `select_neighbors_heuristic` and `add_reverse_edge`). Reusing scratch buffers
  on `insert` and adding AVX2/FMA kernels are the highest-leverage next steps.
