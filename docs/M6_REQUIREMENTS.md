# Milestone 6 — Benchmarks vs FAISS & hnswlib: Results

## Configuration
- **Dataset:** Real SIFT1M prefix (`sift-128-euclidean.hdf5` from `ann-benchmarks.com`)
- **Size:** `N = 50,000` vectors, `dim = 128`, `Q = 1,000` queries, `k = 10`, metric = squared L2
- **Ground truth:** Exact `faiss.IndexFlatL2` on the same 50,000 vectors
- **Index params:** `M = 16`, `ef_construction = 100`, `ef_search = [16, 32, 64, 128, 256]`
- **Threads:** Single-threaded query execution (`omp_set_num_threads(1)`, `num_threads=1`, single Rust thread)
- **Hardware:** Intel Core i7-12650H (Windows 11, release build `rustc 1.100.1`)

## Acceptance Criteria
- [x] Compare `vecdb` against `faiss` (`IndexHNSWFlat`) and `hnswlib` on a real benchmark dataset.
- [x] Report recall@10, QPS, p50/p95/p99 latency, build time, and memory honestly.
- [x] Generate Recall@10 vs QPS curve (`docs/bench_recall_qps.png`) and latency percentile chart (`docs/bench_latency.png`).
- [x] Store raw benchmark JSON in `bench/results.json`.
- [x] Quality gate passes; merged to `main`, tagged `v0.6.0`, and pushed.

## Results

| Engine | ef_search | Recall@10 | QPS | p50 (ms) | p95 (ms) | p99 (ms) | Build (s) | Memory (MB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| vecdb | 16 | 0.9267 | 11,964 | 0.082 | 0.115 | 0.162 | 56.47 | 68.8 (peak RSS) |
| vecdb | 32 | 0.9731 | 6,997 | 0.144 | 0.196 | 0.231 | 56.47 | 68.8 (peak RSS) |
| vecdb | 64 | 0.9932 | 4,789 | 0.212 | 0.291 | 0.328 | 56.47 | 68.8 (peak RSS) |
| vecdb | 128 | 0.9965 | 2,801 | 0.364 | 0.496 | 0.583 | 56.47 | 68.8 (peak RSS) |
| vecdb | 256 | 0.9968 | 1,527 | 0.655 | 0.980 | 1.112 | 56.47 | 68.8 (peak RSS) |
| faiss (IndexHNSWFlat) | 16 | 0.8886 | 22,666 | 0.038 | 0.052 | 0.070 | 6.38 | 32.2 (RSS delta) |
| faiss (IndexHNSWFlat) | 32 | 0.9588 | 15,016 | 0.059 | 0.085 | 0.126 | 6.38 | 32.2 (RSS delta) |
| faiss (IndexHNSWFlat) | 64 | 0.9910 | 8,558 | 0.108 | 0.149 | 0.189 | 6.38 | 32.2 (RSS delta) |
| faiss (IndexHNSWFlat) | 128 | 0.9985 | 4,682 | 0.205 | 0.270 | 0.331 | 6.38 | 32.2 (RSS delta) |
| faiss (IndexHNSWFlat) | 256 | 0.9996 | 2,391 | 0.413 | 0.507 | 0.584 | 6.38 | 32.2 (RSS delta) |
| hnswlib | 16 | 0.8909 | 21,419 | 0.041 | 0.057 | 0.066 | 5.91 | 42.9 (RSS delta) |
| hnswlib | 32 | 0.9578 | 14,449 | 0.063 | 0.086 | 0.113 | 5.91 | 42.9 (RSS delta) |
| hnswlib | 64 | 0.9914 | 8,941 | 0.104 | 0.145 | 0.180 | 5.91 | 42.9 (RSS delta) |
| hnswlib | 128 | 0.9976 | 4,790 | 0.191 | 0.304 | 0.496 | 5.91 | 42.9 (RSS delta) |
| hnswlib | 256 | 0.9988 | 3,121 | 0.308 | 0.429 | 0.520 | 5.91 | 42.9 (RSS delta) |

## Honest Takeaways
- **Recall@10:** `vecdb` achieves strong recall (exceeding 0.97 at `ef=32` and 0.993 at `ef=64`, slightly *higher* than both `FAISS` and `hnswlib` at `ef=16/32/64` because of our `keep_pruned_connections = true` heuristic and `ef_search` beam stopping condition).
- **Query QPS / Latency:** `vecdb` is ~**1.7–2.1x slower** than C++ SIMD-tuned `FAISS` and `hnswlib` at matching `ef_search` (safe scalar Rust distance loop without explicit AVX2/FMA intrinsics).
- **Build Time:** `vecdb` took **56.47s** vs **6.38s** (`FAISS`) and **5.91s** (`hnswlib`) (~**9x slower**), making explicit SIMD distance kernels and reduced insert-path allocations the top future optimization.
- **Memory:** `vecdb` reported **68.8 MB peak RSS** (includes the loaded `train.f32` buffer ~25.6 MB held during build), vs `FAISS` **32.2 MB** and `hnswlib` **42.9 MB** RSS delta.
