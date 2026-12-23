# vecdb v1.1.0 — Performance & Benchmark Report

> Every numeric value in this report is generated directly from
> [results/level_a.csv](results/level_a.csv),
> [results/level_b.csv](results/level_b.csv), and
> [results/environment.json](results/environment.json) via
> [bench/python/plot.py](bench/python/plot.py) (see
> [results/tables.md](results/tables.md)).

## 1. Summary

1. **Single-thread matched-recall champion on full SIFT1M (`N=1,000,000, d=128`):**
   On a P-core (`0x1`, median of 3 repeats), `vecdb` achieves **3,956 QPS @ 0.99 recall**
   (vs `hnswlib` **3,948 QPS** and `faiss` **3,103 QPS**), **8,902 QPS @ 0.95 recall**
   (vs **8,314 / 7,039**), and **13,668 QPS @ 0.90 recall** (vs **12,208 / 10,494**).
   *(Caveat: the `faiss` SIFT1M run was flagged `throttled=True` by our Windows clock-drop detector.)*
2. **Build time & memory on SIFT1M are competitive with C++ libraries:**
   `vecdb` built 1M vectors in **355.61 s** (within 6.2% of `hnswlib` **334.82 s**, faster
   than `faiss` **381.97 s**) with **690.9 MB** index RSS delta (**12.8% smaller** than
   `hnswlib`'s **792.0 MB**, slightly above `faiss`'s **641.7 MB**).
3. **Optimization impact (C2 + C3) cut build time by 11.1× on SIFT 50k:**
   Profiling showed `add_reverse_edge` consumed **73.1%** of build time. Selecting `M`
   outgoing neighbors on layer 0 (HNSW Algorithm 1) cut build time from `29.25 s → 12.83 s`,
   and adding runtime-dispatched AVX2+FMA kernels cut it further to **`5.07 s`** (`56.47 s`
   in M6 before LTO/`target-cpu=native`).
4. **Hybrid CPU scaling peaks on P-cores (6 threads):**
   Across **all three engines**, moving from 6 physical P-core threads (`0x555`) to 16
   threads (`0xFFFF`, adding E-cores + Hyper-Threading) **drops SIFT1M QPS by 34–43%**
   (`vecdb` `15,832 → 8,963`, `faiss` `17,189 → 10,470`, `hnswlib` `17,483 → 11,593` at
   `ef=80`). At 6 threads (`ef=160`, ~99.4% recall), `faiss` (**9,760 QPS**) and `hnswlib`
   (**9,284 QPS**) slightly edge out `vecdb` (**8,331 QPS**).
5. **HTTP server throughput (Level B, `sift20k`, `c=64`, `oha`, `0` errors):**
   `vecdb` (`axum` + `tokio`) delivers **46,456.8 RPS** (**p50 1.33 ms, p99 2.74 ms, 21.9 MB RSS**) —
   **24.3× faster** than `faiss-fastapi` (**1,912.9 RPS, 97.1 MB RSS**) and **60.7× faster**
   than `chroma` server mode (**765.0 RPS, 138.2 MB RSS**).

## 2. Setup

| Item | Value |
| --- | --- |
| Hardware | 12th Gen Intel Core i7-12650H (6 P-cores + 4 E-cores, 16 logical CPUs, AVX2+FMA, no AVX-512) |
| OS environment | Native Windows (`Microsoft Windows NT 10.0.26300.0`) |
| Power | AC plugged in (`BatteryStatus=2`), `High performance` scheme (enforced before every run) |
| CPU pinning | `1t`: CPU `0` (`0x1`) · `6t` P-cores: CPUs `0,2,4,6,8,10` (`0x555`) · `16t`: `0xFFFF` (verified via Win32 `GetLogicalProcessorInformationEx`) |
| Rust build | `rustc 1.100.1`, `cargo build --release`, `lto = "fat"`, `codegen-units = 1`, `RUSTFLAGS="-C target-cpu=native"` |
| Python env | Python 3.12 (`bench/.venv`), pinned in `bench/python/requirements.txt` (`faiss-cpu 1.16.1`, `hnswlib 0.8.0`, `chromadb 1.5.9`, `fastapi 0.168.3`, `uvicorn 0.58.0`) |
| Load tester | `oha 1.17.0` |
| Dataset (Level A) | SIFT1M (`sift-128-euclidean.hdf5`, `525,128,288` bytes, SHA256 `DD6F0A6ED6B7EBB8934680F861A33ED01FF33991EAEE4FD60914D854A0CA5984`): `100k` subset (exact `FlatIndex` GT) and full `1M` (provided GT, validated **1.000000** vs `FlatIndex`) |
| Dataset (Level B) | First `20,000` vectors of SIFT1M (`sift20k`), `M=16, ef_construction=200, ef_search=80`, exact `IndexFlatL2` GT for API recall |
| HNSW parameters | `M = 16`, `ef_construction = 200`, `ef_search ∈ {10, 20, 40, 80, 160, 320}`, squared L2 distance |

## 3. Methodology

- **Fairness:** Identical dataset, metric (squared L2), query set (`1,000` queries for `1t` latency, `10,000` queries for `6t`/`16t` SIFT1M throughput), HNSW parameters, OS environment, and fresh subprocess per engine.
- **Memory (C1):** Each subprocess records `rss_before_load`, `rss_before_build` (after reading raw vectors), `rss_after_build` (index RSS delta = `after_build - before_build`), and `peak_rss` separately.
- **Repeats & warmup:** Warmup precedes timed queries; each `(system, dataset, ef, threads)` configuration runs **3 repeats**, reporting **median [min–max]**.
- **Matched recall:** Primary comparisons interpolate linearly at **0.90, 0.95, and 0.99 recall@10** rather than comparing unequal recall at fixed `ef_search`.
- **Single-thread vs multi-thread:** `1t` runs execute one query at a time for latency percentiles; `6t`/`16t` runs execute batched multi-thread throughput. Build time is always measured separately (`1t` build on P-core 0).
- **Thermal monitoring:** `MSAcpi_ThermalZoneTemperature` is unavailable without Administrator elevation on Windows; `env_check.py` logs `\Processor Information(_Total)\% Processor Performance` and flags runs where performance drops below 85% median or >30% below peak.
- **HTTP error accounting:** `oha` client-side `'aborted due to deadline'` cancellations at timer expiration are excluded from server error counts (`statusCodeDistribution` verified 100% HTTP `200`).

## 4. Results

### Matched-Recall Comparison (`sift1m`, 1 thread, median across 3 runs)

| Target Recall@10 | System | QPS | p50 (ms) | p95 (ms) | p99 (ms) |
| ---: | --- | ---: | ---: | ---: | ---: |
| 0.90 | vecdb | 13,668 | 0.073 | 0.113 | 0.188 |
| 0.90 | faiss | 10,494 | 0.093 | 0.145 | 0.208 |
| 0.90 | hnswlib | 12,208 | 0.080 | 0.106 | 0.168 |
| 0.95 | vecdb | 8,902 | 0.116 | 0.177 | 0.242 |
| 0.95 | faiss | 7,039 | 0.144 | 0.220 | 0.274 |
| 0.95 | hnswlib | 8,314 | 0.124 | 0.175 | 0.238 |
| 0.99 | vecdb | 3,956 | 0.265 | 0.356 | 0.415 |
| 0.99 | faiss | 3,103 | 0.340 | 0.473 | 0.579 |
| 0.99 | hnswlib | 3,948 | 0.260 | 0.362 | 0.438 |

### Level A Charts (`sift1m`)

![Recall@10 vs QPS](report/recall_vs_qps.png)

![Latency Percentiles at Matched Recall 0.99](report/latency_percentiles.png)

![Build Time and Index Memory](report/build_time_memory.png)

### Level B — HTTP Server Benchmarks (`sift20k`, `oha`)

| System | Dataset | Concurrency | RPS | p50 (ms) | p95 (ms) | p99 (ms) | Errors | RSS (MB) | API Recall@10 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| vecdb | sift20k | 1 | 9,591.9 | 0.09 | 0.16 | 0.22 | 0 | 21.9 | 0.9990 |
| vecdb | sift20k | 8 | 31,520.6 | 0.24 | 0.37 | 0.47 | 0 | 21.9 | 0.9990 |
| vecdb | sift20k | 16 | 43,729.9 | 0.35 | 0.52 | 0.64 | 0 | 21.9 | 0.9990 |
| vecdb | sift20k | 64 | 46,456.8 | 1.33 | 2.25 | 2.74 | 0 | 21.9 | 0.9990 |
| faiss-fastapi | sift20k | 1 | 1,266.4 | 0.74 | 1.09 | 1.26 | 0 | 97.1 | 1.0000 |
| faiss-fastapi | sift20k | 8 | 1,787.6 | 4.33 | 5.67 | 6.58 | 0 | 97.1 | 1.0000 |
| faiss-fastapi | sift20k | 16 | 1,958.3 | 7.94 | 9.76 | 18.56 | 0 | 97.1 | 1.0000 |
| faiss-fastapi | sift20k | 64 | 1,912.9 | 32.29 | 39.99 | 48.04 | 0 | 97.1 | 1.0000 |
| chroma | sift20k | 1 | 686.6 | 1.43 | 1.71 | 1.88 | 0 | 138.2 | 0.9990 |
| chroma | sift20k | 8 | 750.4 | 8.92 | 21.88 | 30.15 | 0 | 138.2 | 0.9990 |
| chroma | sift20k | 16 | 702.8 | 18.62 | 40.74 | 66.25 | 0 | 138.2 | 0.9990 |
| chroma | sift20k | 64 | 765.0 | 81.78 | 108.03 | 123.41 | 0 | 138.2 | 0.9990 |

![HTTP Throughput and p99 Latency](report/http_throughput.png)

Full `sift100k` and `sift1m` (`1t`, `6t`, `16t`) median [min–max] tables are in [results/tables.md](results/tables.md).

## 5. Analysis

- **Why `vecdb` matches/beats `hnswlib` and `FAISS` at `1t`:**
  1. Contiguous `Vec<f32>` storage plus a single flat layer-0 `u32` adjacency buffer (`stride = 2 * M`) maximizes L1/L2 cache locality.
  2. Dual-accumulator AVX2+FMA kernels (ADR-019) saturate both 256-bit FMA units on Alder Lake.
  3. Zero-allocation `SearchScratch` (generation-stamped `VisitedSet` + reused heaps/vectors) removes allocator churn.
  4. Zero Python/NumPy call overhead per single-vector query (which hurts Python bindings on `1t` one-query-at-a-time loops).
- **Where `vecdb` loses and why:**
  1. **Multi-thread `6t`/`16t` batched queries on SIFT1M:** `faiss` (**17,189 QPS @ `ef=80`, 9,760 @ `ef=160`**) and `hnswlib` (**17,483 @ `ef=80`, 9,284 @ `ef=160`**) slightly outperform `vecdb` (**15,832 @ `ef=80`, 8,331 @ `ef=160`**) because C++ OpenMP/work-stealing amortizes tail queries better than static equal-chunk partitioning (`q.div_ceil(threads)`).
  2. **SIFT1M Index RSS Δ:** `faiss` (**641.7 MB**) is 7.1% smaller than `vecdb` (**690.9 MB**) because FAISS stores compact CSR-packed neighbor offsets instead of fixed-stride `2 * M` slots on layer 0.
  3. **SIFT1M build time:** `hnswlib` (**334.82 s**) is 5.9% faster than `vecdb` (**355.61 s**), partly due to `vecdb`'s `HashMap<u64, u32>` external-ID tracking and deterministic `total_cmp` sorting.
- **Why `vecdb` dominates Level B HTTP serving:**
  `axum` + `tokio` compiles to a native multi-threaded async binary with zero GIL, zero Pydantic validation, and no GC pauses — while `faiss-fastapi` saturates around ~1.9k RPS (Python/ASGI/JSON overhead) and `chroma` adds full metadata/storage/telemetry layers (~765 RPS).

## 6. Limitations

- **Single laptop:** Measurements come from one Intel i7-12650H laptop; absolute numbers vary on server CPUs with larger L3 caches or AVX-512.
- **Throttling flag on `faiss` SIFT1M:** Our Windows `% Processor Performance` monitor flagged the `faiss` SIFT1M run as `throttled=True`. While `faiss` `6t` still led slightly, its `1t` numbers should be re-run after an extended cool-down on dedicated hardware before drawing fine-grained conclusions against `vecdb`.
- **No raw °C thermal readings:** `MSAcpi_ThermalZoneTemperature` requires elevation on Windows; only frequency/`% Processor Performance` counters were recorded.
- **Batched `6t`/`16t` latency percentiles:** `faiss` and `hnswlib` batch queries inside C++ and expose only total batch duration, so their `6t`/`16t` CSV rows report mean latency in `p50/p95/p99`.
- **Single-dataset focus:** Primary numbers use SIFT1M (L2, 128-dim); GloVe-100 (cosine) was not run in this pass.
- **Level B scope:** HTTP load tests target `sift20k` with a single repeated query vector to measure serving overhead cleanly (not full cache-busting 1M working sets), and do not test concurrent writes/WAL fsync under load.

## 7. Reproduction

**Windows (PowerShell):**
```powershell
.\bench\run_all.ps1
```

**Linux / macOS / WSL2:**
```bash
./bench/run_all.sh
```

## 8. Future Work

- **Dynamic work-stealing** (e.g., atomic query cursor / `rayon`) for multi-thread `vecdb` search to close the 6t/16t gap.
- **CSR/compact layer-0 edge packing** or `int8` scalar quantization to shrink `vecdb` SIFT1M RSS below `faiss`.
- **Parallel index construction** across P-cores (`RwLock` striped neighbor updates) to cut 1M build time from ~356 s toward ~60–90 s.
- **GloVe-100 (cosine)** benchmark and mixed read/write HTTP load tests with live WAL `fsync`.
