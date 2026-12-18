# vecdb

A vector database written in Rust featuring a **from-scratch HNSW**
(Hierarchical Navigable Small World) index, **CRC32-checksummed WAL + atomic
snapshots**, and an **`axum` + `tokio` REST API**.

- **Version:** `v1.0.0` (Milestones M0–M7 complete)
- **Zero external HNSW crates:** core index implemented completely in
  `crates/hnsw` with no I/O
- **No `unwrap()` in library code:** enforced via `#![deny(clippy::unwrap_used)]`
- **Test coverage** (measured with `cargo llvm-cov`): **98.99%** on
  `vecdb-hnsw`, **98.04%** on `vecdb-storage`, **85.65%** on `vecdb-server`
  (**95.49%** total across 1,798 lines)

## Architecture

```text
  HTTP Client
       │
       ▼
  crates/server  (axum 0.8 + tokio, Arc<RwLock<Database>>)
       ├──► crates/hnsw     (pure index library, no I/O)
       │      ├── DistanceMetric: L2 (squared), Cosine, Dot
       │      ├── FlatIndex: exact brute-force oracle
       │      └── HnswIndex: contiguous Vec<f32>, flat layer-0 u32 edges,
       │                     Algorithm 4 heuristic, tombstones, VisitedSet
       └──► crates/storage  (durability layer)
              ├── Wal: binary framing + CRC32 + fsync + torn-tail recovery
              └── Snapshot: atomic temp-file + fsync + rename
```

## Workspace Layout

```text
crates/
  hnsw/      Pure HNSW and flat vector index library (no I/O)
  storage/   Write-ahead log (WAL) and atomic snapshots
  server/    axum + tokio REST API binary (vecdb-server)
bench/       Rust (criterion + CLI) and Python (FAISS / hnswlib) benchmarks
docs/        Milestone requirements, ADR log, profiling notes, and charts
scripts/     Quality gate scripts (check.sh, check.ps1)
```

## Quick Start

### Run the Quality Gate
```powershell
# Windows PowerShell
.\scripts\check.ps1

# Git Bash / WSL / Linux
./scripts/check.sh
```

### Start the Server

**Windows (PowerShell):**
```powershell
$env:VECDB_ADDR = "127.0.0.1:8080"       # optional (default)
$env:VECDB_DATA_DIR = "./data"           # optional (default)
$env:VECDB_SNAPSHOT_EVERY = "1000"       # optional (default)
cargo run --release -p vecdb-server
```

**Linux / macOS:**
```bash
VECDB_ADDR=127.0.0.1:8080 VECDB_DATA_DIR=./data VECDB_SNAPSHOT_EVERY=1000 \
  cargo run --release -p vecdb-server
```

### Measure Line Coverage
```bash
# Windows, Linux, and macOS
cargo llvm-cov --package vecdb-hnsw --package vecdb-storage --package vecdb-server --summary-only
```

## REST API

| Method | Path | Body / Behavior |
| --- | --- | --- |
| `GET` | `/health` | Returns `{"status": "ok"}` |
| `POST` | `/collections` | `{"name", "dim", "metric": "l2"\|"cosine"\|"dot", "m", "ef_construction", "ef_search"?}` |
| `POST` | `/collections/{name}/vectors` | Single `{"id", "vector", "payload"?}` or batch `{"vectors": [...]}` (atomic validation) |
| `POST` | `/collections/{name}/search` | `{"vector", "k", "ef_search"?}` → sorted hits with optional payloads |
| `GET` | `/collections/{name}/vectors/{id}` | Retrieve vector and optional payload |
| `DELETE` | `/collections/{name}/vectors/{id}` | Tombstone delete (persisted to WAL) |
| `GET` | `/collections/{name}/stats` | Counts, tombstones, total slots, max level, and index parameters |

### Example Session
```bash
# Create collection
curl -s -X POST http://127.0.0.1:8080/collections \
  -H 'content-type: application/json' \
  -d '{"name":"docs","dim":3,"metric":"l2","m":16,"ef_construction":128}'

# Insert vectors (batch)
curl -s -X POST http://127.0.0.1:8080/collections/docs/vectors \
  -H 'content-type: application/json' \
  -d '{"vectors":[{"id":1,"vector":[0.1,0.2,0.3],"payload":{"tag":"a"}},{"id":2,"vector":[1.0,2.0,3.0]}]}'

# Search top-2
curl -s -X POST http://127.0.0.1:8080/collections/docs/search \
  -H 'content-type: application/json' \
  -d '{"vector":[0.1,0.2,0.25],"k":2,"ef_search":64}'
```

## Benchmarks (vs FAISS & hnswlib)

Measured on a **50,000-vector prefix of real SIFT1M** (`sift-128-euclidean.hdf5`,
`dim = 128`, `Q = 1,000` queries, `k = 10`, squared L2, `M = 16`,
`ef_construction = 100`, **single-threaded** query evaluation against exact
`faiss.IndexFlatL2` ground truth) on Intel Core i7-12650H (`rustc 1.100.1`,
release build).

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

![Recall@10 vs QPS](docs/bench_recall_qps.png)

![Query Latency Percentiles](docs/bench_latency.png)

**Honest summary:** `vecdb` achieves strong recall (slightly ahead of both
FAISS and hnswlib at `ef_search = 16, 32, 64`), while running ~1.7–2.1× slower
on queries and ~9× slower on index build than C++ SIMD-optimized libraries
because its distance kernels are currently pure safe scalar Rust without AVX2/FMA
intrinsics.

### Reproducing Benchmarks

**Windows (PowerShell):**
```powershell
# Rust criterion micro-benchmarks
cargo bench -p vecdb-bench --bench hnsw_bench

# Python head-to-head vs FAISS & hnswlib (requires data/sift-128-euclidean.hdf5)
cargo build --release --bin vecdb-bench-cli
bench\.venv\Scripts\python.exe bench\compare.py
```

**Linux / macOS:**
```bash
# Rust criterion micro-benchmarks
cargo bench -p vecdb-bench --bench hnsw_bench

# Python head-to-head vs FAISS & hnswlib (requires data/sift-128-euclidean.hdf5)
cargo build --release --bin vecdb-bench-cli
bench/.venv/bin/python bench/compare.py
```

## Documentation & Tracking
- [PROGRESS.md](PROGRESS.md) — milestone history and future scope
- [HANDOFF.md](HANDOFF.md) — onboarding brief for engineers and AI agents
- [docs/DECISIONS.md](docs/DECISIONS.md) — architecture decision log (ADR-001..ADR-018)
- [docs/M6_REQUIREMENTS.md](docs/M6_REQUIREMENTS.md) — full benchmark methodology
- [docs/M7_PROFILING.md](docs/M7_PROFILING.md) — profiling notes and hot-path analysis
