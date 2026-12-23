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

## Benchmarks (vs FAISS, hnswlib & Chroma)

Full methodology, SIFT100k/SIFT1M (`1t`, `6t`, `16t`) tables, Level B HTTP
results, and honest limitations live in **[REPORT.md](REPORT.md)**.

### Headline: QPS at Matched Recall@10 (Full SIFT1M, `N=1,000,000, d=128`, 1 P-core thread, median of 3 runs)

| Target Recall@10 | vecdb (Rust + AVX2+FMA) | hnswlib (C++) | faiss (IndexHNSWFlat)* |
| ---: | ---: | ---: | ---: |
| **0.90** | **13,668 QPS** (p50 `0.073 ms`) | 12,208 QPS (`0.080 ms`) | 10,494 QPS (`0.093 ms`) |
| **0.95** | **8,902 QPS** (p50 `0.116 ms`) | 8,314 QPS (`0.124 ms`) | 7,039 QPS (`0.144 ms`) |
| **0.99** | **3,956 QPS** (p50 `0.265 ms`) | 3,948 QPS (`0.260 ms`) | 3,103 QPS (`0.340 ms`) |

*`faiss` SIFT1M run was flagged `throttled=True` by the clock-drop monitor; see [REPORT.md](REPORT.md#6-limitations).

- **SIFT1M Build / Index RSS Δ:** `hnswlib` `334.82 s / 792.0 MB` · `vecdb` **`355.61 s / 690.9 MB`** · `faiss` `381.97 s / 641.7 MB`.
- **Level B HTTP (`sift20k`, `c=64`, `oha`, `0` errors):** `vecdb` (`axum`) **`46,456.8 RPS`** (`21.9 MB RSS`) vs `faiss-fastapi` `1,912.9 RPS` (`97.1 MB`) vs `chroma` `765.0 RPS` (`138.2 MB`).

![Recall@10 vs QPS](report/recall_vs_qps.png)

### Reproducing Benchmarks

**Windows (PowerShell):**
```powershell
# Full B0-B5 suite (Level A + Level B + plots)
.\bench\run_all.ps1

# Rust criterion micro-benchmarks
cargo bench -p vecdb-bench --bench hnsw_bench
```

**Linux / macOS:**
```bash
# Full B0-B5 suite (Level A + Level B + plots)
./bench/run_all.sh

# Rust criterion micro-benchmarks
cargo bench -p vecdb-bench --bench hnsw_bench
```

## Documentation & Tracking
- [PROGRESS.md](PROGRESS.md) — milestone history and future scope
- [HANDOFF.md](HANDOFF.md) — onboarding brief for engineers and AI agents
- [docs/DECISIONS.md](docs/DECISIONS.md) — architecture decision log (ADR-001..ADR-018)
- [docs/M6_REQUIREMENTS.md](docs/M6_REQUIREMENTS.md) — full benchmark methodology
- [docs/M7_PROFILING.md](docs/M7_PROFILING.md) — profiling notes and hot-path analysis
