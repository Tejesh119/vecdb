# vecdb

A vector database written in Rust with a from-scratch HNSW (Hierarchical
Navigable Small World) index, WAL + snapshot persistence, and an `axum` +
`tokio` REST API.

> **Status:** Milestone 0 (Repository setup) complete. Core index, storage,
> server, and benchmarks follow in M1–M7.

## Workspace Layout

```text
crates/
  hnsw/      Pure HNSW and flat vector index library (no I/O)
  storage/   Write-ahead log (WAL) and periodic snapshots
  server/    axum + tokio REST API binary (vecdb-server)
bench/       Rust (criterion) and Python (FAISS / hnswlib) benchmarks
docs/        Requirements, design notes, and architecture decisions
scripts/     Quality gate scripts (check.sh, check.ps1)
```

## Planned REST API (M5)

| Method | Path | Purpose |
| --- | --- | --- |
| `POST` | `/collections` | Create a collection (`name`, `dim`, `metric`, `m`, `ef_construction`) |
| `POST` | `/collections/{name}/vectors` | Insert one vector or a batch (`id`, `vector`, `payload?`) |
| `POST` | `/collections/{name}/search` | Search k nearest neighbors (`vector`, `k`, `ef_search?`) |
| `GET` | `/collections/{name}/vectors/{id}` | Retrieve a vector and payload by ID |
| `DELETE` | `/collections/{name}/vectors/{id}` | Delete a vector by ID (tombstone) |
| `GET` | `/collections/{name}/stats` | Inspect collection counts and index parameters |

## Quick Start

```powershell
# Run the full quality gate (Windows PowerShell)
.\scripts\check.ps1

# Or under Git Bash / WSL / Linux
./scripts/check.sh

# Build & run server skeleton
cargo run -p vecdb-server
```

## Benchmarks (M6)

Benchmark comparisons against `faiss` (`IndexHNSWFlat`) and `hnswlib` on
SIFT1M or GloVe-100 (recall@10, QPS, p50/p95/p99 latency, memory, build time)
will be published here in M6.

## Project Tracking

- [PROGRESS.md](PROGRESS.md) — completed, active, and planned work
- [HANDOFF.md](HANDOFF.md) — onboarding brief for engineers and AI agents
- [docs/DECISIONS.md](docs/DECISIONS.md) — architecture decision log
