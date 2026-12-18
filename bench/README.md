# Benchmarks

This directory will hold:

- **Rust micro-benchmarks (`criterion`)**: added starting in M3/M6.
- **Python comparison benchmarks (`bench/*.py`)**: added in M6 to compare
  `vecdb` against `faiss` (`IndexHNSWFlat`) and `hnswlib` on SIFT1M or GloVe-100
  (recall@10, QPS, p50/p95/p99 latency, memory, build time).

## Python Environment (local, git-ignored)

A Python 3.12 virtual environment is expected at `bench/.venv`:

```powershell
py -3.12 -m venv bench\.venv
bench\.venv\Scripts\pip install numpy matplotlib faiss-cpu hnswlib
```
