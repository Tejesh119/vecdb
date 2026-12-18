"""Compare vecdb (Rust HNSW), FAISS (IndexHNSWFlat), and hnswlib on SIFT1M.

Each engine runs in its own fresh subprocess and measures RSS identically:
  - rss_before_load_mb:  before reading binary dataset files
  - rss_before_build_mb: after loading dataset, before constructing index
  - rss_after_build_mb:  immediately after index build completes
  - mem_delta_mb:        rss_after_build_mb - rss_before_build_mb (index delta)
  - peak_rss_mb:         process peak working set (Windows peak_wset / Linux maxrss)
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import psutil

ROOT = Path(__file__).resolve().parent.parent
DATA_HDF5 = ROOT / "data" / "sift-128-euclidean.hdf5"
EXPORT_DIR = ROOT / "data" / "bench_export"
RESULTS_JSON = ROOT / "bench" / "results.json"
DOCS_DIR = ROOT / "docs"
VECDB_CLI = ROOT / "target" / "release" / (
    "vecdb-bench-cli.exe" if sys.platform == "win32" else "vecdb-bench-cli"
)

N = int(os.environ.get("VECDB_BENCH_N", "50000"))
Q = int(os.environ.get("VECDB_BENCH_Q", "1000"))
K = 10
M = 16
EF_CONSTRUCTION = 100
EF_LIST = [16, 32, 64, 128, 256]


def rss_and_peak_mb() -> tuple[float, float]:
    mem = psutil.Process().memory_info()
    rss = mem.rss / (1024 * 1024)
    peak = getattr(mem, "peak_wset", mem.rss) / (1024 * 1024)
    return rss, peak


def percentiles(lat_ms: list[float]) -> tuple[float, float, float]:
    arr = np.sort(np.asarray(lat_ms, dtype=np.float64))
    return (
        float(np.percentile(arr, 50)),
        float(np.percentile(arr, 95)),
        float(np.percentile(arr, 99)),
    )


def prepare_dataset() -> int:
    import faiss
    import h5py

    with h5py.File(DATA_HDF5, "r") as f:
        train = np.ascontiguousarray(f["train"][:N], dtype=np.float32)
        test = np.ascontiguousarray(f["test"][:Q], dtype=np.float32)
        if N == f["train"].shape[0]:
            gt = np.ascontiguousarray(f["neighbors"][:Q, :K], dtype=np.uint32)
        else:
            flat = faiss.IndexFlatL2(train.shape[1])
            flat.add(train)
            _, gt_idx = flat.search(test, K)
            gt = np.ascontiguousarray(gt_idx, dtype=np.uint32)

    EXPORT_DIR.mkdir(parents=True, exist_ok=True)
    train.tofile(EXPORT_DIR / "train.f32")
    test.tofile(EXPORT_DIR / "test.f32")
    gt.tofile(EXPORT_DIR / "neighbors.u32")
    return int(train.shape[1])


def worker_main(engine: str, dim: int) -> None:
    rss_before_load, _ = rss_and_peak_mb()
    train = np.fromfile(EXPORT_DIR / "train.f32", dtype=np.float32).reshape(N, dim)
    test = np.fromfile(EXPORT_DIR / "test.f32", dtype=np.float32).reshape(Q, dim)
    gt = np.fromfile(EXPORT_DIR / "neighbors.u32", dtype=np.uint32).reshape(Q, K)
    rss_before_build, _ = rss_and_peak_mb()

    if engine == "faiss":
        import faiss

        faiss.omp_set_num_threads(1)
        index = faiss.IndexHNSWFlat(dim, M, faiss.METRIC_L2)
        index.hnsw.efConstruction = EF_CONSTRUCTION
        t_build = time.perf_counter()
        index.add(train)
        build_time_s = time.perf_counter() - t_build
        rss_after_build, _ = rss_and_peak_mb()

        index.hnsw.efSearch = EF_LIST[0]
        index.search(test[:1], K)

        sweep = []
        for ef in EF_LIST:
            index.hnsw.efSearch = ef
            lat_ms = []
            total_hits = 0
            t_all = time.perf_counter()
            for qi in range(Q):
                t0 = time.perf_counter()
                _, ids = index.search(test[qi : qi + 1], K)
                lat_ms.append((time.perf_counter() - t0) * 1000.0)
                truth = set(gt[qi].tolist())
                total_hits += sum(1 for x in ids[0].tolist() if x in truth)
            total_s = time.perf_counter() - t_all
            p50, p95, p99 = percentiles(lat_ms)
            sweep.append(
                {
                    "ef_search": ef,
                    "recall": total_hits / (Q * K),
                    "qps": Q / total_s,
                    "p50_ms": p50,
                    "p95_ms": p95,
                    "p99_ms": p99,
                }
            )
        label = "faiss (IndexHNSWFlat)"
    elif engine == "hnswlib":
        import hnswlib

        index = hnswlib.Index(space="l2", dim=dim)
        index.init_index(max_elements=N, ef_construction=EF_CONSTRUCTION, M=M)
        index.set_num_threads(1)
        ids_arr = np.arange(N, dtype=np.int64)
        t_build = time.perf_counter()
        index.add_items(train, ids_arr)
        build_time_s = time.perf_counter() - t_build
        rss_after_build, _ = rss_and_peak_mb()

        index.set_ef(EF_LIST[0])
        index.knn_query(test[:1], k=K)

        sweep = []
        for ef in EF_LIST:
            index.set_ef(ef)
            lat_ms = []
            total_hits = 0
            t_all = time.perf_counter()
            for qi in range(Q):
                t0 = time.perf_counter()
                labels, _ = index.knn_query(test[qi : qi + 1], k=K)
                lat_ms.append((time.perf_counter() - t0) * 1000.0)
                truth = set(gt[qi].tolist())
                total_hits += sum(1 for x in labels[0].tolist() if x in truth)
            total_s = time.perf_counter() - t_all
            p50, p95, p99 = percentiles(lat_ms)
            sweep.append(
                {
                    "ef_search": ef,
                    "recall": total_hits / (Q * K),
                    "qps": Q / total_s,
                    "p50_ms": p50,
                    "p95_ms": p95,
                    "p99_ms": p99,
                }
            )
        label = "hnswlib"
    else:
        raise ValueError(f"Unknown worker engine: {engine}")

    _, peak_rss = rss_and_peak_mb()
    out = {
        "engine": label,
        "n": N,
        "q": Q,
        "dim": dim,
        "k": K,
        "m": M,
        "ef_construction": EF_CONSTRUCTION,
        "build_time_s": build_time_s,
        "rss_before_load_mb": round(rss_before_load, 2),
        "rss_before_build_mb": round(rss_before_build, 2),
        "rss_after_build_mb": round(rss_after_build, 2),
        "mem_delta_mb": round(max(0.0, rss_after_build - rss_before_build), 2),
        "peak_rss_mb": round(peak_rss, 2),
        "sweep": sweep,
    }
    print(json.dumps(out))


def run_vecdb(dim: int) -> dict:
    cmd = [
        str(VECDB_CLI),
        "--dir",
        str(EXPORT_DIR),
        "--n",
        str(N),
        "--q",
        str(Q),
        "--dim",
        str(dim),
        "--k",
        str(K),
        "--m",
        str(M),
        "--efc",
        str(EF_CONSTRUCTION),
        "--ef-list",
        ",".join(str(x) for x in EF_LIST),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    return json.loads(res.stdout)


def run_python_worker(engine: str, dim: int) -> dict:
    cmd = [sys.executable, str(Path(__file__).resolve()), "--worker", engine, "--dim", str(dim)]
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    return json.loads(res.stdout)


def make_charts(results: list[dict]) -> None:
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    colors = {
        "vecdb": "#e05a2b",
        "faiss (IndexHNSWFlat)": "#1f77b4",
        "hnswlib": "#2ca02c",
    }

    fig, ax = plt.subplots(figsize=(8, 5))
    for r in results:
        recalls = [p["recall"] for p in r["sweep"]]
        qps = [p["qps"] for p in r["sweep"]]
        ax.plot(recalls, qps, marker="o", linewidth=2, label=r["engine"], color=colors.get(r["engine"]))
        for p in r["sweep"]:
            ax.annotate(f"ef={p['ef_search']}", (p["recall"], p["qps"]), textcoords="offset points", xytext=(4, 4), fontsize=7)
    ax.set_yscale("log")
    ax.set_xlabel("Recall@10")
    ax.set_ylabel("QPS (queries/sec, single-threaded, log scale)")
    ax.set_title(f"SIFT1M Subset (N={N:,}, d=128, M={M}, efC={EF_CONSTRUCTION}) — Recall@10 vs QPS")
    ax.grid(True, which="both", linestyle="--", alpha=0.4)
    ax.legend()
    fig.tight_layout()
    fig.savefig(DOCS_DIR / "bench_recall_qps.png", dpi=150)
    plt.close(fig)

    target_ef = 128 if 128 in EF_LIST else EF_LIST[-1]
    engines = [r["engine"] for r in results]
    p50 = [next(p for p in r["sweep"] if p["ef_search"] == target_ef)["p50_ms"] for r in results]
    p95 = [next(p for p in r["sweep"] if p["ef_search"] == target_ef)["p95_ms"] for r in results]
    p99 = [next(p for p in r["sweep"] if p["ef_search"] == target_ef)["p99_ms"] for r in results]

    x = np.arange(len(engines))
    w = 0.25
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.bar(x - w, p50, width=w, label="p50")
    ax.bar(x, p95, width=w, label="p95")
    ax.bar(x + w, p99, width=w, label="p99")
    ax.set_xticks(x)
    ax.set_xticklabels(engines)
    ax.set_ylabel("Latency (ms)")
    ax.set_title(f"Query Latency Percentiles at ef_search={target_ef} (N={N:,}, d=128, single-threaded)")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend()
    fig.tight_layout()
    fig.savefig(DOCS_DIR / "bench_latency.png", dpi=150)
    plt.close(fig)


def print_markdown_table(results: list[dict]) -> None:
    print("\n### Benchmark Results (fresh process per engine)\n")
    print("| Engine | ef_search | Recall@10 | QPS | p50 (ms) | p95 (ms) | p99 (ms) | Build (s) | Index RSS Δ (MB) | Peak RSS (MB) |")
    print("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for r in results:
        for p in r["sweep"]:
            print(
                f"| {r['engine']} | {p['ef_search']} | {p['recall']:.4f} | "
                f"{p['qps']:,.0f} | {p['p50_ms']:.3f} | {p['p95_ms']:.3f} | "
                f"{p['p99_ms']:.3f} | {r['build_time_s']:.2f} | "
                f"{r['mem_delta_mb']:.1f} | {r['peak_rss_mb']:.1f} |"
            )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", choices=["faiss", "hnswlib"])
    parser.add_argument("--dim", type=int, default=128)
    args = parser.parse_args()

    if args.worker:
        worker_main(args.worker, args.dim)
        return 0

    if not DATA_HDF5.exists():
        print(f"Missing dataset: {DATA_HDF5}", file=sys.stderr)
        return 1
    if not VECDB_CLI.exists():
        print(f"Missing release binary: {VECDB_CLI}.", file=sys.stderr)
        return 1

    print(f"Preparing SIFT1M prefix (N={N:,}, Q={Q:,}, K={K})...")
    dim = prepare_dataset()

    print("Running vecdb in fresh process...")
    vecdb_res = run_vecdb(dim)

    print("Running FAISS in fresh process...")
    faiss_res = run_python_worker("faiss", dim)

    print("Running hnswlib in fresh process...")
    hnswlib_res = run_python_worker("hnswlib", dim)

    all_results = [vecdb_res, faiss_res, hnswlib_res]
    RESULTS_JSON.write_text(json.dumps(all_results, indent=2), encoding="utf-8")
    make_charts(all_results)
    print_markdown_table(all_results)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
