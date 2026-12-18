"""Compare vecdb (Rust HNSW), FAISS (IndexHNSWFlat), and hnswlib on SIFT1M."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import faiss
import h5py
import hnswlib
import matplotlib.pyplot as plt
import numpy as np
import psutil

ROOT = Path(__file__).resolve().parent.parent
DATA_HDF5 = ROOT / "data" / "sift-128-euclidean.hdf5"
EXPORT_DIR = ROOT / "data" / "bench_export"
RESULTS_JSON = ROOT / "bench" / "results.json"
DOCS_DIR = ROOT / "docs"
VECDB_CLI = ROOT / "target" / "release" / "vecdb-bench-cli.exe"

# Benchmark configuration (apples-to-apples, single-threaded query evaluation).
N = int(os.environ.get("VECDB_BENCH_N", "50000"))
Q = int(os.environ.get("VECDB_BENCH_Q", "1000"))
K = 10
M = 16
EF_CONSTRUCTION = 100
EF_LIST = [16, 32, 64, 128, 256]


def load_dataset():
    with h5py.File(DATA_HDF5, "r") as f:
        train = np.ascontiguousarray(f["train"][:N], dtype=np.float32)
        test = np.ascontiguousarray(f["test"][:Q], dtype=np.float32)
        if N == f["train"].shape[0]:
            gt = np.ascontiguousarray(f["neighbors"][:Q, :K], dtype=np.uint32)
        else:
            # Compute exact L2 ground truth for the chosen SIFT1M prefix.
            flat = faiss.IndexFlatL2(train.shape[1])
            flat.add(train)
            _, gt_idx = flat.search(test, K)
            gt = np.ascontiguousarray(gt_idx, dtype=np.uint32)
    return train, test, gt


def export_for_rust(train: np.ndarray, test: np.ndarray, gt: np.ndarray) -> None:
    EXPORT_DIR.mkdir(parents=True, exist_ok=True)
    train.tofile(EXPORT_DIR / "train.f32")
    test.tofile(EXPORT_DIR / "test.f32")
    gt.tofile(EXPORT_DIR / "neighbors.u32")


def percentiles(lat_ms: list[float]) -> tuple[float, float, float]:
    arr = np.sort(np.asarray(lat_ms, dtype=np.float64))
    return (
        float(np.percentile(arr, 50)),
        float(np.percentile(arr, 95)),
        float(np.percentile(arr, 99)),
    )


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
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    peak_rss_mb = 0.0
    ps_proc = psutil.Process(proc.pid)
    while proc.poll() is None:
        try:
            mem = ps_proc.memory_info()
            rss_mb = getattr(mem, "peak_wset", mem.rss) / (1024 * 1024)
            peak_rss_mb = max(peak_rss_mb, rss_mb)
        except psutil.NoSuchProcess:
            break
        time.sleep(0.05)

    stdout, stderr = proc.communicate()
    if proc.returncode != 0:
        raise RuntimeError(f"vecdb-bench-cli failed ({proc.returncode}):\n{stderr}")
    data = json.loads(stdout)
    data["peak_rss_mb"] = round(peak_rss_mb, 1)
    return data


def run_faiss(train: np.ndarray, test: np.ndarray, gt: np.ndarray) -> dict:
    dim = train.shape[1]
    faiss.omp_set_num_threads(1)

    mem_before = psutil.Process().memory_info().rss / (1024 * 1024)
    index = faiss.IndexHNSWFlat(dim, M, faiss.METRIC_L2)
    index.hnsw.efConstruction = EF_CONSTRUCTION

    t_build = time.perf_counter()
    index.add(train)
    build_time_s = time.perf_counter() - t_build
    mem_after = psutil.Process().memory_info().rss / (1024 * 1024)

    # Warmup.
    index.hnsw.efSearch = EF_LIST[0]
    index.search(test[:1], K)

    sweep = []
    for ef in EF_LIST:
        index.hnsw.efSearch = ef
        lat_ms = []
        total_hits = 0
        t_all = time.perf_counter()
        for qi in range(Q):
            q_vec = test[qi : qi + 1]
            t0 = time.perf_counter()
            _, ids = index.search(q_vec, K)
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

    return {
        "engine": "faiss (IndexHNSWFlat)",
        "n": N,
        "q": Q,
        "dim": dim,
        "k": K,
        "m": M,
        "ef_construction": EF_CONSTRUCTION,
        "build_time_s": build_time_s,
        "mem_delta_mb": round(max(0.0, mem_after - mem_before), 1),
        "sweep": sweep,
    }


def run_hnswlib(train: np.ndarray, test: np.ndarray, gt: np.ndarray) -> dict:
    dim = train.shape[1]
    mem_before = psutil.Process().memory_info().rss / (1024 * 1024)

    index = hnswlib.Index(space="l2", dim=dim)
    index.init_index(max_elements=N, ef_construction=EF_CONSTRUCTION, M=M)
    index.set_num_threads(1)

    t_build = time.perf_counter()
    index.add_items(train, np.arange(N, dtype=np.int64))
    build_time_s = time.perf_counter() - t_build
    mem_after = psutil.Process().memory_info().rss / (1024 * 1024)

    # Warmup.
    index.set_ef(EF_LIST[0])
    index.knn_query(test[:1], k=K)

    sweep = []
    for ef in EF_LIST:
        index.set_ef(ef)
        lat_ms = []
        total_hits = 0
        t_all = time.perf_counter()
        for qi in range(Q):
            q_vec = test[qi : qi + 1]
            t0 = time.perf_counter()
            labels, _ = index.knn_query(q_vec, k=K)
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

    return {
        "engine": "hnswlib",
        "n": N,
        "q": Q,
        "dim": dim,
        "k": K,
        "m": M,
        "ef_construction": EF_CONSTRUCTION,
        "build_time_s": build_time_s,
        "mem_delta_mb": round(max(0.0, mem_after - mem_before), 1),
        "sweep": sweep,
    }


def make_charts(results: list[dict]) -> None:
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    colors = {
        "vecdb": "#e05a2b",
        "faiss (IndexHNSWFlat)": "#1f77b4",
        "hnswlib": "#2ca02c",
    }

    # Chart 1: Recall@10 vs QPS curve.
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

    # Chart 2: p50 / p95 / p99 latency at ef_search=128.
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
    print("\n### Benchmark Results\n")
    print("| Engine | ef_search | Recall@10 | QPS | p50 (ms) | p95 (ms) | p99 (ms) | Build (s) | Memory (MB) |")
    print("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for r in results:
        mem_str = (
            f"{r['peak_rss_mb']:.1f} (peak RSS)"
            if "peak_rss_mb" in r
            else f"{r['mem_delta_mb']:.1f} (RSS delta)"
        )
        for p in r["sweep"]:
            print(
                f"| {r['engine']} | {p['ef_search']} | {p['recall']:.4f} | "
                f"{p['qps']:,.0f} | {p['p50_ms']:.3f} | {p['p95_ms']:.3f} | "
                f"{p['p99_ms']:.3f} | {r['build_time_s']:.2f} | {mem_str} |"
            )


def main() -> int:
    if not DATA_HDF5.exists():
        print(f"Missing dataset: {DATA_HDF5}", file=sys.stderr)
        return 1
    if not VECDB_CLI.exists():
        print(f"Missing release binary: {VECDB_CLI}. Run: cargo build --release --bin vecdb-bench-cli", file=sys.stderr)
        return 1

    print(f"Loading SIFT1M prefix (N={N:,}, Q={Q:,}, K={K})...")
    train, test, gt = load_dataset()
    export_for_rust(train, test, gt)

    print("Running vecdb (Rust HNSW)...")
    vecdb_res = run_vecdb(train.shape[1])

    print("Running FAISS (IndexHNSWFlat)...")
    faiss_res = run_faiss(train, test, gt)

    print("Running hnswlib...")
    hnswlib_res = run_hnswlib(train, test, gt)

    all_results = [vecdb_res, faiss_res, hnswlib_res]
    RESULTS_JSON.write_text(json.dumps(all_results, indent=2), encoding="utf-8")
    make_charts(all_results)
    print_markdown_table(all_results)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
