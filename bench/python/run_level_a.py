"""Level A benchmark runner: vecdb (Rust HNSW), faiss-cpu IndexHNSWFlat, and hnswlib.

Follows strict fairness rules:
  - AC power + High Performance scheme check before starting
  - Fresh subprocess per engine with identical RSS delta measurement
  - P-core affinity pinning (1t: 0x1, 6t P-cores: 0x555, 16t: 0xFFFF)
  - M=16, ef_construction=200, ef_search=[10, 20, 40, 80, 160, 320]
  - 3 repeats per (system, threads) config, recording every run in results/level_a.csv
  - Throttling sampled via Windows % Processor Performance counter
"""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import psutil

sys.path.insert(0, str(Path(__file__).resolve().parent))
from env_check import (  # noqa: E402
    DEFAULT_ALL_THREADS_MASK,
    DEFAULT_PCORE_6T_MASK,
    DEFAULT_PCORE_SINGLE_MASK,
    check_power_and_performance,
    detect_throttling,
    sample_cpu_perf_pct,
    set_process_affinity_mask,
)

ROOT = Path(__file__).resolve().parent.parent.parent
VECDB_CLI = ROOT / "target" / "release" / (
    "vecdb-bench-cli.exe" if sys.platform == "win32" else "vecdb-bench-cli"
)
LEVEL_A_CSV = ROOT / "results" / "level_a.csv"
CSV_FIELDS = [
    "system",
    "dataset",
    "ef",
    "run",
    "threads",
    "recall",
    "qps",
    "p50_ms",
    "p95_ms",
    "p99_ms",
    "build_s",
    "rss_mb",
    "throttled",
]

M = 16
EF_CONSTRUCTION = 200
EF_LIST = [10, 20, 40, 80, 160, 320]
K = 10


def affinity_for_threads(threads: int) -> int:
    if threads == 1:
        return DEFAULT_PCORE_SINGLE_MASK
    if threads == 6:
        return DEFAULT_PCORE_6T_MASK
    return DEFAULT_ALL_THREADS_MASK


def rss_and_peak_mb() -> tuple[float, float]:
    mem = psutil.Process().memory_info()
    return mem.rss / (1024 * 1024), getattr(mem, "peak_wset", mem.rss) / (1024 * 1024)


def compute_percentiles(lat_ms: list[float]) -> tuple[float, float, float]:
    arr = np.sort(np.asarray(lat_ms, dtype=np.float64))
    return (
        float(np.percentile(arr, 50)),
        float(np.percentile(arr, 95)),
        float(np.percentile(arr, 99)),
    )


def worker_python(engine: str, data_dir: Path, threads: int, ef_list: list[int]) -> None:
    meta = json.loads((data_dir / "meta.json").read_text(encoding="utf-8"))
    n, q, dim = int(meta["n"]), int(meta["q"]), int(meta["dim"])
    set_process_affinity_mask(psutil.Process().pid, affinity_for_threads(threads))

    rss_before_load, _ = rss_and_peak_mb()
    train = np.fromfile(data_dir / "train.f32", dtype=np.float32).reshape(n, dim)
    test = np.fromfile(data_dir / "test.f32", dtype=np.float32).reshape(q, dim)
    gt = np.fromfile(data_dir / "neighbors.u32", dtype=np.uint32).reshape(q, K)
    rss_before_build, _ = rss_and_peak_mb()

    if engine == "faiss":
        import faiss

        faiss.omp_set_num_threads(threads)
        index = faiss.IndexHNSWFlat(dim, M, faiss.METRIC_L2)
        index.hnsw.efConstruction = EF_CONSTRUCTION
        t_b = time.perf_counter()
        index.add(train)
        build_s = time.perf_counter() - t_b
        rss_after_build, _ = rss_and_peak_mb()

        index.hnsw.efSearch = ef_list[0]
        index.search(test[: min(q, 100)], K)

        sweep = []
        for ef in ef_list:
            index.hnsw.efSearch = ef
            if threads == 1:
                lat_ms = []
                total_hits = 0
                t0_all = time.perf_counter()
                for qi in range(q):
                    t0 = time.perf_counter()
                    _, ids = index.search(test[qi : qi + 1], K)
                    lat_ms.append((time.perf_counter() - t0) * 1000.0)
                    truth = set(gt[qi].tolist())
                    total_hits += sum(1 for x in ids[0].tolist() if x in truth)
                total_s = time.perf_counter() - t0_all
                p50, p95, p99 = compute_percentiles(lat_ms)
            else:
                # Batched multi-thread throughput run.
                t0_all = time.perf_counter()
                _, ids_all = index.search(test, K)
                total_s = time.perf_counter() - t0_all
                total_hits = sum(
                    1
                    for qi in range(q)
                    for x in ids_all[qi].tolist()
                    if x in set(gt[qi].tolist())
                )
                avg_ms = (total_s / q) * 1000.0
                p50 = p95 = p99 = avg_ms

            sweep.append(
                {
                    "ef_search": ef,
                    "recall": total_hits / (q * K),
                    "qps": q / total_s,
                    "p50_ms": p50,
                    "p95_ms": p95,
                    "p99_ms": p99,
                }
            )
    elif engine == "hnswlib":
        import hnswlib

        index = hnswlib.Index(space="l2", dim=dim)
        index.init_index(max_elements=n, ef_construction=EF_CONSTRUCTION, M=M)
        index.set_num_threads(threads)
        ids_arr = np.arange(n, dtype=np.int64)
        t_b = time.perf_counter()
        index.add_items(train, ids_arr)
        build_s = time.perf_counter() - t_b
        rss_after_build, _ = rss_and_peak_mb()

        index.set_ef(ef_list[0])
        index.knn_query(test[: min(q, 100)], k=K)

        sweep = []
        for ef in ef_list:
            index.set_ef(ef)
            if threads == 1:
                lat_ms = []
                total_hits = 0
                t0_all = time.perf_counter()
                for qi in range(q):
                    t0 = time.perf_counter()
                    labels, _ = index.knn_query(test[qi : qi + 1], k=K)
                    lat_ms.append((time.perf_counter() - t0) * 1000.0)
                    truth = set(gt[qi].tolist())
                    total_hits += sum(1 for x in labels[0].tolist() if x in truth)
                total_s = time.perf_counter() - t0_all
                p50, p95, p99 = compute_percentiles(lat_ms)
            else:
                t0_all = time.perf_counter()
                labels_all, _ = index.knn_query(test, k=K)
                total_s = time.perf_counter() - t0_all
                total_hits = sum(
                    1
                    for qi in range(q)
                    for x in labels_all[qi].tolist()
                    if x in set(gt[qi].tolist())
                )
                avg_ms = (total_s / q) * 1000.0
                p50 = p95 = p99 = avg_ms

            sweep.append(
                {
                    "ef_search": ef,
                    "recall": total_hits / (q * K),
                    "qps": q / total_s,
                    "p50_ms": p50,
                    "p95_ms": p95,
                    "p99_ms": p99,
                }
            )
    else:
        raise ValueError(f"unknown engine: {engine}")

    _, peak_rss = rss_and_peak_mb()
    print(
        json.dumps(
            {
                "engine": engine,
                "n": n,
                "q": q,
                "dim": dim,
                "threads": threads,
                "build_time_s": build_s,
                "rss_before_load_mb": rss_before_load,
                "rss_before_build_mb": rss_before_build,
                "rss_after_build_mb": rss_after_build,
                "mem_delta_mb": max(0.0, rss_after_build - rss_before_build),
                "peak_rss_mb": peak_rss,
                "sweep": sweep,
            }
        )
    )


def run_subprocess_with_monitoring(cmd: list[str]) -> tuple[dict, bool]:
    import tempfile

    with (
        tempfile.TemporaryFile(mode="w+", encoding="utf-8") as out_f,
        tempfile.TemporaryFile(mode="w+", encoding="utf-8") as err_f,
    ):
        proc = subprocess.Popen(cmd, stdout=out_f, stderr=err_f, text=True)
        perf_samples: list[float] = []
        s0 = sample_cpu_perf_pct()
        if s0["perf_pct"] is not None:
            perf_samples.append(s0["perf_pct"])

        while proc.poll() is None:
            time.sleep(2.0)
            if proc.poll() is not None:
                break
            s = sample_cpu_perf_pct()
            if s["perf_pct"] is not None:
                perf_samples.append(s["perf_pct"])

        rc = proc.wait()
        out_f.seek(0)
        err_f.seek(0)
        stdout = out_f.read()
        stderr = err_f.read()
    if rc != 0:
        raise RuntimeError(f"Benchmark subprocess failed ({rc}):\n{stderr}")
    return json.loads(stdout), detect_throttling(perf_samples)


def run_single(engine: str, data_dir: Path, threads: int, ef_list: list[int]) -> tuple[dict, bool]:
    mask_hex = hex(affinity_for_threads(threads))
    if engine == "vecdb":
        meta = json.loads((data_dir / "meta.json").read_text(encoding="utf-8"))
        cmd = [
            str(VECDB_CLI),
            "--dir",
            str(data_dir),
            "--n",
            str(meta["n"]),
            "--q",
            str(meta["q"]),
            "--dim",
            str(meta["dim"]),
            "--k",
            str(K),
            "--m",
            str(M),
            "--efc",
            str(EF_CONSTRUCTION),
            "--threads",
            str(threads),
            "--affinity-mask",
            mask_hex,
            "--ef-list",
            ",".join(str(x) for x in ef_list),
        ]
    else:
        cmd = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--worker",
            engine,
            "--data-dir",
            str(data_dir),
            "--threads",
            str(threads),
            "--ef-list",
            ",".join(str(x) for x in ef_list),
        ]
    return run_subprocess_with_monitoring(cmd)


def append_csv_rows(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not path.exists() or path.stat().st_size == 0
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        if write_header:
            writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Level A HNSW benchmarks")
    parser.add_argument("--worker", choices=["faiss", "hnswlib"])
    parser.add_argument("--data-dir", type=Path, default=Path("data/sift100k"))
    parser.add_argument("--dataset", default="sift100k")
    parser.add_argument("--engines", default="vecdb,faiss,hnswlib")
    parser.add_argument("--threads", default="1")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--ef-list", default=",".join(str(x) for x in EF_LIST))
    parser.add_argument("--csv-out", type=Path, default=LEVEL_A_CSV)
    parser.add_argument("--reset-csv", action="store_true")
    parser.add_argument("--cooldown-s", type=int, default=0)
    parser.add_argument("--skip-sanity", action="store_true")
    args = parser.parse_args()

    ef_list = [int(x) for x in args.ef_list.split(",")]

    if args.worker:
        worker_python(args.worker, args.data_dir, int(args.threads), ef_list)
        return 0

    check_power_and_performance(require_strict=True)
    if args.reset_csv and args.csv_out.exists():
        args.csv_out.unlink()

    engines = [e.strip() for e in args.engines.split(",") if e.strip()]
    thread_counts = [int(t.strip()) for t in args.threads.split(",") if t.strip()]

    for threads in thread_counts:
        for engine in engines:
            for run_idx in range(1, args.repeats + 1):
                print(f"[{args.dataset}] engine={engine} threads={threads} run={run_idx}/{args.repeats} ...")
                data, throttled = run_single(engine, args.data_dir, threads, ef_list)
                rows = []
                for pt in data["sweep"]:
                    rows.append(
                        {
                            "system": engine,
                            "dataset": args.dataset,
                            "ef": pt["ef_search"],
                            "run": run_idx,
                            "threads": threads,
                            "recall": f"{pt['recall']:.6f}",
                            "qps": f"{pt['qps']:.2f}",
                            "p50_ms": f"{pt['p50_ms']:.4f}",
                            "p95_ms": f"{pt['p95_ms']:.4f}",
                            "p99_ms": f"{pt['p99_ms']:.4f}",
                            "build_s": f"{data['build_time_s']:.4f}",
                            "rss_mb": f"{data['mem_delta_mb']:.2f}",
                            "throttled": str(throttled).lower(),
                        }
                    )
                append_csv_rows(args.csv_out, rows)
                ef80 = next((p for p in data["sweep"] if p["ef_search"] >= 80), data["sweep"][-1])
                print(
                    f"   -> build={data['build_time_s']:.2f}s rss_delta={data['mem_delta_mb']:.1f}MB "
                    f"peak={data['peak_rss_mb']:.1f}MB ef={ef80['ef_search']} "
                    f"recall={ef80['recall']:.4f} qps={ef80['qps']:,.0f} throttled={throttled}"
                )

                # B1 sanity check: vecdb recall@10 >= 0.95 at ef>=100 on sift100k.
                if (
                    not args.skip_sanity
                    and engine == "vecdb"
                    and args.dataset == "sift100k"
                    and run_idx == 1
                ):
                    check_pt = next((p for p in data["sweep"] if p["ef_search"] >= 100), None)
                    if check_pt and check_pt["recall"] < 0.95:
                        raise RuntimeError(
                            f"Sanity check FAILED: vecdb recall@10={check_pt['recall']:.4f} < 0.95 "
                            f"at ef={check_pt['ef_search']}"
                        )

                if args.cooldown_s > 0:
                    time.sleep(args.cooldown_s)

    print(f"Level A complete. Wrote {args.csv_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
