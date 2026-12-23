"""B2 full SIFT1M (and multi-thread) Level A runner.

Each engine runs in its own fresh subprocess, builds the index ONCE (1t build
pinned to P-core 0 for identical single-thread build comparison), measures exact
Index RSS delta + Peak RSS, and sweeps ef=[10,20,40,80,160,320] across
threads=[1, 6, 16] with 3 repeats each (1t pinned 0x1, 6t P-cores 0x555,
16t all threads 0xFFFF).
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


def affinity_for(threads: int) -> int:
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


def worker_python(engine: str, data_dir: Path, threads_list: list[int], repeats: int) -> None:
    meta = json.loads((data_dir / "meta.json").read_text(encoding="utf-8"))
    n, q, dim = int(meta["n"]), int(meta["q"]), int(meta["dim"])
    pid = psutil.Process().pid
    set_process_affinity_mask(pid, DEFAULT_PCORE_SINGLE_MASK)

    rss_before_load, _ = rss_and_peak_mb()
    train = np.fromfile(data_dir / "train.f32", dtype=np.float32).reshape(n, dim)
    test = np.fromfile(data_dir / "test.f32", dtype=np.float32).reshape(q, dim)
    gt = np.fromfile(data_dir / "neighbors.u32", dtype=np.uint32).reshape(q, K)
    gt_sets = [set(gt[qi].tolist()) for qi in range(q)]
    rss_before_build, _ = rss_and_peak_mb()

    multi_runs = []
    if engine == "faiss":
        import faiss

        faiss.omp_set_num_threads(1)
        index = faiss.IndexHNSWFlat(dim, M, faiss.METRIC_L2)
        index.hnsw.efConstruction = EF_CONSTRUCTION
        t_b = time.perf_counter()
        index.add(train)
        build_s = time.perf_counter() - t_b
        rss_after_build, _ = rss_and_peak_mb()

        index.hnsw.efSearch = EF_LIST[0]
        index.search(test[: min(q, 100)], K)

        for th in threads_list:
            set_process_affinity_mask(pid, affinity_for(th))
            faiss.omp_set_num_threads(th)
            for run_idx in range(1, repeats + 1):
                pts = []
                for ef in EF_LIST:
                    index.hnsw.efSearch = ef
                    if th == 1:
                        # Single-thread latency measured on first 1,000 queries for speed
                        # on full SIFT1M (same 1,000 queries across all 3 engines).
                        nq = min(q, 1000)
                        lat_ms = []
                        hits = 0
                        t0_all = time.perf_counter()
                        for qi in range(nq):
                            t0 = time.perf_counter()
                            _, ids = index.search(test[qi : qi + 1], K)
                            lat_ms.append((time.perf_counter() - t0) * 1000.0)
                            ts = gt_sets[qi]
                            hits += sum(1 for x in ids[0].tolist() if x in ts)
                        total_s = time.perf_counter() - t0_all
                        p50, p95, p99 = compute_percentiles(lat_ms)
                        pts.append(
                            {
                                "ef_search": ef,
                                "recall": hits / (nq * K),
                                "qps": nq / total_s,
                                "p50_ms": p50,
                                "p95_ms": p95,
                                "p99_ms": p99,
                            }
                        )
                    else:
                        t0_all = time.perf_counter()
                        _, ids_all = index.search(test, K)
                        total_s = time.perf_counter() - t0_all
                        hits = sum(
                            1 for qi in range(q) for x in ids_all[qi].tolist() if x in gt_sets[qi]
                        )
                        avg_ms = (total_s / q) * 1000.0
                        pts.append(
                            {
                                "ef_search": ef,
                                "recall": hits / (q * K),
                                "qps": q / total_s,
                                "p50_ms": avg_ms,
                                "p95_ms": avg_ms,
                                "p99_ms": avg_ms,
                            }
                        )
                multi_runs.append({"threads": th, "run": run_idx, "points": pts})

    elif engine == "hnswlib":
        import hnswlib

        index = hnswlib.Index(space="l2", dim=dim)
        index.init_index(max_elements=n, ef_construction=EF_CONSTRUCTION, M=M)
        index.set_num_threads(1)
        ids_arr = np.arange(n, dtype=np.int64)
        t_b = time.perf_counter()
        index.add_items(train, ids_arr)
        build_s = time.perf_counter() - t_b
        rss_after_build, _ = rss_and_peak_mb()

        index.set_ef(EF_LIST[0])
        index.knn_query(test[: min(q, 100)], k=K)

        for th in threads_list:
            set_process_affinity_mask(pid, affinity_for(th))
            index.set_num_threads(th)
            for run_idx in range(1, repeats + 1):
                pts = []
                for ef in EF_LIST:
                    index.set_ef(ef)
                    if th == 1:
                        nq = min(q, 1000)
                        lat_ms = []
                        hits = 0
                        t0_all = time.perf_counter()
                        for qi in range(nq):
                            t0 = time.perf_counter()
                            labels, _ = index.knn_query(test[qi : qi + 1], k=K)
                            lat_ms.append((time.perf_counter() - t0) * 1000.0)
                            ts = gt_sets[qi]
                            hits += sum(1 for x in labels[0].tolist() if x in ts)
                        total_s = time.perf_counter() - t0_all
                        p50, p95, p99 = compute_percentiles(lat_ms)
                        pts.append(
                            {
                                "ef_search": ef,
                                "recall": hits / (nq * K),
                                "qps": nq / total_s,
                                "p50_ms": p50,
                                "p95_ms": p95,
                                "p99_ms": p99,
                            }
                        )
                    else:
                        t0_all = time.perf_counter()
                        labels_all, _ = index.knn_query(test, k=K)
                        total_s = time.perf_counter() - t0_all
                        hits = sum(
                            1 for qi in range(q) for x in labels_all[qi].tolist() if x in gt_sets[qi]
                        )
                        avg_ms = (total_s / q) * 1000.0
                        pts.append(
                            {
                                "ef_search": ef,
                                "recall": hits / (q * K),
                                "qps": q / total_s,
                                "p50_ms": avg_ms,
                                "p95_ms": avg_ms,
                                "p99_ms": avg_ms,
                            }
                        )
                multi_runs.append({"threads": th, "run": run_idx, "points": pts})
    else:
        raise ValueError(f"unknown engine: {engine}")

    _, peak_rss = rss_and_peak_mb()
    print(
        json.dumps(
            {
                "engine": engine,
                "build_time_s": build_s,
                "mem_delta_mb": max(0.0, rss_after_build - rss_before_build),
                "peak_rss_mb": peak_rss,
                "multi_runs": multi_runs,
            }
        )
    )


def run_monitored(cmd: list[str]) -> tuple[dict, bool]:
    import tempfile

    with (
        tempfile.TemporaryFile(mode="w+", encoding="utf-8") as out_f,
        tempfile.TemporaryFile(mode="w+", encoding="utf-8") as err_f,
    ):
        proc = subprocess.Popen(cmd, stdout=out_f, stderr=err_f, text=True)
        perf_samples: list[float] = []
        while proc.poll() is None:
            time.sleep(3.0)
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
        raise RuntimeError(f"Subprocess failed ({rc}):\n{stderr}")
    return json.loads(stdout), detect_throttling(perf_samples)


def append_rows(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not path.exists() or path.stat().st_size == 0
    with path.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        if write_header:
            w.writeheader()
        w.writerows(rows)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", choices=["faiss", "hnswlib"])
    parser.add_argument("--data-dir", type=Path, default=Path("data/sift1m"))
    parser.add_argument("--dataset", default="sift1m")
    parser.add_argument("--threads-list", default="1,6,16")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--engines", default="vecdb,faiss,hnswlib")
    parser.add_argument("--cooldown-s", type=int, default=60)
    args = parser.parse_args()

    threads_list = [int(x) for x in args.threads_list.split(",")]
    if args.worker:
        worker_python(args.worker, args.data_dir, threads_list, args.repeats)
        return 0

    check_power_and_performance(require_strict=True)
    meta = json.loads((args.data_dir / "meta.json").read_text(encoding="utf-8"))
    engines = [e.strip() for e in args.engines.split(",") if e.strip()]

    for ei, engine in enumerate(engines):
        if ei > 0 and args.cooldown_s > 0:
            print(f"Cooling down {args.cooldown_s}s before {engine}...")
            time.sleep(args.cooldown_s)

        print(f"\n=== [{args.dataset}] engine={engine} threads={threads_list} repeats={args.repeats} ===")
        if engine == "vecdb":
            cmd = [
                str(VECDB_CLI),
                "--dir",
                str(args.data_dir),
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
                "--threads-list",
                args.threads_list,
                "--affinity-mask",
                "0x1",
                "--query-repeats",
                str(args.repeats),
                "--ef-list",
                ",".join(str(x) for x in EF_LIST),
            ]
        else:
            cmd = [
                sys.executable,
                str(Path(__file__).resolve()),
                "--worker",
                engine,
                "--data-dir",
                str(args.data_dir),
                "--threads-list",
                args.threads_list,
                "--repeats",
                str(args.repeats),
            ]

        data, throttled = run_monitored(cmd)
        print(
            f"  build={data['build_time_s']:.2f}s rss_delta={data['mem_delta_mb']:.1f}MB "
            f"peak={data['peak_rss_mb']:.1f}MB throttled={throttled}"
        )
        rows = []
        for mr in data["multi_runs"]:
            th = mr["threads"]
            run_idx = mr["run"]
            for pt in mr["points"]:
                rows.append(
                    {
                        "system": engine,
                        "dataset": args.dataset,
                        "ef": pt["ef_search"],
                        "run": run_idx,
                        "threads": th,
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
            ef80 = next((p for p in mr["points"] if p["ef_search"] == 80), mr["points"][-1])
            if run_idx == 1:
                print(f"    t={th:>2} run=1 ef=80 recall={ef80['recall']:.4f} qps={ef80['qps']:,.0f}")
        append_rows(LEVEL_A_CSV, rows)

    print(f"\nDone. Appended {args.dataset} results to {LEVEL_A_CSV}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
