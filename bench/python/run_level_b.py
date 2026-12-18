"""Level B HTTP benchmark runner: vecdb (axum), FAISS+FastAPI, and Chroma server mode.

Loads the same vector set into each server, verifies recall@10 through the HTTP
API, then runs `oha` at concurrency 1, 8, 16, 64 and writes results/level_b.csv.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import httpx
import numpy as np
import psutil

sys.path.insert(0, str(Path(__file__).resolve().parent))
from env_check import check_power_and_performance  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent.parent
VECDB_SERVER_BIN = ROOT / "target" / "release" / (
    "vecdb-server.exe" if sys.platform == "win32" else "vecdb-server"
)
LEVEL_B_CSV = ROOT / "results" / "level_b.csv"
CSV_FIELDS = [
    "system",
    "dataset",
    "concurrency",
    "rps",
    "p50_ms",
    "p95_ms",
    "p99_ms",
    "errors",
    "rss_mb",
    "api_recall",
]

CONCURRENCIES = [1, 8, 16, 64]
M = 16
EF_CONSTRUCTION = 200
EF_SEARCH = 80
K = 10


def wait_ready(url: str, timeout_s: float = 30.0) -> None:
    deadline = time.time() + timeout_s
    with httpx.Client(timeout=2.0) as client:
        while time.time() < deadline:
            try:
                r = client.get(url)
                if r.status_code == 200:
                    return
            except Exception:
                pass
            time.sleep(0.25)
    raise RuntimeError(f"Server did not become ready at {url} within {timeout_s}s")


def run_oha(
    url: str,
    body: dict,
    concurrency: int,
    duration_s: int = 5,
) -> dict:
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as tf:
        json.dump(body, tf)
        body_path = Path(tf.name)
    try:
        cmd = [
            "oha",
            "-z",
            f"{duration_s}s",
            "-c",
            str(concurrency),
            "-m",
            "POST",
            "-H",
            "content-type: application/json",
            "-D",
            str(body_path),
            "--output-format",
            "json",
            "--no-tui",
            url,
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, check=True)
        return json.loads(res.stdout)
    finally:
        body_path.unlink(missing_ok=True)


def extract_oha_metrics(data: dict) -> tuple[float, float, float, float, int]:
    summary = data.get("summary", {})
    rps = float(summary.get("requestsPerSec", 0.0))
    pct = data.get("latencyPercentiles", {})
    p50_ms = float(pct.get("p50", 0.0)) * 1000.0
    p95_ms = float(pct.get("p95", 0.0)) * 1000.0
    p99_ms = float(pct.get("p99", 0.0)) * 1000.0
    status_dist = data.get("statusCodeDistribution", {})
    ok_2xx = sum(int(v) for k, v in status_dist.items() if str(k).startswith("2"))
    total_non_2xx = sum(int(v) for k, v in status_dist.items() if not str(k).startswith("2"))
    err_dist = data.get("errorDistribution", {})
    # Exclude oha's own client-side cancellation when the -z timer expires.
    transport_errs = sum(
        int(v)
        for k, v in err_dist.items()
        if "aborted due to deadline" not in str(k).lower()
    )
    errors = total_non_2xx + transport_errs
    if ok_2xx == 0 and errors == 0:
        errors = int(summary.get("total", 0))
    return rps, p50_ms, p95_ms, p99_ms, errors


def process_tree_rss_mb(pid: int) -> float:
    try:
        p = psutil.Process(pid)
        total = p.memory_info().rss
        for ch in p.children(recursive=True):
            try:
                total += ch.memory_info().rss
            except psutil.NoSuchProcess:
                pass
        return total / (1024 * 1024)
    except psutil.NoSuchProcess:
        return 0.0


def stop_proc(proc: subprocess.Popen) -> None:
    try:
        p = psutil.Process(proc.pid)
        for ch in p.children(recursive=True):
            ch.terminate()
        p.terminate()
        proc.wait(timeout=5)
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass


def compute_api_recall_rest(
    base_url: str, test: np.ndarray, gt: np.ndarray, num_q: int = 100
) -> float:
    total_hits = 0
    n_eval = min(num_q, len(test))
    with httpx.Client(timeout=10.0) as client:
        for qi in range(n_eval):
            r = client.post(
                f"{base_url}/collections/bench/search",
                json={"vector": test[qi].tolist(), "k": K, "ef_search": EF_SEARCH},
            )
            r.raise_for_status()
            hits = r.json()["results"]
            truth = set(gt[qi].tolist())
            total_hits += sum(1 for h in hits if int(h["id"]) in truth)
    return total_hits / (n_eval * K)


def bench_rest_server(
    system: str,
    dataset_label: str,
    proc: subprocess.Popen,
    base_url: str,
    train: np.ndarray,
    test: np.ndarray,
    gt: np.ndarray,
    duration_s: int,
    batch_size: int = 500,
) -> list[dict]:
    dim = int(train.shape[1])
    with httpx.Client(timeout=60.0) as client:
        r = client.post(
            f"{base_url}/collections",
            json={
                "name": "bench",
                "dim": dim,
                "metric": "l2",
                "m": M,
                "ef_construction": EF_CONSTRUCTION,
                "ef_search": EF_SEARCH,
            },
        )
        r.raise_for_status()

        for start in range(0, len(train), batch_size):
            end = min(start + batch_size, len(train))
            items = [{"id": int(i), "vector": train[i].tolist()} for i in range(start, end)]
            r = client.post(f"{base_url}/collections/bench/vectors", json={"vectors": items})
            r.raise_for_status()

    api_recall = compute_api_recall_rest(base_url, test, gt, num_q=100)
    rss_mb = process_tree_rss_mb(proc.pid)
    search_url = f"{base_url}/collections/bench/search"
    body = {"vector": test[0].tolist(), "k": K, "ef_search": EF_SEARCH}

    # Warmup.
    run_oha(search_url, body, concurrency=1, duration_s=1)

    rows = []
    for c in CONCURRENCIES:
        oha_data = run_oha(search_url, body, concurrency=c, duration_s=duration_s)
        rps, p50, p95, p99, errs = extract_oha_metrics(oha_data)
        print(
            f"  [{system}] c={c:>2} rps={rps:8.1f} p50={p50:.2f}ms p95={p95:.2f}ms "
            f"p99={p99:.2f}ms errs={errs} rss={rss_mb:.1f}MB api_recall={api_recall:.4f}"
        )
        rows.append(
            {
                "system": system,
                "dataset": dataset_label,
                "concurrency": c,
                "rps": f"{rps:.2f}",
                "p50_ms": f"{p50:.4f}",
                "p95_ms": f"{p95:.4f}",
                "p99_ms": f"{p99:.4f}",
                "errors": errs,
                "rss_mb": f"{rss_mb:.2f}",
                "api_recall": f"{api_recall:.4f}",
            }
        )
    return rows


def bench_chroma_server(
    dataset_label: str,
    train: np.ndarray,
    test: np.ndarray,
    gt: np.ndarray,
    duration_s: int,
) -> list[dict]:
    import chromadb

    chroma_exe = Path(sys.executable).parent / ("chroma.exe" if sys.platform == "win32" else "chroma")
    tmp_dir = Path(tempfile.mkdtemp(prefix="vecdb_chroma_"))
    port = 18083
    proc = subprocess.Popen(
        [str(chroma_exe), "run", "--host", "127.0.0.1", "--port", str(port), "--path", str(tmp_dir)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        wait_ready(f"http://127.0.0.1:{port}/api/v2/heartbeat", timeout_s=30.0)
        client = chromadb.HttpClient(host="127.0.0.1", port=port)
        col = client.create_collection(
            name="bench",
            configuration={
                "hnsw": {
                    "space": "l2",
                    "ef_construction": EF_CONSTRUCTION,
                    "max_neighbors": M,
                    "ef_search": EF_SEARCH,
                }
            },
        )
        batch = 500
        for start in range(0, len(train), batch):
            end = min(start + batch, len(train))
            col.add(
                ids=[str(i) for i in range(start, end)],
                embeddings=train[start:end].tolist(),
            )

        # Measure recall@10 via HTTP client.
        total_hits = 0
        n_eval = min(100, len(test))
        for qi in range(n_eval):
            res = col.query(query_embeddings=[test[qi].tolist()], n_results=K)
            got_ids = [int(x) for x in res["ids"][0]]
            truth = set(gt[qi].tolist())
            total_hits += sum(1 for x in got_ids if x in truth)
        api_recall = total_hits / (n_eval * K)
        rss_mb = process_tree_rss_mb(proc.pid)

        # Query endpoint URL in Chroma v2 HTTP API.
        query_url = (
            f"http://127.0.0.1:{port}/api/v2/tenants/default_tenant/"
            f"databases/default_database/collections/{col.id}/query"
        )
        body = {"query_embeddings": [test[0].tolist()], "n_results": K}

        # Warmup.
        run_oha(query_url, body, concurrency=1, duration_s=1)

        rows = []
        for c in CONCURRENCIES:
            oha_data = run_oha(query_url, body, concurrency=c, duration_s=duration_s)
            rps, p50, p95, p99, errs = extract_oha_metrics(oha_data)
            print(
                f"  [chroma] c={c:>2} rps={rps:8.1f} p50={p50:.2f}ms p95={p95:.2f}ms "
                f"p99={p99:.2f}ms errs={errs} rss={rss_mb:.1f}MB api_recall={api_recall:.4f}"
            )
            rows.append(
                {
                    "system": "chroma",
                    "dataset": dataset_label,
                    "concurrency": c,
                    "rps": f"{rps:.2f}",
                    "p50_ms": f"{p50:.4f}",
                    "p95_ms": f"{p95:.4f}",
                    "p99_ms": f"{p99:.4f}",
                    "errors": errs,
                    "rss_mb": f"{rss_mb:.2f}",
                    "api_recall": f"{api_recall:.4f}",
                }
            )
        return rows
    finally:
        stop_proc(proc)
        shutil.rmtree(tmp_dir, ignore_errors=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Level B HTTP server benchmarks")
    parser.add_argument("--data-dir", type=Path, default=Path("data/sift100k"))
    parser.add_argument("--max-n", type=int, default=20000)
    parser.add_argument("--duration", type=int, default=5)
    parser.add_argument("--csv-out", type=Path, default=LEVEL_B_CSV)
    args = parser.parse_args()

    check_power_and_performance(require_strict=True)

    meta = json.loads((args.data_dir / "meta.json").read_text(encoding="utf-8"))
    n_full, q, dim = int(meta["n"]), int(meta["q"]), int(meta["dim"])
    train_full = np.fromfile(args.data_dir / "train.f32", dtype=np.float32).reshape(n_full, dim)
    test = np.fromfile(args.data_dir / "test.f32", dtype=np.float32).reshape(q, dim)

    n = min(args.max_n, n_full)
    train = np.ascontiguousarray(train_full[:n], dtype=np.float32)
    dataset_label = f"sift{n // 1000}k"

    # Compute exact ground truth for the HTTP subset so api_recall is exact.
    import faiss

    flat = faiss.IndexFlatL2(dim)
    flat.add(train)
    _, gt_idx = flat.search(test[:100], K)
    gt = np.ascontiguousarray(gt_idx, dtype=np.uint32)

    all_rows: list[dict] = []

    # 1. vecdb axum server
    print(f"\n=== Level B: vecdb (axum) on {dataset_label} ===")
    v_dir = Path(tempfile.mkdtemp(prefix="vecdb_srv_"))
    v_env = os.environ.copy()
    v_env["VECDB_ADDR"] = "127.0.0.1:18081"
    v_env["VECDB_DATA_DIR"] = str(v_dir)
    v_env["VECDB_SNAPSHOT_EVERY"] = "1000000"
    v_proc = subprocess.Popen(
        [str(VECDB_SERVER_BIN)],
        env=v_env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        wait_ready("http://127.0.0.1:18081/health")
        all_rows.extend(
            bench_rest_server(
                "vecdb", dataset_label, v_proc, "http://127.0.0.1:18081", train, test, gt, args.duration
            )
        )
    finally:
        stop_proc(v_proc)
        shutil.rmtree(v_dir, ignore_errors=True)

    # 2. FastAPI + FAISS server
    print(f"\n=== Level B: faiss-fastapi on {dataset_label} ===")
    f_proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "uvicorn",
            "faiss_server:app",
            "--app-dir",
            str(Path(__file__).resolve().parent),
            "--host",
            "127.0.0.1",
            "--port",
            "18082",
            "--log-level",
            "error",
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        wait_ready("http://127.0.0.1:18082/health")
        all_rows.extend(
            bench_rest_server(
                "faiss-fastapi",
                dataset_label,
                f_proc,
                "http://127.0.0.1:18082",
                train,
                test,
                gt,
                args.duration,
            )
        )
    finally:
        stop_proc(f_proc)

    # 3. Chroma server mode
    print(f"\n=== Level B: chroma on {dataset_label} ===")
    all_rows.extend(bench_chroma_server(dataset_label, train, test, gt, args.duration))

    args.csv_out.parent.mkdir(parents=True, exist_ok=True)
    with args.csv_out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(all_rows)
    print(f"\nLevel B complete. Wrote {args.csv_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
