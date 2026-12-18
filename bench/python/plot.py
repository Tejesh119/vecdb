"""Generate all 4 benchmark charts in report/ and markdown tables from results/*.csv."""

from __future__ import annotations

import csv
import statistics
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
LEVEL_A_CSV = ROOT / "results" / "level_a.csv"
LEVEL_B_CSV = ROOT / "results" / "level_b.csv"
REPORT_DIR = ROOT / "report"
TABLES_MD = ROOT / "results" / "tables.md"

COLORS = {
    "vecdb": "#e05a2b",
    "faiss": "#1f77b4",
    "faiss-fastapi": "#1f77b4",
    "hnswlib": "#2ca02c",
    "chroma": "#9467bd",
}


def load_csv(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open("r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def aggregate_level_a(rows: list[dict]) -> dict[tuple[str, str, int, int], dict]:
    groups: dict[tuple[str, str, int, int], list[dict]] = defaultdict(list)
    for r in rows:
        key = (r["system"], r["dataset"], int(r["threads"]), int(r["ef"]))
        groups[key].append(r)

    agg = {}
    for key, items in groups.items():
        def stats(col: str) -> tuple[float, float, float]:
            vals = [float(x[col]) for x in items]
            return statistics.median(vals), min(vals), max(vals)

        agg[key] = {
            "runs": len(items),
            "recall": stats("recall"),
            "qps": stats("qps"),
            "p50_ms": stats("p50_ms"),
            "p95_ms": stats("p95_ms"),
            "p99_ms": stats("p99_ms"),
            "build_s": stats("build_s"),
            "rss_mb": stats("rss_mb"),
            "throttled_any": any(x["throttled"].lower() == "true" for x in items),
        }
    return agg


def interpolate_at_recall(points: list[tuple[float, float, float, float, float]], target: float):
    """Given sorted (recall, qps, p50, p95, p99), linearly interpolate at target recall."""
    pts = sorted(points, key=lambda x: x[0])
    if not pts or target > pts[-1][0] or target < pts[0][0]:
        # Return closest point if out of range, marked None for exact interpolation.
        return None
    for i in range(len(pts) - 1):
        r0, q0, p50_0, p95_0, p99_0 = pts[i]
        r1, q1, p50_1, p95_1, p99_1 = pts[i + 1]
        if r0 <= target <= r1:
            if r1 == r0:
                return (q0, p50_0, p95_0, p99_0)
            t = (target - r0) / (r1 - r0)
            return (
                q0 + t * (q1 - q0),
                p50_0 + t * (p50_1 - p50_0),
                p95_0 + t * (p95_1 - p95_0),
                p99_0 + t * (p99_1 - p99_0),
            )
    return None


def make_level_a_charts(agg: dict, dataset: str) -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    systems = ["vecdb", "faiss", "hnswlib"]

    # 1. Recall@10 vs QPS (single-thread, median with min/max error bars).
    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    for sys_name in systems:
        pts = sorted(
            [(ef, v) for (s, d, t, ef), v in agg.items() if s == sys_name and d == dataset and t == 1],
            key=lambda x: x[0],
        )
        if not pts:
            continue
        xs = [v["recall"][0] for _, v in pts]
        ys = [v["qps"][0] for _, v in pts]
        yerr_lo = [v["qps"][0] - v["qps"][1] for _, v in pts]
        yerr_hi = [v["qps"][2] - v["qps"][0] for _, v in pts]
        ax.errorbar(
            xs,
            ys,
            yerr=[yerr_lo, yerr_hi],
            marker="o",
            linewidth=2,
            capsize=3,
            label=sys_name,
            color=COLORS.get(sys_name),
        )
        for ef, v in pts:
            ax.annotate(
                f"ef={ef}",
                (v["recall"][0], v["qps"][0]),
                textcoords="offset points",
                xytext=(4, 4),
                fontsize=7,
            )
    ax.set_yscale("log")
    ax.set_xlabel("Recall@10 (median of 3 runs)")
    ax.set_ylabel("QPS (single-thread P-core, log scale)")
    ax.set_title(f"{dataset.upper()} — Recall@10 vs QPS (M=16, efC=200, 1 thread)")
    ax.grid(True, which="both", linestyle="--", alpha=0.4)
    ax.legend()
    fig.tight_layout()
    fig.savefig(REPORT_DIR / "recall_vs_qps.png", dpi=150)
    plt.close(fig)

    # 2. Latency p50/p95/p99 at matched recall (~0.99).
    target_recall = 0.99
    labels, p50s, p95s, p99s = [], [], [], []
    for sys_name in systems:
        pts = [
            (v["recall"][0], v["qps"][0], v["p50_ms"][0], v["p95_ms"][0], v["p99_ms"][0])
            for (s, d, t, _), v in agg.items()
            if s == sys_name and d == dataset and t == 1
        ]
        interp = interpolate_at_recall(pts, target_recall)
        if interp is not None:
            _, p50, p95, p99 = interp
            labels.append(sys_name)
            p50s.append(p50)
            p95s.append(p95)
            p99s.append(p99)
    if labels:
        x = np.arange(len(labels))
        w = 0.25
        fig, ax = plt.subplots(figsize=(8, 4.8))
        ax.bar(x - w, p50s, width=w, label="p50")
        ax.bar(x, p95s, width=w, label="p95")
        ax.bar(x + w, p99s, width=w, label="p99")
        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.set_ylabel("Latency (ms)")
        ax.set_title(f"{dataset.upper()} — Latency Percentiles at Matched Recall@10 = {target_recall:.2f} (1t)")
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        ax.legend()
        fig.tight_layout()
        fig.savefig(REPORT_DIR / "latency_percentiles.png", dpi=150)
        plt.close(fig)

    # 3. Build time and Index RSS delta bars.
    b_labels, builds, rsses = [], [], []
    for sys_name in systems:
        matches = [v for (s, d, t, _), v in agg.items() if s == sys_name and d == dataset and t == 1]
        if matches:
            b_labels.append(sys_name)
            builds.append(matches[0]["build_s"][0])
            rsses.append(matches[0]["rss_mb"][0])
    if b_labels:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.5))
        colors = [COLORS.get(s) for s in b_labels]
        ax1.bar(b_labels, builds, color=colors)
        ax1.set_ylabel("Build Time (s, median)")
        ax1.set_title(f"{dataset.upper()} — Build Time (1t, M=16, efC=200)")
        ax1.grid(axis="y", linestyle="--", alpha=0.4)

        ax2.bar(b_labels, rsses, color=colors)
        ax2.set_ylabel("Index RSS Δ (MB, median)")
        ax2.set_title(f"{dataset.upper()} — Index Memory (RSS Δ)")
        ax2.grid(axis="y", linestyle="--", alpha=0.4)

        fig.tight_layout()
        fig.savefig(REPORT_DIR / "build_time_memory.png", dpi=150)
        plt.close(fig)


def make_level_b_chart(rows_b: list[dict]) -> None:
    if not rows_b:
        return
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    by_sys: dict[str, list[dict]] = defaultdict(list)
    for r in rows_b:
        by_sys[r["system"]].append(r)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.6))
    for sys_name, items in by_sys.items():
        items_s = sorted(items, key=lambda x: int(x["concurrency"]))
        cs = [int(x["concurrency"]) for x in items_s]
        rps = [float(x["rps"]) for x in items_s]
        p99 = [float(x["p99_ms"]) for x in items_s]
        ax1.plot(cs, rps, marker="o", linewidth=2, label=sys_name, color=COLORS.get(sys_name))
        ax2.plot(cs, p99, marker="o", linewidth=2, label=sys_name, color=COLORS.get(sys_name))

    ax1.set_xlabel("Concurrency")
    ax1.set_ylabel("HTTP Requests / sec")
    ax1.set_title("Level B — HTTP Throughput vs Concurrency")
    ax1.set_xticks([1, 8, 16, 64])
    ax1.grid(True, linestyle="--", alpha=0.4)
    ax1.legend()

    ax2.set_xlabel("Concurrency")
    ax2.set_ylabel("p99 Latency (ms)")
    ax2.set_title("Level B — HTTP p99 Latency vs Concurrency")
    ax2.set_xticks([1, 8, 16, 64])
    ax2.grid(True, linestyle="--", alpha=0.4)
    ax2.legend()

    fig.tight_layout()
    fig.savefig(REPORT_DIR / "http_throughput.png", dpi=150)
    plt.close(fig)


def emit_tables(agg: dict, rows_b: list[dict], primary_dataset: str) -> str:
    lines: list[str] = []

    # Matched-recall summary (single-thread, primary dataset).
    lines.append(f"### Matched-Recall Comparison ({primary_dataset}, 1 thread, median across 3 runs)\n")
    lines.append("| Target Recall@10 | System | QPS | p50 (ms) | p95 (ms) | p99 (ms) |")
    lines.append("| ---: | --- | ---: | ---: | ---: | ---: |")
    for target in [0.90, 0.95, 0.99]:
        for sys_name in ["vecdb", "faiss", "hnswlib"]:
            pts = [
                (v["recall"][0], v["qps"][0], v["p50_ms"][0], v["p95_ms"][0], v["p99_ms"][0])
                for (s, d, t, _), v in agg.items()
                if s == sys_name and d == primary_dataset and t == 1
            ]
            interp = interpolate_at_recall(pts, target)
            if interp:
                qps, p50, p95, p99 = interp
                lines.append(f"| {target:.2f} | {sys_name} | {qps:,.0f} | {p50:.3f} | {p95:.3f} | {p99:.3f} |")
            else:
                lines.append(f"| {target:.2f} | {sys_name} | n/a | n/a | n/a | n/a |")

    # Full Level A median (min–max) table for every dataset & thread count.
    datasets = sorted({d for (_, d, _, _) in agg.keys()})
    for ds in datasets:
        threads_list = sorted({t for (_, d, t, _) in agg.keys() if d == ds})
        for t in threads_list:
            lines.append(f"\n### Level A — `{ds}` ({t} thread{'s' if t > 1 else ''}, median [min–max])\n")
            lines.append("| System | ef | Recall@10 | QPS | p50 (ms) | p95 (ms) | p99 (ms) | Build (s) | RSS Δ (MB) | Throttled |")
            lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |")
            for sys_name in ["vecdb", "faiss", "hnswlib"]:
                pts = sorted(
                    [(ef, v) for (s, d, th, ef), v in agg.items() if s == sys_name and d == ds and th == t],
                    key=lambda x: x[0],
                )
                for ef, v in pts:
                    q_med, q_min, q_max = v["qps"]
                    lines.append(
                        f"| {sys_name} | {ef} | {v['recall'][0]:.4f} | "
                        f"{q_med:,.0f} [{q_min:,.0f}–{q_max:,.0f}] | "
                        f"{v['p50_ms'][0]:.3f} | {v['p95_ms'][0]:.3f} | {v['p99_ms'][0]:.3f} | "
                        f"{v['build_s'][0]:.2f} | {v['rss_mb'][0]:.1f} | "
                        f"{'yes' if v['throttled_any'] else 'no'} |"
                    )

    if rows_b:
        lines.append("\n### Level B — HTTP Server Benchmarks (`oha`)\n")
        lines.append("| System | Dataset | Concurrency | RPS | p50 (ms) | p95 (ms) | p99 (ms) | Errors | RSS (MB) | API Recall@10 |")
        lines.append("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for r in rows_b:
            lines.append(
                f"| {r['system']} | {r['dataset']} | {r['concurrency']} | "
                f"{float(r['rps']):,.1f} | {float(r['p50_ms']):.2f} | {float(r['p95_ms']):.2f} | "
                f"{float(r['p99_ms']):.2f} | {r['errors']} | {float(r['rss_mb']):.1f} | {float(r['api_recall']):.4f} |"
            )

    return "\n".join(lines) + "\n"


def main() -> int:
    rows_a = load_csv(LEVEL_A_CSV)
    rows_b = load_csv(LEVEL_B_CSV)
    agg = aggregate_level_a(rows_a)

    datasets = sorted({d for (_, d, _, _) in agg.keys()})
    primary = "sift1m" if "sift1m" in datasets else (datasets[0] if datasets else "sift100k")
    if agg:
        make_level_a_charts(agg, primary)
    make_level_b_chart(rows_b)

    md = emit_tables(agg, rows_b, primary)
    TABLES_MD.parent.mkdir(parents=True, exist_ok=True)
    TABLES_MD.write_text(md, encoding="utf-8")
    print(f"Generated charts in {REPORT_DIR} and tables in {TABLES_MD}")
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
