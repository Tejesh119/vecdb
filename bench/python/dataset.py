"""Dataset loading and binary export utilities for vecdb benchmarks."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Tuple

import h5py
import numpy as np


def load_sift_hdf5(
    path: Path,
    max_train: int | None = None,
    max_test: int | None = None,
    k: int = 10,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Load train vectors, test queries, and top-k ground truth from HDF5.

    Returns ``(train, test, neighbors, full_train_count)``.
    """
    with h5py.File(path, "r") as f:
        full_n = int(f["train"].shape[0])
        n = full_n if max_train is None else min(max_train, full_n)
        full_q = int(f["test"].shape[0])
        q = full_q if max_test is None else min(max_test, full_q)
        train = np.ascontiguousarray(f["train"][:n], dtype=np.float32)
        test = np.ascontiguousarray(f["test"][:q], dtype=np.float32)
        neighbors = np.ascontiguousarray(f["neighbors"][:q, :k], dtype=np.uint32)
    return train, test, neighbors, full_n


def export_binary_dataset(
    out_dir: Path,
    train: np.ndarray,
    test: np.ndarray,
    neighbors: np.ndarray | None,
    dataset_name: str,
    metric: str = "l2",
) -> dict:
    """Write contiguous little-endian ``.f32`` / ``.u32`` files + ``meta.json``."""
    out_dir.mkdir(parents=True, exist_ok=True)
    train_c = np.ascontiguousarray(train, dtype=np.float32)
    test_c = np.ascontiguousarray(test, dtype=np.float32)

    train_c.tofile(out_dir / "train.f32")
    test_c.tofile(out_dir / "test.f32")

    k = 0
    if neighbors is not None:
        nb_c = np.ascontiguousarray(neighbors, dtype=np.uint32)
        nb_c.tofile(out_dir / "neighbors.u32")
        k = int(nb_c.shape[1])

    meta = {
        "dataset": dataset_name,
        "metric": metric,
        "n": int(train_c.shape[0]),
        "q": int(test_c.shape[0]),
        "dim": int(train_c.shape[1]),
        "k": k,
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def main() -> int:
    parser = argparse.ArgumentParser(description="Export SIFT1M and 100k subset to raw binaries")
    parser.add_argument(
        "--hdf5",
        type=Path,
        default=Path("data/sift-128-euclidean.hdf5"),
        help="Path to sift-128-euclidean.hdf5",
    )
    parser.add_argument(
        "--out-root",
        type=Path,
        default=Path("data"),
        help="Output root directory",
    )
    parser.add_argument("--k", type=int, default=10)
    args = parser.parse_args()

    print(f"Loading full SIFT1M from {args.hdf5}...")
    train, test, neighbors, full_n = load_sift_hdf5(args.hdf5, k=args.k)
    full_meta = export_binary_dataset(
        args.out_root / "sift1m", train, test, neighbors, "sift1m", "l2"
    )
    print(f"Exported full SIFT1M ({full_n:,} train): {full_meta}")

    # Export 100k subset; ground truth is recomputed with vecdb FlatIndex (brute force).
    sub_n = min(100_000, len(train))
    sub_q = min(1_000, len(test))
    sub_meta = export_binary_dataset(
        args.out_root / "sift100k",
        train[:sub_n],
        test[:sub_q],
        None,
        "sift100k",
        "l2",
    )
    print(f"Exported 100k subset (neighbors to be computed by validate-gt): {sub_meta}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
