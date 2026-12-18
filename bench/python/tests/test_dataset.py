"""Unit tests for bench/python/dataset.py using a tiny synthetic HDF5 fixture."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import h5py
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from dataset import export_binary_dataset, load_sift_hdf5  # noqa: E402


class TestDatasetLoader(unittest.TestCase):
    def test_load_and_export_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            hdf5_path = tmp_path / "mini.hdf5"

            train = np.arange(20 * 4, dtype=np.float32).reshape(20, 4)
            test = np.arange(5 * 4, dtype=np.float32).reshape(5, 4)
            neighbors = np.tile(np.arange(10, dtype=np.int32), (5, 1))

            with h5py.File(hdf5_path, "w") as f:
                f.create_dataset("train", data=train)
                f.create_dataset("test", data=test)
                f.create_dataset("neighbors", data=neighbors)

            got_tr, got_te, got_nb, full_n = load_sift_hdf5(
                hdf5_path, max_train=12, max_test=3, k=5
            )
            self.assertEqual(full_n, 20)
            self.assertEqual(got_tr.shape, (12, 4))
            self.assertEqual(got_te.shape, (3, 4))
            self.assertEqual(got_nb.shape, (3, 5))
            np.testing.assert_array_equal(got_tr, train[:12])
            np.testing.assert_array_equal(got_nb, neighbors[:3, :5].astype(np.uint32))

            out_dir = tmp_path / "exported"
            meta = export_binary_dataset(out_dir, got_tr, got_te, got_nb, "mini", "l2")
            self.assertEqual(meta["n"], 12)
            self.assertEqual(meta["q"], 3)
            self.assertEqual(meta["dim"], 4)
            self.assertEqual(meta["k"], 5)

            reloaded_tr = np.fromfile(out_dir / "train.f32", dtype=np.float32).reshape(12, 4)
            reloaded_nb = np.fromfile(out_dir / "neighbors.u32", dtype=np.uint32).reshape(3, 5)
            np.testing.assert_array_equal(reloaded_tr, got_tr)
            np.testing.assert_array_equal(reloaded_nb, got_nb)

            saved_meta = json.loads((out_dir / "meta.json").read_text(encoding="utf-8"))
            self.assertEqual(saved_meta, meta)


if __name__ == "__main__":
    unittest.main()
