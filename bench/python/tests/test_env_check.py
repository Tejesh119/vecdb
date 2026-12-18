"""Unit tests for power-status parsing and throttling detection logic."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from env_check import detect_throttling, parse_windows_power_status  # noqa: E402


class TestEnvCheck(unittest.TestCase):
    def test_power_status_parsing(self) -> None:
        on_ac, hi, _ = parse_windows_power_status(
            2, "Power Scheme GUID: 8c5e7fda-e8bf-4a96-9a85-a6e23a8c635c  (High performance)"
        )
        self.assertTrue(on_ac)
        self.assertTrue(hi)

        on_ac_b, hi_b, _ = parse_windows_power_status(
            1, "Power Scheme GUID: 381b4222-f694-41f0-9685-ff5bb260df2e  (Balanced)"
        )
        self.assertFalse(on_ac_b)
        self.assertFalse(hi_b)

        # No battery (desktop) counts as AC power.
        on_ac_d, hi_d, _ = parse_windows_power_status(
            None, "Power Scheme GUID: xxx (Ultimate Performance)"
        )
        self.assertTrue(on_ac_d)
        self.assertTrue(hi_d)

    def test_throttling_detector(self) -> None:
        self.assertFalse(detect_throttling([]))
        self.assertFalse(detect_throttling([115.0, 118.0, 116.0]))
        self.assertTrue(detect_throttling([70.0, 72.0, 71.0]))
        # Large clock drop (>30% from peak) signals thermal throttling.
        self.assertTrue(detect_throttling([130.0, 125.0, 80.0]))
        # High temperature overrides normal perf %.
        self.assertTrue(detect_throttling([120.0, 120.0], temp_samples_c=[96.0]))


if __name__ == "__main__":
    unittest.main()
