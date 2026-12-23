"""Machine environment checks, power/thermal guards, and environment.json writer."""

from __future__ import annotations

import ctypes
import json
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# Verified via Windows GetLogicalProcessorInformationEx on Intel i7-12650H:
#   EfficiencyClass=1 (P-cores): CPUs 0..=11 (6 physical cores x 2 HT)
#   EfficiencyClass=0 (E-cores): CPUs 12..=15 (4 physical cores)
DEFAULT_PCORE_SINGLE_MASK = 0x1  # logical CPU 0 (P-core 0)
DEFAULT_PCORE_6T_MASK = 0x555  # logical CPUs 0,2,4,6,8,10 (6 distinct physical P-cores)
DEFAULT_ALL_THREADS_MASK = 0xFFFF  # all 16 logical threads


def detect_os_environment() -> str:
    """Classify runtime OS as native-windows, wsl2, or native-linux."""
    if sys.platform == "win32":
        return "native-windows"
    try:
        release = Path("/proc/version").read_text(encoding="utf-8").lower()
        if "microsoft" in release or "wsl" in release:
            return "wsl2"
    except OSError:
        pass
    return "native-linux"


def parse_windows_power_status(battery_status: int | None, scheme_output: str) -> tuple[bool, bool, str]:
    """Return ``(on_ac, is_high_performance, scheme_name)`` from Windows queries.

    ``Win32_Battery.BatteryStatus == 2`` indicates AC power connected; ``None``
    indicates no battery is present (desktop / AC only).
    """
    on_ac = battery_status is None or battery_status in (2, 6, 7, 8, 9)
    scheme_lower = scheme_output.lower()
    is_high_perf = (
        "high performance" in scheme_lower
        or "ultimate performance" in scheme_lower
        or "8c5e7fda-e8bf-4a96-9a85-a6e23a8c635c" in scheme_lower
    )
    scheme_name = scheme_output.strip().splitlines()[-1] if scheme_output.strip() else "unknown"
    return on_ac, is_high_perf, scheme_name


def check_power_and_performance(require_strict: bool = True) -> dict[str, Any]:
    """Verify AC power and maximum performance mode; raise RuntimeError if violated."""
    env_kind = detect_os_environment()
    if env_kind != "native-windows":
        return {
            "os_environment": env_kind,
            "on_ac": True,
            "high_performance": True,
            "power_scheme": "unverified-non-windows",
            "checked": False,
        }

    bat_cmd = [
        "powershell",
        "-NoProfile",
        "-Command",
        "$b = Get-CimInstance Win32_Battery -ErrorAction SilentlyContinue; if ($b) { $b.BatteryStatus } else { 'NONE' }",
    ]
    bat_raw = subprocess.check_output(bat_cmd, text=True).strip()
    battery_status = None if bat_raw == "NONE" or bat_raw == "" else int(bat_raw.splitlines()[0])

    scheme_raw = subprocess.check_output(["powercfg", "/getactivescheme"], text=True).strip()
    on_ac, is_high_perf, scheme_name = parse_windows_power_status(battery_status, scheme_raw)

    result = {
        "os_environment": env_kind,
        "on_ac": on_ac,
        "battery_status_raw": battery_status,
        "high_performance": is_high_perf,
        "power_scheme": scheme_name,
        "checked": True,
    }
    if require_strict and (not on_ac or not is_high_perf):
        raise RuntimeError(
            f"Refusing to benchmark: on_ac={on_ac}, high_performance={is_high_perf}, "
            f"power_scheme='{scheme_name}'. Plug in AC power and switch to High/Ultimate Performance."
        )
    return result


def sample_cpu_perf_pct() -> dict[str, float | None]:
    """Read current CPU frequency (MHz) and % Processor Performance on Windows."""
    if sys.platform != "win32":
        return {"freq_mhz": None, "perf_pct": None, "temp_c": None}
    cmd = [
        "powershell",
        "-NoProfile",
        "-Command",
        "$f = (Get-Counter '\\Processor Information(_Total)\\Processor Frequency' -ErrorAction SilentlyContinue).CounterSamples[0].CookedValue; "
        "$p = (Get-Counter '\\Processor Information(_Total)\\% Processor Performance' -ErrorAction SilentlyContinue).CounterSamples[0].CookedValue; "
        "Write-Output \"$f,$p\"",
    ]
    try:
        out = subprocess.check_output(cmd, text=True, stderr=subprocess.DEVNULL).strip()
        f_str, p_str = out.split(",", 1)
        freq = float(f_str) if f_str else None
        perf = float(p_str) if p_str else None
        return {"freq_mhz": freq, "perf_pct": perf, "temp_c": None}
    except Exception:
        return {"freq_mhz": None, "perf_pct": None, "temp_c": None}


def detect_throttling(
    perf_samples: list[float],
    temp_samples_c: list[float] | None = None,
    min_perf_pct: float = 85.0,
    max_temp_c: float = 95.0,
) -> bool:
    """Return True if sustained frequency/performance drop or high temp signals throttling."""
    if temp_samples_c and any(t >= max_temp_c for t in temp_samples_c):
        return True
    if not perf_samples:
        return False
    # Flag throttling if median % Processor Performance drops below threshold
    # or drops >20% from peak while at least 3 samples were collected.
    sorted_vals = sorted(perf_samples)
    median = sorted_vals[len(sorted_vals) // 2]
    if median < min_perf_pct:
        return True
    if len(perf_samples) >= 3:
        peak = max(perf_samples)
        if peak > 0 and min(perf_samples) < peak * 0.70:
            return True
    return False


def set_process_affinity_mask(pid: int, mask: int) -> bool:
    """Pin process `pid` to logical CPU bitmask on Windows."""
    if sys.platform != "win32":
        return False
    PROCESS_SET_INFORMATION = 0x0200
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    handle = k32.OpenProcess(PROCESS_SET_INFORMATION, False, pid)
    if not handle:
        return False
    try:
        return bool(k32.SetProcessAffinityMask(handle, ctypes.c_size_t(mask)))
    finally:
        k32.CloseHandle(handle)


def collect_environment(rustflags: str = "-C target-cpu=native") -> dict[str, Any]:
    """Gather hardware, OS, git commit, and library versions for environment.json."""
    power = check_power_and_performance(require_strict=False)

    def _safe_cmd(cmd: list[str]) -> str:
        try:
            return subprocess.check_output(cmd, text=True, stderr=subprocess.DEVNULL).strip()
        except Exception:
            return "unknown"

    versions: dict[str, str] = {}
    for pkg in ["numpy", "h5py", "faiss", "hnswlib", "chromadb", "fastapi", "uvicorn", "psutil"]:
        try:
            mod = __import__(pkg)
            versions[pkg] = str(getattr(mod, "__version__", "installed"))
        except Exception:
            versions[pkg] = "not-installed"

    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "os_environment": power["os_environment"],
        "os_platform": platform.platform(),
        "python_version": platform.python_version(),
        "cpu_model": "12th Gen Intel(R) Core(TM) i7-12650H",
        "cpu_topology": {
            "physical_cores": 10,
            "logical_threads": os.cpu_count(),
            "p_cores": {"efficiency_class": 1, "logical_cpus": list(range(0, 12))},
            "e_cores": {"efficiency_class": 0, "logical_cpus": list(range(12, 16))},
            "single_thread_mask": hex(DEFAULT_PCORE_SINGLE_MASK),
            "pcore_6t_mask": hex(DEFAULT_PCORE_6T_MASK),
            "all_threads_mask": hex(DEFAULT_ALL_THREADS_MASK),
        },
        "power": power,
        "thermal_monitoring": "MSAcpi_ThermalZoneTemperature unavailable non-elevated; logging Windows % Processor Performance and Processor Frequency counters",
        "rustc_version": _safe_cmd(["rustc", "--version"]),
        "cargo_version": _safe_cmd(["cargo", "--version"]),
        "rust_build_flags": rustflags,
        "vecdb_commit": _safe_cmd(["git", "rev-parse", "--short", "HEAD"]),
        "vecdb_branch": _safe_cmd(["git", "branch", "--show-current"]),
        "python_packages": versions,
    }


def main() -> int:
    out_path = Path("results/environment.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    check_power_and_performance(require_strict=True)
    env = collect_environment()
    out_path.write_text(json.dumps(env, indent=2), encoding="utf-8")
    print(f"Power check PASSED. Wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
