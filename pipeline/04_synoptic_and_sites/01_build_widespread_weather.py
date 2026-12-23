#!/usr/bin/env python
"""Stage 4.1: Build ERA5 synoptic and NZRA land weather composites for widespread droughts.

Orchestrates the four weather-composite builders used for Figures 6 and 7 and
Supplementary Figures S16--S19:
  1. NZRA peak-day temperature, rainfall and circulation anomalies
  2. ERA5 0.25-deg MSLP and 850-hPa wind anomalies integrated to fixed NZST days
  3. Seasonal (DJF, MAM, JJA, SON) peak-day land and ERA5 composites
  4. Cosine-latitude-weighted North Island and South Island summary CSVs

Typical runtime: ~3 minutes interactively (< 8 GB RAM).
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
STEPS: list[tuple[str, ...]] = [
    ("scripts/widespread_temperature.py", "temperature"),
    ("scripts/widespread_temperature.py", "rainfall"),
    ("scripts/widespread_circulation.py",),
    ("scripts/widespread_era5.py",),
    ("scripts/seasonal_peaks.py", "land"),
    ("scripts/seasonal_peaks.py", "era5"),
    ("scripts/island_weather_summary.py",),
    ("scripts/island_weather_summary.py", "--seasonal"),
]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="Print commands without executing")
    args = parser.parse_args()

    for rel, *extra_args in STEPS:
        script_path = REPO_ROOT / rel
        if not script_path.exists():
            raise FileNotFoundError(f"Expected weather builder script not found: {script_path}")
        cmd = [sys.executable, str(script_path), *extra_args]
        print("+", " ".join(cmd), flush=True)
        if not args.dry_run:
            subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
