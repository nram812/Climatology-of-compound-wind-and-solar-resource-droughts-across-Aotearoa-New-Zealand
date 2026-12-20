#!/usr/bin/env python
"""Stage 3.2: Hourly wind-speed variability (|Delta U100|) and operating-range counts.

Computes:
  1. Mean absolute hour-to-hour change in 100-m wind speed on complete 24-hour
     fixed-NZST days (never bridging midnight or missing hours).
  2. Monthly and annual operating-range hour counts (wind 12--25 m s-1 and
     solar G/G99 > 0.80) used in Figures 3 and 4 of the manuscript.

Recommended execution: PBS array job (see ``scripts/hourly_counts.pbs`` and
``pipeline/pbs/02_consolidate_and_hourly.pbs``) for full 29-year 1.5-km runs.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from pipeline.common import load_catalog

MIN_WIND_M_S = 0.0
MAX_WIND_M_S = 100.0


def daily_hourly_wind_variability(
    hourly_speed: np.ndarray,
    times: pd.DatetimeIndex,
) -> dict[str, np.ndarray | pd.DatetimeIndex]:
    """Compute daily mean and P95 absolute hour-to-hour wind speed changes."""
    arr = np.asarray(hourly_speed, dtype=float)
    times = pd.DatetimeIndex(times)
    if arr.shape[0] != len(times):
        raise ValueError("First dimension must match time length")
    if times.has_duplicates or not times.is_monotonic_increasing:
        raise ValueError("Hourly timestamps must be unique and strictly increasing")

    dates = times.floor("D")
    uniq = pd.DatetimeIndex(dates.unique()).sort_values()
    shape = (len(uniq), *arr.shape[1:])
    mean_chg = np.full(shape, np.nan, dtype=np.float32)
    p95_chg = np.full(shape, np.nan, dtype=np.float32)
    complete = np.zeros(shape, dtype=bool)

    clean = np.where(np.isfinite(arr) & (arr >= MIN_WIND_M_S) & (arr <= MAX_WIND_M_S), arr, np.nan)
    for i, day in enumerate(uniq):
        sel = np.asarray(dates == day)
        dt = times[sel]
        if len(dt) != 24 or not np.array_equal(dt.hour.to_numpy(), np.arange(24)):
            continue
        blk = clean[sel]
        ok = np.isfinite(blk).sum(axis=0) == 24
        complete[i] = ok
        diff = np.abs(np.diff(blk, axis=0))
        mean_chg[i] = np.where(ok, np.nanmean(diff, axis=0), np.nan)
        p95_chg[i] = np.where(ok, np.nanquantile(diff, 0.95, axis=0), np.nan)

    return {
        "time": uniq,
        "mean_absolute_hourly_wind_speed_change": mean_chg,
        "p95_absolute_hourly_wind_speed_change": p95_chg,
        "complete_day": complete,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=None)
    args = parser.parse_args()

    cat = load_catalog(args.config)
    for key in ("wind_variability", "wind_states", "hourly_counts"):
        p = cat.path(key)
        print(f"Configured {key:18s}: {p} (exists={p.exists()})")


if __name__ == "__main__":
    main()
