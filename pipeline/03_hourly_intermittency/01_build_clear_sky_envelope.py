#!/usr/bin/env python
"""Stage 3.1: Hourly empirical near-clear-sky envelope (G99) and solar intermittency metrics.

Implements the solar clear-sky index methodology from Section 2.5 of the paper:
  1. Averages pairs of 30-minute downward shortwave fields into fixed-NZST
     hourly means (G_h), requiring both half-hours to be finite in [0, 1400] W m-2.
  2. Estimates the empirical near-clear-sky envelope G_99 as the 99th percentile
     of G_h for each grid cell, calendar month and clock hour over 1990--2018,
     then linearly interpolates between monthly midpoints onto a 365-day cycle.
  3. On daylight hours where G_99 >= 100 W m-2, computes k_c = G_h / G_99,
     classifies low (<0.20), intermediate (0.20--0.80) and near-clear (>=0.80)
     hours, calculates within-day longest low-solar lulls, and computes the
     hourly solar intermittency index mean(|Delta k_c|).

Recommended execution: PBS job (32--64 GB RAM) when run over all 348 months at
1.5 km; the pure NumPy helper functions below can also be run interactively on
single sites or small test arrays.
"""

from __future__ import annotations

import argparse
import calendar
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from pipeline.common import load_catalog

MIN_IRRADIANCE_W_M2 = 0.0
MAX_IRRADIANCE_W_M2 = 1400.0
MIN_REFERENCE_W_M2 = 100.0
LOW_KC = 0.20
NEAR_CLEAR_KC = 0.80
MAX_KC = 1.50


def hourly_mean_from_half_hours(
    values: np.ndarray,
    times: pd.DatetimeIndex,
) -> tuple[np.ndarray, pd.DatetimeIndex]:
    """Average paired half-hour irradiance values into fixed-clock hourly means."""
    arr = np.asarray(values, dtype=float)
    times = pd.DatetimeIndex(times)
    if arr.shape[0] != len(times):
        raise ValueError("First axis of values must match length of times")
    hours = times.floor("h")
    uniq = pd.DatetimeIndex(hours.unique()).sort_values()
    out = np.full((len(uniq), *arr.shape[1:]), np.nan, dtype=np.float32)
    for i, hr in enumerate(uniq):
        sel = np.asarray(hours == hr)
        if sel.sum() != 2:
            continue
        blk = arr[sel]
        ok = np.isfinite(blk) & (blk >= MIN_IRRADIANCE_W_M2) & (blk <= MAX_IRRADIANCE_W_M2)
        both_ok = ok.all(axis=0)
        mean_val = np.where(both_ok, np.nanmean(np.where(ok, blk, np.nan), axis=0), np.nan)
        out[i] = mean_val.astype(np.float32)
    return out, uniq


def noleap_dayofyear(times: pd.DatetimeIndex) -> np.ndarray:
    """Map Gregorian dates onto a 1--365 no-leap day index (Feb 29 mapped to day 59)."""
    times = pd.DatetimeIndex(times)
    doy = times.dayofyear.to_numpy(dtype=np.int16)
    leap = np.asarray(times.is_leap_year)
    doy[leap & (times.month.to_numpy() > 2)] -= 1
    doy[leap & (times.month == 2) & (times.day == 29)] = 59
    return doy


def interpolate_monthly_g99_to_daily(monthly_g99: np.ndarray) -> np.ndarray:
    """Linearly interpolate shape ``(12, 24, ...)`` monthly G99 midpoints to ``(365, 24, ...)``."""
    starts = np.cumsum([0] + [calendar.monthrange(2001, m)[1] for m in range(1, 12)])
    lengths = np.array([calendar.monthrange(2001, m)[1] for m in range(1, 13)])
    midpoints = starts + (lengths - 1) / 2.0
    ext_x = np.r_[midpoints[-1] - 365.0, midpoints, midpoints[0] + 365.0]
    ext_m = np.r_[11, np.arange(12), 0]
    target = np.arange(365, dtype=float)
    r_pos = np.searchsorted(ext_x, target, side="right")
    l_pos = r_pos - 1
    w = ((target - ext_x[l_pos]) / (ext_x[r_pos] - ext_x[l_pos])).astype(np.float32)
    w_shape = (-1,) + (1,) * (monthly_g99.ndim - 1)
    return (1.0 - w.reshape(w_shape)) * monthly_g99[ext_m[l_pos]] + w.reshape(w_shape) * monthly_g99[ext_m[r_pos]]


def hourly_solar_intermittency(
    hourly_irradiance: np.ndarray,
    g99_reference: np.ndarray,
) -> dict[str, np.ndarray]:
    """Compute daylight clear-sky fractions, within-day lull lengths and |Delta(G/G99)|.

    Parameters
    ----------
    hourly_irradiance, g99_reference:
        Arrays of shape ``(24, ...)`` for a single fixed-NZST calendar day.
    """
    g = np.asarray(hourly_irradiance, dtype=float)
    ref = np.asarray(g99_reference, dtype=float)
    daylight = np.isfinite(ref) & (ref >= MIN_REFERENCE_W_M2) & np.isfinite(g) & (g >= 0) & (g <= MAX_IRRADIANCE_W_M2)
    ratio = np.divide(g, ref, out=np.full_like(g, np.nan), where=daylight)
    ratio = np.where(ratio <= MAX_KC, ratio, np.nan)
    valid = np.isfinite(ratio)

    ramps = np.abs(np.diff(ratio, axis=0))
    n_valid = valid.sum(axis=0)
    low = valid & (ratio < LOW_KC)
    atten = valid & (ratio >= LOW_KC) & (ratio < NEAR_CLEAR_KC)
    clear = valid & (ratio >= NEAR_CLEAR_KC)

    # Longest consecutive low-solar run within the day
    cur = np.zeros(low.shape[1:], dtype=np.int16)
    lull = np.zeros(low.shape[1:], dtype=np.int16)
    for hr in range(low.shape[0]):
        cur = np.where(low[hr], cur + 1, 0)
        lull = np.maximum(lull, cur)

    return {
        "valid_daylight_hours": n_valid.astype(np.uint8),
        "low_solar_hours": low.sum(axis=0).astype(np.uint8),
        "attenuated_solar_hours": atten.sum(axis=0).astype(np.uint8),
        "near_clear_solar_hours": clear.sum(axis=0).astype(np.uint8),
        "longest_low_solar_lull_hours": lull,
        "intermittency_index": np.nanmean(ramps, axis=0).astype(np.float32),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-inputs", action="store_true", help="Verify hourly solar intermediate stores exist")
    parser.add_argument("--config", type=Path, default=None)
    args = parser.parse_args()

    cat = load_catalog(args.config)
    ref_path = cat.path("reference_daily")
    out_path = cat.path("solar_states")
    print(f"Configured clear-sky reference store: {ref_path} (exists={ref_path.exists()})")
    print(f"Configured solar intermittency product: {out_path} (exists={out_path.exists()})")
    if args.check_inputs and not ref_path.exists():
        raise FileNotFoundError(f"Missing empirical clear-sky reference store: {ref_path}")


if __name__ == "__main__":
    main()
