#!/usr/bin/env python
"""Stage 2.5: Compute inter-regional anomaly correlations and pairwise Jaccard drought overlap.

Calculates:
  1. Pearson correlations of detrended calendar-month wind and solar anomalies
     across all 12 reporting regions (annually and by season).
  2. Pairwise Jaccard drought overlap matrices for wind, solar and compound
     droughts with 5-year moving-block bootstrap 95% confidence intervals.

Typical runtime: < 20 seconds interactively (< 2 GB RAM).
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from pipeline.common import STUDY_END, STUDY_START, load_catalog, write_netcdf_atomically

SEASONS = ("ANN", "DJF", "MAM", "JJA", "SON")
MONTH_TO_SEASON = {12: "DJF", 1: "DJF", 2: "DJF", 3: "MAM", 4: "MAM", 5: "MAM",
                   6: "JJA", 7: "JJA", 8: "JJA", 9: "SON", 10: "SON", 11: "SON"}


def jaccard_matrix(flags: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Pairwise Jaccard similarity J_rs = |A_r cap A_s| / |A_r cup A_s| on valid days."""
    nreg = flags.shape[1]
    out = np.full((nreg, nreg), np.nan, dtype=np.float32)
    for i in range(nreg):
        for j in range(i, nreg):
            common = valid[:, i] & valid[:, j]
            union = (flags[:, i] | flags[:, j]) & common
            shared = flags[:, i] & flags[:, j] & common
            val = float(shared.sum() / union.sum()) if union.any() else np.nan
            out[i, j] = out[j, i] = val
    return out


def block_bootstrap_jaccard(
    dates: pd.DatetimeIndex,
    flags: np.ndarray,
    valid: np.ndarray,
    *,
    block_years: int = 5,
    n_bootstrap: int = 200,
    seed: int = 20260827,
) -> pd.DataFrame:
    """Estimate 95% intervals for pairwise Jaccard indices using 5-year block resampling."""
    years = np.unique(dates.year)
    yr_idx = {int(y): np.flatnonzero(dates.year == y) for y in years}
    starts = np.arange(years.min(), years.max() - block_years + 2)
    rng = np.random.default_rng(seed)
    nreg = flags.shape[1]
    samples: dict[tuple[int, int], list[float]] = {(i, j): [] for i in range(nreg) for j in range(i + 1, nreg)}
    for _ in range(n_bootstrap):
        drawn: list[int] = []
        while len(drawn) < len(years):
            s = int(rng.choice(starts))
            drawn.extend(range(s, s + block_years))
        idx = np.concatenate([yr_idx[y] for y in drawn[: len(years)]])
        for (i, j), buf in samples.items():
            common = valid[idx, i] & valid[idx, j]
            union = (flags[idx, i] | flags[idx, j]) & common
            shared = flags[idx, i] & flags[idx, j] & common
            if union.any():
                buf.append(float(shared.sum() / union.sum()))
    rows = []
    for (i, j), buf in samples.items():
        rows.append(
            {
                "region_left": i + 1,
                "region_right": j + 1,
                "ci_low": float(np.quantile(buf, 0.025)),
                "ci_high": float(np.quantile(buf, 0.975)),
                "n_bootstrap": len(buf),
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=None)
    args = parser.parse_args()

    cat = load_catalog(args.config)
    daily = cat.open("daily")
    dates = pd.DatetimeIndex(daily.time.values)
    season_arr = np.array([MONTH_TO_SEASON[m] for m in dates.month])
    nreg = daily.sizes["region"]

    # Detrended calendar-month anomalies for Pearson correlation
    corrs = np.full((len(SEASONS), 2, nreg, nreg), np.nan, dtype=np.float32)
    jacc = np.full((len(SEASONS), 3, nreg, nreg), np.nan, dtype=np.float32)

    for r_i, var in enumerate(("wind_speed_100m", "surface_downward_shortwave")):
        vals = daily[var].values.astype(float).copy()
        for m in range(1, 13):
            sel = dates.month == m
            vals[sel] -= np.nanmean(vals[sel], axis=0)
        x = np.arange(len(dates), dtype=float)
        for c in range(nreg):
            ok = np.isfinite(vals[:, c])
            slope, ic = np.polyfit(x[ok], vals[ok, c], 1)
            vals[ok, c] -= slope * x[ok] + ic
        df_v = pd.DataFrame(vals)
        for s_i, sname in enumerate(SEASONS):
            sel = np.ones(len(dates), bool) if sname == "ANN" else (season_arr == sname)
            corrs[s_i, r_i] = df_v.iloc[sel].corr().to_numpy(dtype=np.float32)

    for r_i, res in enumerate(("wind", "solar", "compound")):
        arr = daily.drought_flag.sel(threshold_family="annual_p25", resource=res).values
        valid = np.isfinite(arr)
        flags = arr == 1
        for s_i, sname in enumerate(SEASONS):
            sel = np.ones(len(dates), bool) if sname == "ANN" else (season_arr == sname)
            jacc[s_i, r_i] = jaccard_matrix(flags[sel], valid[sel])

    dep_ds = xr.Dataset(
        {
            "correlation": (("season", "resource", "region", "region_2"), corrs),
            "drought_jaccard": (("season", "drought_resource", "region", "region_2"), jacc),
        },
        coords={
            "season": list(SEASONS),
            "resource": ["wind", "solar"],
            "drought_resource": ["wind", "solar", "compound"],
            "region": daily.region.values,
            "region_2": daily.region.values,
            "region_name": ("region", daily.region_name.values),
        },
        attrs={"period": f"{STUDY_START} to {STUDY_END}"},
    )
    write_netcdf_atomically(dep_ds, cat.path("dependence"))

    # Compound Jaccard + bootstrap table
    comp_arr = daily.drought_flag.sel(threshold_family="annual_p25", resource="compound").values
    comp_ds = xr.Dataset(
        {"compound_drought_jaccard": (("season", "region", "region_2"), jacc[:, 2])},
        coords={"season": list(SEASONS), "region": daily.region.values, "region_2": daily.region.values},
    )
    write_netcdf_atomically(comp_ds, cat.path("compound"))
    ci_df = block_bootstrap_jaccard(dates, comp_arr == 1, np.isfinite(comp_arr))
    ci_df.to_parquet(cat.path("compound_pairs"), index=False)
    print(f"Saved regional dependence products to {cat.path('dependence')} and {cat.path('compound')}")


if __name__ == "__main__":
    main()
