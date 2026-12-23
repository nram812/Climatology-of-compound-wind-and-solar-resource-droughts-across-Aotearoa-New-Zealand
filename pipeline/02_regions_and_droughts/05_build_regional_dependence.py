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
WIND_SOLAR_SEED = 20260814
COMPOUND_SEED = 20260827
DEFAULT_BLOCK_YEARS = 5
DEFAULT_N_BOOTSTRAP = 200


def _quantile_pair(samples: list[float]) -> tuple[float, float]:
    """Return 2.5% and 97.5% quantiles, or (nan, nan) for an empty bootstrap sample."""
    if not samples:
        return (float("nan"), float("nan"))
    return (float(np.quantile(samples, 0.025)), float(np.quantile(samples, 0.975)))


def _year_block_starts(years: np.ndarray, block_years: int) -> tuple[np.ndarray, int]:
    """Return valid starting years for moving-block resampling and effective block length."""
    eff_block = min(block_years, len(years))
    max_start_idx = len(years) - eff_block
    return years[: max_start_idx + 1], eff_block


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


def block_bootstrap_resource_pairs(
    dates: pd.DatetimeIndex,
    anomaly: np.ndarray,
    flags: np.ndarray,
    valid: np.ndarray,
    resource: str,
    *,
    block_years: int = DEFAULT_BLOCK_YEARS,
    n_bootstrap: int = DEFAULT_N_BOOTSTRAP,
    seed: int | None = None,
) -> pd.DataFrame:
    """Estimate 95% intervals for pairwise correlation and Jaccard using 5-year block resampling."""
    years = np.unique(dates.year)
    yr_idx = {int(y): np.flatnonzero(dates.year == y) for y in years}
    starts, eff_block = _year_block_starts(years, block_years)
    eff_seed = (WIND_SOLAR_SEED + (0 if resource == "wind" else 1000)) if seed is None else seed
    rng = np.random.default_rng(eff_seed)
    nreg = flags.shape[1]
    samples: dict[tuple[int, int], dict[str, list[float]]] = {
        (i, j): {"correlation": [], "jaccard": []}
        for i in range(nreg)
        for j in range(i + 1, nreg)
    }
    year_list = list(years)
    for _ in range(n_bootstrap):
        drawn: list[int] = []
        while len(drawn) < len(year_list):
            s = int(rng.choice(starts))
            s_pos = int(np.searchsorted(years, s))
            drawn.extend(int(y) for y in years[s_pos : s_pos + eff_block])
        idx = np.concatenate([yr_idx[y] for y in drawn[: len(year_list)]])
        for (i, j), storage in samples.items():
            common_a = np.isfinite(anomaly[idx, i]) & np.isfinite(anomaly[idx, j])
            if common_a.sum() >= 30:
                xi = anomaly[idx, i][common_a]
                xj = anomaly[idx, j][common_a]
                if np.std(xi) > 0 and np.std(xj) > 0:
                    r = float(np.corrcoef(xi, xj)[0, 1])
                    if np.isfinite(r):
                        storage["correlation"].append(r)
            common = valid[idx, i] & valid[idx, j]
            union = (flags[idx, i] | flags[idx, j]) & common
            shared = flags[idx, i] & flags[idx, j] & common
            if union.any():
                storage["jaccard"].append(float(shared.sum() / union.sum()))

    rows = []
    for (i, j), storage in samples.items():
        corr_lo, corr_hi = _quantile_pair(storage["correlation"])
        jacc_lo, jacc_hi = _quantile_pair(storage["jaccard"])
        rows.append(
            {
                "resource": resource,
                "region_left": i + 1,
                "region_right": j + 1,
                "correlation_ci_low": corr_lo,
                "correlation_ci_high": corr_hi,
                "correlation_n_bootstrap": len(storage["correlation"]),
                "drought_jaccard_ci_low": jacc_lo,
                "drought_jaccard_ci_high": jacc_hi,
                "drought_jaccard_n_bootstrap": len(storage["jaccard"]),
                "bootstrap_seed": int(eff_seed),
            }
        )
    return pd.DataFrame(rows)


def block_bootstrap_jaccard(
    dates: pd.DatetimeIndex,
    flags: np.ndarray,
    valid: np.ndarray,
    *,
    block_years: int = DEFAULT_BLOCK_YEARS,
    n_bootstrap: int = DEFAULT_N_BOOTSTRAP,
    seed: int = COMPOUND_SEED,
) -> pd.DataFrame:
    """Estimate 95% intervals for pairwise Jaccard indices using 5-year block resampling."""
    years = np.unique(dates.year)
    yr_idx = {int(y): np.flatnonzero(dates.year == y) for y in years}
    starts, eff_block = _year_block_starts(years, block_years)
    rng = np.random.default_rng(seed)
    nreg = flags.shape[1]
    samples: dict[tuple[int, int], list[float]] = {(i, j): [] for i in range(nreg) for j in range(i + 1, nreg)}
    year_list = list(years)
    for _ in range(n_bootstrap):
        drawn: list[int] = []
        while len(drawn) < len(year_list):
            s = int(rng.choice(starts))
            s_pos = int(np.searchsorted(years, s))
            drawn.extend(int(y) for y in years[s_pos : s_pos + eff_block])
        idx = np.concatenate([yr_idx[y] for y in drawn[: len(year_list)]])
        for (i, j), buf in samples.items():
            common = valid[idx, i] & valid[idx, j]
            union = (flags[idx, i] | flags[idx, j]) & common
            shared = flags[idx, i] & flags[idx, j] & common
            if union.any():
                buf.append(float(shared.sum() / union.sum()))
    rows = []
    for (i, j), buf in samples.items():
        lo, hi = _quantile_pair(buf)
        rows.append(
            {
                "region_left": i + 1,
                "region_right": j + 1,
                "ci_low": lo,
                "ci_high": hi,
                "n_bootstrap": len(buf),
                "bootstrap_seed": int(seed),
            }
        )
    return pd.DataFrame(rows)


def build_regional_dependence(
    daily: xr.Dataset,
    *,
    block_years: int = DEFAULT_BLOCK_YEARS,
    n_bootstrap: int = DEFAULT_N_BOOTSTRAP,
) -> tuple[xr.Dataset, pd.DataFrame, xr.Dataset, pd.DataFrame]:
    """Build dependence matrices and 66-row ranked pair tables for wind, solar and compound."""
    dates = pd.DatetimeIndex(daily.time.values)
    season_arr = np.array([MONTH_TO_SEASON[m] for m in dates.month])
    nreg = daily.sizes["region"]

    corrs = np.full((2, len(SEASONS), nreg, nreg), np.nan, dtype=np.float32)
    jacc = np.full((2, len(SEASONS), nreg, nreg), np.nan, dtype=np.float32)
    anomalies: dict[str, np.ndarray] = {}

    for r_i, (res, var) in enumerate((("wind", "wind_speed_100m"), ("solar", "surface_downward_shortwave"))):
        vals = daily[var].values.astype(float).copy()
        for m in range(1, 13):
            sel = dates.month == m
            if sel.any():
                vals[sel] -= np.nanmean(vals[sel], axis=0)
        x = np.arange(len(dates), dtype=float)
        for c in range(nreg):
            ok = np.isfinite(vals[:, c])
            if ok.sum() >= 2:
                slope, ic = np.polyfit(x[ok], vals[ok, c], 1)
                vals[ok, c] -= slope * x[ok] + ic
        anomalies[res] = vals
        df_v = pd.DataFrame(vals)
        for s_i, sname in enumerate(SEASONS):
            sel = np.ones(len(dates), bool) if sname == "ANN" else (season_arr == sname)
            corrs[r_i, s_i] = df_v.iloc[sel].corr().to_numpy(dtype=np.float32)

    pair_point_rows: list[dict] = []
    pair_ci_frames: list[pd.DataFrame] = []
    for r_i, res in enumerate(("wind", "solar")):
        arr = daily.drought_flag.sel(threshold_family="annual_p25", resource=res).values
        valid = np.isfinite(arr)
        flags = arr == 1
        for s_i, sname in enumerate(SEASONS):
            sel = np.ones(len(dates), bool) if sname == "ANN" else (season_arr == sname)
            jacc[r_i, s_i] = jaccard_matrix(flags[sel], valid[sel])
        for left in range(nreg):
            for right in range(left + 1, nreg):
                pair_point_rows.append(
                    {
                        "resource": res,
                        "region_left": left + 1,
                        "region_right": right + 1,
                        "correlation": float(corrs[r_i, 0, left, right]),
                        "drought_jaccard": float(jacc[r_i, 0, left, right]),
                    }
                )
        pair_ci_frames.append(
            block_bootstrap_resource_pairs(
                dates,
                anomalies[res],
                flags,
                valid,
                res,
                block_years=block_years,
                n_bootstrap=n_bootstrap,
            )
        )

    dep_ds = xr.Dataset(
        {
            "correlation": (("resource", "season", "region", "region_2"), corrs),
            "drought_jaccard": (("resource", "season", "region", "region_2"), jacc),
        },
        coords={
            "resource": ["wind", "solar"],
            "season": list(SEASONS),
            "region": daily.region.values,
            "region_2": daily.region.values,
            "region_name": ("region", daily.region_name.values),
        },
        attrs={
            "period": f"{STUDY_START} to {STUDY_END}",
            "correlation_preprocessing": "daily calendar-month anomaly then linear detrending",
            "drought_overlap": "Jaccard overlap of annual pooled-P25 physical drought days",
            "bootstrap_block_years": int(block_years),
            "bootstrap_n": int(n_bootstrap),
            "bootstrap_seed_wind": int(WIND_SOLAR_SEED),
            "bootstrap_seed_solar": int(WIND_SOLAR_SEED + 1000),
        },
    )

    pairs_df = pd.DataFrame(pair_point_rows).merge(
        pd.concat(pair_ci_frames, ignore_index=True),
        on=["resource", "region_left", "region_right"],
        how="left",
    )

    # Compound Jaccard matrix + 66-row pair table with point estimate and bootstrap CI
    comp_arr = daily.drought_flag.sel(threshold_family="annual_p25", resource="compound").values
    comp_valid = np.isfinite(comp_arr)
    comp_flags = comp_arr == 1
    comp_jacc = np.full((len(SEASONS), nreg, nreg), np.nan, dtype=np.float32)
    for s_i, sname in enumerate(SEASONS):
        sel = np.ones(len(dates), bool) if sname == "ANN" else (season_arr == sname)
        comp_jacc[s_i] = jaccard_matrix(comp_flags[sel], comp_valid[sel])

    comp_ds = xr.Dataset(
        {"compound_drought_jaccard": (("season", "region", "region_2"), comp_jacc)},
        coords={
            "season": list(SEASONS),
            "region": daily.region.values,
            "region_2": daily.region.values,
            "region_name": ("region", daily.region_name.values),
        },
        attrs={
            "period": f"{STUDY_START} to {STUDY_END}",
            "bootstrap_block_years": int(block_years),
            "bootstrap_n": int(n_bootstrap),
            "bootstrap_seed": int(COMPOUND_SEED),
        },
    )

    comp_point_rows = [
        {
            "region_left": left + 1,
            "region_right": right + 1,
            "compound_drought_jaccard": float(comp_jacc[0, left, right]),
        }
        for left in range(nreg)
        for right in range(left + 1, nreg)
    ]
    comp_ci_df = block_bootstrap_jaccard(
        dates,
        comp_flags,
        comp_valid,
        block_years=block_years,
        n_bootstrap=n_bootstrap,
        seed=COMPOUND_SEED,
    )
    comp_pairs_df = pd.DataFrame(comp_point_rows).merge(
        comp_ci_df,
        on=["region_left", "region_right"],
        how="left",
    )
    return dep_ds, pairs_df, comp_ds, comp_pairs_df


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=None)
    args = parser.parse_args()

    cat = load_catalog(args.config)
    daily = cat.open("daily")
    dep_ds, pairs_df, comp_ds, comp_pairs_df = build_regional_dependence(daily)

    write_netcdf_atomically(dep_ds, cat.path("dependence"))
    pairs_path = cat.path("pairs")
    pairs_path.parent.mkdir(parents=True, exist_ok=True)
    pairs_df.to_parquet(pairs_path, index=False)

    write_netcdf_atomically(comp_ds, cat.path("compound"))
    comp_pairs_path = cat.path("compound_pairs")
    comp_pairs_path.parent.mkdir(parents=True, exist_ok=True)
    comp_pairs_df.to_parquet(comp_pairs_path, index=False)
    print(
        f"Saved regional dependence products to {cat.path('dependence')}, {pairs_path}, "
        f"{cat.path('compound')} and {comp_pairs_path}"
    )


if __name__ == "__main__":
    main()
