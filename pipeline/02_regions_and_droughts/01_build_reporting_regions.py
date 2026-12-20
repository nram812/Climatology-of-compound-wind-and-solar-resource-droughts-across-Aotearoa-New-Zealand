#!/usr/bin/env python
"""Stage 2.1: Partition NZRA land cells into 12 reporting regions and identify daily droughts.

Assigns every onshore cell to the nearest of 12 north-to-south regional seeds
(accounting for longitude convergence by latitude), calculates cosine-latitude-
weighted regional daily means of 100-m wind speed, 24-hour downward shortwave
radiation and rainfall over 1990--2018, pools all regional daily means to find
the national 25th-percentile thresholds (T_W and T_S), and writes:
  - ``nzra_reporting_regions.nc``
  - ``nzra_reporting_region_summary.csv``
  - ``nzra_physical_first_region_daily.nc``

Typical runtime: ~3 minutes interactively (< 8 GB RAM).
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

# Twelve north-to-south reporting regions (region_number, name, seed_lat, seed_lon)
REGIONS: tuple[tuple[int, str, float, float], ...] = (
    (1, "Northland", -35.55, 173.80),
    (2, "Auckland", -36.75, 174.70),
    (3, "Waikato", -37.75, 175.20),
    (4, "Bay of Plenty--Central Plateau", -38.35, 176.20),
    (5, "Gisborne--Hawke's Bay", -39.25, 177.05),
    (6, "Taranaki--Manawatū--Whanganui", -39.45, 174.55),
    (7, "Wellington--Wairarapa", -41.05, 175.10),
    (8, "Nelson--Tasman--Marlborough", -41.35, 173.45),
    (9, "West-central South Island", -42.80, 171.55),
    (10, "Canterbury", -43.65, 172.25),
    (11, "Otago", -45.20, 170.25),
    (12, "Southland--Fiordland", -46.10, 168.55),
)


def assign_regions(latitude: np.ndarray, longitude: np.ndarray) -> np.ndarray:
    """Assign each land cell to its nearest reporting-region seed (0-indexed)."""
    seeds_lat = np.array([row[2] for row in REGIONS], dtype=float)
    seeds_lon = np.array([row[3] for row in REGIONS], dtype=float)
    mean_lat = np.deg2rad((latitude[:, None] + seeds_lat[None, :]) / 2.0)
    dy = latitude[:, None] - seeds_lat[None, :]
    dx = (longitude[:, None] - seeds_lon[None, :]) * np.cos(mean_lat)
    return np.argmin(dx * dx + dy * dy, axis=1).astype(np.int16)


def pooled_p25_thresholds(wind_regional: np.ndarray, solar_regional: np.ndarray) -> tuple[float, float]:
    """Compute national fixed 25th-percentile thresholds pooled across all regions and days."""
    tw = float(np.nanquantile(wind_regional, 0.25))
    ts = float(np.nanquantile(solar_regional, 0.25))
    return tw, ts


def detrended_monthly_anomalies(values: np.ndarray, dates: pd.DatetimeIndex) -> np.ndarray:
    """Subtract 1990--2018 calendar-month means and remove a linear trend per region."""
    out = values.astype(float).copy()
    for month in range(1, 13):
        sel = dates.month == month
        out[sel] -= np.nanmean(out[sel], axis=0)
    x = np.arange(len(dates), dtype=float)
    for col in range(out.shape[1]):
        valid = np.isfinite(out[:, col])
        if valid.sum() < 365:
            out[:, col] = np.nan
            continue
        slope, intercept = np.polyfit(x[valid], out[valid, col], 1)
        out[valid, col] -= slope * x[valid] + intercept
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--block-cells", type=int, default=4096)
    parser.add_argument("--config", type=Path, default=None)
    args = parser.parse_args()

    cat = load_catalog(args.config)
    core = cat.open("core", chunks=None).sel(time=slice(STUDY_START, STUDY_END))
    lat = core.latitude.values.astype(float)
    lon = core.longitude.values.astype(float)
    labels = assign_regions(lat, lon)
    weights = np.cos(np.deg2rad(lat)).astype(np.float64)
    ntime, ncell, nreg = core.sizes["time"], core.sizes["cell"], len(REGIONS)

    # Accumulate cosine-latitude-weighted regional daily averages in bounded memory blocks
    variables = ("wind_speed_100m", "surface_downward_shortwave", "rainfall")
    sums = {v: np.zeros((ntime, nreg), dtype=np.float64) for v in variables}
    denoms = {v: np.zeros((ntime, nreg), dtype=np.float64) for v in variables}
    for start in range(0, ncell, args.block_cells):
        stop = min(start + args.block_cells, ncell)
        onehot = np.eye(nreg, dtype=np.float64)[labels[start:stop]]
        w_mem = weights[start:stop, None] * onehot
        for v in variables:
            arr = core[v].isel(cell=slice(start, stop)).values.astype(float)
            fin = np.isfinite(arr)
            sums[v] += np.where(fin, arr, 0.0) @ w_mem
            denoms[v] += fin.astype(np.float64) @ w_mem

    regional = {
        v: np.divide(sums[v], denoms[v], out=np.full_like(sums[v], np.nan), where=denoms[v] > 0)
        for v in variables
    }
    tw, ts = pooled_p25_thresholds(regional["wind_speed_100m"], regional["surface_downward_shortwave"])

    w_val = np.isfinite(regional["wind_speed_100m"])
    s_val = np.isfinite(regional["surface_downward_shortwave"])
    c_val = w_val & s_val
    w_flg = w_val & (regional["wind_speed_100m"] < tw)
    s_flg = s_val & (regional["surface_downward_shortwave"] < ts)
    c_flg = w_flg & s_flg & c_val

    reg_ids = np.array([f"R{r[0]:02d}" for r in REGIONS], dtype=object)
    reg_names = np.array([r[1] for r in REGIONS], dtype=object)

    # 1. Gridded region mask
    regions_ds = xr.Dataset(
        {"reporting_region": ("cell", labels)},
        coords={
            "cell": core.cell.values,
            "latitude": ("cell", core.latitude.values.astype("float32")),
            "longitude": ("cell", core.longitude.values.astype("float32")),
            "x_index": ("cell", core.x_index.values.astype("int16")),
            "y_index": ("cell", core.y_index.values.astype("int16")),
            "region": reg_ids,
            "region_name": ("region", reg_names),
        },
    )
    write_netcdf_atomically(regions_ds, cat.path("regions"))

    # 2. Region summary CSV
    summary_rows = []
    for i, (num, name, slat, slon) in enumerate(REGIONS):
        sel = labels == i
        summary_rows.append(
            {
                "region_number": num,
                "region_id": f"R{num:02d}",
                "region_name": name,
                "seed_latitude": slat,
                "seed_longitude": slon,
                "centroid_latitude": float(np.average(lat[sel], weights=weights[sel])),
                "centroid_longitude": float(np.average(lon[sel], weights=weights[sel])),
                "cell_count": int(sel.sum()),
            }
        )
    summary_path = cat.path("region_names")
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(summary_rows).to_csv(summary_path, index=False)

    # 3. Daily regional resource and drought flags
    flags = np.stack(
        [
            np.where(w_val, w_flg.astype(np.float32), np.nan),
            np.where(s_val, s_flg.astype(np.float32), np.nan),
            np.where(c_val, c_flg.astype(np.float32), np.nan),
        ],
        axis=0,
    )
    daily_ds = xr.Dataset(
        {
            "wind_speed_100m": (("time", "region"), regional["wind_speed_100m"].astype("float32")),
            "surface_downward_shortwave": (("time", "region"), regional["surface_downward_shortwave"].astype("float32")),
            "rainfall": (("time", "region"), regional["rainfall"].astype("float32")),
            "drought_flag": (("threshold_family", "resource", "time", "region"), flags[None, ...]),
            "threshold": (
                ("threshold_family", "threshold_season", "threshold_resource"),
                np.array([[[tw, ts]]], dtype=np.float32),
            ),
        },
        coords={
            "time": core.time.values,
            "region": reg_ids,
            "region_name": ("region", reg_names),
            "resource": ["wind", "solar", "compound"],
            "threshold_family": ["annual_p25"],
            "threshold_season": ["ANN"],
            "threshold_resource": ["wind", "solar"],
        },
        attrs={
            "period": f"{STUDY_START} to {STUDY_END}",
            "wind_threshold_m_s-1": tw,
            "solar_threshold_W_m-2": ts,
        },
    )
    write_netcdf_atomically(daily_ds, cat.path("daily"))
    print(f"Saved 12 reporting regions and daily droughts (T_W={tw:.3f} m/s, T_S={ts:.2f} W/m^2)")


if __name__ == "__main__":
    main()
