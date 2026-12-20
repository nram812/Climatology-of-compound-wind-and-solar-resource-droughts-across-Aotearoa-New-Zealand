#!/usr/bin/env python
"""Stage 1.2: Reduce one calendar month of raw 30-min NZRA fields to fixed-NZST daily Zarr.

For a given ``--group`` (``wind``, ``solar``, ``rain``, ``synoptic``), ``--year``
and ``--month``, this script:
  1. Discovers raw 6-hourly UTC NZRA NetCDF files overlapping the fixed-NZST
     (UTC+12) calendar month.
  2. Extracts the 158,932 onshore land cells before computing derivatives.
  3. Computes 10-m wind speed and 100-m hub-height wind speed (power law,
     alpha = 1/7), half-hourly turbine operating-range fractions (<3, 3--25,
     12--25, >25 m s-1), monthly low-wind lull run metadata, 24-hour mean
     shortwave irradiance, daily accumulated rainfall, air temperature, MSLP
     and relative humidity.
  4. Enforces complete fixed-NZST days (48 valid half-hours) and writes a
     monthly Zarr shard under ``interim/monthly/<group>/<YYYYMM>.zarr``.

Recommended execution: PBS array job (see ``pipeline/pbs/01_reduce_nzra_month.pbs``),
as reading a full month of raw 30-minute fields requires ~32--48 GB RAM.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import xarray as xr
from dask.distributed import Client, LocalCluster

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from pipeline.common import (
    EXPECTED_HALF_HOURS_PER_DAY,
    NZRA_PRODUCTS,
    daily_complete_aggregate,
    extrapolate_wind_speed,
    files_for_nzst_month,
    load_catalog,
    open_nzra_product,
    select_nzst_month,
    write_zarr_atomically,
)


def run_metadata_1d(flags: np.ndarray) -> tuple[np.int16, np.int16, np.int16, np.bool_]:
    """Summarise uninterrupted True runs across one month so multi-month lulls can be stitched."""
    arr = np.asarray(flags, dtype=bool)
    padded = np.r_[False, arr, False]
    edges = np.flatnonzero(padded[1:] != padded[:-1])
    lengths = edges[1::2] - edges[::2]
    longest = int(lengths.max()) if lengths.size else 0
    prefix = int(np.argmax(~arr)) if (~arr).any() else len(arr)
    suffix = int(np.argmax(~arr[::-1])) if (~arr).any() else len(arr)
    return np.int16(longest), np.int16(prefix), np.int16(suffix), np.bool_(arr.all())


def extract_onshore_cells(dataset: xr.DataArray | xr.Dataset, mask: xr.DataArray):
    """Stack 2-D (latitude, longitude) fields onto the 1-D onshore ``cell`` dimension."""
    if "cell" in dataset.dims:
        return dataset
    sub = dataset.sel(latitude=mask.latitude, longitude=mask.longitude)
    stacked = sub.stack(cell=("latitude", "longitude"), create_index=False)
    keep = np.flatnonzero(mask.values.ravel().astype(bool))
    selected = stacked.isel(cell=keep)
    y_idx, x_idx = np.unravel_index(keep, mask.shape)
    return selected.assign_coords(
        latitude=("cell", mask.latitude.values[y_idx].astype("float32")),
        longitude=("cell", mask.longitude.values[x_idx].astype("float32")),
        y_index=("cell", y_idx.astype("int16")),
        x_index=("cell", x_idx.astype("int16")),
    )


def load_month_land(raw_root: Path, mask: xr.DataArray, product: str, year: int, month: int) -> xr.DataArray:
    """Open one NZST calendar month of a raw 30-min product over onshore cells."""
    files = files_for_nzst_month(raw_root, product, year, month)
    raw = open_nzra_product(files, product)
    monthly = extract_onshore_cells(select_nzst_month(raw, year, month), mask)
    start = pd.Timestamp(year=year, month=month, day=1)
    stop = start + pd.offsets.MonthBegin(1)
    expected = pd.date_range(start, stop, freq="30min", inclusive="left")
    return monthly.reindex(time=expected)


def reduce_wind(raw_root: Path, mask: xr.DataArray, year: int, month: int) -> xr.Dataset:
    u10 = load_month_land(raw_root, mask, "u10", year, month)
    v10 = load_month_land(raw_root, mask, "v10", year, month)
    w10 = np.hypot(u10, v10).astype("float32")
    w100 = extrapolate_wind_speed(w10).astype("float32")

    count = (u10.notnull() & v10.notnull()).resample(time="1D").sum()
    complete = count == EXPECTED_HALF_HOURS_PER_DAY
    daily = xr.Dataset(
        {
            "u10": u10.resample(time="1D").mean(skipna=True).where(complete).astype("float32"),
            "v10": v10.resample(time="1D").mean(skipna=True).where(complete).astype("float32"),
            "wind_speed_10m": w10.resample(time="1D").mean(skipna=True).where(complete).astype("float32"),
            "wind_speed_100m": w100.resample(time="1D").mean(skipna=True).where(complete).astype("float32"),
            "hours_below_cut_in_fraction": (w100 < 3.0).resample(time="1D").mean().where(complete).astype("float32"),
            "hours_generating_fraction": ((w100 >= 3.0) & (w100 <= 25.0)).resample(time="1D").mean().where(complete).astype("float32"),
            "hours_at_rated_fraction": ((w100 >= 12.0) & (w100 <= 25.0)).resample(time="1D").mean().where(complete).astype("float32"),
            "hours_above_cut_out_fraction": (w100 > 25.0).resample(time="1D").mean().where(complete).astype("float32"),
            "wind_valid_count": count.astype("uint8"),
            "wind_complete_day": complete,
        }
    )
    # Record monthly low-wind lull boundary runs (< 3 m s-1) for multi-month reconstruction
    low = w100.notnull() & (w100 < 3.0)
    mx, pref, suff, all_t = xr.apply_ufunc(
        run_metadata_1d,
        low,
        input_core_dims=[["time"]],
        output_core_dims=[[], [], [], []],
        vectorize=True,
        dask="parallelized",
        output_dtypes=[np.int16, np.int16, np.int16, bool],
        dask_gufunc_kwargs={"allow_rechunk": True},
    )
    lulls = xr.Dataset(
        {
            "below_cut_in_maximum": mx,
            "below_cut_in_prefix": pref,
            "below_cut_in_suffix": suff,
            "below_cut_in_all": all_t,
        }
    ).expand_dims(month=[np.datetime64(f"{year:04d}-{month:02d}-01")])
    lulls["reporting_period_count"] = ("month", np.array([w100.sizes["time"]], dtype=np.int16))
    return xr.merge([daily, lulls], compat="override")


def reduce_solar(raw_root: Path, mask: xr.DataArray, year: int, month: int) -> xr.Dataset:
    sw = load_month_land(raw_root, mask, "solar", year, month)
    agg = daily_complete_aggregate(sw, "mean")
    return xr.Dataset(
        {
            "surface_downward_shortwave": agg["value"],
            "solar_irradiation": (agg["value"] * 24.0 / 1000.0).astype("float32"),
            "valid_count": agg["valid_count"],
            "complete_day": agg["complete_day"],
        }
    )


def reduce_rain(raw_root: Path, mask: xr.DataArray, year: int, month: int) -> xr.Dataset:
    rain = daily_complete_aggregate(load_month_land(raw_root, mask, "rainfall", year, month), "sum")
    return xr.Dataset(
        {
            "rainfall": rain["value"],
            "rainfall_valid_count": rain["valid_count"],
            "rainfall_complete_day": rain["complete_day"],
        }
    )


def reduce_synoptic(raw_root: Path, mask: xr.DataArray, year: int, month: int) -> xr.Dataset:
    parts = []
    for product in ("mslp", "temperature", "humidity"):
        agg = daily_complete_aggregate(
            load_month_land(raw_root, mask, product, year, month),
            NZRA_PRODUCTS[product].aggregation,
        )
        parts.append(
            agg.rename(
                {
                    "value": product,
                    "valid_count": f"{product}_valid_count",
                    "complete_day": f"{product}_complete_day",
                }
            )
        )
    return xr.merge(parts, compat="override")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group", choices=["wind", "solar", "rain", "synoptic"], required=True)
    parser.add_argument("--year", type=int, required=True)
    parser.add_argument("--month", type=int, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--memory-limit", default="10GB")
    parser.add_argument("--config", type=Path, default=None)
    args = parser.parse_args()

    cat = load_catalog(args.config)
    mask = xr.open_dataarray(cat.roots["nzra"] / "nzra_onshore_mask.nc")
    cluster = LocalCluster(
        n_workers=args.workers,
        threads_per_worker=1,
        memory_limit=args.memory_limit,
        dashboard_address=":0",
    )
    client = Client(cluster)
    try:
        builders = {
            "wind": reduce_wind,
            "solar": reduce_solar,
            "rain": reduce_rain,
            "synoptic": reduce_synoptic,
        }
        result = builders[args.group](cat.roots["raw"], mask, args.year, args.month)
        result.attrs.update(
            {
                "dataset": "NZRA",
                "daily_time_basis": "fixed NZST (UTC+12, no daylight saving)",
                "source_resolution": "1.5 km",
                "year_month": f"{args.year:04d}-{args.month:02d}",
            }
        )
        output = cat.roots["interim"] / "monthly" / args.group / f"{args.year:04d}{args.month:02d}.zarr"
        chunks = {"cell": 2048}
        if "time" in result.dims:
            chunks["time"] = -1
        if "month" in result.dims:
            chunks["month"] = -1
        write_zarr_atomically(result, output, chunk_sizes=chunks)
        print(f"Wrote {output}")
    finally:
        client.close()
        cluster.close()


if __name__ == "__main__":
    main()
