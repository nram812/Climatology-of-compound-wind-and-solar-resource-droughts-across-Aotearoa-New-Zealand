#!/usr/bin/env python
"""Stage 1.3: Consolidate monthly NZRA daily shards into ``nzra_daily_core.zarr``.

Run first for each group (``wind``, ``solar``, ``rain``, ``synoptic``) to
concatenate the 1990--2018 monthly shards with canonical CF units and uniform
chunks (``time=31, cell=2048``), then run with ``--group core`` to merge all
four groups into ``nzra_daily_core.zarr``.

Recommended execution: PBS job with 32--64 GB RAM (see ``pipeline/pbs/02_consolidate_and_hourly.pbs``).
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from pipeline.common import load_catalog, write_netcdf_atomically, write_zarr_atomically

DAILY_CHUNKS = {"time": 31, "cell": 2048}

CANONICAL_UNITS = {
    "u10": "m s-1",
    "v10": "m s-1",
    "wind_speed_10m": "m s-1",
    "wind_speed_100m": "m s-1",
    "surface_downward_shortwave": "W m-2",
    "solar_irradiation": "kWh m-2 day-1",
    "rainfall": "mm",
    "mslp": "Pa",
    "temperature": "K",
    "humidity": "1",
}

GROUP_STORES = {
    "wind": "nzra_daily_wind.zarr",
    "solar": "nzra_solar_daily.zarr",
    "rain": "nzra_daily_rain.zarr",
    "synoptic": "nzra_daily_synoptic.zarr",
}


def expected_months(start_year: int = 1990, end_year: int = 2018) -> list[str]:
    return [f"{y:04d}{m:02d}.zarr" for y in range(start_year, end_year + 1) for m in range(1, 13)]


def apply_canonical_units(ds: xr.Dataset) -> xr.Dataset:
    out = ds.copy()
    for name, unit in CANONICAL_UNITS.items():
        if name in out:
            out[name].attrs["units"] = unit
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group", choices=["wind", "solar", "rain", "synoptic", "core"], required=True)
    parser.add_argument("--config", type=Path, default=None)
    args = parser.parse_args()

    cat = load_catalog(args.config)
    processed = cat.roots["nzra"]
    interim = cat.roots["interim"]

    if args.group == "core":
        stores = [processed / GROUP_STORES[g] for g in ("wind", "solar", "rain", "synoptic")]
        missing = [str(p) for p in stores if not (p / ".zmetadata").exists()]
        if missing:
            raise FileNotFoundError(f"Missing consolidated group stores: {missing}")
        datasets = [xr.open_zarr(p, consolidated=True, chunks="auto") for p in stores]
        combined = xr.merge(datasets, compat="override", join="exact")
        destination = processed / "nzra_daily_core.zarr"
    else:
        shard_dir = interim / "monthly" / args.group
        paths = sorted(shard_dir.glob("*.zarr"))
        wanted = set(expected_months())
        present = {p.name for p in paths}
        if not wanted.issubset(present):
            raise RuntimeError(f"Missing {args.group} shards: {sorted(wanted - present)[:10]}")
        datasets = [xr.open_zarr(p, consolidated=True, chunks={}) for p in paths if p.name in wanted]
        if args.group == "wind":
            lull_vars = [v for v in datasets[0].data_vars if v.startswith("below_cut_in_") or v == "reporting_period_count"]
            if lull_vars:
                lulls = xr.concat([d[lull_vars] for d in datasets], dim="month").sortby("month")
                write_netcdf_atomically(lulls, processed / "nzra_wind_lull_monthly.nc")
                datasets = [d.drop_vars(lull_vars).drop_dims("month") for d in datasets]
        combined = xr.concat(datasets, dim="time", data_vars="minimal", coords="minimal", compat="override").sortby("time")
        _, unique = np.unique(combined.time.values, return_index=True)
        combined = combined.isel(time=np.sort(unique))
        destination = processed / GROUP_STORES[args.group]

    combined = apply_canonical_units(combined)
    combined.attrs["daily_time_basis"] = "fixed NZST (UTC+12, no daylight saving)"
    write_zarr_atomically(combined, destination, chunk_sizes=DAILY_CHUNKS)
    print(f"Consolidated {destination}")


if __name__ == "__main__":
    main()
