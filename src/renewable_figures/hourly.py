"""Recount hours on the native NZRA land grid. Write one resumable shard per month."""

from concurrent.futures import ProcessPoolExecutor
from calendar import monthrange
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

SOLAR_THRESHOLD = 0.8


def wind_counts(u, v):
    """Pairs are consecutive :00 and :30 values; average speed before classifying."""
    speed = np.hypot(u, v) * 10 ** (1 / 7)
    speed = np.where(speed <= 100, speed, np.nan)
    hourly = (speed[::2] + speed[1::2]) * 0.5
    return ((hourly >= 12) & (hourly <= 25)).sum(axis=0), np.isfinite(hourly).sum(axis=0)


def solar_counts(g, ref):
    """Count eligible daylight hours strictly above 80% of the local hourly envelope."""
    valid = (
        np.isfinite(g) & np.isfinite(ref) & (ref >= 100) & (g >= 0) & (g <= 1400) & (g <= 1.5 * ref)
    )
    return (valid & (g > SOLAR_THRESHOLD * ref.astype("float64"))).sum(axis=0), valid.sum(axis=0)


def grid_indices(axis, points):
    index = np.rint((points - axis[0]) / (axis[1] - axis[0])).astype(int)
    if np.any((index < 0) | (index >= len(axis))) or not np.allclose(
        axis[index], points, rtol=0, atol=0.00003
    ):
        raise ValueError("Land cells do not match the wind grid")
    return index


def count_wind_cycles(task):
    paths, start, end, lat, lon = task
    totals = np.zeros((2, len(lat)), dtype=np.uint16)
    grid = None
    for u_path, v_path in paths:
        with (
            xr.open_dataset(u_path, engine="netcdf4") as u,
            xr.open_dataset(v_path, engine="netcdf4") as v,
        ):
            if grid is None:
                grid = (grid_indices(u.latitude.values, lat), grid_indices(u.longitude.values, lon))
            time = pd.DatetimeIndex(u.time.values) + pd.Timedelta(hours=12)
            if (
                not np.array_equal(u.time, v.time)
                or len(time) != 12
                or time[0].minute != 0
                or not np.all(np.diff(time) == np.timedelta64(30, "m"))
            ):
                raise ValueError(f"Unexpected half-hour sequence in {u_path}")
            inside = (time >= start) & (time < end)
            if inside.any():
                # Each raw six-hour field is a single compressed HDF5 chunk.
                east = u.sfc_zonal_wind.values[:, grid[0], grid[1]][inside]
                north = v.sfc_merid_wind.values[:, grid[0], grid[1]][inside]
                hits, valid = wind_counts(east, north)
                totals += np.asarray([hits, valid], dtype=np.uint16)
    return totals


def calendar_reference(cat, dates):
    """Reproduce the archived cyclic linear interpolation between monthly P99s."""
    lengths = np.array([monthrange(2001, m)[1] for m in range(1, 13)])
    centres = lengths.cumsum() - (lengths + 1) / 2
    anchors = np.r_[centres[-1] - 365, centres, centres[0] + 365]
    month_ids = np.r_[12, np.arange(1, 13), 1]
    daily = dates.dayofyear.to_numpy() - 1 - (dates.is_leap_year & (dates.month > 2))
    daily = np.where((dates.month == 2) & (dates.day == 29), 58, daily)
    right = np.searchsorted(anchors, daily, side="right")
    left = right - 1
    weights = ((daily - anchors[left]) / (anchors[right] - anchors[left])).astype("float32")
    fields = {}
    for m in set(month_ids[left]) | set(month_ids[right]):
        with xr.open_zarr(
            cat.path("solar_reference", month=m), consolidated=True, chunks=None
        ) as ref:
            fields[m] = ref.p99_irradiance.transpose("hour", "cell").values
    for a, b, weight in zip(month_ids[left], month_ids[right], weights):
        yield fields[a] * (1 - weight) + fields[b] * weight


def month_counts(cat, year, month, workers=1, wind_shard=None):
    start = pd.Timestamp(year, month, 1)
    end = start + pd.offsets.MonthBegin()
    regions = cat.open("regions").load()
    if wind_shard is not None:
        with xr.open_dataset(wind_shard) as ds:
            if ds.attrs["month"] != f"{start:%Y-%m}" or not ds.cell.equals(regions.cell):
                raise ValueError(f"Wrong month or grid in {wind_shard}")
            wind = np.stack([ds.wind_hits.values, ds.wind_valid.values])
    else:
        wind = month_wind(cat, start, end, regions, workers)
    dates = pd.date_range(start, end, freq="D", inclusive="left")
    with xr.open_zarr(
        cat.path("solar_hours", month=f"{year}{month:02d}"), consolidated=True, chunks=None
    ) as source:
        expected = pd.date_range(start, end, freq="h", inclusive="left")
        if (
            not np.array_equal(source.time, expected)
            or not np.allclose(source.latitude, regions.latitude)
            or not np.allclose(source.longitude, regions.longitude)
        ):
            raise ValueError("Solar times or grid differ from the requested month")
        solar = source.surface_downward_shortwave.transpose("time", "cell").values
    sun = np.zeros_like(wind)
    for day, ref in enumerate(calendar_reference(cat, dates)):
        sun += np.array(solar_counts(solar[24 * day : 24 * (day + 1)], ref), dtype=np.uint16)
    return xr.Dataset(
        {
            name: ("cell", values)
            for name, values in zip(
                ("wind_hits", "wind_valid", "solar_hits", "solar_valid"), [*wind, *sun]
            )
        },
        coords={"cell": regions.cell},
        attrs={"month": f"{year:04d}-{month:02d}", "solar_strict_gt": SOLAR_THRESHOLD},
    )


def month_wind(cat, start, end, regions, workers):
    cycles = pd.date_range(start - pd.Timedelta(hours=18), end - pd.Timedelta(hours=18), freq="6h")
    manifest = cat.table("input_manifest")
    available = {
        k: set(
            pd.to_datetime(manifest.loc[manifest["product"].eq(k), "reference_time_utc"], utc=True)
        )
        for k in ("u10", "v10")
    }
    pairs = [
        (
            cat.path("raw_u", stamp=t.strftime("%Y%m%d%H")),
            cat.path("raw_v", stamp=t.strftime("%Y%m%d%H")),
        )
        for t in cycles
        if all(t.tz_localize("UTC") in a for a in available.values())
    ]
    if not pairs:
        raise ValueError(f"No paired wind inputs for {start:%Y-%m}")
    tasks = [
        (pairs[i::workers], start, end, regions.latitude.values, regions.longitude.values)
        for i in range(workers)
    ]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return np.sum(list(pool.map(count_wind_cycles, tasks)), axis=0, dtype=np.uint16)


def monthly_climatology_counts(shards):
    """Pool the valid-hour and threshold-hit counts by calendar month."""
    paths = [
        Path(shards) / f"{year}{month:02d}.nc"
        for year in range(1990, 2019)
        for month in range(1, 13)
    ]
    monthly = {}
    for path in paths:
        with xr.open_dataset(path) as ds:
            if ds.attrs.get("solar_strict_gt") != SOLAR_THRESHOLD:
                raise ValueError(f"Incorrect solar threshold in {path}")
            if ds.attrs["month"].replace("-", "") != path.stem:
                raise ValueError(f"Wrong month inside {path}")
            values = ds.load().astype("int32")
            month = int(path.stem[-2:])
            if month in monthly:
                previous, values = xr.align(monthly[month], values, join="exact")
                values = previous + values
            monthly[month] = values
    result = xr.concat(
        list(monthly.values()), dim=pd.Index(list(monthly), name="month"),
        join="exact", combine_attrs="drop",
    )
    result.attrs = {"period": "1990-01 through 2018-12, fixed NZST", "n_months": len(paths),
                    "solar_strict_gt": SOLAR_THRESHOLD}
    return result


def merge_counts(shards, output):
    totals = monthly_climatology_counts(shards).sum("month", dtype="int32", keep_attrs=True)
    tmp = Path(output).with_suffix(".partial.nc")
    totals.to_netcdf(tmp, encoding={k: {"zlib": True} for k in totals.data_vars})
    tmp.replace(output)
