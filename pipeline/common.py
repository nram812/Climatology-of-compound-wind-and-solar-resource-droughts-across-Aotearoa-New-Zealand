"""Shared configuration, NZRA discovery, time-axis and atomic I/O helpers.

All filesystem paths are resolved through ``config/datasets.yaml`` overlaid
with the gitignored ``config/paths.local.yaml`` (or ``RENEWABLE_PATHS_CONFIG``),
so no machine-specific archive paths are ever hardcoded in pipeline scripts.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
import shutil
import sys
from tempfile import TemporaryDirectory
from typing import Sequence

import numpy as np
import pandas as pd
import xarray as xr

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from renewable_figures.catalog import Catalog  # noqa: E402

# Fixed New Zealand Standard Time (UTC+12, no daylight saving)
NZST_OFFSET_HOURS = 12
EXPECTED_HALF_HOURS_PER_DAY = 48
DEFAULT_HUB_HEIGHT_M = 100.0
DEFAULT_SHEAR_EXPONENT = 1.0 / 7.0
STUDY_START = "1990-01-01"
STUDY_END = "2018-12-31"
DOMAIN_BBOX = (166.0, 179.0, -47.5, -34.0)  # (lon_min, lon_max, lat_min, lat_max)

FILE_PATTERN = re.compile(r"(?P<stamp>\d{10})-utc_ll\.nc$")


@dataclass(frozen=True)
class NZRAProduct:
    """Mapping from logical product name to raw NZRA subdirectory and variable."""

    key: str
    relative_directory: str
    variable: str
    aggregation: str
    units: str


NZRA_PRODUCTS: dict[str, NZRAProduct] = {
    "u10": NZRAProduct("u10", "uwnd10m", "sfc_zonal_wind", "mean", "m s-1"),
    "v10": NZRAProduct("v10", "vwnd10m", "sfc_merid_wind", "mean", "m s-1"),
    "solar": NZRAProduct("solar", "solar/total_DW_SW_mean", "mean_sfc_dw_sw_flux", "mean", "W m-2"),
    "rainfall": NZRAProduct("rainfall", "accum_prcp", "sum_rain_amount", "sum", "mm"),
    "rain_rate": NZRAProduct("rain_rate", "rain_rate", "rain_rate", "max", "kg m-2 s-1"),
    "mslp": NZRAProduct("mslp", "mslp", "mean_mslp", "mean", "Pa"),
    "temperature": NZRAProduct("temperature", "sfc_temp/mean", "mean_sfc_temp", "mean", "K"),
    "humidity": NZRAProduct("humidity", "RH/mean", "mean_sfc_rh", "mean", "1"),
}


def load_catalog(config: Path | str | None = None) -> Catalog:
    """Load the repository Catalog (automatically applying config/paths.local.yaml)."""
    return Catalog() if config is None else Catalog(config)


def extrapolate_wind_speed(
    speed_10m: np.ndarray | xr.DataArray,
    *,
    source_height_m: float = 10.0,
    target_height_m: float = DEFAULT_HUB_HEIGHT_M,
    shear_exponent: float = DEFAULT_SHEAR_EXPONENT,
):
    """Extrapolate wind speed from 10 m to hub height using the power law."""
    factor = (target_height_m / source_height_m) ** shear_exponent
    return speed_10m * factor


def parse_reference_time(path: str | Path) -> pd.Timestamp:
    """Return the UTC forecast-reference timestamp encoded in an NZRA filename."""
    match = FILE_PATTERN.search(Path(path).name)
    if not match:
        raise ValueError(f"Unrecognised NZRA surface filename: {path}")
    return pd.to_datetime(match.group("stamp"), format="%Y%m%d%H", utc=True)


def discover_nzra_files(
    raw_root: str | Path,
    product: str,
    *,
    start_utc: str | pd.Timestamp | None = None,
    end_utc: str | pd.Timestamp | None = None,
) -> list[Path]:
    """List raw 6-hourly NZRA NetCDF files for one product, sorted by reference time."""
    spec = NZRA_PRODUCTS[product]
    directory = Path(raw_root) / spec.relative_directory
    files = sorted(directory.glob("*.nc"), key=parse_reference_time)
    if start_utc is None and end_utc is None:
        return files
    lo = pd.Timestamp.min.tz_localize("UTC") if start_utc is None else pd.Timestamp(start_utc)
    hi = pd.Timestamp.max.tz_localize("UTC") if end_utc is None else pd.Timestamp(end_utc)
    if lo.tzinfo is None:
        lo = lo.tz_localize("UTC")
    if hi.tzinfo is None:
        hi = hi.tz_localize("UTC")
    return [p for p in files if lo <= parse_reference_time(p) <= hi]


def files_for_nzst_month(raw_root: str | Path, product: str, year: int, month: int) -> list[Path]:
    """Return raw UTC files whose 30-minute steps overlap a fixed-NZST calendar month."""
    local_start = pd.Timestamp(year=year, month=month, day=1)
    local_stop = local_start + pd.offsets.MonthBegin(1)
    utc_start = (local_start - pd.Timedelta(hours=NZST_OFFSET_HOURS)).tz_localize("UTC")
    utc_stop = (local_stop - pd.Timedelta(hours=NZST_OFFSET_HOURS)).tz_localize("UTC")
    # Each 6-hourly hindcast retains forecast hours +3 to +8.5, so pad 9 h before start.
    return discover_nzra_files(
        raw_root, product, start_utc=utc_start - pd.Timedelta(hours=9), end_utc=utc_stop
    )


def open_nzra_product(
    files: Sequence[str | Path],
    product: str,
    *,
    chunks: dict[str, int] | None = None,
) -> xr.DataArray:
    """Lazily open and concatenate raw 30-minute NZRA NetCDF files for one variable."""
    if not files:
        raise FileNotFoundError(f"No raw NZRA files found for product '{product}'")
    spec = NZRA_PRODUCTS[product]

    def _select_var(ds: xr.Dataset) -> xr.Dataset:
        return ds[[spec.variable]]

    ds = xr.open_mfdataset(
        [str(p) for p in files],
        combine="nested",
        concat_dim="time",
        preprocess=_select_var,
        engine="h5netcdf",
        chunks=chunks or {"time": 12, "latitude": 256, "longitude": 256},
        parallel=True,
        data_vars="minimal",
        coords="minimal",
        compat="override",
    )
    arr = ds[spec.variable].sortby("time")
    _, unique_idx = np.unique(arr.time.values, return_index=True)
    arr = arr.isel(time=np.sort(unique_idx))
    arr.attrs["nzra_product"] = product
    return arr


def select_nzst_month(data: xr.DataArray, year: int, month: int) -> xr.DataArray:
    """Convert UTC timestamps to fixed NZST (UTC+12) and slice one calendar month."""
    shifted = data.assign_coords(time=data.time + np.timedelta64(NZST_OFFSET_HOURS, "h"))
    start = np.datetime64(f"{year:04d}-{month:02d}-01")
    stop = (pd.Timestamp(year=year, month=month, day=1) + pd.offsets.MonthBegin(1)).to_datetime64()
    return shifted.sel(time=slice(start, stop - np.timedelta64(1, "ns")))


def daily_complete_aggregate(
    half_hourly: xr.DataArray,
    aggregation: str = "mean",
    *,
    expected_steps: int = EXPECTED_HALF_HOURS_PER_DAY,
) -> xr.Dataset:
    """Aggregate fixed-NZST 30-minute series to daily values requiring complete days."""
    count = half_hourly.notnull().resample(time="1D").sum()
    complete = count == expected_steps
    resampler = half_hourly.resample(time="1D")
    if aggregation == "mean":
        daily = resampler.mean(skipna=True)
    elif aggregation == "sum":
        daily = resampler.sum(skipna=True)
    elif aggregation == "max":
        daily = resampler.max(skipna=True)
    else:
        raise ValueError(f"Unsupported aggregation: {aggregation}")
    return xr.Dataset(
        {
            "value": daily.where(complete).astype("float32"),
            "valid_count": count.astype("uint8"),
            "complete_day": complete,
        }
    )


def write_netcdf_atomically(obj: xr.Dataset | xr.DataArray, destination: Path) -> None:
    """Write a NetCDF file via a temporary sibling file to prevent truncated outputs."""
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent, prefix=".tmp-nc-") as tmp:
        staged = Path(tmp) / destination.name
        obj.to_netcdf(staged)
        staged.replace(destination)


def write_zarr_atomically(
    dataset: xr.Dataset,
    destination: Path,
    *,
    chunk_sizes: dict[str, int] | None = None,
) -> None:
    """Write a consolidated Zarr store atomically so failed jobs leave no partial store."""
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if chunk_sizes:
        applicable = {k: v for k, v in chunk_sizes.items() if k in dataset.dims}
        if applicable:
            dataset = dataset.chunk(applicable)
    with TemporaryDirectory(dir=destination.parent, prefix=".tmp-zarr-") as tmp:
        staged = Path(tmp) / destination.name
        dataset.to_zarr(staged, mode="w", consolidated=True)
        if destination.exists():
            shutil.rmtree(destination)
        staged.replace(destination)


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance in kilometres between two WGS84 points."""
    p1, p2 = np.deg2rad(lat1), np.deg2rad(lat2)
    dp = np.deg2rad(lat2 - lat1)
    dl = np.deg2rad(lon2 - lon1)
    a = np.sin(dp / 2.0) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2.0) ** 2
    return float(2.0 * 6371.0 * np.arcsin(np.sqrt(a)))
