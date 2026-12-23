"""Build NZRA–VCSN climatology and daily site evaluation including bias-corrected rainfall (rain_bc)."""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import netCDF4 as nc
import numpy as np
import pandas as pd
import xarray as xr
from scipy.interpolate import RegularGridInterpolator
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from renewable_figures.catalog import Catalog

_CAT = Catalog()
OUT = _CAT.roots["local"]
NZRA = _CAT.roots["nzra"]
VCSN = _CAT.roots["vcsn"]
YEARS = range(1990, 2019)
CASE_YEARS = (2011, 2013)


def vcsn_path(variable: str, year: int, vcsn_root: Path = VCSN) -> Path:
    return {
        "wind": vcsn_root / "wind" / f"VCSN_WIND_{year}.nc",
        "rainfall_bc": vcsn_root / "precbc" / f"VCSN_Rainbc5k_{year}.nc",
        "solar": vcsn_root / "srad" / f"VCSN_SRad5k_{year}.nc",
        "tmin": vcsn_root / "tmin" / f"VCSN_Tmin5k_{year}.nc",
        "tmax": vcsn_root / "tmax" / f"VCSN_Tmax5k_{year}.nc",
    }[variable]


def build_rain_bc_climatology(
    eval_ds: xr.Dataset,
    vcsn_root: Path = VCSN,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute 1990–2018 VCSN rain_bc annual mean interpolated bilinearly to NZRA land cells."""
    t0 = time.time()
    annual = []
    lat_v = lon_v = None
    for yr in YEARS:
        with nc.Dataset(vcsn_path("rainfall_bc", yr, vcsn_root)) as f:
            if lat_v is None:
                lat_v = np.asarray(f.variables["latitude"][:], dtype=float)
                lon_v = np.asarray(f.variables["longitude"][:], dtype=float)
            raw = f.variables["precipitation_amount"][:]
            arr = np.ma.filled(raw, np.nan).astype(np.float64)
            valid = np.isfinite(arr).sum(axis=0)
            tot = np.nansum(arr, axis=0)
            tot[valid < 350] = np.nan
            annual.append(tot)
    print(f"  Read 29 annual rain_bc files in {time.time()-t0:.1f}s", flush=True)
    mean_bc = np.nanmean(np.stack(annual, axis=0), axis=0)
    if lat_v[0] > lat_v[-1]:
        lat_v = lat_v[::-1]
        mean_bc = mean_bc[::-1, :]
    if lon_v[0] > lon_v[-1]:
        lon_v = lon_v[::-1]
        mean_bc = mean_bc[:, ::-1]

    pts = np.column_stack([eval_ds.latitude.values, eval_ds.longitude.values])
    rgi_lin = RegularGridInterpolator((lat_v, lon_v), mean_bc, method="linear", bounds_error=False, fill_value=np.nan)
    rgi_near = RegularGridInterpolator((lat_v, lon_v), mean_bc, method="nearest", bounds_error=False, fill_value=np.nan)
    linear = rgi_lin(pts).astype(np.float32)
    nearest = rgi_near(pts).astype(np.float32)
    fallback = ~np.isfinite(linear)
    linear[fallback] = nearest[fallback]
    missing = ~np.isfinite(linear)
    if missing.any():
        slon, slat = np.meshgrid(lon_v, lat_v)
        fin = np.isfinite(mean_bc)
        tree = cKDTree(np.column_stack([slon[fin], slat[fin]]))
        _, idx = tree.query(np.column_stack([eval_ds.longitude.values[missing], eval_ds.latitude.values[missing]]))
        linear[missing] = mean_bc[fin][idx]
    print(f"  Interpolated rain_bc to {len(linear)} cells in {time.time()-t0:.1f}s total", flush=True)
    return linear, fallback


def build_evaluation_points(
    core: xr.Dataset,
    *,
    verified_sites_path: Path | None = None,
    diag_points_path: Path | None = None,
    vcsn_root: Path = VCSN,
) -> pd.DataFrame:
    verified = pd.read_csv(verified_sites_path or (OUT / "verified_wind_solar_sites.csv"))
    wind_names = ["Harapaki", "Kaiwera Downs", "Te Āpiti", "Tararua (I–III)"]
    wind = verified[verified["site_name"].isin(wind_names)].copy()
    wind["order"] = wind["site_name"].map({n: i for i, n in enumerate(wind_names)})
    wind = wind.sort_values("order")

    diag = pd.read_csv(diag_points_path or (NZRA / "nzra_vcsn_diagnostic_points.csv"))

    with xr.open_dataset(vcsn_path("wind", 2013, vcsn_root)) as ds_el:
        elev = ds_el.elevation.sortby("latitude").sortby("longitude")
        vlon, vlat = np.meshgrid(elev.longitude.values, elev.latitude.values)
        fin = np.isfinite(elev.values)
        vtree = cKDTree(np.column_stack([vlon[fin], vlat[fin]]))

        rows = []
        for r in wind.itertuples():
            cell = int(r.source_cell)
            nlat = float(core.latitude.values[cell])
            nlon = float(core.longitude.values[cell])
            el = float(elev.interp(longitude=nlon, latitude=nlat).values)
            if not np.isfinite(el):
                _, vi = vtree.query([[nlon, nlat]])
                el = float(elev.values[fin][vi[0]])
            rows.append({
                "point_name": r.site_name,
                "point_type": "sites",
                "target_latitude": float(r.latitude),
                "target_longitude": float(r.longitude),
                "nzra_cell": cell,
                "nzra_latitude": nlat,
                "nzra_longitude": nlon,
                "vcsn_elevation_m": round(el, 1),
            })

    for r in diag.itertuples():
        rows.append({
            "point_name": r.point_name,
            "point_type": r.point_type,
            "target_latitude": float(r.target_latitude),
            "target_longitude": float(r.target_longitude),
            "nzra_cell": int(r.nzra_cell),
            "nzra_latitude": float(r.nzra_latitude),
            "nzra_longitude": float(r.nzra_longitude),
            "vcsn_elevation_m": round(float(r.vcsn_elevation_m), 1),
        })
    return pd.DataFrame(rows)


def extract_vcsn_series(
    year: int,
    points: pd.DataFrame,
    vcsn_root: Path = VCSN,
) -> dict[str, tuple[pd.DatetimeIndex, np.ndarray]]:
    """Fast bilinear + nearest-fallback interpolation of daily VCSN to 13 points."""
    pts_lat = points["nzra_latitude"].to_numpy(dtype=float)
    pts_lon = points["nzra_longitude"].to_numpy(dtype=float)

    def read_var(path: Path, varname: str) -> tuple[pd.DatetimeIndex, np.ndarray, np.ndarray, np.ndarray]:
        with nc.Dataset(path) as f:
            tvar = f.variables["time"]
            times = pd.DatetimeIndex(nc.num2date(tvar[:], tvar.units, only_use_cftime_datetimes=False)).normalize()
            lat = np.asarray(f.variables["latitude"][:], dtype=float)
            lon = np.asarray(f.variables["longitude"][:], dtype=float)
            arr = np.ma.filled(f.variables[varname][:], np.nan).astype(np.float64)
        if lat[0] > lat[-1]:
            lat = lat[::-1]
            arr = arr[:, ::-1, :]
        if lon[0] > lon[-1]:
            lon = lon[::-1]
            arr = arr[:, :, ::-1]
        return times, lat, lon, arr

    def interp_3d(lat: np.ndarray, lon: np.ndarray, arr: np.ndarray) -> np.ndarray:
        # Bilinear interpolation over spatial axes for all days at once, with nearest-finite VCSN land fallback
        finite_mask = np.isfinite(arr).any(axis=0)
        fy, fx = np.nonzero(finite_mask)
        tree = cKDTree(np.column_stack([lon[fx], lat[fy]]))
        out = np.full((arr.shape[0], len(pts_lat)), np.nan, dtype=float)
        for k, (la, lo) in enumerate(zip(pts_lat, pts_lon)):
            iy = int(np.searchsorted(lat, la)) - 1
            ix = int(np.searchsorted(lon, lo)) - 1
            iy = max(0, min(iy, len(lat) - 2))
            ix = max(0, min(ix, len(lon) - 2))
            wy = (la - lat[iy]) / (lat[iy + 1] - lat[iy])
            wx = (lo - lon[ix]) / (lon[ix + 1] - lon[ix])
            c00 = arr[:, iy, ix]
            c01 = arr[:, iy, ix + 1]
            c10 = arr[:, iy + 1, ix]
            c11 = arr[:, iy + 1, ix + 1]
            val = (1 - wy) * (1 - wx) * c00 + (1 - wy) * wx * c01 + wy * (1 - wx) * c10 + wy * wx * c11
            bad = ~np.isfinite(val)
            if bad.any():
                # Nearest finite VCSN land cell (handles coastal cells like Dunedin)
                _, idx = tree.query([lo, la])
                cand = arr[:, fy[idx], fx[idx]]
                val[bad] = cand[bad]
            out[:, k] = val
        return out

    tw, lat, lon, aw = read_var(vcsn_path("wind", year, vcsn_root), "ws10")
    ttn, lat_t, lon_t, atn = read_var(vcsn_path("tmin", year, vcsn_root), "tmin")
    ttx, _, _, atx = read_var(vcsn_path("tmax", year, vcsn_root), "tmax")
    ts, lat_s, lon_s, asr = read_var(vcsn_path("solar", year, vcsn_root), "srad")
    tr, lat_r, lon_r, ar = read_var(vcsn_path("rainfall_bc", year, vcsn_root), "precipitation_amount")

    return {
        "wind_speed_10m": (tw, interp_3d(lat, lon, aw)),
        "temperature": (ttn, interp_3d(lat_t, lon_t, (atn + atx) / 2.0 - 273.15)),
        "surface_downward_shortwave": (ts, interp_3d(lat_s, lon_s, asr)),
        "rainfall": (tr, interp_3d(lat_r, lon_r, ar)),
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=None, help="Optional dataset catalog YAML")
    parser.add_argument(
        "--base-climatology",
        type=Path,
        default=Path(os.environ["VCSN_BASE_CLIMATOLOGY"]) if "VCSN_BASE_CLIMATOLOGY" in os.environ else None,
        help="Path to base NZRA-VCSN climatology NetCDF; env: VCSN_BASE_CLIMATOLOGY",
    )
    parser.add_argument(
        "--vcsn-root",
        type=Path,
        default=Path(os.environ["VCSN_ROOT"]) if "VCSN_ROOT" in os.environ else None,
        help="Override VCSN archive root directory; env: VCSN_ROOT",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Override output directory (defaults to catalog 'local' root)",
    )
    parser.add_argument(
        "--force-rebuild-rainbc",
        action="store_true",
        help="Recompute vcsn_climatology_rainbc.nc even if a cached file already exists",
    )
    return parser.parse_args(argv)


def _validate_cached_climatology(cached: xr.Dataset, base_path: Path) -> None:
    """Validate cached rain_bc climatology against required variables and base coordinates."""
    required_vars = {
        "nzra_wind_speed_10m",
        "vcsn_wind_speed_10m",
        "nzra_temperature",
        "vcsn_temperature",
        "nzra_rainfall",
        "vcsn_rainfall",
        "vcsn_rainfall_bc",
        "bias_rainfall_bc",
        "nzra_surface_downward_shortwave",
        "vcsn_surface_downward_shortwave",
    }
    missing_vars = sorted(required_vars - set(cached.data_vars))
    if missing_vars:
        raise ValueError(
            f"Cached rain_bc climatology is missing variables {missing_vars}; "
            "re-run with --force-rebuild-rainbc."
        )
    if base_path.exists():
        with xr.open_dataset(base_path) as base:
            if cached.sizes.get("cell") != base.sizes.get("cell"):
                raise ValueError(
                    f"Cached rain_bc climatology cell count ({cached.sizes.get('cell')}) does not "
                    f"match base climatology ({base.sizes.get('cell')}); re-run with --force-rebuild-rainbc."
                )
            for coord in ("latitude", "longitude"):
                if not np.allclose(cached[coord].values, base[coord].values, equal_nan=True):
                    raise ValueError(
                        f"Cached rain_bc climatology '{coord}' coordinates do not match {base_path}; "
                        "re-run with --force-rebuild-rainbc."
                    )


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    cat = Catalog(args.config) if args.config is not None else _CAT
    out_dir = args.output_dir if args.output_dir is not None else cat.roots["local"]
    nzra_dir = cat.roots["nzra"]
    vcsn_root = args.vcsn_root if args.vcsn_root is not None else cat.roots["vcsn"]
    base_clim_path = (
        args.base_climatology
        if args.base_climatology is not None
        else (nzra_dir / "nzra_vcsn_climatology_evaluation.nc")
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    clim_path = out_dir / "vcsn_climatology_rainbc.nc"

    verified_sites_path = out_dir / "verified_wind_solar_sites.csv"
    if not verified_sites_path.exists():
        verified_sites_path = cat.roots["local"] / "verified_wind_solar_sites.csv"
    diag_points_path = nzra_dir / "nzra_vcsn_diagnostic_points.csv"
    core_path = nzra_dir / "nzra_daily_core.zarr"

    missing_inputs: list[str] = []
    if args.force_rebuild_rainbc or not clim_path.exists():
        if not base_clim_path.exists():
            missing_inputs.append(
                f"  - Base VCSN climatology (--base-climatology / VCSN_BASE_CLIMATOLOGY): {base_clim_path}"
            )
        missing_rain = [
            str(vcsn_path("rainfall_bc", yr, vcsn_root))
            for yr in YEARS
            if not vcsn_path("rainfall_bc", yr, vcsn_root).exists()
        ]
        if missing_rain:
            missing_inputs.append(
                f"  - VCSN annual rain_bc files ({len(missing_rain)} missing under {vcsn_root}, e.g. {missing_rain[0]})"
            )
    for label, path in (
        ("Verified wind/solar sites CSV", verified_sites_path),
        ("NZRA-VCSN diagnostic points CSV", diag_points_path),
        ("NZRA daily core Zarr store", core_path),
    ):
        if not path.exists():
            missing_inputs.append(f"  - {label}: {path}")
    for yr in CASE_YEARS:
        for var in ("wind", "tmin", "tmax", "solar", "rainfall_bc"):
            p = vcsn_path(var, yr, vcsn_root)
            if not p.exists():
                missing_inputs.append(f"  - VCSN {var} ({yr}): {p}")
    if missing_inputs:
        raise FileNotFoundError(
            "Missing required input(s) for build_vcsn_rainbc_evaluation.py:\n" + "\n".join(missing_inputs)
        )

    if args.force_rebuild_rainbc or not clim_path.exists():
        eval_ds = xr.open_dataset(base_clim_path).load()
        print("Computing 1990–2018 VCSN rain_bc climatology...", flush=True)
        vcsn_bc, bc_fallback = build_rain_bc_climatology(eval_ds, vcsn_root=vcsn_root)
        eval_ds["vcsn_rainfall_bc"] = ("cell", vcsn_bc)
        eval_ds["bias_rainfall_bc"] = ("cell", (eval_ds["nzra_rainfall"].values - vcsn_bc).astype(np.float32))
        eval_ds["vcsn_rainfall_bc_nearest_fallback"] = ("cell", bc_fallback)
        eval_ds.attrs["rainfall_bc_note"] = (
            "VCSN bias-corrected rainfall (VCSN_Rainbc5k, Tait et al. 2012) 1990–2018 annual totals, "
            "bilinearly interpolated to NZRA land cells with coastal nearest-finite fallback."
        )
        eval_ds.attrs["rainfall_bc_period"] = f"{YEARS.start}-{YEARS.stop - 1}"
        eval_ds.attrs["base_climatology_file"] = base_clim_path.name
        eval_ds.to_netcdf(clim_path)
    else:
        eval_ds = xr.open_dataset(clim_path).load()
        _validate_cached_climatology(eval_ds, base_clim_path)
        print(f"Using validated existing {clim_path.name}", flush=True)

    specs = [
        ("wind_speed_10m", "nzra_wind_speed_10m", "vcsn_wind_speed_10m", "m s-1"),
        ("temperature", "nzra_temperature", "vcsn_temperature", "degC"),
        ("rainfall", "nzra_rainfall", "vcsn_rainfall", "mm yr-1"),
        ("rainfall_bc", "nzra_rainfall", "vcsn_rainfall_bc", "mm yr-1"),
        ("surface_downward_shortwave", "nzra_surface_downward_shortwave", "vcsn_surface_downward_shortwave", "W m-2"),
    ]
    m_rows = []
    for var, nkey, vkey, unit in specs:
        m = eval_ds[nkey].values.astype(float)
        r = eval_ds[vkey].values.astype(float)
        fin = np.isfinite(m) & np.isfinite(r)
        diff = m[fin] - r[fin]
        m_rows.append({
            "variable": var,
            "units": unit,
            "n_cells": int(fin.sum()),
            "mean_nzra": float(m[fin].mean()),
            "mean_vcsn": float(r[fin].mean()),
            "mean_bias": float(diff.mean()),
            "mae": float(np.abs(diff).mean()),
            "rmse": float(np.sqrt((diff ** 2).mean())),
            "pattern_correlation": float(np.corrcoef(m[fin], r[fin])[0, 1]),
        })
    metrics_df = pd.DataFrame(m_rows)
    metrics_df.to_csv(out_dir / "vcsn_climatology_metrics.csv", index=False)

    t0 = time.time()
    print("Extracting 2011 & 2013 daily NZRA vs VCSN (wind, temp, shortwave, rain_bc)...", flush=True)
    core = xr.open_zarr(core_path, consolidated=True, chunks=None)
    points = build_evaluation_points(
        core,
        verified_sites_path=verified_sites_path,
        diag_points_path=diag_points_path,
        vcsn_root=vcsn_root,
    )
    points.to_csv(out_dir / "vcsn_evaluation_points.csv", index=False)

    cells = points["nzra_cell"].to_numpy(dtype=int)
    var_specs = [
        ("wind_speed_10m", "m s-1"),
        ("temperature", "degC"),
        ("surface_downward_shortwave", "W m-2"),
        ("rainfall", "mm d-1"),
    ]
    daily_rows = []
    for year in CASE_YEARS:
        nz = core[[v for v, _ in var_specs]].sel(time=slice(f"{year}-01-01", f"{year}-12-31")).isel(cell=cells).load()
        vc = extract_vcsn_series(year, points, vcsn_root=vcsn_root)
        nd = pd.DatetimeIndex(nz.time.values).normalize()
        n_lookup = pd.Series(np.arange(len(nd)), index=nd)
        for var, unit in var_specs:
            vd, v_arr = vc[var]
            common = nd.intersection(vd)
            ni = n_lookup.loc[common].to_numpy()
            vi = pd.Series(np.arange(len(vd)), index=vd).loc[common].to_numpy()
            nz_arr = nz[var].isel(time=ni).values.astype(float)
            if var == "temperature":
                nz_arr = nz_arr - 273.15
            vc_arr = v_arr[vi, :]
            for p_idx, p in points.iterrows():
                for k, dt in enumerate(common):
                    daily_rows.append({
                        "date": dt, "year": year,
                        "point_type": p.point_type, "point_name": p.point_name,
                        "elevation_m": p.vcsn_elevation_m,
                        "variable": var, "units": unit,
                        "nzra": nz_arr[k, p_idx], "vcsn": vc_arr[k, p_idx],
                    })
        print(f"  Completed {year} in {time.time()-t0:.1f}s", flush=True)
    daily_df = pd.DataFrame(daily_rows)
    daily_df.to_parquet(out_dir / "vcsn_site_daily_all.parquet", index=False)

    stat_rows = []
    for (year, ptype, pname, var, unit), grp in daily_df.groupby(
        ["year", "point_type", "point_name", "variable", "units"], sort=False
    ):
        ok = grp.dropna(subset=["nzra", "vcsn"])
        diff = ok["nzra"].to_numpy() - ok["vcsn"].to_numpy()
        stat_rows.append({
            "year": year, "point_type": ptype, "point_name": pname,
            "variable": var, "units": unit, "n_days": len(ok),
            "pearson_r": float(ok["nzra"].corr(ok["vcsn"])),
            "bias": float(diff.mean()),
            "rmse": float(np.sqrt((diff ** 2).mean())),
            "mae": float(np.abs(diff).mean()),
        })
    stats_df = pd.DataFrame(stat_rows)
    stats_df.to_csv(out_dir / "vcsn_site_daily_stats.csv", index=False)
    print(f"Saved {len(daily_df)} daily rows and {len(stats_df)} stats in {time.time()-t0:.1f}s.", flush=True)
    print("\n=== 2013 URBAN DAILY STATS (all 4 variables) ===", flush=True)
    print(stats_df[(stats_df.year == 2013) & (stats_df.point_type == "urban")].to_string(index=False), flush=True)
    print("\n=== 2013 VERIFIED WIND FARMS DAILY STATS ===", flush=True)
    print(stats_df[(stats_df.year == 2013) & (stats_df.point_type == "sites")].to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
