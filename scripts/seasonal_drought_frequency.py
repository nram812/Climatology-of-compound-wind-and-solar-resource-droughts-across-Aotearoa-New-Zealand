"""Compute 1990–2018 seasonal (DJF, MAM, JJA, SON, ANN) grid-cell drought frequencies."""
from pathlib import Path
import sys

import numpy as np
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from renewable_figures.catalog import Catalog

SEASONS = {
    "ANN": tuple(range(1, 13)),
    "DJF": (12, 1, 2),
    "MAM": (3, 4, 5),
    "JJA": (6, 7, 8),
    "SON": (9, 10, 11),
}


def main():
    cat = Catalog()
    dur = cat.open("duration")
    daily = cat.open("daily")
    thresholds = daily.threshold.sel(threshold_family="annual_p25", threshold_season="ANN")
    tw = float(thresholds.sel(threshold_resource="wind").item())
    ts = float(thresholds.sel(threshold_resource="solar").item())

    core = cat.open("core", chunks=None).sel(time=slice("1990-01-01", "2018-12-31"))
    np.testing.assert_array_equal(core.cell.values, dur.cell.values)
    months = core.time.dt.month.values
    masks = {s: np.isin(months, m) for s, m in SEASONS.items()}
    season_names = list(SEASONS)
    n_cells = core.sizes["cell"]

    out = {
        r: np.empty((len(season_names), n_cells), dtype="f4")
        for r in ("wind", "solar", "compound")
    }
    w_var = core["wind_speed_100m"]
    s_var = core["surface_downward_shortwave"]

    for start in range(0, n_cells, 4096):
        col = slice(start, start + 4096)
        w_vals = w_var.isel(cell=col).values
        s_vals = s_var.isel(cell=col).values
        w_valid = np.isfinite(w_vals)
        s_valid = np.isfinite(s_vals)
        c_valid = w_valid & s_valid
        w_flag = w_valid & (w_vals < tw)
        s_flag = s_valid & (s_vals < ts)
        c_flag = w_flag & s_flag
        for i, sname in enumerate(season_names):
            m = masks[sname]
            out["wind"][i, col] = 100.0 * w_flag[m].sum(axis=0) / w_valid[m].sum(axis=0)
            out["solar"][i, col] = 100.0 * s_flag[m].sum(axis=0) / s_valid[m].sum(axis=0)
            out["compound"][i, col] = 100.0 * c_flag[m].sum(axis=0) / c_valid[m].sum(axis=0)
        if start % 40960 == 0:
            print(f"cells {start}/{n_cells}", flush=True)

    # Cross-check ANN against duration product
    for r in ("wind", "solar", "compound"):
        ref = dur[f"{r}_drought_probability"].values * 100.0
        max_diff = np.nanmax(np.abs(out[r][0] - ref))
        print(f"{r} ANN max abs diff vs duration (%): {max_diff:.6f}", flush=True)
        np.testing.assert_allclose(out[r][0], ref, rtol=0, atol=0.05)

    ds = xr.Dataset(
        data_vars={
            f"{r}_drought_frequency_pct": (("season", "cell"), out[r], {"units": "%"})
            for r in ("wind", "solar", "compound")
        },
        coords={
            "season": season_names,
            "cell": dur.cell.values,
            "latitude": ("cell", dur.latitude.values),
            "longitude": ("cell", dur.longitude.values),
            "x_index": ("cell", dur.x_index.values),
            "y_index": ("cell", dur.y_index.values),
        },
        attrs={
            "description": (
                "1990-2018 seasonal and annual drought day percentage at NZRA land cells "
                f"using fixed annual P25 thresholds (T_W={tw:.4f} m/s, T_S={ts:.4f} W/m^2)."
            )
        },
    )
    ds.to_netcdf(cat.path("seasonal_drought_frequency"))
    print("Saved", cat.path("seasonal_drought_frequency"), flush=True)


if __name__ == "__main__":
    main()
