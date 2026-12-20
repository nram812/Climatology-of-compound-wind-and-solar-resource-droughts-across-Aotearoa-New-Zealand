"""Rebuild historical slopes and bootstrap intervals at native NZRA land cells."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from renewable_figures.catalog import Catalog, ROOT
from renewable_figures.historical import METRICS, trend_interval


def cell_block(task):
    config, start, stop, wind_p25, solar_p25 = task
    cat = Catalog(config)
    dates = pd.date_range("1990-01-01", "2018-12-31", freq="D")
    with cat.open("core", chunks=None) as core:
        slab = core.sel(time=slice(dates[0], dates[-1])).isel(cell=slice(start, stop))
        if not dates.equals(pd.DatetimeIndex(slab.time.values)):
            raise ValueError("Expected complete daily calendar from 1990 through 2018")
        wind = slab.wind_speed_100m.transpose("time", "cell").values
        solar = slab.surface_downward_shortwave.transpose("time", "cell").values
    years = np.unique(dates.year)
    annual = np.empty((len(years), len(METRICS), stop-start))
    for i, year in enumerate(years):
        selected = dates.year == year
        w, s = wind[selected], solar[selected]
        vw, vs = np.isfinite(w), np.isfinite(s)
        if ((vw & vs).sum(axis=0) < 0.9 * len(w)).any():
            raise ValueError(f"Inadequate cell-year coverage in [{start}, {stop}) for {year}")
        low_w, low_s = vw & (w < wind_p25), vs & (s < solar_p25)
        annual[i] = [np.nanmean(w, axis=0, dtype=np.float64),
                     np.nanmean(s, axis=0, dtype=np.float64),
                     low_w.sum(axis=0), low_s.sum(axis=0), (low_w & low_s).sum(axis=0)]
    result = np.empty((3, len(METRICS), stop-start), dtype=np.float32)
    for m in range(len(METRICS)):
        for offset in range(0, stop-start, 192):
            part = slice(offset, offset+192)
            result[:, m, part] = trend_interval(years, annual[:, m, part])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "config/datasets.yaml")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    cat = Catalog(args.config)
    with cat.open("daily") as daily:
        t = daily.threshold.sel(threshold_family="annual_p25", threshold_season="ANN")
        cutoffs = [t.sel(threshold_resource=r).item() for r in ("wind", "solar")]
    with cat.open("core", chunks=None) as core:
        coords = {k: core[k].load() for k in ("cell", "latitude", "longitude", "x_index", "y_index")}
    n = len(coords["cell"])
    tasks = [(args.config, i, min(i+2048, n), *cutoffs) for i in range(0, n, 2048)]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        slopes, low, high = np.concatenate(list(pool.map(cell_block, tasks)), axis=2)
    out = xr.Dataset(
        {k: (("metric", "cell"), v) for k, v in (("per_decade", slopes), ("low", low), ("high", high))},
        coords={**coords, "metric": list(METRICS)},
        attrs={"period": "1990-2018", "minimum_joint_annual_coverage": 0.90,
               "wind_threshold_m_s": cutoffs[0], "solar_threshold_W_m2": cutoffs[1],
               "interval": "95% pointwise circular residual bootstrap, 3-year blocks, 5000 draws",
               "units_by_metric": "m/s, W/m2, wind days, solar days, compound days; all per decade"},
    )
    path = cat.path("grid_trends")
    tmp = path.with_suffix(".partial.nc")
    out.to_netcdf(tmp, encoding={k: {"zlib": True} for k in out.data_vars})
    tmp.replace(path)
    print(f"Wrote {len(METRICS)} trends at {n} land cells to {path}")


if __name__ == "__main__":
    main()
