#!/usr/bin/env python
"""Stage 2.3: Compute seasonal (DJF, MAM, JJA, SON, ANN) gridded drought frequencies.

Applies the fixed national P25 thresholds to every NZRA land cell for each
season over 1990--2018 and writes ``seasonal_drought_frequency.nc`` (used by
Figure 5 of the manuscript).

Typical runtime: ~1 minute interactively (< 4 GB RAM).
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from pipeline.common import STUDY_END, STUDY_START, load_catalog, write_netcdf_atomically

SEASONS: dict[str, tuple[int, ...]] = {
    "ANN": tuple(range(1, 13)),
    "DJF": (12, 1, 2),
    "MAM": (3, 4, 5),
    "JJA": (6, 7, 8),
    "SON": (9, 10, 11),
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--block-cells", type=int, default=4096)
    parser.add_argument("--config", type=Path, default=None)
    args = parser.parse_args()

    cat = load_catalog(args.config)
    daily = cat.open("daily")
    th = daily.threshold.sel(threshold_family="annual_p25", threshold_season="ANN")
    tw = float(th.sel(threshold_resource="wind").item())
    ts = float(th.sel(threshold_resource="solar").item())

    core = cat.open("core", chunks=None).sel(time=slice(STUDY_START, STUDY_END))
    months = core.time.dt.month.values
    masks = {s: np.isin(months, m) for s, m in SEASONS.items()}
    names = list(SEASONS)
    ncell = core.sizes["cell"]

    out = {r: np.empty((len(names), ncell), dtype="f4") for r in ("wind", "solar", "compound")}
    for start in range(0, ncell, args.block_cells):
        sl = slice(start, min(start + args.block_cells, ncell))
        w = core.wind_speed_100m.isel(cell=sl).values
        s = core.surface_downward_shortwave.isel(cell=sl).values
        wv, sv = np.isfinite(w), np.isfinite(s)
        cv = wv & sv
        wf, sf, cf = wv & (w < tw), sv & (s < ts), cv & (w < tw) & (s < ts)
        for i, sname in enumerate(names):
            m = masks[sname]
            out["wind"][i, sl] = 100.0 * wf[m].sum(axis=0) / wv[m].sum(axis=0)
            out["solar"][i, sl] = 100.0 * sf[m].sum(axis=0) / sv[m].sum(axis=0)
            out["compound"][i, sl] = 100.0 * cf[m].sum(axis=0) / cv[m].sum(axis=0)

    ds = xr.Dataset(
        {f"{r}_drought_frequency_pct": (("season", "cell"), out[r], {"units": "%"}) for r in out},
        coords={
            "season": names,
            "cell": core.cell.values,
            "latitude": ("cell", core.latitude.values.astype("float32")),
            "longitude": ("cell", core.longitude.values.astype("float32")),
            "x_index": ("cell", core.x_index.values.astype("int16")),
            "y_index": ("cell", core.y_index.values.astype("int16")),
        },
        attrs={"period": f"{STUDY_START} to {STUDY_END}", "wind_threshold_m_s-1": tw, "solar_threshold_W_m-2": ts},
    )
    write_netcdf_atomically(ds, cat.path("seasonal_drought_frequency"))
    print(f"Saved seasonal drought frequencies to {cat.path('seasonal_drought_frequency')}")


if __name__ == "__main__":
    main()
