#!/usr/bin/env python
"""Stage 2.2: Compute gridded drought probability, mean annual longest spell and record longest spell.

Evaluates all 158,932 NZRA land cells in bounded blocks (8,192 cells per block)
using the fixed national P25 thresholds from Stage 2.1. Missing days terminate
runs; annual spells reset at calendar-year boundaries while record spells span
the full 1990--2018 archive.

Typical runtime: ~2 minutes interactively (< 6 GB RAM).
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


def longest_run(flags: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Return each cell's longest uninterrupted drought spell; missing days end spells."""
    current = np.zeros(flags.shape[1], dtype=np.uint16)
    longest = np.zeros(flags.shape[1], dtype=np.uint16)
    for day in range(flags.shape[0]):
        current = np.where(valid[day] & flags[day], current + 1, 0)
        longest = np.maximum(longest, current)
    return longest


def mean_annual_longest_spell(flags: np.ndarray, valid: np.ndarray, years: np.ndarray) -> np.ndarray:
    """Return the mean across calendar years of each year's longest drought spell."""
    totals = np.zeros(flags.shape[1], dtype=np.float64)
    counts = np.zeros(flags.shape[1], dtype=np.uint16)
    for yr in np.unique(years):
        sel = years == yr
        eligible = valid[sel].any(axis=0)
        ann_max = longest_run(flags[sel], valid[sel])
        totals[eligible] += ann_max[eligible]
        counts[eligible] += 1
    return np.divide(
        totals, counts, out=np.full(flags.shape[1], np.nan, dtype=np.float64), where=counts > 0
    ).astype(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--block-cells", type=int, default=8192)
    parser.add_argument("--config", type=Path, default=None)
    args = parser.parse_args()

    cat = load_catalog(args.config)
    daily = cat.open("daily")
    th = daily.threshold.sel(threshold_family="annual_p25", threshold_season="ANN")
    tw = float(th.sel(threshold_resource="wind").item())
    ts = float(th.sel(threshold_resource="solar").item())

    core = cat.open("core", chunks=None).sel(time=slice(STUDY_START, STUDY_END))
    years = pd.DatetimeIndex(core.time.values).year.to_numpy()
    ncell = core.sizes["cell"]

    prob = {r: np.full(ncell, np.nan, dtype=np.float32) for r in ("wind", "solar", "compound")}
    mean_ann = {r: np.full(ncell, np.nan, dtype=np.float32) for r in prob}
    rec_max = {r: np.zeros(ncell, dtype=np.uint16) for r in prob}

    for start in range(0, ncell, args.block_cells):
        stop = min(start + args.block_cells, ncell)
        w = core.wind_speed_100m.isel(cell=slice(start, stop)).values
        s = core.surface_downward_shortwave.isel(cell=slice(start, stop)).values
        wv, sv = np.isfinite(w), np.isfinite(s)
        cv = wv & sv
        flags = {"wind": wv & (w < tw), "solar": sv & (s < ts), "compound": cv & (w < tw) & (s < ts)}
        valids = {"wind": wv, "solar": sv, "compound": cv}
        for res in ("wind", "solar", "compound"):
            vsum = valids[res].sum(axis=0)
            prob[res][start:stop] = np.divide(
                flags[res].sum(axis=0), vsum, out=np.full(stop - start, np.nan), where=vsum > 0
            )
            mean_ann[res][start:stop] = mean_annual_longest_spell(flags[res], valids[res], years)
            rec_max[res][start:stop] = longest_run(flags[res], valids[res])

    out = xr.Dataset(
        coords={
            "cell": core.cell.values,
            "latitude": ("cell", core.latitude.values.astype("float32")),
            "longitude": ("cell", core.longitude.values.astype("float32")),
            "x_index": ("cell", core.x_index.values.astype("int16")),
            "y_index": ("cell", core.y_index.values.astype("int16")),
        },
        attrs={
            "period": f"{STUDY_START} to {STUDY_END}",
            "wind_threshold_m_s-1": tw,
            "solar_threshold_W_m-2": ts,
        },
    )
    for res in ("wind", "solar", "compound"):
        out[f"{res}_drought_probability"] = ("cell", prob[res], {"units": "1"})
        out[f"{res}_mean_annual_longest_spell_days"] = ("cell", mean_ann[res], {"units": "day"})
        out[f"{res}_record_longest_spell_days"] = ("cell", rec_max[res], {"units": "day"})

    write_netcdf_atomically(out, cat.path("duration"))
    print(f"Saved gridded drought duration metrics to {cat.path('duration')}")


if __name__ == "__main__":
    main()
