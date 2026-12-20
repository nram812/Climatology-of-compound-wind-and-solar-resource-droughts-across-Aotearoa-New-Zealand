#!/usr/bin/env python
"""Stage 1.1: Build the 1.5-km onshore New Zealand land mask from a sample NZRA file.

Reads one raw NZRA solar file to obtain the rotated-pole lat/lon grid within
New Zealand's bounding box (166--179 E, 47.5--34.0 S), masks cells intersecting
Natural Earth 10m land polygons, and writes ``nzra_onshore_mask.nc``.

Typical runtime: < 1 minute interactively (< 4 GB RAM).
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import cartopy.io.shapereader as shpreader
import numpy as np
import shapely
from shapely.ops import unary_union
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from pipeline.common import (
    DOMAIN_BBOX,
    discover_nzra_files,
    load_catalog,
    open_nzra_product,
    write_netcdf_atomically,
)


def build_land_mask(sample_grid: xr.DataArray) -> xr.DataArray:
    """Return a uint8 onshore land mask matching ``sample_grid`` coordinates."""
    lon_min, lon_max, lat_min, lat_max = DOMAIN_BBOX
    sub = sample_grid.sel(longitude=slice(lon_min, lon_max), latitude=slice(lat_min, lat_max))
    land_path = shpreader.natural_earth(resolution="10m", category="physical", name="land")
    land_geom = unary_union(list(shpreader.Reader(land_path).geometries()))
    lon2d, lat2d = np.meshgrid(sub.longitude.values, sub.latitude.values)
    values = shapely.contains_xy(land_geom, lon2d, lat2d).astype("uint8")
    return xr.DataArray(
        values,
        dims=("latitude", "longitude"),
        coords={"latitude": sub.latitude, "longitude": sub.longitude},
        name="onshore",
        attrs={
            "source": "Natural Earth 10m physical land polygons",
            "domain": f"onshore New Zealand within bbox {DOMAIN_BBOX}",
        },
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=None, help="Path to datasets.yaml")
    args = parser.parse_args()

    cat = load_catalog(args.config)
    sample_files = discover_nzra_files(cat.roots["raw"], "solar")[:1]
    sample = open_nzra_product(sample_files, "solar", chunks={})
    try:
        mask = build_land_mask(sample.isel(time=0))
        output = cat.roots["nzra"] / "nzra_onshore_mask.nc"
        write_netcdf_atomically(mask, output)
        print(f"Saved onshore mask ({int(mask.sum()):,} land cells) to {output}")
    finally:
        sample.close()


if __name__ == "__main__":
    main()
