"""Spatial means of VCSN temperature extremes on the supplied file dates."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from renewable_figures.catalog import Catalog

root = Catalog().roots["vcsn"]
series = []
for year in range(1990, 2019):
    daily = pd.DataFrame(index=pd.date_range(f'{year}-01-01', f'{year}-12-31'))
    for v in ['tmin', 'tmax']:
        with xr.open_dataset(root / v / f'VCSN_{v.capitalize()}5k_{year}.nc') as ds:
            assert ds.time.to_index().normalize().equals(daily.index)
            assert ds[v].units == '[K]'
            t = ds[v].values
            assert np.nanmin(t) > 200 and np.nanmax(t) < 330
            daily[v] = np.nanmean(t, axis=(1, 2)) - 273.15
            del t
    series.append(daily)
    if year % 5 == 0:
        print(year, daily.mean(), flush=True)
pd.concat(series).to_csv(Path(__file__).resolve().parents[1] / 'data/widespread_vcsn_daily.csv', index_label='date')
