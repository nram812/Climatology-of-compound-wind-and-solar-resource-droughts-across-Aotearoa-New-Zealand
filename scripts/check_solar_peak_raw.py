"""Verify the 2002 solar peak directly against the half-hour files."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from renewable_figures.catalog import Catalog

cat = Catalog()
day = pd.Timestamp(cat.open('widespread').case_peak_date.sel(resource='solar').item())
core = cat.open('core', chunks=None).sel(time=day)
manifest = cat.table('input_manifest')
cycles = pd.to_datetime(manifest.reference_time_utc, utc=True).dt.tz_localize(None)
for v, key in [('temperature', 'mean_sfc_temp'), ('rainfall', 'sum_rain_amount')]:
    paths = manifest.loc[(manifest['product'] == v) &
                         cycles.between(day - pd.Timedelta(hours=18), day + pd.Timedelta(hours=6)), 'path']
    samples = {}
    for path in paths:
        with xr.open_dataset(path) as ds:
            assert (ds.time_bnd.values[:, 1] == ds.time.values).all()
            times = ds.time.to_index() + pd.Timedelta(hours=12)
            y = ds.latitude.to_index().get_indexer(core.latitude.values, method='nearest', tolerance=0.0001)
            x = ds.longitude.to_index().get_indexer(core.longitude.values, method='nearest', tolerance=0.0001)
            assert min(y.min(), x.min()) >= 0
            values = ds[key].values
            for i, t in enumerate(times):
                if day <= t <= day + pd.Timedelta(days=1):
                    samples[t] = values[i, y, x]
    obs = np.stack([samples[t] for t in pd.date_range(day, periods=49, freq='30min')])
    reduce = np.mean if v == 'temperature' else np.sum
    archive = reduce(obs[:-1], axis=0, dtype=float)
    midnight = reduce(obs[1:], axis=0, dtype=float)
    error = np.abs(archive - core[v].values)
    print(v, 'max archive error', error.max(), 'midnight adjustment, land mean', (midnight-archive).mean(), flush=True)
    assert error.max() < 0.001
