"""Wind direction and humidity at one central land cell per reporting region."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from renewable_figures.catalog import Catalog

cat = Catalog()
regions = cat.open('regions')
core = cat.open('core', chunks=None).sel(time=slice('1990', '2018'))
series = pd.DataFrame(index=core.time.to_index())
for i, name in enumerate(regions.region.values):
    cells = np.flatnonzero(regions.reporting_region.values == i)
    lat, lon = regions.latitude.values[cells], regions.longitude.values[cells]
    distance = (lat-lat.mean())**2 + ((lon-lon.mean())*np.cos(np.deg2rad(lat.mean())))**2
    cell = cells[distance.argmin()]
    for var in ['v10', 'humidity']:
        series[f'{var}_{name}'] = core[var].isel(cell=cell).values
    print(name, cell, flush=True)
series.to_csv(cat.roots['local'] / 'widespread_flow_daily.csv', index_label='date')
