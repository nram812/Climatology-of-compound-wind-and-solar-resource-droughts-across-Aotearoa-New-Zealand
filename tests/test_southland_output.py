"""Independent checks of Figure S20 against daily operating-region and site data."""
import numpy as np
import pandas as pd

from renewable_figures.catalog import Catalog
from renewable_figures.supplement import southland_cases


def test_southland_selection_and_series():
    cat = Catalog()
    ds = cat.open('output_regions', chunks=None).sel(time=slice('1990', '2018'))
    days = ds.time.to_index()
    assert days.equals(pd.date_range('1990-01-01', '2018-12-31'))
    deficits = {r: t - ds[r + '_cf'].transpose('region', 'time').values.astype(float)
                for r, t in [('wind', .10), ('solar', .05)]}
    sites = cat.open('site_daily', chunks=None).swap_dims({'site': 'asset_id'})
    members = cat.table('sites').query("region_id == 'OIR-05'")
    for event, local, regional in southland_cases(cat):
        # Reconstruct all qualifying spells without using the output catalogue.
        shortfalls = [d for r, d in deficits.items() if event.resource in (r, 'compound')]
        candidates = []
        for i, active in enumerate(np.all(np.array(shortfalls) > 0, axis=0)):
            edges = np.flatnonzero(np.diff(np.r_[False, active, False]))
            for a, b in edges.reshape(-1, 2):
                if b - a >= 3:
                    score = sum(d[i, a:b].sum() for d in shortfalls)
                    candidates.append((score, ds.region.values[i], days[a], days[b - 1]))
        score, region, start, end = max(candidates)
        assert (region, start, end) == ('OIR-05', event.start, event.end)
        np.testing.assert_allclose(score, event.cumulative_cf_deficit, atol=1e-6)
        point = 'EA-DIST-15' if event.resource == 'solar' else 'EA-ONS-031'
        subset = sites.sel(time=local.time)
        for key in ('wind_cf', 'solar_cf', 'wind_speed_100m', 'surface_downward_shortwave'):
            np.testing.assert_allclose(local[key], subset[key].sel(asset_id=point))
        for r in ('wind', 'solar'):
            assets = members[members.resource == r]
            cf = subset[r + '_cf'].sel(asset_id=assets.asset_id.tolist()).transpose('time', 'asset_id')
            expected = np.average(cf.values, axis=1, weights=assets.capacity_mw.to_numpy())
            np.testing.assert_allclose(regional[r + '_cf'], expected, atol=1e-6)
