"""All four seasons (DJF, MAM, JJA, SON) widespread events, one first maximum per episode in 1990–2018."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from renewable_figures.catalog import Catalog

SEASONS = {'DJF': (12, 1, 2), 'MAM': (3, 4, 5), 'JJA': (6, 7, 8), 'SON': (9, 10, 11)}
SUFFIX = '_widespread_composite_anomaly'


def selection(cat):
    annual = cat.open('widespread')
    events = cat.table('widespread_events')
    days = pd.date_range(*cat.provenance['era5_synoptic']['study_days_nzst'])
    groups = []
    for r in annual.resource.values:
        peaks = events.loc[events.resource == r, 'peak_date']
        assert peaks.is_unique and peaks.isin(days).all()
        groups.append(days.get_indexer(peaks))
    np.testing.assert_array_equal(list(map(len, groups)), annual.widespread_event_count)
    samples = [g[days[g].month.isin(months)] for months in SEASONS.values() for g in groups]
    counts = np.array(list(map(len, samples))).reshape(len(SEASONS), len(groups))
    if (counts == 0).any():
        raise ValueError('Missing seasonal sample')
    seasonal = xr.Dataset(coords={'season': list(SEASONS), 'resource': annual.resource.values,
                                  'widespread_event_count': (('season', 'resource'), counts)})
    seasonal['single_peak_date'] = (('season', 'resource'), np.array([
        days[g[0]].to_datetime64() if len(g) == 1 else np.datetime64('NaT', 'ns')
        for g in samples]).reshape(counts.shape))
    seasonal.attrs['selection'] = ('All 1990–2018 peaks by local calendar month. One earliest maximum '
                                   'per episode. Anomalies against the matching 1990–2018 calendar month.')
    print(seasonal.widespread_event_count.values, flush=True)
    return days, groups + samples, seasonal


def land(cat):
    days, groups, result = selection(cat)
    nres = result.sizes['resource']
    core = cat.open('core', chunks=None).sel(time=slice(days[0], days[-1]))
    assert core.time.to_index().equals(days)
    annual = cat.open('widespread')
    for kind in ('rainfall', 'temperature', 'circulation'):
        annual = annual.merge(cat.open('widespread_'+kind), join='exact', compat='no_conflicts')
    np.testing.assert_array_equal(result.resource, annual.resource)
    for k in ['latitude', 'longitude', 'x_index', 'y_index']:
        np.testing.assert_array_equal(annual[k], core[k])
        result.coords[k] = ('cell', core[k].values)
    result.coords['cell'] = annual.cell.values
    fields = ['wind_speed_100m', 'surface_downward_shortwave', 'temperature', 'rainfall', 'mslp', 'u10', 'v10']
    months = days.month.to_numpy()-1
    n = core.sizes['cell']

    def calculate(key):
        var = core[key]
        maps = np.empty((len(groups), n), dtype='f4')
        normals = np.empty((len(groups), n), dtype='f4') if key == 'rainfall' else None
        for start in range(0, n, 2048):
            col = slice(start, start+2048)
            values = var.isel(cell=col).values
            normal = np.stack([np.nanmean(values[months == i], axis=0, dtype='f8') for i in range(12)])
            for j, idx in enumerate(groups):
                delta = values[idx] - normal[months[idx]]
                if not np.isfinite(delta).all():
                    raise ValueError(f'Missing {key} peak data at {start}')
                maps[j, col] = delta.mean(axis=0) * (0.01 if key == 'mslp' else 1.)
                if normals is not None:
                    normals[j, col] = normal[months[idx]].mean(axis=0)
            if start % 40960 == 0:
                print(key, start, flush=True)
        return key, maps, normals

    with ThreadPoolExecutor(max_workers=3) as pool:
        for key, maps, normals in pool.map(calculate, fields):
            error = abs(maps[:nres]-annual[key + SUFFIX].values)
            print(key, 'max annual discrepancy', error.max(), flush=True)
            # Original wind and radiation maps use float32 monthly reductions.
            np.testing.assert_allclose(maps[:nres], annual[key + SUFFIX].values, rtol=0, atol=.002)
            unit = {'mslp': 'hPa', 'temperature': 'degC'}.get(key, core[key].units)
            result[key + SUFFIX] = (('season', 'resource', 'cell'), maps[nres:].reshape(len(SEASONS), nres, n), {'units': unit})
            if normals is not None:
                result[key + '_widespread_composite_normal'] = (
                    ('season', 'resource', 'cell'),
                    normals[nres:].reshape(len(SEASONS), nres, n),
                    {'units': unit},
                )
    result.to_netcdf(cat.path('seasonal_peak_land'))


def circulation(cat):
    from widespread_era5 import archive_metadata, era5_maps

    days, groups, result = selection(cat)
    nres = result.sizes['resource']
    annual = cat.open('widespread_era5')
    np.testing.assert_array_equal(result.resource, annual.resource)
    weights = np.zeros((len(groups), len(days)))
    for row, idx in zip(weights, groups):
        row[idx] = 1 / len(idx)
    for key, spec, era, maps in era5_maps(cat, weights):
        result = result.assign_coords(latitude=era.latitude.values, longitude=era.longitude.values)
        data = xr.DataArray(maps[:nres], dims=('resource', 'latitude', 'longitude'),
                            coords={'latitude':era.latitude, 'longitude':era.longitude})
        check = data.sel(latitude=annual.latitude, longitude=annual.longitude)
        np.testing.assert_allclose(check.values, annual[key + SUFFIX].values, atol=1e-5, rtol=0)
        result[key + SUFFIX] = (('season', 'resource', 'latitude', 'longitude'),
                              maps[nres:].reshape(len(SEASONS), nres, *maps.shape[1:]).astype('f4'),
                              {'units': spec['output_units']})
    result.attrs.update(archive_metadata(cat))
    result.sel(latitude=annual.latitude, longitude=annual.longitude).to_netcdf(cat.path('seasonal_peak_era5'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('source', choices=['land', 'era5'])
    args = parser.parse_args()
    (land if args.source == 'land' else circulation)(Catalog())
