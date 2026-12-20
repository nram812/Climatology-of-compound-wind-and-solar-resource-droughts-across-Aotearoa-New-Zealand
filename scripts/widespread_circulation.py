"""NZRA land circulation anomalies at the dates of the published widespread events."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from renewable_figures.catalog import Catalog


def main():
    cat = Catalog()
    core = cat.open("core", chunks=None).sel(time=slice("1990", "2018"))
    original = cat.open("widespread")
    events = cat.table("widespread_events")
    for coord in ["latitude", "longitude", "x_index", "y_index"]:
        np.testing.assert_array_equal(core[coord], original[coord])
    dates = core.time.to_index()
    assert dates.equals(pd.date_range("1990-01-01", "2018-12-31"))
    months = dates.month.to_numpy() - 1
    cases = dates.get_indexer(original.case_peak_date.values)
    groups = [dates.get_indexer(events.loc[events.resource == r, "peak_date"])
              for r in original.resource.values]
    np.testing.assert_array_equal(list(map(len, groups)), original.widespread_event_count)
    for case, group in zip(cases, groups):
        assert min(group) >= 0 and case in group
    result = original[[]].assign_coords(resource=original.resource, cell=original.cell).load()
    fields = {"mslp": ("Pa", "hPa", 0.01), "u10": ("m s-1", "m s-1", 1),
              "v10": ("m s-1", "m s-1", 1)}
    shape = (len(groups), core.sizes["cell"])

    def compute(var):
        field = core[var]
        assert field.units == fields[var][0]
        case = np.empty(shape, 'f4')
        composite = np.empty_like(case)
        count = np.empty(shape, 'i2')
        for start in range(0, shape[1], 2048):
            cells = slice(start, start + 2048)
            data = field.isel(cell=cells).values
            normal = np.stack([np.nanmean(data[months == m], axis=0, dtype='f8')
                               for m in range(12)])
            case[:, cells] = (data[cases] - normal[months[cases]]) * fields[var][2]
            for i, group in enumerate(groups):
                delta = data[group] - normal[months[group]]
                count[i, cells] = np.isfinite(delta).sum(axis=0)
                composite[i, cells] = np.nanmean(delta, axis=0) * fields[var][2]
            if start % 20480 == 0:
                print(var, start, count[:, cells].min(axis=1), flush=True)
        assert np.isfinite(case).all() and np.isfinite(composite).all()
        return var, case, composite, count

    with ThreadPoolExecutor(max_workers=3) as pool:
        for var, case, composite, count in pool.map(compute, fields):
            print(var, 'min and max counts', count.min(axis=1), count.max(axis=1))
            for key, values in [('case_anomaly', case), ('widespread_composite_anomaly', composite),
                                ('widespread_composite_n_days', count)]:
                result[var + '_' + key] = (('resource', 'cell'), values,
                                           {'units': 'days' if values is count else fields[var][1]})
    result.attrs['description'] = ('Daily mean sea-level pressure and 10 m eastward and northward '
                                   'wind component anomalies from 1990–2018 calendar-month means. '
                                   'One earliest maximum per episode. NZRA land cells only.')
    result.to_netcdf(cat.path('widespread_circulation'))


if __name__ == '__main__':
    main()
