"""Build peak-day temperature or rainfall anomalies with the original NZRA event definition."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from renewable_figures.catalog import Catalog


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("variable", choices=["temperature", "rainfall"], nargs="?", default="temperature")
    variable = parser.parse_args().variable
    cat = Catalog()
    source = cat.open("widespread")
    events = cat.table("widespread_events")
    core = cat.open("core", chunks=None).sel(time=slice("1990", "2018"))
    field = core[variable]
    assert field.units == ("K" if variable == "temperature" else "mm")
    daily_sum = np.zeros(field.sizes["time"])
    daily_count = np.zeros(field.sizes["time"], dtype=int)
    for name in ("latitude", "longitude"):
        np.testing.assert_array_equal(source[name], field[name])
    dates = field.time.to_index()
    assert dates.equals(pd.date_range("1990-01-01", "2018-12-31"))
    groups = []
    for resource in source.resource.values:
        ds = source.sel(resource=resource)
        peaks = pd.DatetimeIndex(events.loc[events.resource == resource, "peak_date"])
        assert len(peaks) == ds.widespread_event_count.item()
        assert pd.Timestamp(ds.case_peak_date.item()) in peaks
        groups.append(dates.get_indexer(peaks))
        assert min(groups[-1]) >= 0
    cases = dates.get_indexer(source.case_peak_date.values)
    shape = (len(groups), field.sizes["cell"])
    case = np.empty(shape, "f4")
    composite = np.empty_like(case)
    case_normal = np.empty_like(case) if variable == "rainfall" else None
    composite_normal = np.empty_like(case) if variable == "rainfall" else None
    counts = np.empty(shape, "i2")
    months = dates.month.to_numpy() - 1
    for start in range(0, shape[1], 2048):
        cells = slice(start, start + 2048)
        values = field.isel(cell=cells).values
        complete = core[variable + "_complete_day"].isel(cell=cells).values
        np.testing.assert_array_equal(np.isfinite(values), complete)
        daily_sum += np.nansum(values, axis=1, dtype="f8")
        daily_count += complete.sum(axis=1)
        clim = np.stack([np.nanmean(values[months == m], axis=0, dtype="f8") for m in range(12)])
        case[:, cells] = values[cases] - clim[months[cases]]
        if case_normal is not None:
            case_normal[:, cells] = clim[months[cases]]
        for i, peaks in enumerate(groups):
            anomalies = values[peaks] - clim[months[peaks]]
            counts[i, cells] = np.isfinite(anomalies).sum(axis=0)
            composite[i, cells] = np.nanmean(anomalies, axis=0)
            if composite_normal is not None:
                composite_normal[i, cells] = np.nanmean(clim[months[peaks]], axis=0)
        if start % 20480 == 0:
            print(start, counts[:, cells].min(axis=1), flush=True)
    daily = pd.DataFrame({"date": dates, "cells": daily_count, variable:
                          daily_sum / np.where(daily_count, daily_count, np.nan)})
    if variable == "temperature":
        daily["temperature_C"] = daily.pop("temperature") - 273.15
    daily.to_csv(cat.roots["local"] / f"widespread_{variable}_daily.csv", index=False)
    result = source[[]].assign_coords(resource=source.resource, cell=source.cell)
    items = [('case_anomaly', case), ('widespread_composite_anomaly', composite),
             ('widespread_composite_n_days', counts)]
    if case_normal is not None:
        items.extend([('case_normal', case_normal), ('widespread_composite_normal', composite_normal)])
    for name, data in items:
        print(name, np.isfinite(data).sum(axis=1), np.nanmin(data, axis=1), np.nanmax(data, axis=1))
        result[variable + '_' + name] = (('resource', 'cell'), data)
        result[variable + '_' + name].attrs['units'] = 'days' if data is counts else ('degC' if variable == 'temperature' else 'mm')
    label = "daily mean 1.5 m air temperature" if variable == "temperature" else "daily precipitation total"
    result.attrs['description'] = f'NZRA {label} relative to 1990–2018 calendar month means. Equal weight per available event peak.'
    result.to_netcdf(cat.path('widespread_' + variable))


if __name__ == "__main__":
    main()
