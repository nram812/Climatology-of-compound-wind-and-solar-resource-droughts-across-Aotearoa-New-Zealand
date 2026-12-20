"""Independently check NZRA peak maps using weights on the daily calendar."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from renewable_figures.catalog import Catalog


def main():
    cat = Catalog()
    saved = cat.open("widespread_temperature")
    timeline = cat.table("timeline").query("threshold_family == 'annual_p25'")
    events = cat.table("widespread_events")
    core = cat.open("core", chunks=None).sel(time=slice("1990", "2018"))
    dates = core.time.to_index()
    expected = []
    for r in saved.resource.values:
        series = timeline[timeline.resource == r].set_index("date").sort_index()
        assert series.index.equals(dates)
        active = series.complete_national_day & (series.affected_regions >= 5)
        peaks = series.affected_regions[active].groupby((~active).cumsum()[active]).idxmax()
        np.testing.assert_array_equal(peaks.values, events.loc[events.resource == r, "peak_date"].values)
        expected.append(dates.isin(peaks))
    selected = np.stack(expected)
    cases = dates.get_indexer(saved.case_peak_date.values)
    totals = np.zeros(len(dates))
    counts = np.zeros(len(dates), dtype=int)
    maximum = 0
    for start in range(0, core.sizes['cell'], 2048):
        cells = slice(start, start+2048)
        temp = core.temperature.isel(cell=cells).values
        valid = core.temperature_valid_count.isel(cell=cells).values == 48
        np.testing.assert_array_equal(valid, np.isfinite(temp))
        assert valid[selected.any(axis=0)].all()
        totals += np.nansum(temp, axis=1, dtype='f8')
        counts += valid.sum(axis=1)
        # Subtract the weighted monthly background from the event mean.
        # This reverses the order of operations used to draw the maps.
        background = np.zeros((len(expected), temp.shape[1]))
        case = temp[cases].astype(float)
        for m in range(1, 13):
            same = dates.month == m
            normal = np.nanmean(temp[same], axis=0, dtype='f8')
            background += selected[:, same].sum(axis=1)[:, None] * normal
            case[dates[cases].month == m] -= normal
        observed = np.stack([temp[mask].sum(axis=0, dtype='f8') for mask in selected])
        composite = (observed - background) / selected.sum(axis=1)[:, None]
        for kind, result in [('case', case), ('widespread_composite', composite)]:
            reference = saved['temperature_' + kind + '_anomaly'].isel(cell=cells).values
            maximum = max(maximum, np.max(np.abs(reference-result)))
            np.testing.assert_allclose(reference, result, atol=1e-6, rtol=0)
        if start % 20480 == 0:
            print(start, maximum, flush=True)
    print('Maximum temperature error (deg C)', maximum)
    pd.DataFrame({'date': dates, 'cells': counts, 'temperature_C':
                  totals / np.where(counts, counts, np.nan) - 273.15}).to_csv(
        cat.roots['local'] / 'widespread_temperature_daily.csv', index=False)


if __name__ == '__main__':
    main()
