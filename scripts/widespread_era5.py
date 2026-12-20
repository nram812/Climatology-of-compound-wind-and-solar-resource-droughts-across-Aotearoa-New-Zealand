"""ERA5 MSLP and 850 hPa wind anomalies for NZRA widespread drought peak days."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from renewable_figures.catalog import Catalog


def archive_metadata(cat):
    info = cat.provenance["era5_synoptic"]
    return {
        "source": info["source"],
        "source_file": cat.path("era5_synoptic").name,
        "source_interval_hours": info["interval_hours"],
        "source_grid_degrees": info["grid_degrees"],
        "source_fields": ", ".join(info["fields"]),
        "references": " ".join(info[k] for k in ("single_levels_doi", "pressure_levels_doi")),
        "provenance_note": info["provenance_note"],
        "description": " ".join([info["aggregation"], info["reference"], info["sampling"]]),
        "study_days_nzst": " to ".join(info["study_days_nzst"]),
        "utc_offset_hours": info["utc_offset_hours"],
    }


def era5_maps(cat, weights):
    """Yield fields for the supplied sets of equally weighted local dates."""
    info = cat.provenance["era5_synoptic"]
    days = pd.date_range(*info["study_days_nzst"])
    offset = pd.Timedelta(hours=info["utc_offset_hours"])
    step = pd.Timedelta(hours=info["interval_hours"])
    intervals, remainder = divmod(pd.Timedelta(days=1), step)
    if remainder:
        raise ValueError("ERA5 interval must divide the local day exactly")
    times = pd.date_range(days[0] - offset, days[-1] + pd.Timedelta(days=1) - offset, freq=step)
    era = cat.open("era5_synoptic").sel(time=slice(times[0], times[-1]))
    if not times.equals(era.time.to_index()):
        raise ValueError("Incomplete or misaligned ERA5 time axis")
    for coord in ("latitude", "longitude"):
        np.testing.assert_allclose(np.diff(era[coord]), info["grid_degrees"])
    for month in range(1, 13):
        mask = days.month == month
        weights[:, mask] -= weights[:, mask].mean(axis=1, keepdims=True)
    np.testing.assert_allclose(weights.sum(axis=1), 0, atol=1e-12)
    # Integrate from local midnight to midnight with trapezoids at 6-hour intervals.
    w = np.zeros((len(weights), len(times)))
    for i in range(intervals + 1):
        fraction = (0.5 if i in (0, intervals) else 1.0) / intervals
        w[:, i:i+intervals*len(days):intervals] += weights * fraction
    for field, spec in info["fields"].items():
        if era[field].units != spec["input_units"]:
            raise ValueError(f"Unexpected units for {field}: {era[field].units}")
        maps = np.zeros((len(weights), era.sizes['latitude'], era.sizes['longitude']))
        for start in range(0, len(times), 384):
            block = slice(start, start+384)
            values = era[field].isel(time=block).values
            if not np.isfinite(values).all():
                raise ValueError(f'Incomplete {field} around {times[start]}')
            maps += np.einsum('it,tyx->iyx', w[:, block], values, optimize=True)
        maps *= spec['factor']
        print(field, maps.min(axis=(1,2)), maps.max(axis=(1,2)), flush=True)
        yield field, spec, era, maps


def main():
    cat = Catalog()
    source = cat.open("widespread")
    events = cat.table("widespread_events")
    days = pd.date_range(*cat.provenance["era5_synoptic"]["study_days_nzst"])
    cases = days.get_indexer(source.case_peak_date.values)
    groups = [days.get_indexer(events.loc[events.resource == r, 'peak_date'])
              for r in source.resource.values]
    np.testing.assert_array_equal(list(map(len, groups)), source.widespread_event_count)
    for case, peaks in zip(cases, groups):
        assert min(peaks) >= 0 and case in peaks
    # Each row is a linear contrast of event days against their matching months.
    weights = np.zeros((6, len(days)))
    for i, (case, peaks) in enumerate(zip(cases, groups)):
        weights[i, case] = 1
        weights[i+3, peaks] = 1 / len(peaks)
    result = xr.Dataset(coords=dict(resource=source.resource))
    for field, spec, era, maps in era5_maps(cat, weights):
        result = result.assign_coords(latitude=era.latitude, longitude=era.longitude)
        for key, data in [('case', maps[:3]), ('widespread_composite', maps[3:])]:
            result[f'{field}_{key}_anomaly'] = (('resource', 'latitude', 'longitude'),
                                                data.astype('f4'), dict(units=spec['output_units']))
    result.attrs.update(archive_metadata(cat))
    result.sel(longitude=slice(158,187), latitude=slice(-52,-29)).to_netcdf(cat.path('widespread_era5'))


if __name__ == '__main__':
    main()
