import numpy as np
import pandas as pd
import pytest
import xarray as xr

from renewable_figures.historical import regional_years, trend_interval
from renewable_figures.hourly import grid_indices, solar_counts, wind_counts
from renewable_figures.regions import regional_values
from renewable_figures.regional_seasons import regional_cycle_values


def test_classify_hour_after_averaging_scalar_speeds():
    # First pair straddles the lower boundary. Its mean qualifies even as the wind reverses.
    u = np.array([[-10, 25, 12], [14, 25, np.nan], [11, 26, 12], [11, 26, 12]]) / 10 ** (1 / 7)
    hits, valid = wind_counts(u, np.zeros_like(u))
    np.testing.assert_array_equal(hits, [1, 1, 1])
    np.testing.assert_array_equal(valid, [2, 2, 1])


def test_solar_threshold_is_strict_and_uses_only_eligible_daylight():
    g = np.array([80.0, 80.1, 130.0, 151.0, 20.0, np.nan, -1])[:, None]
    ref = np.array([100.0, 100.0, 100.0, 100.0, 80.0, 100.0, 100.0])[:, None]
    hits, valid = solar_counts(g, ref)
    assert (int(hits[0]), int(valid[0])) == (2, 3)


def test_grid_indices_rejects_points_outside_or_between_cells():
    grid = np.array([-2.0, -1.0, 0.0])
    np.testing.assert_array_equal(grid_indices(grid, np.array([0.0, -2.0])), [2, 0])
    for point in [-3.0, -1.4]:
        with pytest.raises(ValueError):
            grid_indices(grid, np.array([point]))


def test_bootstraps_recover_known_trend():
    years = np.arange(1990, 2019)
    np.testing.assert_allclose(trend_interval(years, 50 + 0.2 * (years - 1990)), 2, atol=1e-9)


def test_annual_regional_drought_uses_observed_days_not_percentages():
    time = pd.date_range("1992-01-01", "1992-12-31")
    values = np.ones((366, 2))
    values[0, 0] = np.nan
    flags = np.stack([values, values, values])[None]
    ds = xr.Dataset({
        "wind_speed_100m": (("time", "region"), 2 * values),
        "surface_downward_shortwave": (("time", "region"), 300 * values),
        "drought_flag": (("threshold_family", "resource", "time", "region"), flags),
    }, coords={"time": time, "region": ["R01", "R02"], "resource": ["wind", "solar", "compound"],
               "threshold_family": ["annual_p25"]})
    annual = regional_years(ds)
    np.testing.assert_array_equal(annual.value.sel(metric="compound", year=1992), [365, 366])
    np.testing.assert_allclose(annual.value.sel(metric="wind_speed_100m", year=1992), 2)
    with pytest.raises(ValueError, match="coverage"):
        regional_years(ds.isel(time=slice(100, None)))


def test_regional_frequencies_average_cell_percentages_before_aggregation():
    class TinyCatalog:
        def __init__(self):
            self.data = {
                "regions": xr.Dataset(
                    {"reporting_region": ("cell", [0, 0]), "latitude": ("cell", [0.0, 60.0])},
                    coords={"cell": [0, 1]},
                ),
                "hourly_counts": xr.Dataset(
                    {
                        k: ("cell", v)
                        for k, v in {
                            "wind_hits": [1, 0],
                            "wind_valid": [1, 10],
                            "solar_hits": [0, 10],
                            "solar_valid": [1, 10],
                        }.items()
                    },
                    coords={"cell": [0, 1]},
                    attrs={"n_months": 348, "solar_strict_gt": 0.80},
                ),
                "daily": xr.Dataset(
                    {
                        "drought_flag": (
                            ("threshold_family", "region", "resource", "time"),
                            np.array([[[[1, 0, np.nan], [0, 1, 1], [0, 0, np.nan]]]]),
                        )
                    },
                    coords={
                        "threshold_family": ["annual_p25"],
                        "region": ["R01"],
                        "resource": ["wind", "solar", "compound"],
                    },
                ),
            }

        def open(self, key):
            return self.data[key]

        def table(self, key):
            return pd.DataFrame({"region_number": [1], "region_id": ["R01"]})

    r = regional_values(TinyCatalog()).iloc[0]
    assert r.wind_hours_pct == pytest.approx(100 * 2 / 3)
    assert r.solar_hours_pct == pytest.approx(100 / 3)
    assert r.wind_days_pct == pytest.approx(50)
    assert r.compound_valid_days == 2


def test_regional_cycle_pools_counts_and_keeps_resource_specific_valid_days():
    months = np.arange(1, 13)
    hits = np.zeros((12, 1), dtype=int)
    hits[-1, 0] = 1
    valid = np.ones_like(hits)
    valid[0, 0] = 9
    monthly = xr.Dataset(
        {
            f"{resource}_{key}": (("month", "cell"), counts)
            for resource in ("wind", "solar")
            for key, counts in (("hits", hits), ("valid", valid))
        },
        coords={"month": months, "cell": [0]},
    )
    regions = xr.Dataset(
        {"reporting_region": ("cell", [0]), "latitude": ("cell", [0.0])},
        coords={"cell": [0]},
    )
    flags = np.zeros((1, 3, 12, 1))
    flags[0, :, 0, 0] = [1, np.nan, np.nan]
    flags[0, :, -1, 0] = 1
    daily = xr.Dataset(
        {
            "drought_flag": (("threshold_family", "resource", "time", "region"), flags),
            "wind_speed_100m": (("time", "region"), np.ones((12, 1))),
            "surface_downward_shortwave": (("time", "region"), np.ones((12, 1))),
        },
        coords={
            "threshold_family": ["annual_p25"],
            "resource": ["wind", "solar", "compound"],
            "time": pd.date_range("2000-01-01", periods=12, freq="MS"),
            "region": ["R01"],
        },
    )
    names = pd.DataFrame({"region_id": ["R01"], "region_number": [1]})
    result = regional_cycle_values(monthly, regions, daily, names).set_index("period")
    assert result.loc["DJF", "wind_hours_pct"] == pytest.approx(100 / 11)
    assert result.loc["DJF", "wind_days_pct"] == pytest.approx(200 / 3)
    assert result.loc["DJF", "solar_days_pct"] == pytest.approx(50)
    assert result.loc["DJF", "compound_valid_days"] == 2
    assert result.loc["12", "wind_hours_pct"] == pytest.approx(100)
