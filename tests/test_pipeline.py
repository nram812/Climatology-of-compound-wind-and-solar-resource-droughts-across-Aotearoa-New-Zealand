"""Unit and smoke tests for the refactored end-to-end processing pipeline."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import xarray as xr
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "src"))

from renewable_figures.catalog import Catalog
from pipeline.common import (
    daily_complete_aggregate,
    extrapolate_wind_speed,
    haversine_km,
    select_nzst_month,
)


def _load_module(rel_path: str, name: str):
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / rel_path)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


def test_catalog_applies_local_path_override(tmp_path):
    base_cfg = tmp_path / "datasets.yaml"
    local_cfg = tmp_path / "paths.local.yaml"
    base_cfg.write_text(
        yaml.safe_dump({"roots": {"raw": "/placeholder/raw", "local": "./data"}, "datasets": {"a": ["raw", "f.nc"]}})
    )
    local_cfg.write_text(yaml.safe_dump({"roots": {"raw": str(tmp_path / "real_raw")}}))

    cat = Catalog(base_cfg)
    assert cat.path("a") == (tmp_path / "real_raw" / "f.nc").resolve()


def test_nzst_shift_and_complete_day_aggregation():
    # 2 full NZST days (96 half-hours starting 1990-01-01 00:00 NZST = 1989-12-31 12:00 UTC)
    utc_times = pd.date_range("1989-12-31 12:00", periods=96, freq="30min")
    vals = np.repeat([4.0, 8.0], 48).astype("float32")
    da = xr.DataArray(vals[:, None], dims=("time", "cell"), coords={"time": utc_times, "cell": [0]})

    nzst = select_nzst_month(da, 1990, 1)
    assert len(nzst.time) == 96
    assert pd.Timestamp(nzst.time.values[0]) == pd.Timestamp("1990-01-01 00:00")

    agg = daily_complete_aggregate(nzst, "mean")
    np.testing.assert_allclose(agg["value"].values[:, 0], [4.0, 8.0])
    assert agg["complete_day"].values.all()

    # Drop one half-hour on day 2 -> day 2 must become NaN
    nzst_gap = nzst.copy()
    nzst_gap.values[60, 0] = np.nan
    agg_gap = daily_complete_aggregate(nzst_gap, "mean")
    assert np.isfinite(agg_gap["value"].values[0, 0])
    assert np.isnan(agg_gap["value"].values[1, 0])


def test_power_law_wind_extrapolation():
    w10 = np.array([0.0, 5.0, 10.0])
    w100 = extrapolate_wind_speed(w10)
    np.testing.assert_allclose(w100, w10 * (10.0 ** (1.0 / 7.0)))


def test_reporting_region_assignment_and_p25():
    reg_mod = _load_module("pipeline/02_regions_and_droughts/01_build_reporting_regions.py", "reg_mod")
    # Auckland CBD -> R02 (index 1), Invercargill -> R12 (index 11), West-central SI seed -> R09 (index 8)
    lats = np.array([-36.85, -46.43, -42.80])
    lons = np.array([174.76, 168.36, 171.55])
    labels = reg_mod.assign_regions(lats, lons)
    assert list(labels) == [1, 11, 8]
    assert reg_mod.REGIONS[8][1] == "West-central South Island"

    tw, ts = reg_mod.pooled_p25_thresholds(np.arange(1, 101, dtype=float).reshape(25, 4), np.full((25, 4), 100.0))
    assert np.isclose(tw, 25.75)
    assert np.isclose(ts, 100.0)


def test_drought_durations_and_widespread_episodes():
    dur_mod = _load_module("pipeline/02_regions_and_droughts/02_build_drought_durations.py", "dur_mod")
    ws_mod = _load_module("pipeline/02_regions_and_droughts/04_build_widespread_catalog.py", "ws_mod")

    # 2 years of 6 days each: year 1 max run = 3, year 2 max run = 2 -> mean annual = 2.5, record = 4 (spans boundary)
    flags = np.array([False, False, False, True, True, True, True, True, False, False, False, False])[:, None]
    valid = np.ones_like(flags, dtype=bool)
    years = np.array([2000] * 6 + [2001] * 6)
    assert dur_mod.longest_run(flags, valid)[0] == 5
    np.testing.assert_allclose(dur_mod.mean_annual_longest_spell(flags, valid, years)[0], 2.5)

    # Missing day splits a run
    valid_gap = valid.copy()
    valid_gap[5, 0] = False
    assert dur_mod.longest_run(flags, valid_gap)[0] == 2

    dates = pd.date_range("2000-06-01", periods=7, freq="D")
    counts = np.array([2, 5, 8, 8, 6, 3, 7])
    eps = ws_mod.extract_widespread_episodes(dates, counts, np.ones(7, dtype=bool))
    assert len(eps) == 2
    assert eps.iloc[0]["duration_days"] == 4
    assert eps.iloc[0]["peak_regions"] == 8
    assert eps.iloc[0]["peak_date"] == pd.Timestamp("2000-06-03")


def test_jaccard_and_hourly_intermittency():
    dep_mod = _load_module("pipeline/02_regions_and_droughts/05_build_regional_dependence.py", "dep_mod")
    sol_mod = _load_module("pipeline/03_hourly_intermittency/01_build_clear_sky_envelope.py", "sol_mod")
    wnd_mod = _load_module("pipeline/03_hourly_intermittency/02_build_hourly_wind_and_counts.py", "wnd_mod")

    fl = np.array([[True, True], [True, False], [False, True], [False, False]])
    jm = dep_mod.jaccard_matrix(fl, np.ones_like(fl))
    np.testing.assert_allclose(jm[0, 1], 1.0 / 3.0)

    # Hourly solar clear-sky intermittency
    g99 = np.zeros((24, 1), dtype=float)
    g99[8:16, 0] = 400.0
    g = np.zeros((24, 1), dtype=float)
    g[8:16, 0] = [40.0, 40.0, 40.0, 200.0, 360.0, 360.0, 200.0, 40.0]
    res = sol_mod.hourly_solar_intermittency(g, g99)
    assert res["valid_daylight_hours"][0] == 8
    assert res["low_solar_hours"][0] == 4
    assert res["longest_low_solar_lull_hours"][0] == 3
    assert res["near_clear_solar_hours"][0] == 2

    # Hourly wind variability (constant ramp of +1 m/s per hour -> mean |delta| = 1.0)
    t_hr = pd.date_range("2001-01-01 00:00", periods=24, freq="h")
    spd = np.arange(24, dtype=float)[:, None]
    w_res = wnd_mod.daily_hourly_wind_variability(spd, t_hr)
    np.testing.assert_allclose(w_res["mean_absolute_hourly_wind_speed_change"][0, 0], 1.0)


def test_verified_site_tables_integrity():
    cat = Catalog()
    ws = cat.table("verified_sites")
    hydro = cat.table("verified_hydro_sites")
    cities = cat.table("nz_cities_towns")
    assert (ws.resource == "wind").sum() == 19
    assert (ws.resource == "solar").sum() == 22
    assert len(hydro) == 31
    assert hydro["site_name"].nunique() == 31
    assert len(cities) == 32
    assert (cities["population_2026"] > 20000).all()
    assert haversine_km(-36.85, 174.76, -41.29, 174.78) > 480.0
