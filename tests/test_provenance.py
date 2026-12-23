"""Check the published data sources and classifications against the archives."""
import hashlib
import json
import re

import numpy as np
import pandas as pd

from renewable_figures.catalog import Catalog, ROOT


def test_era5_source_and_derived_metadata():
    cat = Catalog()
    info = cat.provenance["era5_synoptic"]
    assert cat.path("era5_synoptic").stat().st_size == info["archive_bytes"]
    with cat.open("era5_synoptic") as raw, cat.open("widespread_era5") as derived:
        expected = pd.date_range(*info["coverage_utc"], freq=f'{info["interval_hours"]}h')
        assert raw.time.to_index().equals(expected)
        for coord in ("latitude", "longitude"):
            np.testing.assert_allclose(np.diff(raw[coord]), info["grid_degrees"])
        assert derived.source_file == cat.path("era5_synoptic").name
        assert derived.source_interval_hours == info["interval_hours"]
        assert derived.study_days_nzst == " to ".join(info["study_days_nzst"])
        for product in ["single_levels_doi", "pressure_levels_doi"]:
            assert info[product] in derived.references
        for field, spec in info["fields"].items():
            assert raw[field].units == spec["input_units"]
            for suffix in ["_case_anomaly", "_widespread_composite_anomaly"]:
                assert derived[field+suffix].units == spec["output_units"]


def test_electricity_authority_snapshot():
    cat = Catalog()
    info = cat.provenance["infrastructure"]
    files = json.loads(cat.path(info["manifest"]).read_text())
    by_id = {row["source_id"]: row for row in files}
    for key, source_id in info["sources"].items():
        row = by_id[source_id]
        path = cat.path(key)
        assert path == cat.roots["inventory"].parent / row["file"]
        assert row["retrieved_utc"] == info["retrieved_utc"]
        assert hashlib.sha256(path.read_bytes()).hexdigest() == row["sha256"]


def test_table_s2_verified_sites_and_cities():
    cat = Catalog()
    sites = cat.table("verified_sites")
    hydro = cat.table("verified_hydro_sites")
    cities = cat.table("nz_cities_towns")
    tex = (ROOT / "paper/supplemental/locations.tex").read_text()
    wind = sites[sites.resource == "wind"]
    solar = sites[sites.resource == "solar"]
    assert len(wind) == 19 and len(solar) == 22 and len(hydro) == 31 and len(cities) == 32
    assert (wind["n_turbines_osm"] >= 3).all()
    assert (cities["population_2026"] > 20000).all()
    assert sites["source_cell"].notna().all() and hydro["source_cell"].notna().all() and cities["source_cell"].notna().all()
    # Every wind farm, utility solar farm, hydro scheme and >20k urban area appears in locations.tex
    for name in list(sites["site_name"]) + list(hydro["site_name"]) + list(cities["site_name"]):
        clean = name.replace("–", "--").replace("&", r"\&")
        assert clean in tex, f"Missing {clean!r} in locations.tex"
    # Combined GitHub site CSV has all 72 infrastructure entries and non-empty source URLs
    pub = cat.table("nz_renewable_sites")
    assert len(pub) == 72
    assert pub["source_url"].astype(str).str.startswith("http").all()
    assert "Mount Stuart" in set(pub["site_name"]) and "Mount Stewart" not in set(pub["site_name"])
    # Confirm VCSN rain_bc climatology and all 4 daily variables are complete (no all-NaN sites)
    stats = cat.table("vcsn_daily_stats")
    assert len(stats) == 104  # 13 points x 2 years x 4 variables
    assert (stats["n_days"] > 350).all()
    assert stats["pearson_r"].notna().all() and stats["rmse"].notna().all()
