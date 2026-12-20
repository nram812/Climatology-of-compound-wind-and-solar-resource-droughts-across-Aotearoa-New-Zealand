"""Cross-check released numbers and smoke-test a figure through the public CLI."""

import subprocess
import sys
from collections import Counter
from itertools import groupby
import numpy as np
import pandas as pd
from renewable_figures.catalog import Catalog, ROOT
from renewable_figures.drought_episodes import events_per_year, national_episodes, national_extent
from renewable_figures.regional_seasons import resources_with_cycles
from renewable_figures.resources import overview
from renewable_figures.style import REGION_CODES, plt
from renewable_figures.supplement import site_ranges


def test_resource_cycles_plot_december_and_average_all_twelve_regions():
    figure = resources_with_cycles(Catalog())
    try:
        cycles = [ax for ax in figure.axes if len(ax.lines) == 13]
        assert len(cycles) == 6
        for ax in cycles:
            *regions, mean = ax.lines
            np.testing.assert_array_equal(mean.get_xdata(), np.arange(1, 13))
            np.testing.assert_allclose(mean.get_ydata(), np.mean([line.get_ydata() for line in regions], axis=0))
            assert np.isfinite(mean.get_ydata()).all()
            assert {text.get_text(): text.xy for text in ax.texts} == {
                code: (12, line.get_ydata()[-1])
                for code, line in zip(REGION_CODES.values(), regions, strict=True)
            }
        assert all("Dec" in [tick.get_text() for tick in ax.get_xticklabels()] for ax in cycles[3:])
    finally:
        plt.close(figure)


def test_drought_episodes_cross_seasons_and_stop_at_incomplete_days():
    dates = pd.to_datetime(["2000-02-28", "2000-02-29", "2000-03-01", "2000-03-03",
                            "2000-03-04", "2000-03-05"])
    records = pd.DataFrame({
        "date": dates,
        "resource": "wind",
        "threshold_family": "annual_p25",
        "affected_regions": [1, 7, 7, 4, 5, 9],
        "complete_national_day": [True, True, True, True, False, True],
    })

    class TimelineCatalog:
        def table(self, key):
            assert key == "timeline"
            return pd.concat([records.assign(resource=r) for r in ("wind", "solar", "compound")])

    episodes = national_episodes(national_extent(TimelineCatalog())).query("resource == 'wind'")
    assert episodes.duration_days.tolist() == [3, 1, 1]
    assert episodes.peak_regions.tolist() == [7, 4, 9]
    assert episodes.peak_season.tolist() == ["DJF", "MAM", "MAM"]
    assert episodes.peak_date.tolist() == dates[[1, 3, 5]].tolist()


def test_drought_heatmap_and_duration_bubbles_from_regional_daily_resources():
    cat = Catalog()
    extent = national_extent(cat)
    with cat.open("daily") as daily:
        np.testing.assert_array_equal(daily.time, extent.index)
        thresholds = daily.threshold.sel(threshold_family="annual_p25", threshold_season="ANN")
        flags = {}
        for resource, variable in (("wind", "wind_speed_100m"), ("solar", "surface_downward_shortwave")):
            values = daily[variable].transpose("time", "region").values
            cutoff = thresholds.sel(threshold_resource=resource).item()
            flags[resource] = np.where(np.isfinite(values), values < cutoff, np.nan)
        flags["compound"] = flags["wind"] * flags["solar"]
        for resource, mask in flags.items():
            archived = daily.drought_flag.sel(threshold_family="annual_p25", resource=resource)
            np.testing.assert_array_equal(mask, archived.transpose("time", "region").values)
            np.testing.assert_array_equal(mask.sum(axis=1), extent[resource])

    season_for_month = [0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3, 0]
    season_ids = [(d.year + int(d.month == 12), season_for_month[d.month - 1]) for d in extent.index]
    fig = events_per_year(cat)
    try:
        assert len(fig.axes) == 6
        for i, (resource, mask) in enumerate(flags.items()):
            totals = mask.sum(axis=1)
            counts = np.zeros((4, 12), dtype=int)
            bubbles = Counter()
            for day, value in enumerate(totals):
                if np.isfinite(value) and value >= 1:
                    counts[season_ids[day][1], int(value) - 1] += 1
            for k in range(1, 13):
                for active, it in groupby(enumerate(totals), key=lambda day: day[1] >= k):
                    if active:
                        bubbles[k, sum(1 for _ in it)] += 1
            np.testing.assert_allclose(fig.axes[i].images[0].get_array(), counts / 29)
            dots = fig.axes[i + 3].collections[0]
            assert set(map(tuple, dots.get_offsets())) == set(bubbles)
            np.testing.assert_allclose((dots.get_sizes()/5.5)**2,
                                       [bubbles[tuple(point)] for point in dots.get_offsets()])
            if resource == "solar":
                winter = totals[extent.index.month.isin([6, 7, 8])]
                assert (np.isfinite(winter).sum(), (winter >= 1).sum(), (winter == 12).sum()) == (2664, 2523, 398)
                assert counts[2].sum() == 2523 and counts[2, 11] == 398
    finally:
        plt.close(fig)


def test_native_trend_product_matches_daily_cell_values_and_resampled_slopes():
    c = Catalog()
    with (c.open("grid_trends") as trends, c.open("daily") as daily,
          c.open("core", chunks=None) as core):
        np.testing.assert_array_equal(trends.cell, core.cell)
        variables = ["wind_speed_100m", "surface_downward_shortwave"]
        thresholds = daily.threshold.sel(threshold_family="annual_p25", threshold_season="ANN")
        for cell in [80000, 80001]:
            series = core[variables].isel(cell=cell).sel(time=slice("1990", "2018")).to_dataframe()
            annual = series[variables].astype(float).groupby(series.index.year).mean()
            wind = series[variables[0]] < thresholds.sel(threshold_resource="wind").item()
            solar = series[variables[1]] < thresholds.sel(threshold_resource="solar").item()
            for name, flag in [("wind", wind), ("solar", solar), ("compound", wind & solar)]:
                annual[name] = flag.groupby(series.index.year).sum()
            x = (annual.index.to_numpy() - 2004) / 10
            slope, intercept = np.polyfit(x, annual.values, 1)
            residual = annual.values - intercept - x[:, None] * slope
            starts = np.random.default_rng(1742).integers(0, 29, (5000, 10))
            samples = (starts[:, :, None] + np.arange(3)).reshape(5000, 30)[:, :29] % 29
            fits = slope + np.einsum("i,bij->bj", x, residual[samples]) / (x @ x)
            ref = [slope, *np.quantile(fits, [0.025, 0.975], axis=0)]
            actual = trends.sel(cell=cell, metric=annual.columns.tolist())
            np.testing.assert_allclose([actual.per_decade, actual.low, actual.high], ref, atol=1e-5)


def test_hourly_products_cover_the_period_and_compound_is_joint():
    with Catalog().open("hourly_counts") as d:
        assert d.sizes["cell"] == 158932 and d.attrs["n_months"] == 348
        assert d.attrs["solar_strict_gt"] == 0.80
        for resource in ("wind", "solar"):
            assert (
                (d[resource + "_hits"] <= d[resource + "_valid"]) & (d[resource + "_valid"] > 0)
            ).all()
    with Catalog().open("daily") as daily:
        f = daily.drought_flag.sel(threshold_family="annual_p25")
        a, b, c = [f.sel(resource=k).values for k in ("wind", "solar", "compound")]
        np.testing.assert_array_equal(c, a * b)
        for metric, resource in [
            ("wind_speed_100m", "wind"),
            ("surface_downward_shortwave", "solar"),
        ]:
            value = daily[metric].values
            threshold = daily.threshold.sel(
                threshold_family="annual_p25", threshold_season="ANN", threshold_resource=resource
            ).item()
            valid = np.isfinite(value)
            flag = f.sel(resource=resource).values
            np.testing.assert_array_equal(flag[valid], value[valid] < threshold)


def test_hydro_panels_use_only_hydroelectric_entries(tmp_path):
    catalog = Catalog()
    for fname in (
        "verified_wind_solar_sites.csv",
        "verified_site_climatology.parquet",
        "verified_hydro_sites.csv",
        "verified_hydro_rainfall.parquet",
    ):
        (tmp_path / fname).symlink_to(ROOT / "data" / fname)
    catalog.roots["local"] = tmp_path
    hydro = catalog.table("verified_hydro_sites")
    assert len(hydro) == 31 and hydro.asset_id.is_unique

    figure = overview(catalog)
    try:
        hydro_markers = next(
            layer for layer in figure.axes[0].collections if layer.get_label() == "Hydro"
        )
        np.testing.assert_array_equal(hydro_markers.get_offsets(), hydro[["longitude", "latitude"]])
    finally:
        plt.close(figure)

    figure = site_ranges(catalog)
    plt.close(figure)
    exported = pd.read_csv(tmp_path / "site_distributions.csv").query("variable == 'annual_rainfall'")
    assert exported.asset_id.is_unique
    assert set(exported.asset_id) == set(hydro.asset_id)
    assert exported.resource.eq("hydro").all()


def test_render_via_cli(tmp_path):
    names = ["f01_events", "s30_operating_boxes"]
    args = [
        sys.executable,
        str(ROOT / "scripts/make_figures.py"),
        *names,
        names[0],
        "--out",
        str(tmp_path),
    ]
    process = subprocess.run(args, check=True, capture_output=True, text=True)
    assert process.stdout.splitlines() == names
    for name in names:
        assert (tmp_path / (name + ".pdf")).read_bytes().startswith(b"%PDF")
        assert (tmp_path / (name + ".png")).read_bytes().startswith(b"\x89PNG")
