"""Historical trends at native land cells and in the national regional-mean series."""

import numpy as np
import pandas as pd
import xarray as xr
from .style import COLOUR, WIND_UNIT, SUN_UNIT, panels, title, draw_map, scale, stipple, symmetric

METRICS = {
    "wind_speed_100m": ("100 m wind", WIND_UNIT, "wind"),
    "surface_downward_shortwave": ("Shortwave radiation", SUN_UNIT, "solar"),
    "wind": ("Wind drought", "% of days", "wind"),
    "solar": ("Solar drought", "% of days", "solar"),
    "compound": ("Compound drought", "% of days", "compound"),
}


def annual_means(daily):
    """Exclude missing days from denominators and require 90% coverage per region-year."""
    years = daily.time.dt.year
    expected = years.groupby("time.year").count()
    records = []
    flags = daily.drought_flag.sel(threshold_family="annual_p25")
    for metric in METRICS:
        series = daily[metric] if metric in daily else flags.sel(resource=metric) * 100
        grouped = series.groupby("time.year")
        count = grouped.count()
        by_region = grouped.mean().where(count >= 0.9 * expected)
        if bool(by_region.isnull().any()):
            raise ValueError(f"Inadequate annual coverage for {metric}")
        records.append(
            pd.DataFrame(
                {
                    "year": by_region.year,
                    "metric": metric,
                    "value": by_region.mean("region").values,
                    "min_valid_days": count.min("region").values,
                }
            )
        )
    return pd.concat(records, ignore_index=True)


def trend_interval(years, values, block=3, draws=5000):
    """OLS slopes per decade and circular moving-block residual CIs, along axis zero."""
    years, values = np.asarray(years, dtype=float), np.asarray(values, dtype=float)
    if not (
        values.ndim in (1, 2) and len(years) >= 2 and len(years) == len(values)
        and np.all(np.diff(years) == 1) and np.isfinite(values).all()
    ):
        raise ValueError("Expected consecutive complete annual values")
    x = (years - years.mean()) / 10
    slope = x @ values / (x @ x)
    residual = values - values.mean(axis=0) - np.multiply.outer(x, slope)
    rng = np.random.default_rng(1742)
    n = len(years)
    starts = rng.integers(0, n, (draws, int(np.ceil(n / block))))
    indices = ((starts[:, :, None] + np.arange(block)) % n).reshape(draws, -1)[:, :n]
    # Accumulate each sampled year's regression weight once, rather than forming
    # a draws x years x cells array. All cells use the same resampled years.
    weights = np.zeros((draws, n))
    np.add.at(weights, (np.arange(draws)[:, None], indices), x / (x @ x))
    slopes = slope + weights @ residual
    return slope, *np.quantile(slopes, [0.025, 0.975], axis=0)


def national_trends(cat):
    annual = annual_means(cat.open("daily"))
    annual.to_csv(cat.roots["local"] / "historical_annual.csv", index=False)
    fig, axes = panels(2, 3, 3.45, sharex=True)
    rows = []
    positions = [(0, 0), (0, 1), (1, 0), (1, 1), (1, 2)]
    for i, ((metric, (name, unit, resource)), pos) in enumerate(zip(METRICS.items(), positions)):
        series = annual.loc[annual.metric == metric]
        for block in (3, 5):
            slope, low, high = trend_interval(series.year, series.value, block)
            first = trend_interval(series.year.iloc[4:], series.value.iloc[4:], block)[0]
            last = trend_interval(series.year.iloc[:-4], series.value.iloc[:-4], block)[0]
            rows.append(
                dict(
                    metric=metric,
                    block_years=block,
                    per_decade=slope,
                    low=low,
                    high=high,
                    from_1994=first,
                    through_2014=last,
                )
            )
        ax = axes[pos]
        ax.plot(series.year, series.value, color=COLOUR[resource], lw=1.15)
        ax.plot(
            series.year,
            series.value.mean() + slope * (series.year - series.year.mean()) / 10,
            color=".18",
            lw=1.1,
            ls="--",
        )
        ax.set(ylabel=unit, xticks=[1990, 2000, 2010, 2018])
        title(ax, i, name)
    key = axes[0, 2]
    key.set_axis_off()
    pd.DataFrame(rows).to_csv(cat.roots["local"] / "historical_trends.csv", index=False)
    return fig


def regional_years(daily):
    years = daily.time.dt.year
    expected = xr.where(years.time.dt.is_leap_year, 366, 365).groupby("time.year").max()
    annual = []
    for metric in METRICS:
        is_resource = metric in daily
        series = (daily[metric] if is_resource else
                  daily.drought_flag.sel(resource=metric, threshold_family="annual_p25", drop=True))
        groups = series.groupby("time.year")
        count = groups.count()
        if bool((count < 0.9 * expected).any()):
            raise ValueError(f"Inadequate regional annual coverage for {metric}")
        values = groups.mean() if is_resource else groups.sum()
        annual.append(xr.Dataset({"value": values, "valid_days": count}).expand_dims(metric=[metric]))
    return xr.concat(annual, dim="metric")


def regional_trend_data(cat):
    annual = regional_years(cat.open("daily"))
    rows = []
    for (metric, region), group in annual.to_dataframe().reset_index().groupby(["metric", "region"]):
        slope, low, high = trend_interval(group.year, group.value)
        rows.append(dict(metric=metric, region=region, per_decade=slope, low=low, high=high))
    trends = pd.DataFrame(rows).set_index(["metric", "region"])
    annual.to_dataframe().to_csv(cat.roots["local"] / "regional_annual.csv")
    trends.to_csv(cat.roots["local"] / "regional_trends.csv")
    return annual, trends.to_xarray()


def trend_figure(cat):
    trend = cat.open("grid_trends")
    fig, axes = panels(2, 3, 4.12, width=4.95)
    drought_limit = symmetric(trend.per_decade.sel(metric=["wind", "solar", "compound"]))
    # Stagger the print-size dots; the fine overlay still covers every qualifying cell.
    x, y = trend.x_index.values, trend.y_index.values
    print_grid = (y % 34 == 0) & ((x + 23 * ((y // 34) % 2)) % 46 == 0)
    for i, ((metric, (label, unit, _)), pos) in enumerate(zip(
        METRICS.items(), [(0, 0), (0, 1), (1, 0), (1, 1), (1, 2)]
    )):
        t = trend.sel(metric=metric)
        ax = axes[pos]
        limits = symmetric(t.per_decade) if i < 2 else drought_limit
        im = draw_map(ax, t.per_decade, trend, "BrBG", limits)
        uncertain = (t.low <= 0) & (t.high >= 0)
        stipple(ax, uncertain, trend)
        mark = uncertain.values & print_grid
        dots = ax.scatter(trend.longitude.values[mark], trend.latitude.values[mark],
                          s=5, facecolor="#181818", edgecolor="white", linewidth=0.3, zorder=3)
        title(ax, i, label if i != 1 else "Shortwave")
        if i < 2:
            scale(fig, im, ax, unit + " / decade", "both")
        elif i == 4:
            scale(fig, im, axes[1].tolist(), "Drought days / decade", "both")
    ax = axes[0, 2]
    ax.axis("off")
    ax.legend([dots], ["95% trend interval\nincludes zero"], loc="center",
              scatterpoints=3, handlelength=1.3, handletextpad=0.5)
    return fig
