"""Annual, seasonal and monthly resource comparisons for the reporting regions."""

from calendar import month_abbr
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import xarray as xr
from matplotlib.colors import PowerNorm
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
from scipy.stats import linregress

from .hourly import SOLAR_THRESHOLD, monthly_climatology_counts
from .regions import label_regional_points, regional_hour_percentages
from .resources import overview, overview_strip
from .style import COLOUR, REGION_CODES, RESOURCES, SUN_UNIT, WIND_UNIT, panels, plt, title

MONTHS = tuple(range(1, 13))
SEASON_MONTHS = {"DJF": (12, 1, 2), "JJA": (6, 7, 8), "MAM": (3, 4, 5), "SON": (9, 10, 11)}
PLOT_PERIODS = ("ANN", "DJF", "MAM", "JJA", "SON")
PERIOD_LABELS = {
    "ANN": ("Annual", "1990–2018"),
    "DJF": ("DJF", "Summer"),
    "MAM": ("MAM", "Autumn"),
    "JJA": ("JJA", "Winter"),
    "SON": ("SON", "Spring"),
}
MONTH_PERIODS = tuple(f"{month:02d}" for month in MONTHS)
MEAN_FIELDS = {"wind_mean_m_s": "wind_speed_100m", "solar_mean_w_m2": "surface_downward_shortwave"}


def regional_cycle_values(monthly, regions, daily, names):
    """Apply the annual methods to each group of calendar months."""
    periods = {"ANN": MONTHS, **SEASON_MONTHS, **{f"{month:02d}": (month,) for month in MONTHS}}
    flags = daily.drought_flag.sel(threshold_family="annual_p25", region=names.region_id.tolist())
    means = daily[list(MEAN_FIELDS.values())].sel(region=names.region_id.tolist())
    rows = []
    for period, months in periods.items():
        counts = monthly.sel(month=list(months)).sum("month", dtype="int32", skipna=False)
        in_period = daily.time.dt.month.isin(months)
        flag = flags.sel(time=in_period)
        mean = means.sel(time=in_period).mean("time")
        row = names.assign(
            period=period,
            solar_strict_gt=SOLAR_THRESHOLD,
            **regional_hour_percentages(counts, regions, names.region_number),
            **{key: mean[var].values for key, var in MEAN_FIELDS.items()},
        )
        for resource in RESOURCES:
            resource_flag = flag.sel(resource=resource)
            row[resource + "_days_pct"] = 100 * resource_flag.mean("time").values
            row[resource + "_valid_days"] = resource_flag.count("time").values
        rows.append(row)
    return pd.concat(rows, ignore_index=True)


def write_regional_cycle(cat, shards):
    monthly = monthly_climatology_counts(shards)
    with cat.open("hourly_counts") as annual:
        xr.testing.assert_equal(monthly.sum("month", dtype="int32"), annual)
    names = cat.table("region_names").sort_values("region_number")
    names = names[["region_id", "region_number", "region_name"]]
    with cat.open("regions") as regions, cat.open("daily") as daily:
        if not monthly.cell.equals(regions.cell):
            raise ValueError("Hourly counts and regions use different land grids")
        values = regional_cycle_values(monthly, regions, daily, names)
    output = cat.path("regional_cycle")
    with TemporaryDirectory(dir=output.parent) as folder:
        staging = Path(folder) / output.name
        values.to_csv(staging, index=False)
        staging.replace(output)


def seasonal_resource_comparison(cat):
    data = cat.table("regional_cycle")
    data = data[data.period.isin(PLOT_PERIODS)]
    top = 5 * np.ceil(data.compound_days_pct.max() / 5)
    norm = PowerNorm(0.6, vmin=0, vmax=top)
    fig, grid = panels(
        len(PLOT_PERIODS), 3, 8.2, width_ratios=[0.20, 1, 1],
        sharex="col",
    )
    fig.get_layout_engine().set(h_pad=0.04, w_pad=0.04, hspace=0.05, wspace=0.04)
    axes = grid[:, 1:]
    for row, period in enumerate(PLOT_PERIODS):
        gutter = grid[row, 0]
        gutter.set_axis_off()
        heading, sub = PERIOD_LABELS[period]
        gutter.text(0.5, 0.56, heading, transform=gutter.transAxes,
                    ha="center", va="center", fontsize=9.5, fontweight="bold", color=".10")
        gutter.text(0.5, 0.36, sub, transform=gutter.transAxes,
                    ha="center", va="center", fontsize=7.2, color=".42")
        values = data[data.period == period].sort_values("region_number")
        for col, suffix in enumerate(("hours_pct", "days_pct")):
            ax = axes[row, col]
            ax.grid(True, linestyle=":", linewidth=0.45, color=".86", zorder=0)
            ax.set_axisbelow(True)
            for spine in ("left", "bottom"):
                ax.spines[spine].set_color(".25")
                ax.spines[spine].set_linewidth(0.55)
            x, y = values["wind_" + suffix], values["solar_" + suffix]
            if col == 1:
                fit = linregress(x, y)
                endpoints = np.array([x.min(), x.max()])
                ax.plot(endpoints, fit.intercept + fit.slope * endpoints, color=".30",
                        lw=0.85, ls="--", zorder=1.5)
                r_str = f"{fit.rvalue:.2f}".replace("-", "−")
                ax.text(0.97, 0.94, f"$r$ = {r_str}",
                        transform=ax.transAxes, ha="right", va="top",
                        fontsize=7.5, color=".15",
                        bbox=dict(boxstyle="square,pad=0.12", fc="white", ec="none", alpha=0.75))
            points = ax.scatter(x, y, c=values.compound_days_pct, norm=norm, cmap="viridis",
                                s=24, edgecolors=".18", linewidths=0.45, zorder=2.5)
            ax.margins(x=0.17, y=0.22)
            ax.xaxis.set_major_locator(MaxNLocator(5))
            ax.yaxis.set_major_locator(MaxNLocator(4))
            ax.tick_params(labelsize=7.5, width=0.55, length=2.8, colors=".18")
    axes[0, 0].set_title(r"$\mathbf{a}$   Regional high-resource hours",
                         loc="left", fontsize=9.0, fontweight="normal", pad=6)
    axes[0, 1].set_title(r"$\mathbf{b}$   Regional drought frequency",
                         loc="left", fontsize=9.0, fontweight="normal", pad=6)
    axes[len(PLOT_PERIODS) // 2, 0].set_ylabel("G/G₉₉ > 0.80 (% of daylight hours)",
                                               fontsize=8.5, labelpad=6)
    axes[len(PLOT_PERIODS) // 2, 1].set_ylabel("Solar-drought days (%)",
                                               fontsize=8.5, labelpad=6)
    axes[-1, 0].set_xlabel("Wind 12–25 m s⁻¹ (% of hours)", fontsize=8.5, labelpad=5)
    axes[-1, 1].set_xlabel("Wind-drought days (%)", fontsize=8.5, labelpad=5)
    for ax in axes[0]:
        ax.set_xlim(left=0)
    for ax in axes.flat:
        low, high = ax.get_ylim()
        ax.set_ylim(max(0, low), min(100, high))
    ticks = [0, 2, *np.arange(5, top + 1, 5)]
    cb = fig.colorbar(points, ax=axes.ravel().tolist(), location="bottom", shrink=0.55,
                      pad=0.022, aspect=44, ticks=ticks)
    cb.set_label("Compound-drought days (%)", fontsize=8.5, labelpad=3)
    cb.ax.tick_params(labelsize=7.5, width=0.55, length=2.8, colors=".18")
    cb.outline.set_linewidth(0.5)
    cb.outline.set_edgecolor(".25")
    fig.canvas.draw()
    fig.set_layout_engine("none")
    for row, period in enumerate(PLOT_PERIODS):
        ids = data[data.period == period].sort_values("region_number").region_id
        for ax in axes[row]:
            label_regional_points(ax, ids, ax.collections[0].get_offsets(), fontsize=6.5,
                                  separate_leaders=True)
    return fig


def monthly_resource_cycles(cat):
    fig, axes = panels(3, 2, 6.0, sharex=True)
    draw_monthly_cycles(cat, fig, axes, order=range(6), first_panel=0)
    return fig


def resources_with_cycles(cat, *, july=False):
    fig = plt.figure(figsize=(7.8, 8.2), layout="constrained")
    maps, cycles = fig.subfigures(2, 1, height_ratios=(3.65, 4.55), hspace=0.015)
    overview_strip(cat, fig=maps)
    axes = cycles.subplots(2, 3, sharex=True)
    draw_monthly_cycles(cat, cycles, axes, order=(0, 2, 4, 1, 3, 5), first_panel=5, july=july)
    return fig


def draw_monthly_cycles(cat, fig, axes, order, first_panel, *, july=False):
    months = MONTHS[6:] + MONTHS[:6] if july else MONTHS
    data = cat.table("regional_cycle")
    data = data[data.period.isin(MONTH_PERIODS)]
    metrics = (
        ("wind_mean_m_s", "Mean 100-m wind speed", WIND_UNIT),
        ("solar_mean_w_m2", "24-hour mean irradiance", SUN_UNIT),
        ("wind_hours_pct", "Rated-power wind hours", "% of hours"),
        ("solar_hours_pct", "Near-clear daylight hours", "% of daylight hours"),
        ("wind_days_pct", "Wind-drought days", "% of valid days"),
        ("solar_days_pct", "Solar-drought days", "% of valid days"),
    )
    endpoints = []
    for i, (ax, j) in enumerate(zip(axes.flat, order)):
        column, label, unit = metrics[j]
        regional = data.pivot(index="period", columns="region_id", values=column).reindex(
            index=[f"{m:02d}" for m in months], columns=list(REGION_CODES),
        )
        if not np.isfinite(regional.to_numpy()).all():
            raise ValueError(f"Missing monthly values for {column}")
        colour = COLOUR[column.split("_")[0]]
        ax.plot(MONTHS, regional, color=".68", lw=0.7, alpha=0.75,
                marker="o", markersize=2, markevery=[-1])
        ax.plot(MONTHS, regional.mean(axis=1), color=colour, lw=1.7, marker="o", ms=3, zorder=4)
        title(ax, first_panel + i, label)
        ax.set(ylabel=unit, xlim=(0.8, 15.45 if july else 14.25))
        ax.yaxis.set_major_locator(MaxNLocator(5))
        endpoints.append((column, regional.iloc[-1]))
    tick_months = (1, 3, 5, 7, 9, 12) if axes.shape[1] == 3 else MONTHS
    for ax in axes[-1]:
        ax.set_xticks(tick_months, [month_abbr[months[t - 1]] for t in tick_months])
    fig.legend(
        [Line2D([], [], color=".68"), Line2D([], [], color=".2", lw=1.7, marker="o", ms=2.5)],
        ["Individual regions", "Mean of 12 regions"],
        loc="outside lower center", ncols=2,
    )
    fig.canvas.draw()
    for ax, (column, ends) in zip(axes.flat, endpoints):
        label_monthly_lines(ax, ends, x_text=14 if july else 12.8, arrows=july or column != "solar_days_pct")


def label_monthly_lines(ax, ends, *, x_text=12.8, arrows=True):
    """Spread the end-of-cycle labels without changing their order or line endpoints."""
    ends = ends.sort_values(kind="stable")
    ymin, ymax = ax.get_ylim()
    fontsize = 6
    gap = (fontsize + 1.3) * ax.figure.dpi / (72 * ax.bbox.height)
    if arrows:
        position = (ends.to_numpy() - ymin) / (ymax - ymin)
        slots = np.arange(len(ends)) * gap
        position = np.maximum.accumulate(np.maximum(position, gap / 2) - slots) + slots
        position = np.minimum(position, 1 - gap / 2 - slots[::-1])
        arrowprops = dict(arrowstyle="->", color=".42", lw=0.45,
                          mutation_scale=4.5, shrinkA=1.0, shrinkB=2.2,
                          relpos=(0, 0.5))
    else:
        margin = max(gap / 2, 0.04)
        position = np.linspace(margin, 1 - margin, len(ends))
        x_text = 12.35
        arrowprops = None
    for (region, end), y in zip(ends.items(), ymin + position * (ymax - ymin)):
        label = ax.annotate(
            REGION_CODES[region], (12, end), xytext=(x_text, y), fontsize=fontsize,
            ha="left", va="center", color=".28", arrowprops=arrowprops,
        )
        label.set_in_layout(False)
