"""Figures 1–7 of the supplied manuscript."""

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr
from matplotlib.colors import ListedColormap

from .style import WIND_UNIT, SUN_UNIT, COLOUR, REGION_CODES, draw_map, nice_name, panels, scale, title


def event_examples(cat):
    daily = cat.open("daily")
    events = cat.table("events").query("threshold_family == 'annual_p25' and persistent")
    fig, axes = panels(2, 2, 4.3)
    variables = {
        "wind": ("wind_speed_100m", WIND_UNIT),
        "solar": ("surface_downward_shortwave", SUN_UNIT),
    }
    for i, (event_type, resource) in enumerate(
        [("wind", "wind"), ("solar", "solar"), ("compound", "wind"), ("compound", "solar")]
    ):
        subset = events[events.resource == event_type]
        column = "selection_score" if event_type == "compound" else "cumulative_deficit"
        event = subset.loc[subset[column].idxmax()]
        start, stop = event.start_date, event.end_date
        window = slice(start - pd.Timedelta(days=10), stop + pd.Timedelta(days=10))
        var, unit = variables[resource]
        s = daily[var].sel(region=event.region, time=window)
        ax = axes.flat[i]
        ax.plot(s.time, s, color=COLOUR[resource])
        threshold = daily.threshold.sel(
            threshold_family="annual_p25", threshold_resource=resource, threshold_season="ANN"
        )
        ax.axhline(float(threshold), color=".3", ls="--", lw=0.85)
        ax.axvspan(
            start - pd.Timedelta(hours=12),
            stop + pd.Timedelta(hours=12),
            color=COLOUR[event_type],
            alpha=0.16,
        )
        ax.set_ylabel(f"{resource.capitalize()} ({unit})")
        ax.xaxis.set_major_locator(mdates.AutoDateLocator(minticks=3, maxticks=4))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
        title(ax, i, f"{event_type.capitalize()} · {event.region} · {start.year}")
    return fig


def solar_examples(cat):
    sites = cat.table("solar_sites").query("complete_day").dropna(subset=["intermittency_index"])
    chosen_site = sites.groupby("site_name").size().idxmax()
    site = sites[sites.site_name == chosen_site].sort_values("time")
    idx = site.intermittency_index
    clear = site[(site.clear_sky_index_mean >= 0.85) & (idx <= idx.quantile(0.2))]
    cloudy = site[(site.clear_sky_index_mean <= 0.35) & (idx <= idx.quantile(0.2))]
    broken = site[idx >= idx.quantile(0.99)]
    fig = plt.figure(figsize=(6.8, 3.8), layout="constrained")
    grid = fig.add_gridspec(2, 4)
    positions = [grid[0, :2], grid[0, 2:], grid[1, 1:3]]
    left_axes, right_axes = [], []
    ref = cat.open("reference_daily", chunks=None)
    for i, (label, frame) in enumerate(
        [("Clear", clear), ("Overcast", cloudy), ("Broken cloud", broken)]
    ):
        row = frame.iloc[len(frame) // 2]
        date = row.time
        with xr.open_zarr(
            cat.path("solar_hours", month=f"{date:%Y%m}"), consolidated=True, chunks=None
        ) as hourly:
            g = (
                hourly.surface_downward_shortwave.sel(time=str(date.date()))
                .isel(cell=int(row.source_cell))
                .values
            )
        doy = date.dayofyear - int(date.is_leap_year and date.month > 2)
        if date.month == 2 and date.day == 29:
            doy = 59
        envelope = (
            ref.p99_irradiance.sel(dayofyear_noleap=doy).isel(cell=int(row.source_cell)).values
        )
        ax = fig.add_subplot(positions[i], sharey=left_axes[0] if left_axes else None)
        left_axes.append(ax)
        ax.plot(envelope, "--", color="0.4", label="Local G₉₉")
        ax.plot(g, color=COLOUR["solar"], label="NZRA")
        title(ax, i, f"{label} · {date:%d %b %Y}")
        ax.set(xlabel="Hour (NZST)", ylabel=f"Irradiance ({SUN_UNIT})", xticks=[0, 6, 12, 18, 23])
        right = ax.twinx()
        right_axes.append(right)
        ratio = np.divide(g, envelope, out=np.full_like(g, np.nan),
                          where=(envelope >= 100) & (g >= 0) & (g <= 1400))
        ratio[ratio > 1.5] = np.nan
        ramp = np.abs(np.diff(ratio))
        np.testing.assert_allclose(np.nanmean(ramp), row.intermittency_index, atol=1e-5)
        right.bar(range(1, 24), ramp, color=COLOUR["compound"], alpha=0.32)
        right.set_ylabel("|Δ(G/G₉₉)|", color=COLOUR["compound"])
        right.tick_params(axis="y", colors=COLOUR["compound"])
    ymax = max(ax.get_ylim()[1] for ax in right_axes)
    for ax in right_axes:
        ax.set_ylim(0, ymax)
    left_axes[0].legend(loc="upper left", fontsize=7)
    fig.suptitle(chosen_site, fontsize=10)
    return fig


def overview(cat, *, fig=None):
    p, r = cat.open("physical"), cat.open("regions")
    names, sites = cat.table("region_names"), cat.table("verified_sites")
    hydro = cat.table("verified_hydro_sites")
    if fig is None:
        fig, axes = panels(2, 3, 5.2, width=6.15)
    else:
        axes = fig.subplots(2, 3)
    ax = axes[0, 0]
    draw_map(ax, np.zeros(r.sizes["cell"]), r, ListedColormap(["#e0e4e0"]))
    for resource, marker, lbl in [("wind", "^", "Wind"), ("solar", "o", "Utility solar")]:
        s = sites[sites.resource == resource]
        ax.scatter(
            s.longitude,
            s.latitude,
            marker=marker,
            s=14,
            color=COLOUR[resource],
            edgecolor="white",
            lw=0.3,
            label=lbl,
            zorder=3,
        )
    ax.scatter(hydro.longitude, hydro.latitude, marker="s", s=6, color="#3c6356", label="Hydro")
    ax.legend(loc="upper left", handlelength=1, borderpad=0, labelspacing=0.2)
    title(ax, 0, "Infrastructure")
    ax = axes[0, 1]
    palette = ListedColormap(plt.get_cmap("Paired").colors)
    draw_map(ax, r.reporting_region, r, palette, (-0.5, 11.5))
    for row in names.itertuples():
        ax.text(
            row.centroid_longitude,
            row.centroid_latitude,
            str(row.region_number),
            ha="center",
            va="center",
            fontsize=7.4,
            weight="bold",
            bbox=dict(boxstyle="round,pad=.06", lw=0, fc="white", alpha=0.86),
        )
    title(ax, 1, "Reporting regions")
    key = axes[0, 2]
    key.set_axis_off()
    for i, row in enumerate(names.itertuples()):
        y = 0.99 - i * 0.085
        key.text(
            0, y, f"{row.region_number} {REGION_CODES[row.region_id]}", weight="bold",
            fontsize=7.3, color="#203038", va="top", transform=key.transAxes
        )
        key.text(
            0.28, y, nice_name(row.region_name), fontsize=7.4, va="top", transform=key.transAxes
        )
    fields = [
        (p.wind_speed_100m_mean, "100 m wind", WIND_UNIT, "viridis", (2, 11)),
        (p.surface_downward_shortwave_mean, "Shortwave radiation", SUN_UNIT, "inferno", (80, 185)),
        (p.rainfall_mean * 365.2425, "Annual rainfall", "mm yr⁻¹", "YlGnBu", (400, 5000)),
    ]
    for i, (field, label, unit, cmap, limits) in enumerate(fields):
        ax = axes[1, i]
        im = draw_map(ax, field, cmap=cmap, limits=limits)
        title(ax, i + 2, label)
        scale(fig, im, ax, unit, "both")
    # Include the northernmost offshore land cells in the overview.
    for ax in (*axes[0, :2], *axes[1]):
        ax.set_ylim(top=-34.1)
    return fig


def intermittency(cat):
    fig, axes = panels(2, 3, 3.95, width=4.05)
    for row, (key, var, label, unit, cmap) in enumerate(
        [
            (
                "wind_variability",
                "mean_absolute_hourly_wind_speed_change",
                "Wind",
                WIND_UNIT,
                "viridis",
            ),
            ("solar_states", "mean_intermittency_index", "Solar", "|Δ(G/G₉₉)|", "magma"),
        ]
    ):
        ds = cat.open(key)
        fields = ds[var].sel(season=["ANN", "DJF", "JJA"])
        limits = tuple(np.nanquantile(fields, [0.01, 0.99]))
        for i, season in enumerate(("ANN", "DJF", "JJA")):
            ax = axes[row, i]
            im = draw_map(ax, fields.sel(season=season), ds, cmap, limits)
            title(ax, row * 3 + i, f"{label} · {season.replace('ANN','annual')}")
        scale(fig, im, axes[row].tolist(), f"Mean absolute hourly change ({unit})", "both")
    return fig
