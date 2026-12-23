"""Supporting site distributions, event diagnostics and seasonal dependence."""

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .regions import drought_grid, matrix
from .style import (
    WIDTH,
    COLOUR,
    PHASES,
    RESOURCES,
    REGION_CODES,
    SEASONS,
    WIND_UNIT,
    SUN_UNIT,
    panels,
    title,
    scale,
    draw_map,
    symmetric,
)


def site_ranges(cat):
    quantiles = cat.table("verified_site_climatology").query("season == 'ANN' and resource in ['wind', 'solar']")
    wind_solar = quantiles.pivot_table(
        index=["asset_id", "site_name", "variable", "resource"], columns="statistic", values="value"
    ).reset_index()
    hydro_raw = cat.table("verified_hydro_rainfall").query("technology == 'Hydro'")
    hydro = (
        hydro_raw
        .groupby(["asset_id", "name"])
        .rainfall_mm.quantile([0.1, 0.5, 0.9])
        .unstack()
    )
    hydro.columns = ["p10", "p50", "p90"]
    hydro = (
        hydro.rename_axis(["asset_id", "site_name"])
        .reset_index()
        .assign(variable="annual_rainfall", resource="hydro")
    )
    fig, axes = panels(1, 3, 7.2, width=14.6)
    cells = pd.concat([
        cat.table("verified_sites")[["asset_id", "source_cell"]],
        cat.table("verified_hydro_sites")[["asset_id", "source_cell"]],
    ]).drop_duplicates().set_index("asset_id").source_cell
    geography = cat.open("regions")
    codes = geography.region.values[geography.reporting_region.values]
    region_codes = pd.Series(codes, index=geography.cell.values)

    tables = []
    for i, (v, label, unit) in enumerate(
        [
            ("wind_speed_100m", "Wind farms", WIND_UNIT),
            ("surface_downward_shortwave", "Utility solar", SUN_UNIT),
            ("annual_rainfall", "Hydro rainfall", "mm yr⁻¹"),
        ]
    ):
        if i < 2:
            resource = ("wind", "solar")[i]
            s = wind_solar[(wind_solar.variable == v) & (wind_solar.resource == resource)]
        else:
            s = hydro
        s = s.sort_values("p50").assign(rank=lambda t: np.arange(1, len(t) + 1))
        tables.append(s)
        ax = axes[0, i]
        ax.hlines(s["rank"], s.p10, s.p90, lw=0.85, color=".65")
        ax.scatter(s.p50, s["rank"], s=11, color=["#176b91", "#bb5809", "#307655"][i])
        site_codes = s.asset_id.map(cells).map(region_codes).map(REGION_CODES)
        if site_codes.isna().any():
            raise ValueError("Missing reporting region for an infrastructure site")
        ax.set(yticks=s["rank"], yticklabels=s.site_name + " · " + site_codes, xlabel=unit)
        ax.tick_params(axis="y", length=0, labelsize=9.2)
        ax.grid(axis="x", alpha=0.18)
        ax.set_axisbelow(True)
        title(ax, i, f"{label} ({len(s)})")
    pd.concat(tables).to_csv(cat.roots["local"] / "site_distributions.csv", index=False)
    return fig


def seasonal_resources(cat):
    """Combined seasonal maps and monthly site cycles for wind, solar and rainfall."""
    ds = cat.open("physical")
    sites = cat.open("verified_site_daily").sel(time=slice("1990", "2018"))
    months = np.arange(1, 13)
    m_labels = "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split()

    fig = plt.figure(figsize=(7.6, 10.65), layout="constrained")
    fig.get_layout_engine().set(h_pad=0.04, w_pad=0.03, hspace=0.04, wspace=0.03)
    outer = fig.add_gridspec(3, 1, hspace=0.14)

    # Row 0: 100-m wind speed
    sub0 = outer[0].subgridspec(2, 4, height_ratios=[1.45, 0.95], hspace=0.08, wspace=0.04)
    maps = []
    for j, s in enumerate(SEASONS):
        ax = fig.add_subplot(sub0[0, j])
        maps.append(ax)
        im = draw_map(ax, ds.wind_speed_100m_seasonal.sel(season=s), cmap="YlGnBu", limits=(2, 10), coastline=True)
        ax.set_title(f"{chr(97 + j)}  {s}", loc="left", fontsize=8.6, weight="semibold", pad=2)
        if j == 0:
            ax.text(-0.10, 0.5, "100 m wind", transform=ax.transAxes, rotation=90,
                    ha="center", va="center", fontsize=8.4, weight="bold", color="#183e58")
    cb = scale(fig, im, maps, f"100 m wind ({WIND_UNIT})", "both")
    cb.ax.tick_params(labelsize=6.8)
    cb.set_label(f"100 m wind ({WIND_UNIT})", fontsize=7.4, labelpad=1.5)

    ax_w = fig.add_subplot(sub0[1, :])
    wind = sites.wind_speed_100m.isel(site=np.flatnonzero(sites.resource.values == "wind")).load()
    cyc_w = wind.groupby("time.month").mean("time")
    lo, hi = cyc_w.quantile([0.25, 0.75], dim="site").values
    ax_w.fill_between(months, lo, hi, color="#c9dfeb", alpha=0.85, label=f"Wind farms IQR ({wind.sizes['site']})")
    ax_w.plot(months, cyc_w.median("site"), color="#183e58", lw=1.8, label="Wind median")
    for nm, col, mk in [("West Wind", "#a04618", "o"), ("Te Uku", "#198269", "s"), ("Kaiwaikawe", "#754c88", "^")]:
        line = cyc_w.where(cyc_w.site_name == nm, drop=True).squeeze("site")
        ax_w.plot(months, line, color=col, marker=mk, ms=2.8, lw=1.0, label=nm)
    ax_w.set(xticks=months, xticklabels=m_labels, ylabel=WIND_UNIT, ylim=(5.2, 9.6))
    ax_w.set_title("e  Monthly site climatology (wind farms)", loc="left", fontsize=8.2, weight="semibold", pad=2)
    ax_w.tick_params(labelsize=6.8)
    ax_w.grid(axis="y", alpha=0.22, lw=0.5)
    ax_w.legend(ncol=5, loc="upper center", fontsize=6.2, frameon=True, facecolor="white", framealpha=0.88, edgecolor="none")

    # Row 1: Downward shortwave irradiance
    sub1 = outer[1].subgridspec(2, 4, height_ratios=[1.45, 0.95], hspace=0.08, wspace=0.04)
    maps = []
    for j, s in enumerate(SEASONS):
        ax = fig.add_subplot(sub1[0, j])
        maps.append(ax)
        im = draw_map(ax, ds.surface_downward_shortwave_seasonal.sel(season=s), cmap="inferno", limits=(35, 300), coastline=True)
        ax.set_title(f"{chr(102 + j)}  {s}", loc="left", fontsize=8.6, weight="semibold", pad=2)
        if j == 0:
            ax.text(-0.10, 0.5, "Shortwave", transform=ax.transAxes, rotation=90,
                    ha="center", va="center", fontsize=8.4, weight="bold", color="#9c450d")
    cb = scale(fig, im, maps, f"Irradiance ({SUN_UNIT})", "both")
    cb.ax.tick_params(labelsize=6.8)
    cb.set_label(f"Irradiance ({SUN_UNIT})", fontsize=7.4, labelpad=1.5)

    ax_s = fig.add_subplot(sub1[1, :])
    sol = sites.surface_downward_shortwave.isel(site=np.flatnonzero(sites.resource.values == "solar")).load()
    cty = sites.surface_downward_shortwave.isel(site=np.flatnonzero(sites.resource.values == "city")).load()
    cyc_s = sol.groupby("time.month").mean("time")
    cyc_c = cty.groupby("time.month").mean("time")
    lo_s, hi_s = cyc_s.quantile([0.25, 0.75], dim="site").values
    lo_c, hi_c = cyc_c.quantile([0.25, 0.75], dim="site").values
    ax_s.fill_between(months, lo_s, hi_s, color="#f0d5a8", alpha=0.85, label=f"Utility solar IQR ({sol.sizes['site']})")
    ax_s.plot(months, cyc_s.median("site"), color="#a8490c", lw=1.8, label="Utility median")
    ax_s.fill_between(months, lo_c, hi_c, color="#d5c6df", alpha=0.45, label=f"Urban >20k IQR ({cty.sizes['site']})")
    ax_s.plot(months, cyc_c.median("site"), color="#5a3470", lw=1.4, ls="--", label="Urban median")
    for arr, nm, col, mk in [(cyc_s, "Pukenui", "#d06010", "o"), (cyc_s, "Clandeboye", "#256a8a", "s"), (cyc_c, "Invercargill", "#3b234d", "^")]:
        line = arr.where(arr.site_name == nm, drop=True).squeeze("site")
        ax_s.plot(months, line, color=col, marker=mk, ms=2.8, lw=1.0, label=nm)
    ax_s.set(xticks=months, xticklabels=m_labels, ylabel=SUN_UNIT, ylim=(30, 330))
    ax_s.set_title("j  Monthly site climatology (utility solar & urban areas >20k)", loc="left", fontsize=8.2, weight="semibold", pad=2)
    ax_s.tick_params(labelsize=6.8)
    ax_s.grid(axis="y", alpha=0.22, lw=0.5)
    ax_s.legend(ncol=4, loc="upper center", fontsize=6.0, frameon=True, facecolor="white", framealpha=0.88, edgecolor="none")

    # Row 2: Daily rainfall
    sub2 = outer[2].subgridspec(2, 4, height_ratios=[1.45, 0.95], hspace=0.08, wspace=0.04)
    maps = []
    for j, s in enumerate(SEASONS):
        ax = fig.add_subplot(sub2[0, j])
        maps.append(ax)
        im = draw_map(ax, ds.rainfall_seasonal.sel(season=s), cmap="GnBu", limits=(1, 14), coastline=True)
        ax.set_title(f"{chr(107 + j)}  {s}", loc="left", fontsize=8.6, weight="semibold", pad=2)
        if j == 0:
            ax.text(-0.10, 0.5, "Rainfall", transform=ax.transAxes, rotation=90,
                    ha="center", va="center", fontsize=8.4, weight="bold", color="#22684b")
    cb = scale(fig, im, maps, "Rainfall (mm d⁻¹)", "both")
    cb.ax.tick_params(labelsize=6.8)
    cb.set_label("Rainfall (mm d⁻¹)", fontsize=7.4, labelpad=1.5)

    ax_r = fig.add_subplot(sub2[1, :])
    hyd = sites.rainfall.isel(site=np.flatnonzero(sites.resource.values == "hydro")).load()
    cyc_r = hyd.groupby("time.month").mean("time")
    lo_r, hi_r = cyc_r.quantile([0.25, 0.75], dim="site").values
    ax_r.fill_between(months, lo_r, hi_r, color="#b8dec9", alpha=0.82, label=f"Hydro schemes IQR ({hyd.sizes['site']})")
    ax_r.plot(months, cyc_r.median("site"), color="#1e5e44", lw=1.8, label="Hydro median")
    for nm, col, mk in [("Manapōuri", "#145374", "o"), ("Cobb", "#2f8f6b", "s"), ("Benmore", "#a85a1a", "^")]:
        line = cyc_r.where(cyc_r.site_name == nm, drop=True).squeeze("site")
        ax_r.plot(months, line, color=col, marker=mk, ms=2.8, lw=1.0, label=nm)
    ax_r.set(xticks=months, xticklabels=m_labels, ylabel="mm d⁻¹", ylim=(0.0, 19.2))
    ax_r.set_title("o  Monthly site climatology (hydroelectric schemes)", loc="left", fontsize=8.2, weight="semibold", pad=2)
    ax_r.tick_params(labelsize=6.8)
    ax_r.grid(axis="y", alpha=0.22, lw=0.5)
    ax_r.legend(ncol=5, loc="upper center", fontsize=6.2, frameon=True, facecolor="white", framealpha=0.88, edgecolor="none")
    return fig


def seasonal_wind(cat):
    ds = cat.open("physical")
    sites = cat.open("verified_site_daily").sel(time=slice("1990", "2018"))
    wind = sites.wind_speed_100m.isel(site=np.flatnonzero(sites.resource.values == "wind")).load()
    fig = plt.figure(figsize=(WIDTH, 4.85), layout="constrained")
    grid = fig.add_gridspec(2, 4, height_ratios=[1.55, 1])
    maps = []
    for i, s in enumerate(SEASONS):
        ax = fig.add_subplot(grid[0, i])
        maps.append(ax)
        im = draw_map(ax, ds.wind_speed_100m_seasonal.sel(season=s), cmap="YlGnBu", limits=(2, 10), coastline=True)
        title(ax, i, s)
    scale(fig, im, maps, f"100 m wind ({WIND_UNIT})", "both")
    ax = fig.add_subplot(grid[1, :])
    cyc = wind.groupby("time.month").mean("time")
    months = np.arange(1, 13)
    lo, hi = cyc.quantile([0.25, 0.75], dim="site").values
    ax.fill_between(months, lo, hi, color="#c9dfeb", label="Middle 50% of wind farms")
    ax.plot(months, cyc.median("site"), color="#183e58", lw=2, label=f"Median ({wind.sizes['site']} wind farms)")
    for name, colour, marker in [("West Wind", "#a04618", "o"), ("Te Uku", "#198269", "s"), ("Kaiwaikawe", "#754c88", "^")]:
        line = cyc.where(cyc.site_name == name, drop=True).squeeze("site")
        ax.plot(months, line, color=colour, marker=marker, ms=3.2, lw=1.1, label=name)
    ax.set(xticks=months, xticklabels="Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split(),
           ylabel=f"100 m wind ({WIND_UNIT})")
    ax.grid(axis="y", alpha=0.22, lw=0.5)
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.15), fontsize=7.0)
    return fig


def extent_and_deficit(cat):
    timeline = cat.table("timeline").query("threshold_family=='annual_p25'")
    pmf = cat.table("pmf").query(
        "season=='JJA' and conditioning=='conditional_positive' and threshold_family=='annual_p25'"
    )
    events = cat.table("events").query("threshold_family=='annual_p25'")
    fig, axes = panels(2, 2, 4.4)
    for r in RESOURCES:
        s = timeline[timeline.resource == r].set_index("date").affected_regions.resample("MS").max()
        axes[0, 0].plot(s.index, s, color=COLOUR[r], lw=0.6)
        s = pmf[pmf.resource == r]
        axes[0, 1].plot(
            s.affected_regions,
            s.probability * 100,
            color=COLOUR[r],
            label=f"{r.capitalize()} ({100*s.occurrence_probability.iloc[0]:.0f}%)",
        )
    axes[0, 1].legend(title="Days with ≥1 region", title_fontsize=7)
    axes[0, 0].set_ylabel("Monthly maximum regions")
    axes[0, 1].set(xlabel="Affected regions", ylabel="Conditional probability (%)")
    title(axes[0, 0], 0, "National footprint")
    title(axes[0, 1], 1, "Winter footprint")
    for i, r in enumerate(("wind", "solar")):
        s = events[events.resource == r]
        ax = axes[1, i]
        ax.scatter(
            s.duration_days,
            s.cumulative_deficit,
            s=3,
            alpha=0.22,
            lw=0,
            color=COLOUR[r],
            rasterized=True,
        )
        ax.set(xlabel="Duration (days)", ylabel=f"Deficit ({[WIND_UNIT,SUN_UNIT][i]} × d)")
        title(ax, i + 2, r.capitalize())
    return fig


def synoptic(cat):
    daily, ds = cat.open("daily"), cat.open("cases").sel(lag_day=0)
    fig, axes = panels(3, 3, 5.8, width=6.08, width_ratios=[1.28, 1, 1])
    for i, r in enumerate(RESOURCES):
        d = ds.sel(resource=r)
        start, stop = pd.Timestamp(d.case_start.item()), pd.Timestamp(d.case_end.item())
        reg = str(d.case_region.item())
        series = daily.sel(
            region=reg, time=slice(start - pd.Timedelta(days=8), stop + pd.Timedelta(days=8))
        )
        ax = axes[i, 0]
        for res, v in [("wind", "wind_speed_100m"), ("solar", "surface_downward_shortwave")]:
            threshold = daily.threshold.sel(
                threshold_family="annual_p25", threshold_resource=res, threshold_season="ANN"
            )
            ax.plot(
                series.time, series[v] / threshold, color=COLOUR[res], lw=1, label=res.capitalize()
            )
        ax.axhline(1, ls="--", color=".35", lw=0.7)
        ax.axvspan(start, stop, color=COLOUR[r], alpha=0.15)
        ax.set_ylabel("Resource / P25")
        ax.xaxis.set_major_locator(mdates.AutoDateLocator(minticks=2, maxticks=3))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
        title(ax, i * 3, f"{r.capitalize()} · {reg}")
        if i == 0:
            ax.legend()
        for j, (v, unit) in enumerate(
            [
                ("wind_speed_100m_anomaly", WIND_UNIT),
                ("surface_downward_shortwave_anomaly", SUN_UNIT),
            ],
            start=1,
        ):
            ax = axes[i, j]
            im = draw_map(ax, d[v], d, "RdBu_r", symmetric(ds[v]))
            title(
                ax,
                i * 3 + j,
                str(pd.Timestamp(d.case_centre.item()).date()) if j == 1 else "Shortwave anomaly",
            )
            if i == 2:
                scale(fig, im, axes[:, j].tolist(), f"Anomaly ({unit})", "both")
    return fig


def engineering_events(cat):
    events = cat.table("output_events").query("definition=='output' and persistent")
    sites = cat.table("sites")
    manifest = cat.table("site_manifest").set_index("asset_id")
    core = cat.open("core", chunks=None)
    specs = [
        ("wind_speed_100m", "Wind", WIND_UNIT),
        ("surface_downward_shortwave", "Shortwave", SUN_UNIT),
        ("wind_cf", "Wind CF", "fraction"),
        ("solar_cf", "Solar CF", "fraction"),
        ("rainfall", "Rainfall", "mm d⁻¹"),
        ("temperature", "Temperature", "°C"),
    ]
    fig, axes = panels(6, 3, 7.1, sharex="col", sharey="row")
    for j, r in enumerate(RESOURCES):
        event = (
            events[events.resource == r]
            .sort_values(["cumulative_cf_deficit", "duration_days"], ascending=False)
            .iloc[0]
        )
        site = sites[
            (sites.region_id == event.region_id) & ((sites.resource == r) | (r == "compound"))
        ].iloc[0]
        start, end = event.start, event.end
        slab = core.isel(cell=int(manifest.loc[site.asset_id, "source_cell"])).sel(
            time=slice(start - pd.Timedelta(days=8), end + pd.Timedelta(days=8))
        )
        for i, (v, label, unit) in enumerate(specs):
            ax = axes[i, j]
            series = slab[v]
            if v == "temperature" and float(series.mean()) > 150:
                series = series - 273.15
            ax.plot(slab.time, series, color=COLOUR[r], lw=0.9)
            ax.axvspan(start, end, color=COLOUR[r], alpha=0.15)
            if v in ("wind_cf", "solar_cf"):
                ax.axhline(0.1 if v == "wind_cf" else 0.05, ls="--", color=".4", lw=0.65)
            if i == 0:
                ax.set_title(f"{r.capitalize()} · {event.region_id}\n{site['name']}", fontsize=8)
            if j == 0:
                ax.set_ylabel(f"{label}\n({unit})")
            ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
            if v == "surface_downward_shortwave":
                ax.set_ylabel("Irradiance\n(W m⁻²)", fontsize=7)
                ax.tick_params(labelleft=True)
            ax.xaxis.set_major_locator(mdates.AutoDateLocator(minticks=2, maxticks=3))
    return fig


def southland_cases(cat):
    """Pair the regional selection series with weather at the original S20 cells."""
    info = cat.provenance['southland_output']
    start, end = map(pd.Timestamp, info['period'])
    events = cat.table('output_events').query("definition == 'output' and persistent")
    events = events[(events.start >= start) & (events.end <= end)]
    region = cat.open('output_regions', chunks=None).sel(region=info['region'])
    manifest = cat.table('site_manifest').set_index('asset_id')
    core = cat.open('core', chunks=None)
    fields = ['wind_cf', 'solar_cf', 'wind_speed_100m', 'surface_downward_shortwave',
              'temperature', 'rainfall']
    day = pd.Timedelta(days=1)
    for resource in RESOURCES:
        event = events[events.resource == resource].sort_values(
            ['cumulative_cf_deficit', 'duration_days'], ascending=False).iloc[0]
        if event.region_id != info['region'] or event.duration_days < info['minimum_days']:
            raise ValueError(f'Check the Southland case for {resource}')
        dates = pd.date_range(event.start - 10*day, event.end + 10*day)
        asset = info['weather_cells'][resource]
        cell = int(manifest.loc[asset, 'source_cell'])
        local = core[fields].isel(cell=cell).sel(time=dates).load()
        regional = region[['wind_cf', 'solar_cf']].sel(time=dates).load()
        if not all(np.isfinite(ds.to_array()).all() for ds in (regional, local)):
            raise ValueError(f'Incomplete data for {resource}')
        # Check both edges and the full spell against daily regional CFs.
        shortfall = np.array([limit - regional[key + '_cf'].values
                              for key, limit in info['thresholds'].items()
                              if resource in (key, 'compound')])
        active = (shortfall > 0).all(axis=0)
        inside = (dates >= event.start) & (dates <= event.end)
        assert inside.sum() == event.duration_days
        edges = np.flatnonzero(inside)
        assert active[inside].all() and not active[edges[0]-1] and not active[edges[-1]+1]
        np.testing.assert_allclose(shortfall[:, inside].sum(), event.cumulative_cf_deficit,
                                   atol=1e-6)
        yield event, local, regional


def southland_output(cat):
    """Current supplement S20. Regional output spells and point diagnostics."""
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    cfg = cat.provenance['southland_output']
    fig, axes = plt.subplots(6, 3, figsize=(7.65, 7.4), sharex='col', sharey='row')
    fig.subplots_adjust(left=.115, right=.99, bottom=.06, top=.855, hspace=.24, wspace=.12)
    shade = '#e0e7ed'
    point = '#757d86'
    specs = [
        ('wind_cf', 'Wind CF', COLOUR['wind'], (0, 1), [0, .5, 1]),
        ('solar_cf', 'Solar CF', COLOUR['solar'], (0, .08), [0, .04, .08]),
        ('wind_speed_100m', '100 m wind\n(m s⁻¹)', COLOUR['wind'], (0, 15), [0, 5, 10, 15]),
        ('surface_downward_shortwave', 'Irradiance\n(W m⁻²)', COLOUR['solar'], (0, 90), [0, 40, 80]),
        ('rainfall', 'Rainfall\n(mm day⁻¹)', '#238064', None, None),
        ('temperature', '1.5 m air\ntemp. (°C)', '#ac3445', (-4, 12), [0, 5, 10]),
    ]
    for col, (event, local, regional) in enumerate(southland_cases(cat)):
        dates = local.time.to_index()
        half = pd.Timedelta(hours=12)
        name = 'Southland solar point' if event.resource == 'solar' else 'Kaiwera Downs'
        top = axes[0, col]
        top.set_title(f'{event.resource.title()}  ·  {event.duration_days} days', fontsize=10, pad=28)
        top.text(.5, 1.09, f'{event.start:%d %b} – {event.end:%d %b %Y}\n{name}',
                 transform=top.transAxes, ha='center', va='bottom', fontsize=8, color='#364859')
        for row, (field, label, color, ylim, ticks) in enumerate(specs):
            ax = axes[row, col]
            ax.axvspan(event.start-half, event.end+half, color=shade, lw=0, zorder=-2)
            ax.set_xlim(dates[0]-half, dates[-1]+half)
            values = local[field].values
            if row < 2:
                limit = cfg['thresholds'][field.split('_')[0]]
                ax.plot(dates, values, color=point, lw=.9)
                ax.plot(dates, regional[field], color=color, lw=1.45)
                ax.axhline(limit, color='#1c2832', ls=':', lw=1.15)
            elif field == 'rainfall':
                ax.bar(dates, values, width=.83, color=color)
            else:
                ax.plot(dates, values - 273.15 if field == 'temperature' else values,
                        color=color, lw=1.15)
            if ticks is not None:
                ax.set(yticks=ticks, ylim=ylim)
            if col == 0:
                ax.set_ylabel(label, fontsize=8)
            ax.grid(axis='y', lw=.45, color='#9fadb7', alpha=.4)
            ax.set_axisbelow(True)
            ax.spines[['left', 'bottom']].set_color('#98a4ac')
            ax.tick_params(length=2, pad=3, labelsize=7.5)
        # Use the same date ticks in each column, centred on the daily samples.
        axes[-1, col].set_xticks(dates[np.linspace(2, len(dates)-3, 4).round().astype(int)])
        axes[-1, col].xaxis.set_major_formatter(mdates.DateFormatter('%d %b'))
    handles = [Line2D([], [], color=COLOUR['wind'], label='Regional wind CF'),
               Line2D([], [], color=COLOUR['solar'], label='Regional solar CF'),
               Line2D([], [], color=point, lw=1, label='Local CF'),
               Line2D([], [], color='#1c2832', ls=':', label='Threshold (0.10 / 0.05)'),
               Patch(facecolor=shade, label='Regional spell')]
    fig.legend(handles=handles, loc='upper center', ncol=5, fontsize=8,
               columnspacing=1.25, handletextpad=.45, handlelength=1.7)
    return fig


def seasonal_dependence(cat):
    d = cat.open("dependence")
    fig, axes = panels(2, 4, 4.05)
    for i, resource in enumerate(("wind", "solar")):
        for j, season in enumerate(SEASONS):
            ax = axes[i, j]
            corr = d.correlation.sel(season=season, resource=resource)
            im = matrix(ax, corr, (-1, 1), "RdBu_r", fontsize=4.3, short=True)
            ax.tick_params(labelsize=5.8)
            title(ax, 4 * i + j, f"{resource.capitalize()} · {season}")
    cb = fig.colorbar(im, ax=axes.ravel().tolist(), location="right", shrink=0.85, aspect=28, pad=0.01)
    cb.set_label("Pearson r", labelpad=2)
    cb.outline.set_linewidth(0.45)
    return fig


def drought_maps(cat):
    fig, axes = panels(3, 3, 6.4, width=4.75)
    drought_grid(fig, axes, cat.open("duration"))
    return fig


def site_exposure(cat):
    data = cat.table("verified_site_drought").query("scope=='annual'")
    w = data[(data.site_resource == "wind") & (data.drought_type == "wind")].sort_values("drought_probability")
    s = data[(data.site_resource == "solar") & (data.drought_type == "solar")].sort_values("drought_probability")
    c = data[(data.site_resource == "city") & (data.drought_type == "solar")].sort_values("drought_probability")

    fig, axes = panels(1, 3, 6.5, width=8.2, width_ratios=[1, 1.15, 1.0])
    for i, (frame, lbl, col) in enumerate([
        (w, f"Wind farms ({len(w)})", COLOUR["wind"]),
        (s, f"Utility solar ({len(s)})", COLOUR["solar"]),
        (c, f"Urban areas >20k (solar, {len(c)})", COLOUR["compound"]),
    ]):
        ax = axes[0, i]
        ax.hlines(range(len(frame)), 0, frame.drought_probability * 100, color=".84", lw=0.7)
        ax.scatter(frame.drought_probability * 100, range(len(frame)), s=14, color=col, zorder=3)
        ax.set(yticks=range(len(frame)), yticklabels=frame.site_name, xlabel="Drought days (%)")
        ax.set_xlim(0, 46)
        ax.set_xticks(range(0, 46, 10))
        ax.grid(axis="x", alpha=0.22)
        ax.set_axisbelow(True)
        ax.tick_params(axis="y", labelsize=6.4, length=0)
        title(ax, i, lbl)
    return fig
