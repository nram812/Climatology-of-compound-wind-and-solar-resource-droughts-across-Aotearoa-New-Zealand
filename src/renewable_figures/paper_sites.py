"""Site geography, seasonal irradiance and drought-spell comparisons."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .style import COLOUR, RESOURCES, SEASONS, draw_map, scale
from .regions import drought_tile


def locator(cat):
    fig = plt.figure(figsize=(8.2, 4.55), layout="constrained")
    axes = fig.subplots(1, 3, width_ratios=[1, 1.12, 1])
    grid = cat.open("regions")
    for ax in (axes[0], axes[2]):
        draw_map(ax, grid.reporting_region * 0, grid, "Greys", (-1, 9), coastline=True)

    eval_pts = cat.table("vcsn_eval_points")
    groups = [
        (eval_pts.query("point_type=='sites'"), "Wind farms", "o", "#167091"),
        (eval_pts.query("point_type=='high_elevation'"), "High-elevation points", "^", "#aa4d25"),
        (eval_pts.query("point_type=='urban'"), "Urban points", "s", "#724a86"),
    ]
    y, ix = 0.96, 0
    axes[1].set_axis_off()
    for frame, group, marker, colour in groups:
        axes[1].text(0, y, group, weight="bold", fontsize=8.0, transform=axes[1].transAxes)
        y -= 0.052
        for _, row in frame.iterrows():
            ix += 1
            axes[0].scatter(row["target_longitude"], row["target_latitude"], marker=marker, s=20, color=colour, zorder=4)
            offset = {3: (6, 8), 4: (-12, -7), 6: (8, -3), 12: (5, 3), 11: (-13, 2)}.get(ix, (4, 2))
            axes[0].annotate(
                str(ix), (row["target_longitude"], row["target_latitude"]),
                xytext=offset, textcoords="offset points", fontsize=6.8, fontweight="semibold",
            )
            axes[1].text(0, y, f"{ix}  {row['point_name']}", fontsize=7.5, transform=axes[1].transAxes)
            y -= 0.049
        y -= 0.026

    sites = cat.table("verified_sites")
    cities = cat.table("nz_cities_towns")
    hydro = cat.table("verified_hydro_sites")
    axes[2].scatter(cities.longitude, cities.latitude, s=11, marker="o", color="#754c88", alpha=0.62,
                    edgecolor="white", lw=0.2, label=f"Urban >20k ({len(cities)})", zorder=2)
    for label, d, m, col, sz in [
        ("Wind farms", sites.query("resource=='wind'"), "^", "#167091", 17),
        ("Utility solar", sites.query("resource=='solar'"), "D", "#ad5624", 13),
        ("Hydro schemes", hydro, "s", "#287252", 11),
    ]:
        axes[2].scatter(d.longitude, d.latitude, s=sz, marker=m, color=col,
                        edgecolor="white", lw=0.25, label=f"{label} ({len(d)})", zorder=4)
    axes[2].legend(loc="upper left", fontsize=6.6, frameon=True, facecolor="white", framealpha=0.85, edgecolor="none")
    axes[0].set_title("a   NZRA–VCSN comparison", loc="left", fontsize=9.0, weight="semibold")
    axes[2].set_title("b   Infrastructure & urban sites", loc="left", fontsize=9.0, weight="semibold")
    return fig


def solar_cycle(cat):
    ds = cat.open("physical")
    field = ds.surface_downward_shortwave_seasonal
    fig = plt.figure(figsize=(7.3, 5.15), layout="constrained")
    grid = fig.add_gridspec(2, 4, height_ratios=[1.55, 1.05])
    maps = []
    for j, season in enumerate(SEASONS):
        ax = fig.add_subplot(grid[0, j])
        maps.append(ax)
        artist = draw_map(ax, field.sel(season=season), cmap="inferno", limits=(35, 300), coastline=True)
        ax.set_title(season, fontsize=9.0, weight="semibold")
    scale(fig, artist, maps, "Daily mean irradiance (W m⁻²)", "both")

    sites = cat.open("verified_site_daily").sel(time=slice("1990", "2018"))
    sol = sites.surface_downward_shortwave.isel(site=np.flatnonzero(sites.resource.values == "solar"))
    cty = sites.surface_downward_shortwave.isel(site=np.flatnonzero(sites.resource.values == "city"))
    x_sol = sol.groupby("time.month").mean("time")
    x_cty = cty.groupby("time.month").mean("time")
    ax = fig.add_subplot(grid[1, :])
    months = x_sol.month.values
    lo, hi = x_sol.quantile([0.25, 0.75], dim="site").values
    ax.fill_between(months, lo, hi, color="#f0d5a8", alpha=0.85, label="Utility solar IQR (22 sites)")
    ax.plot(months, x_sol.median("site"), color="#a8490c", lw=2.0, label="Utility solar median")
    lo_c, hi_c = x_cty.quantile([0.25, 0.75], dim="site").values
    ax.fill_between(months, lo_c, hi_c, color="#d5c6df", alpha=0.45, label=f"Urban >20k IQR ({cty.sizes['site']} sites)")
    ax.plot(months, x_cty.median("site"), color="#5a3470", lw=1.5, ls="--", label="Urban >20k median")
    for arr, name, col, mk in [
        (x_sol, "Pukenui", "#d06010", "o"),
        (x_sol, "Clandeboye", "#256a8a", "s"),
        (x_cty, "Invercargill", "#3b234d", "^"),
    ]:
        line = arr.where(arr.site_name == name, drop=True).squeeze("site")
        ax.plot(months, line, color=col, marker=mk, ms=3.2, lw=1.1, label=name)
    ax.set(xticks=months, xticklabels="Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split(), ylabel="W m⁻²")
    ax.grid(axis="y", alpha=0.22, lw=0.5)
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.15), fontsize=6.7)
    return fig


def spell_geography(cat):
    fig, axes = plt.subplots(3, 3, figsize=(7.4, 7.5), layout="constrained", width_ratios=[1, 1, 1.44])
    ds = cat.open("duration")
    sites = cat.open("verified_site_daily").sel(time=slice("1990", "2018"))
    infra_mask = np.isin(sites.resource.values, ["wind", "solar"])
    sites = sites.isel(site=np.flatnonzero(infra_mask))
    thresholds = cat.open("daily").threshold.sel(threshold_family="annual_p25", threshold_season="ANN")
    wind = sites.wind_speed_100m
    solar = sites.surface_downward_shortwave
    w = wind < thresholds.sel(threshold_resource="wind").item()
    g = solar < thresholds.sel(threshold_resource="solar").item()
    for i, (r, flag, valid) in enumerate(zip(RESOURCES, [w, g, w & g], [wind.notnull(), solar.notnull(), wind.notnull() & solar.notnull()])):
        for j, metric in enumerate(["Drought days", "Annual longest"]):
            ax = axes[i, j]
            drought_tile(fig, ax, ds, r, j, "%" if j == 0 else "Days", contrast=True)
            ax.set_title(f"{chr(97+3*i+j)}   {r.capitalize()} · {metric}", fontsize=8)
        select = (sites.resource == r).values if r != "compound" else np.ones(sites.sizes["site"], bool)
        f = flag.values[:, select]
        v = valid.values[:, select]
        frequency = f.sum(axis=0) / v.sum(axis=0)
        annual = []
        for year in np.unique(sites.time.dt.year):
            mask = sites.time.dt.year.values == year
            run = np.zeros(select.sum(), int)
            longest = run.copy()
            for day in f[mask]:
                run = np.where(day, run + 1, 0)
                longest = np.maximum(longest, run)
            annual.append(np.where(v[mask].any(axis=0), longest, np.nan))
        annual = np.asarray(annual)
        names = sites.site_name.values[select]
        ax = axes[i, 2]
        for series, label, col in [
            (annual.ravel(), "All sites", "#525659"),
            (annual[:, frequency.argmin()], str(names[frequency.argmin()]) + " (low)", "#21618b"),
            (annual[:, frequency.argmax()], str(names[frequency.argmax()]) + " (high)", "#ad4d1f"),
        ]:
            values = np.sort(series[np.isfinite(series)])
            ax.ecdf(values, label=label, color=col, lw=1.5)
        ax.set(xlim=(0, None), ylim=(0, 1.04), ylabel="Cumulative fraction", xlabel="Annual longest spell (days)")
        ax.set_title(f"{chr(99+3*i)}   Infrastructure sites", fontsize=8)
        ax.legend(fontsize=6.6, loc="lower right")
    return fig


def record_spells(cat):
    ds = cat.open("duration")
    fig, axes = plt.subplots(1, 3, figsize=(7, 3.6), layout="constrained")
    for ax, r in zip(axes, RESOURCES):
        drought_tile(fig, ax, ds, r, 2, "Days", contrast=True)
        ax.set_title(r.capitalize())
    return fig


def spell_boxes(cat):
    ds = cat.open("duration")
    sites = cat.table("verified_sites")
    fig = plt.figure(figsize=(7.3, 7.15), layout="constrained")
    grid = fig.add_gridspec(3, 3, height_ratios=[1, 1, 0.48], hspace=0.025, wspace=0.025)
    for i, resource in enumerate(RESOURCES):
        freq = ds[f"{resource}_drought_probability"].values
        longest = ds[f"{resource}_mean_annual_longest_spell_days"].values
        for j, (field, unit) in enumerate([(freq * 100, "%"), (longest, "days")]):
            ax = fig.add_subplot(grid[j, i])
            lo, hi = 0, np.nanpercentile(field, 95)
            artist = draw_map(ax, field, ds, ["viridis", "inferno", "cividis"][i], (lo, hi), coastline=True)
            from matplotlib.colors import PowerNorm
            artist.set_norm(PowerNorm(0.66, vmin=lo, vmax=hi))
            bar = scale(fig, artist, ax, unit, "max")
            ticks = bar.get_ticks()
            bar.set_ticks(np.r_[0, ticks[(ticks > 0) & (ticks <= hi)]])
            if j == 0:
                ax.set_title(resource.capitalize(), fontsize=14, weight="bold")
            if i == 0:
                ax.text(-0.07, 0.5, ["Drought Frequency", "Annual Longest Spell"][j],
                        transform=ax.transAxes, rotation=90, ha="center", va="center",
                        fontsize=10, weight="bold")
        sub = sites if resource == "compound" else sites[sites.resource == resource]
        cells = sub["source_cell"].to_numpy(dtype=int)
        boxes = fig.add_subplot(grid[2, i])
        ticks, labels = [], []
        for j, values in enumerate([longest, longest[cells]]):
            y = 2 - j
            boxes.boxplot(values[np.isfinite(values)], positions=[y], vert=False, widths=0.49,
                          whis=(5, 95), showfliers=False, patch_artist=True,
                          boxprops=dict(facecolor=["#d8dfe1", "#8dc0c6"][j]), medianprops=dict(color="#26394a"))
            ticks.append(y)
            labels.append("Land" if j == 0 else "Sites")
        boxes.set(yticks=ticks, yticklabels=labels, ylim=(0.2, 2.5), xlabel="Mean annual longest (days)", title=resource.capitalize())
        boxes.set_xscale("symlog", linthresh=12)
        end = boxes.get_xlim()[1]
        ticks = [v for v in (0, 5, 10, 20, 40, 80) if v <= end]
        boxes.set_xticks(ticks, labels=[str(v) for v in ticks])
    return fig


def _annotate_city_markers(ax, city_vals, city_names, y_pos, key_cities, *, is_symlog=False):
    """Plot lowest/highest urban areas (>20k) and key NZ cities cleanly on the Cities track."""
    abbr = {
        "Auckland": "Akl",
        "Wellington": "Wlg",
        "Christchurch": "Chch",
        "Invercargill": "Inv",
        "Dunedin": "Dun",
        "Queenstown": "Qtn",
        "Whangārei": "Whg",
        "Hibiscus Coast": "Hib.C",
        "Ashburton": "Ash",
        "Hamilton": "Ham",
        "Nelson": "Nel",
    }
    lo_idx = int(np.argmin(city_vals))
    hi_idx = int(np.argmax(city_vals))

    picks = []
    seen = set()
    for idx, col, mk, ext in [(lo_idx, "#1c5b8c", "o", True), (hi_idx, "#b83a14", "o", True)]:
        nm = str(city_names[idx])
        picks.append((float(city_vals[idx]), abbr.get(nm, nm), col, mk, ext))
        seen.add(nm)
    for kc in key_cities:
        if kc in seen:
            continue
        matches = np.flatnonzero(city_names == kc)
        if len(matches):
            idx = int(matches[0])
            picks.append((float(city_vals[idx]), abbr.get(kc, kc), "#33263d", "s", False))
            seen.add(kc)

    picks.sort(key=lambda t: t[0])
    x0, x1 = ax.get_xlim()
    def to_frac(xv):
        if is_symlog:
            def tr(v):
                return v / 12.0 if v <= 12.0 else 1.0 + np.log10(v / 12.0) / np.log10(2.0)
            return (tr(xv) - tr(x0)) / max(tr(x1) - tr(x0), 1e-6)
        return (xv - x0) / max(x1 - x0, 1e-6)

    placed = []
    for k, (xv, lbl, col, mk, ext) in enumerate(picks):
        ax.plot(xv, y_pos, mk, ms=3.5 if ext else 2.7, color=col,
                markeredgecolor="white", markeredgewidth=0.35, zorder=6)
        fx = to_frac(xv)
        side = -1 if (k % 2 == 0) else 1
        close_same = [p for p in placed if p[1] == side and abs(p[0] - fx) < 0.19]
        if close_same:
            side = -side
        close_after = [p for p in placed if p[1] == side and abs(p[0] - fx) < 0.18]
        dy_pts = (-10.0 if side < 0 else 7.2) + (side * 6.5 if close_after else 0.0)
        ha = "center"
        dx_pts = 0.0
        if fx < 0.12:
            ha = "left"
            dx_pts = 1.0
        elif fx > 0.88:
            ha = "right"
            dx_pts = -1.0
        elif close_after:
            dx_pts = 6.5 if fx >= close_after[-1][0] else -6.5
        ax.annotate(
            lbl, (xv, y_pos), xytext=(dx_pts, dy_pts), textcoords="offset points",
            ha=ha, va="top" if side < 0 else "bottom",
            fontsize=5.6, fontweight="semibold" if ext else "normal", color=col,
            arrowprops=dict(arrowstyle="-", color=col, lw=0.45, alpha=0.65, shrinkA=0.5, shrinkB=2.0),
            zorder=7,
        )
        placed.append((fx, side))


def seasonal_frequency_boxes(cat):
    """DJF and JJA drought frequency maps with Land, Wind farms, Utility solar and Urban (>20k) boxplots."""
    from matplotlib.colors import FuncNorm, ListedColormap

    def piecewise_norm(knots, positions):
        knots = np.asarray(knots, dtype=float)
        positions = np.asarray(positions, dtype=float)
        return FuncNorm(
            (lambda x: np.interp(x, knots, positions), lambda y: np.interp(y, positions, knots)),
            vmin=knots[0],
            vmax=knots[-1],
        )

    ds = cat.open("seasonal_drought_frequency")
    dur = cat.open("duration")
    sites = cat.table("verified_sites")
    cities = cat.table("nz_cities_towns")
    wind_cells = sites[sites.resource == "wind"]["source_cell"].to_numpy(dtype=int)
    solar_cells = sites[sites.resource == "solar"]["source_cell"].to_numpy(dtype=int)
    city_cells = cities["source_cell"].to_numpy(dtype=int)
    city_names = cities["site_name"].to_numpy(dtype=str)

    fig = plt.figure(figsize=(7.95, 11.45), layout="constrained")
    grid = fig.add_gridspec(5, 3, height_ratios=[1.0, 0.62, 1.0, 0.62, 0.66], hspace=0.055, wspace=0.065)

    specs = {
        "wind": (
            ListedColormap(plt.get_cmap("YlGnBu")(np.linspace(0.0, 1.0, 256))),
            piecewise_norm([0, 5, 15, 30, 50, 70], [0.0, 0.14, 0.34, 0.56, 0.78, 1.0]),
            [0, 5, 15, 30, 50, 70],
            {"DJF": ((0, 80), [0, 20, 40, 60, 80]), "JJA": ((0, 80), [0, 20, 40, 60, 80])},
        ),
        "solar": (
            ListedColormap(plt.get_cmap("YlOrRd")(np.linspace(0.0, 1.0, 256))),
            piecewise_norm([0, 4, 10, 18, 40, 65, 85], [0.0, 0.14, 0.30, 0.44, 0.62, 0.82, 1.0]),
            [0, 4, 10, 18, 40, 65, 85],
            {"DJF": ((0, 25), [0, 5, 10, 15, 20, 25]), "JJA": ((0, 100), [0, 20, 40, 60, 80, 100])},
        ),
        "compound": (
            ListedColormap(plt.get_cmap("PuBuGn")(np.linspace(0.0, 1.0, 256))),
            piecewise_norm([0, 1, 3, 7, 15, 30, 45], [0.0, 0.14, 0.28, 0.44, 0.62, 0.82, 1.0]),
            [0, 1, 3, 7, 15, 30, 45],
            {"DJF": ((0, 10), [0, 2, 4, 6, 8, 10]), "JJA": ((0, 75), [0, 15, 30, 45, 60, 75])},
        ),
    }

    def draw_box_panel(boxes, field, resource, x_lim=None, x_ticks=None, xlabel="", is_symlog=False, key_cities=()):
        if resource == "wind":
            groups = [("Land", field, "#d8dfe1", 2.45), ("Wind farms", field[wind_cells], "#8dc0c6", 1.15)]
            ylim = (0.25, 3.25)
            bw = 0.52
            city_y = None
        elif resource == "solar":
            groups = [
                ("Land", field, "#d8dfe1", 3.70),
                ("Utility solar", field[solar_cells], "#f1c38d", 2.60),
                ("Urban areas", field[city_cells], "#c9b5d6", 1.05),
            ]
            ylim = (-0.35, 4.35)
            bw = 0.52
            city_y = 1.05
        else:
            groups = [
                ("Land", field, "#d8dfe1", 4.50),
                ("Wind farms", field[wind_cells], "#8dc0c6", 3.55),
                ("Utility solar", field[solar_cells], "#f1c38d", 2.60),
                ("Urban areas", field[city_cells], "#c9b5d6", 1.05),
            ]
            ylim = (-0.42, 5.15)
            bw = 0.48
            city_y = 1.05

        ticks, labels = [], []
        for lbl, vals, fc, y in groups:
            clean = vals[np.isfinite(vals)]
            boxes.boxplot(
                clean, positions=[y], vert=False, widths=bw,
                whis=(5, 95), showfliers=False, patch_artist=True,
                boxprops=dict(facecolor=fc, linewidth=0.68),
                whiskerprops=dict(linewidth=0.68),
                capprops=dict(linewidth=0.68),
                medianprops=dict(color="#1f3140", linewidth=1.15),
            )
            boxes.plot(float(np.mean(clean)), y, "D", ms=2.8, color="#99491a", zorder=4)
            ticks.append(y)
            labels.append(lbl)

        boxes.set(yticks=ticks, yticklabels=labels, ylim=ylim, xlabel=xlabel)
        if is_symlog:
            boxes.set_xscale("symlog", linthresh=12)
            end = max(float(np.nanpercentile(field, 98)), float(np.nanmax(field[city_cells])) * 1.18, 16.0)
            if resource == "compound":
                end = max(end, 42.0)
            boxes.set_xlim(0, end)
            xt = [v for v in (0, 5, 10, 20, 40, 80, 120) if v <= end]
            boxes.set_xticks(xt, labels=[str(v) for v in xt])
        else:
            boxes.set(xlim=x_lim, xticks=x_ticks)

        if city_y is not None:
            _annotate_city_markers(boxes, field[city_cells], city_names, city_y, key_cities, is_symlog=is_symlog)

        boxes.grid(axis="x", alpha=0.22, lw=0.48)
        boxes.set_axisbelow(True)
        boxes.tick_params(axis="x", labelsize=6.9)
        boxes.tick_params(axis="y", labelsize=6.4, pad=2)
        boxes.xaxis.label.set_size(7.2)

    seasons = [("DJF", "Summer (DJF)"), ("JJA", "Winter (JJA)")]
    panel_idx = 0
    for s_idx, (season, s_label) in enumerate(seasons):
        map_row = 2 * s_idx
        box_row = 2 * s_idx + 1
        for i, resource in enumerate(RESOURCES):
            cmap, norm, cb_ticks, box_axes = specs[resource]
            x_lim, x_ticks = box_axes[season]
            field = ds[f"{resource}_drought_frequency_pct"].sel(season=season).values

            ax = fig.add_subplot(grid[map_row, i])
            artist = draw_map(ax, field, ds, cmap, (norm.vmin, norm.vmax), coastline=True)
            artist.set_norm(norm)
            bar = scale(fig, artist, ax, "% of days", "max")
            bar.set_ticks(cb_ticks)
            bar.ax.tick_params(labelsize=6.6, length=2.2, pad=1.5)
            letter = chr(97 + panel_idx)
            panel_idx += 1
            if s_idx == 0:
                ax.set_title(f"{letter}   {resource.capitalize()}", loc="left", fontsize=10.5, weight="semibold")
            else:
                ax.set_title(f"{letter}", loc="left", fontsize=10.5, weight="semibold")
            if i == 0:
                ax.text(-0.08, 0.5, f"{s_label}\nDrought Frequency",
                        transform=ax.transAxes, rotation=90, ha="center", va="center",
                        fontsize=9.2, weight="bold")

            boxes = fig.add_subplot(grid[box_row, i])
            if resource == "solar":
                kc = ("Christchurch", "Invercargill") if season == "DJF" else ("Auckland", "Christchurch", "Invercargill")
            else:
                kc = ("Wellington", "Christchurch") if season == "DJF" else ("Auckland", "Wellington", "Christchurch")
            draw_box_panel(boxes, field, resource, x_lim=x_lim, x_ticks=x_ticks,
                           xlabel=f"{season} {resource} frequency (%)", key_cities=kc)

    # Bottom row: Mean annual longest spell box plots
    for i, resource in enumerate(RESOURCES):
        longest = dur[f"{resource}_mean_annual_longest_spell_days"].values
        boxes = fig.add_subplot(grid[4, i])
        kc = ("Auckland", "Wellington", "Christchurch", "Invercargill") if resource == "solar" else ("Auckland", "Christchurch")
        draw_box_panel(boxes, longest, resource, xlabel="Mean annual longest spell (days)",
                       is_symlog=True, key_cities=kc)
        letter = chr(97 + 6 + i)
        boxes.set_title(f"{letter}", loc="left", fontsize=9.5, weight="semibold", pad=2)
        if i == 0:
            boxes.text(-0.44, 0.5, "Mean Annual\nLongest Spell",
                       transform=boxes.transAxes, rotation=90, ha="center", va="center",
                       fontsize=8.6, weight="bold")
    return fig


def annual_and_record_spells(cat):
    """Supplement figure: Mean annual longest spell (top) and record longest spell (bottom)."""
    from matplotlib.colors import PowerNorm

    ds = cat.open("duration")
    fig = plt.figure(figsize=(7.3, 6.2), layout="constrained")
    grid = fig.add_gridspec(2, 3, hspace=0.05, wspace=0.04)

    row_specs = [
        ("mean_annual_longest_spell_days", "Mean Annual\nLongest Spell",
         {"wind": (0, 25, [0, 5, 10, 15, 25]),
          "solar": (0, 85, [0, 10, 25, 50, 85]),
          "compound": (0, 14, [0, 3, 6, 10, 14])}),
        ("record_longest_spell_days", "Record Longest\nSpell (1990–2018)",
         {"wind": (0, 55, [0, 10, 20, 35, 55]),
          "solar": (0, 110, [0, 15, 35, 70, 110]),
          "compound": (0, 35, [0, 5, 12, 22, 35])}),
    ]
    cmaps = {"wind": "viridis", "solar": "inferno", "compound": "cividis"}

    for row, (suffix, row_label, limits_map) in enumerate(row_specs):
        for col, resource in enumerate(RESOURCES):
            ax = fig.add_subplot(grid[row, col])
            lo, hi, ticks = limits_map[resource]
            field = ds[f"{resource}_{suffix}"].values
            artist = draw_map(ax, field, ds, cmaps[resource], (lo, hi), coastline=True)
            artist.set_norm(PowerNorm(0.66, vmin=lo, vmax=hi))
            bar = scale(fig, artist, ax, "days", "max")
            bar.set_ticks(ticks)
            bar.ax.tick_params(labelsize=7, length=2.2, pad=1.5)
            letter = chr(97 + 3 * row + col)
            if row == 0:
                ax.set_title(f"{letter}   {resource.capitalize()}", loc="left", fontsize=10.5, weight="semibold")
            else:
                ax.set_title(f"{letter}", loc="left", fontsize=10.5, weight="semibold")
            if col == 0:
                ax.text(-0.08, 0.5, row_label, transform=ax.transAxes,
                        rotation=90, ha="center", va="center", fontsize=9.2, weight="bold")
    return fig


def operating_boxes(cat):
    """Detailed operating-range distributions with tailored y-axes and labelled cities/wind farms."""
    sites = cat.table("verified_sites")
    cities = cat.table("nz_cities_towns")
    wind = cat.open("wind_states")
    solar = cat.open("solar_states").sel(season="ANN")
    wind_df = sites[sites.resource == "wind"].reset_index(drop=True)
    solar_df = sites[sites.resource == "solar"].reset_index(drop=True)
    wind_cells = wind_df["source_cell"].to_numpy(dtype=int)
    solar_cells = solar_df["source_cell"].to_numpy(dtype=int)
    city_cells = cities["source_cell"].to_numpy(dtype=int)
    wind_names = wind_df["site_name"].to_numpy(dtype=str)
    city_names = cities["site_name"].to_numpy(dtype=str)

    fig, axes_2d = plt.subplots(2, 2, figsize=(7.8, 6.2), layout="constrained", sharey=False)
    axes = axes_2d.ravel()
    specs = [
        (wind.hours_between_3_and_25m_s_pct, "wind", "a   Wind · 3–25 m s⁻¹", (38, 100),
         ["Flat Hill", "West Wind", "Te Uku", "Kaiwera Downs", "Mount Stuart"]),
        (wind.hours_between_12_and_25m_s_pct, "wind", "b   Wind · 12–25 m s⁻¹ (rated power)", (-1, 33),
         ["Waipipi", "Flat Hill", "Tararua (I–III)", "West Wind", "Kaiwera Downs", "Te Uku"]),
        (solar.attenuated_solar_daylight_hours_pct, "solar", "c   Solar · 0.20 ≤ k < 0.80", (42, 65),
         ["Invercargill", "Auckland", "Christchurch", "Wellington", "Nelson"]),
        (solar.near_clear_solar_daylight_hours_pct, "solar", "d   Solar · k ≥ 0.80", (18, 47),
         ["Nelson", "Wellington", "Christchurch", "Auckland", "Dunedin", "Invercargill"]),
    ]

    for idx_p, (ax, (field, r, label, ylim, callouts)) in enumerate(zip(axes, specs)):
        v = field.values
        if r == "wind":
            groups = [
                ("NZ land", v[np.isfinite(v)], "#d8dfe1", 1.0),
                ("Wind farms", v[wind_cells][np.isfinite(v[wind_cells])], "#8dc0c6", 2.0),
            ]
            pts_vals, pts_names, pts_x = v[wind_cells], wind_names, 2.0
            xlim = (0.5, 3.35)
        else:
            groups = [
                ("NZ land", v[np.isfinite(v)], "#d8dfe1", 1.0),
                ("Utility\nsolar", v[solar_cells][np.isfinite(v[solar_cells])], "#f1c38d", 2.0),
                ("Urban\nareas", v[city_cells][np.isfinite(v[city_cells])], "#c9b5d6", 3.0),
            ]
            pts_vals, pts_names, pts_x = v[city_cells], city_names, 3.0
            xlim = (0.5, 4.45)

        for lbl, clean, fc, x in groups:
            ax.boxplot(
                clean, positions=[x], widths=0.44, whis=(5, 95), showfliers=False,
                patch_artist=True,
                boxprops=dict(facecolor=fc, linewidth=0.75, edgecolor="#2c3e4c"),
                whiskerprops=dict(linewidth=0.75, color="#2c3e4c"),
                capprops=dict(linewidth=0.75, color="#2c3e4c"),
                medianprops=dict(color="#1a2834", linewidth=1.3),
            )
            ax.plot(x, float(np.mean(clean)), "D", ms=3.4, color="#9e4314", zorder=5)

        # Plot individual sites/cities slightly offset to the right of the box
        ax.scatter(np.full(len(pts_vals), pts_x + 0.28), pts_vals, s=12,
                   color="#34495e" if r == "wind" else "#5a3470", alpha=0.52, edgecolor="none", zorder=4)

        # Resolve non-overlapping label y-positions for selected callouts
        picks = []
        for nm in callouts:
            m = np.flatnonzero(pts_names == nm)
            if len(m):
                picks.append((float(pts_vals[m[0]]), nm))
        picks.sort(key=lambda t: t[0])
        min_gap = (ylim[1] - ylim[0]) * 0.078
        ys_placed = []
        for yv, nm in picks:
            yt = yv
            if ys_placed and yt - ys_placed[-1] < min_gap:
                yt = ys_placed[-1] + min_gap
            ys_placed.append(yt)
        if ys_placed and ys_placed[-1] > ylim[1] - 0.03 * (ylim[1] - ylim[0]):
            shift = ys_placed[-1] - (ylim[1] - 0.03 * (ylim[1] - ylim[0]))
            ys_placed = [y - shift for y in ys_placed]
        for (yv, nm), yt in zip(picks, ys_placed):
            ax.scatter(pts_x + 0.28, yv, s=22, color="#a83214", edgecolor="white", lw=0.4, zorder=6)
            ax.annotate(
                f"{nm} ({yv:.0f}%)",
                xy=(pts_x + 0.30, yv), xytext=(pts_x + 0.44, yt),
                fontsize=6.8, color="#1f2d38", va="center", ha="left",
                arrowprops=dict(arrowstyle="-", color="#7d8a96", lw=0.5, shrinkA=1.0, shrinkB=1.5),
                zorder=7,
            )

        ax.set_xticks([g[3] for g in groups], [g[0] for g in groups])
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        ax.set_title(label, loc="left", fontsize=9.2, weight="semibold", pad=5)
        ax.tick_params(axis="x", labelsize=7.8)
        ax.tick_params(axis="y", labelsize=7.5)
        ax.grid(axis="y", alpha=0.22, lw=0.5)
        ax.set_axisbelow(True)
    axes_2d[0, 0].set_ylabel("Half-hours in wind range (%)", fontsize=8.4)
    axes_2d[1, 0].set_ylabel("Daylight hours in solar range (%)", fontsize=8.4)
    return fig
