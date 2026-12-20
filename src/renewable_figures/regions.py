"""Regional operating conditions, drought footprints and shared drought days."""

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import colors, patheffects
from matplotlib.text import Text
from matplotlib.ticker import MaxNLocator
from matplotlib.transforms import Bbox

from .hourly import SOLAR_THRESHOLD
from .style import (
    COLOUR,
    REGION_CODES,
    RESOURCES,
    SEASONS,
    WIND_UNIT,
    SUN_UNIT,
    WIDTH,
    draw_map,
    panels,
    scale,
    symmetric,
    title,
)


def regional_hour_percentages(counts, regions, region_numbers):
    weight = np.cos(np.deg2rad(regions.latitude))
    values = {}
    for resource in ("wind", "solar"):
        hits, valid = counts[resource + "_hits"], counts[resource + "_valid"]
        if bool(((hits > valid) | (hits < 0) | (valid <= 0)).any()):
            raise ValueError(f"Invalid hourly counts for {resource}")
        fraction = 100 * hits.astype("float64") / valid
        values[resource + "_hours_pct"] = [
            float(fraction.where(regions.reporting_region == number - 1).weighted(weight).mean())
            for number in region_numbers
        ]
    return values


def regional_values(cat):
    counts = cat.open("hourly_counts")
    regions = cat.open("regions")
    if counts.attrs["n_months"] != 348 or not counts.cell.equals(regions.cell):
        raise ValueError("Expected all 348 months on the NZRA land grid")
    if counts.attrs.get("solar_strict_gt") != SOLAR_THRESHOLD:
        raise ValueError("Rebuild hourly counts for the strict 0.80 solar threshold")
    names = cat.table("region_names").sort_values("region_number").copy()
    names = names.assign(**regional_hour_percentages(counts, regions, names.region_number))
    daily = cat.open("daily")
    flags = daily.drought_flag.sel(threshold_family="annual_p25", region=names.region_id.tolist())
    for resource in RESOURCES:
        flag = flags.sel(resource=resource)
        names[resource + "_days_pct"] = 100 * flag.mean("time").values
        names[resource + "_valid_days"] = flag.count("time").values
    names["solar_strict_gt"] = SOLAR_THRESHOLD
    return names


def regional_resources(cat):
    t = regional_values(cat)
    t.to_csv(cat.roots["local"] / "regional_values.csv", index=False)
    fig, (axes,) = panels(1, 2, 3.0)
    norm = colors.Normalize(np.floor(t.compound_days_pct.min()), np.ceil(t.compound_days_pct.max()))
    for i, (ax, x, y, name, xlabel, ylabel) in enumerate((
        (axes[0], t.wind_hours_pct, t.solar_hours_pct, "Regional high-resource hours",
         "Wind 12–25 m s⁻¹ (% of hours)", "G/G₉₉ > 0.80 (% of daylight hours)"),
        (axes[1], t.wind_days_pct, t.solar_days_pct, "Regional drought frequency",
         "Wind-drought days (%)", "Solar-drought days (%)"),
    )):
        dots = ax.scatter(x, y, c=t.compound_days_pct, cmap="viridis", norm=norm,
                          s=22, edgecolors=".2", linewidths=0.45)
        ax.set(xlabel=xlabel, ylabel=ylabel)
        ax.margins(x=0.15, y=0.14)
        title(ax, i, name)
    cb = fig.colorbar(dots, ax=axes, location="bottom", shrink=0.53, aspect=42, pad=0.03)
    cb.set_label("Compound-drought days (%)", labelpad=1)
    fig.canvas.draw()
    fig.set_layout_engine("none")
    for ax in axes:
        label_regional_points(ax, t.region_id, ax.collections[0].get_offsets())
    return fig


def _segments_intersect(a, b, c, d):
    def orient(p, q, r):
        return (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])

    o1, o2 = orient(a, b, c), orient(a, b, d)
    o3, o4 = orient(c, d, a), orient(c, d, b)
    return (o1 * o2 < 0) and (o3 * o4 < 0)


def _segment_hits_box(a, b, box):
    x0, y0, x1, y1 = box.x0, box.y0, box.x1, box.y1
    if max(a[0], b[0]) < x0 or min(a[0], b[0]) > x1 or max(a[1], b[1]) < y0 or min(a[1], b[1]) > y1:
        return False
    corners = ((x0, y0), (x1, y0), (x1, y1), (x0, y1))
    return any(_segments_intersect(a, b, corners[k], corners[(k + 1) % 4]) for k in range(4))


def label_regional_points(ax, region_ids, points, *, fontsize=7, separate_leaders=False):
    renderer = ax.figure.canvas.get_renderer()
    px = ax.figure.dpi / 72
    disp_points = ax.transData.transform(points)
    point_boxes = [Bbox.from_bounds(a - 3*px, b - 3*px, 6*px, 6*px) for a, b in disp_points]
    occupied = list(point_boxes)
    leaders = []
    lines = [line.get_path().transformed(line.get_transform()) for line in ax.lines]
    arrow_style = dict(arrowstyle="->", lw=0.45, color=".38", mutation_scale=5,
                       shrinkA=1, shrinkB=2.3)
    candidates = [(sx*k, sy*k) for k in (7, 10, 13, 16, 20, 24, 30, 38, 46) for sx, sy in
                  ((1, 1), (-1, 1), (1, -1), (-1, -1), (0, 1), (0, -1), (1, 0), (-1, 0))]
    for idx, (rid, (a, b)) in enumerate(zip(region_ids, points)):
        label = ax.annotate(REGION_CODES[rid], (a, b), xytext=(7, 7), textcoords="offset points",
                            fontsize=fontsize, arrowprops=None if separate_leaders else arrow_style)
        p0 = tuple(disp_points[idx])
        fallback = None
        for dx, dy in candidates:
            label.set_position((dx, dy))
            label.set_ha("left" if dx > 0 else "right" if dx < 0 else "center")
            label.set_va("bottom" if dy > 0 else "top" if dy < 0 else "center")
            label.update_positions(renderer)
            box = Text.get_window_extent(label, renderer).expanded(1.07, 1.12)
            within_axes = ax.bbox.contains(*box.p0) and ax.bbox.contains(*box.p1)
            if not within_axes or any(box.overlaps(other) for other in occupied):
                continue
            if any(line.intersects_bbox(box, filled=False) for line in lines):
                continue
            if fallback is None:
                fallback = (dx, dy, box)
            p1 = (p0[0] + dx * px, p0[1] + dy * px)
            if any(_segments_intersect(p0, p1, s0, s1) for s0, s1 in leaders):
                continue
            if any(_segment_hits_box(p0, p1, pb) for j, pb in enumerate(point_boxes) if j != idx):
                continue
            if any(_segment_hits_box(p0, p1, other) for other in occupied[len(point_boxes):]):
                continue
            chosen = (dx, dy, box, (p0, p1))
            break
        else:
            if fallback is None:
                raise ValueError(f"No non-overlapping label position for {rid}")
            dx, dy, box = fallback
            label.set_position((dx, dy))
            label.set_ha("left" if dx > 0 else "right" if dx < 0 else "center")
            label.set_va("bottom" if dy > 0 else "top" if dy < 0 else "center")
            label.update_positions(renderer)
            chosen = (dx, dy, box, (p0, (p0[0] + dx * px, p0[1] + dy * px)))
        occupied.append(chosen[2])
        leaders.append(chosen[3])
        if separate_leaders:
            ax.annotate("", (a, b), xytext=label.get_position(), textcoords="offset points",
                        arrowprops=arrow_style, zorder=1.9)
            label.set_path_effects([patheffects.withStroke(linewidth=1.8, foreground="white")])
            label.set_zorder(4)


DROUGHT_MAPS = (
    ("drought_probability", "Drought days", "%", 100),
    ("mean_annual_longest_spell_days", "Annual longest", "days", 1),
    ("record_longest_spell_days", "Record longest", "days", 1),
)

# The first and last ticks set each map's range, in percent or days.
DROUGHT_SCALES = {
    "wind": ("Blues", [(0, 20, 40, 60, 80), (0, 10, 20, 30), (0, 20, 40, 55)]),
    "solar": ("YlOrBr", [(15, 25, 35, 50), (5, 20, 50, 95), (5, 20, 50, 110)]),
    "compound": ("Purples", [(0, 5, 15, 25), (0, 5, 10, 18), (0, 10, 20, 35)]),
}


def drought_tile(fig, ax, ds, resource, j, label="", *, contrast=False):
    key, _, _, factor = DROUGHT_MAPS[j]
    cmap, tick_sets = DROUGHT_SCALES[resource]
    field = ds[f"{resource}_{key}"].values * factor
    ticks = tick_sets[j]
    lo, hi = ticks[0], ticks[-1]
    palette = colors.ListedColormap(plt.get_cmap(cmap)(np.linspace(0.24, 0.98, 256)))
    if contrast:
        palette = {"wind": "viridis", "solar": "inferno", "compound": "cividis"}[resource]
    im = draw_map(ax, field, ds, palette, (lo, hi), coastline=True)
    if resource == "solar" and j > 0:
        # Expand the lower end so the shorter solar spells are distinguishable.
        im.set_norm(colors.PowerNorm(0.55, vmin=lo, vmax=hi))
    lower, upper = np.nanmin(field) < lo, np.nanmax(field) > hi
    extend = ("both" if upper else "min") if lower else ("max" if upper else "neither")
    cb = scale(fig, im, ax, label, extend)
    cb.set_ticks(ticks)
    cb.ax.tick_params(labelsize=7, length=2.5, pad=2)
    return field


def drought_grid(fig, axes, ds):
    """Three resources by three persistence metrics; column letters a-c."""
    fields = [[] for _ in DROUGHT_MAPS]
    for i, r in enumerate(RESOURCES):
        for j, (_, name, _, _) in enumerate(DROUGHT_MAPS):
            ax = axes[i][j]
            unit_label = ("% of days" if j == 0 else "Days") if i == len(RESOURCES) - 1 else ""
            field = drought_tile(fig, ax, ds, r, j, unit_label)
            if i == 0:
                ax.set_title(f"{'abc'[j]}  {name}", fontsize=8.2)
            if j == 0:
                ax.text(-0.07, 0.52, r.capitalize(), transform=ax.transAxes, ha="center",
                        va="center", rotation=90, fontsize=8, weight="semibold")
            fields[j].append(field[np.isfinite(field)])
    return fields


def drought_geography(cat):
    fig = plt.figure(figsize=(5.2, 6.3))
    maps = fig.add_gridspec(3, 3, left=0.16, right=0.92, bottom=0.275, top=0.97,
                           wspace=0.055, hspace=0.09)
    distributions = fig.add_gridspec(1, 3, left=0.185, right=0.895, bottom=0.065, top=0.185,
                                     wspace=0.34)
    axes = [[fig.add_subplot(maps[i, j]) for j in range(3)] for i in range(len(RESOURCES))]
    with cat.open("duration") as ds:
        map_fields = drought_grid(fig, axes, ds)
    for j, ((_, name, unit, _), fields) in enumerate(zip(DROUGHT_MAPS, map_fields)):
        density = fig.add_subplot(distributions[0, j])
        title(density, 3 + j, "")
        width = (2, 2, 4)[j]
        end = max(np.max(f) for f in fields)
        edges = np.arange(0, np.ceil(end / width) + 1) * width
        for r, field in zip(RESOURCES, fields):
            heights, _ = np.histogram(field, bins=edges, density=True)
            density.stairs(heights, edges, label=r.capitalize(), color=COLOUR[r], lw=1.1)
        density.set(xlim=(0, edges[-1]), ylim=(0, None))
        density.set_xlabel(f"{name} ({unit})", fontsize=8)
        density.tick_params(labelsize=7)
        density.yaxis.set_major_locator(MaxNLocator(3))
        if j > 0:
            density.set_xscale("symlog", linthresh=20)
            duration_ticks = (0, 10, 20, 50, 150) if j == 1 else (0, 10, 20, 75, 300)
            ticks = [v for v in duration_ticks if v <= edges[-1]]
            density.set_xticks(ticks, labels=[str(v) for v in ticks])
        if j == 0:
            density.set_ylabel("Density")
            handles, labels = density.get_legend_handles_labels()
            fig.legend(handles, labels, loc="center", bbox_to_anchor=(0.54, 0.219), ncols=3,
                       fontsize=7, handlelength=1.3)
    return fig


def event_timeline(ax, ds, timeline, resource, panel, *, show_peak):
    start, end = pd.Timestamp(ds.case_start.item()), pd.Timestamp(ds.case_end.item())
    s = timeline[
        (timeline.resource == resource)
        & timeline.date.between(start - pd.Timedelta(days=8), end + pd.Timedelta(days=8))
    ]
    ax.step(s.date, s.affected_regions, where="mid", color=COLOUR[resource])
    ax.axvspan(start, end, alpha=0.15, color=COLOUR[resource])
    ax.axhline(5, ls="--", lw=0.7, color=".4")
    ax.set(ylabel="Regions affected", ylim=(-0.4, 12.5), yticks=[0, 4, 8, 12])
    ax.xaxis.set_major_locator(mdates.AutoDateLocator(minticks=2, maxticks=3))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    heading = f"{resource.capitalize()} · {start.year}"
    if show_peak:
        peak = pd.Timestamp(ds.case_peak_date.item())
        ax.plot(peak, ds.case_peak_affected_regions.item(), "o", ms=4, color=".15",
                markeredgecolor="white", markeredgewidth=0.5, zorder=5)
        heading = f"{resource.capitalize()} · {peak:%d %b %Y}"
    title(ax, panel, heading)


def widespread(cat, composite=False, *, temperature=False, rainfall=False):
    source = cat.open("widespread")
    timeline = cat.table("timeline").query("threshold_family == 'annual_p25'")
    fields = [
        ("wind_speed_100m", "Wind", WIND_UNIT),
        ("surface_downward_shortwave", "Shortwave", SUN_UNIT),
    ]
    if temperature:
        source = source.merge(cat.open("widespread_temperature"), join="exact", compat="no_conflicts")
        fields.append(("temperature", "Temperature", "°C"))
    if rainfall:
        source = source.merge(cat.open("widespread_rainfall"), join="exact", compat="no_conflicts")
        fields.append(("rainfall", "Rainfall", "mm day⁻¹"))
    ratios = ([] if composite else [1.28]) + [1] * len(fields)
    width = (3.6 if composite else 6.08) + 1.8 * (len(fields) - 2)
    fig, axes = panels(3, len(ratios), 5.85, width=width, width_ratios=ratios)
    for i, resource in enumerate(RESOURCES):
        ds = source.sel(resource=resource)
        if not composite:
            ax = axes[i, 0]
            event_timeline(ax, ds, timeline, resource, axes.shape[1] * i, show_peak=rainfall)
        for j, (v, label, unit) in enumerate(fields):
            suffix = "_widespread_composite_anomaly" if composite else "_case_anomaly"
            ax = axes[i, j + int(not composite)]
            cmap = "BrBG" if v == "rainfall" else "RdBu_r"
            im = draw_map(ax, ds[v + suffix], ds, cmap, symmetric(source[v + suffix]))
            text = f"{resource.capitalize()} · {label.lower()}" if composite else label
            if composite and (temperature or rainfall):
                count = int(ds.widespread_event_count)
                text = label
                if j == 0:
                    ax.text(-0.04, 0.5, f"{resource.capitalize()}\nn = {count:,}",
                            transform=ax.transAxes, rotation=90, ha="right", va="center",
                            fontsize=8, weight="bold")
            title(ax, i * axes.shape[1] + j + int(not composite), text)
            if i == 2:
                scale(
                    fig, im, axes[:, j + int(not composite)].tolist(), f"Anomaly ({unit})", "both"
                )
    return fig


def extent_probability(cat, family="annual_p25"):
    t = cat.table("pmf").query("conditioning == 'conditional_positive' and threshold_family == @family")
    grids = {}
    for resource in RESOURCES:
        rows = []
        for season in SEASONS:
            v = t[(t.resource == resource) & (t.season == season)]
            prob = v.set_index("affected_regions").probability
            if not np.isclose(prob.sum(), 1) or not prob.index.isin(range(1, 13)).all():
                raise ValueError(f"Incomplete extent PMF for {family}/{season}/{resource}")
            # The archive has rows only for observed counts. Unobserved bins have zero mass.
            rows.append(100 * prob.reindex(range(1, 13), fill_value=0).values)
        grids[resource] = np.array(rows)
    top = 10 * np.ceil(max(g.max() for g in grids.values()) / 10)
    return extent_heatmaps(grids, top, lambda value: "<1" if value < 0.5 else f"{value:.0f}",
                           "Number of regions affected")


def extent_heatmaps(grids, top, format_value, xlabel, *, heading=None, fig=None,
                    xticklabels=None, yticklabels=None, divider_row=None):
    """Draw the three seasonal heatmaps on the same square-root scale."""
    if fig is None:
        fig, axes = panels(3, 1, 3.95, width=5.6, sharex=True)
    else:
        axes = fig.subplots(3, 1, sharex=True, squeeze=False)
    if heading:
        fig.suptitle(heading, fontsize=10, fontweight="semibold")
    norm = colors.PowerNorm(0.5, vmin=0, vmax=top)
    xlabels = range(1, 13) if xticklabels is None else xticklabels
    ylabels = SEASONS if yticklabels is None else yticklabels
    nrows = len(ylabels)
    for i, (resource, cmap) in enumerate(zip(RESOURCES, ("Blues", "Oranges", "Purples"))):
        ax, grid = axes[i, 0], grids[resource]
        im = ax.imshow(grid, cmap=cmap, norm=norm, aspect="auto", interpolation="nearest")
        for (row, col), value in np.ndenumerate(grid):
            if value == 0:
                continue
            red, green, blue, _ = im.cmap(im.norm(value))
            light = 0.299 * red + 0.587 * green + 0.114 * blue
            ax.text(col, row, format_value(value), ha="center", va="center",
                    fontsize=6.3, color="#171717" if light > 0.5 else "white")
        ax.set_xticks(range(12), labels=xlabels)
        ax.set_yticks(range(nrows), labels=ylabels)
        ax.set_xticks(np.arange(-0.5, 12), minor=True)
        ax.set_yticks(np.arange(-0.5, nrows), minor=True)
        ax.grid(which="minor", color="white", lw=0.8)
        if divider_row is not None:
            ax.axhline(divider_row - 0.5, color="white", lw=2.2, zorder=3)
        ax.tick_params(which="both", length=0)
        for side in ax.spines.values():
            side.set_visible(False)
        title(ax, i, resource.capitalize())
    axes[-1, 0].set_xlabel(xlabel)
    return fig


def matrix(ax, arr, amp, cmap, fontsize=5.1, short=False):
    a = arr.transpose("region", "region_2").values.copy()
    np.fill_diagonal(a, np.nan)
    im = ax.imshow(a, cmap=cmap, vmin=amp[0], vmax=amp[1], interpolation="nearest")
    for i, j in zip(*np.where(np.isfinite(a))):
        red, green, blue, _ = im.cmap(im.norm(a[i, j]))
        light = 0.299 * red + 0.587 * green + 0.114 * blue
        text = f"{round(a[i, j], 2) + 0.0:.2f}"
        # Short labels keep the narrow hyphen so negative values fit in 12-pt cells.
        text = text.replace("0.", ".", 1) if short else text.replace("-", "−")
        ax.text(j, i, text, ha="center", va="center", fontsize=fontsize,
                color="#171717" if light > 0.55 else "white")
    for setter, ids in ((ax.set_xticks, arr.region_2), (ax.set_yticks, arr.region)):
        setter(range(len(ids)), labels=[REGION_CODES[v] for v in ids.values])
    ax.tick_params(length=1.5, pad=1, labelsize=6.3)
    ax.tick_params(axis="x", labelrotation=90)
    return im


def dependence(cat):
    d = cat.open("dependence").sel(season="ANN")
    co = cat.open("compound").sel(season="ANN")
    rows = [
        [(d.correlation.sel(resource="wind"), "Wind correlation"),
         (d.correlation.sel(resource="solar"), "Solar correlation")],
        [(d.drought_jaccard.sel(resource="wind"), "Wind drought overlap"),
         (d.drought_jaccard.sel(resource="solar"), "Solar drought overlap"),
         (co.compound_drought_jaccard, "Compound drought overlap")],
    ]
    pairs = pair_table(cat)
    pairs[["resource", "region_left", "region_right", "value", "lo", "hi"]].to_csv(
        cat.roots["local"] / "pair_overlap.csv", index=False
    )
    height = 7.0
    side, gap, left = 2.0, 0.12, 0.34

    def axes_at(x, y, w, h):
        return fig.add_axes([x / WIDTH, y / height, w / WIDTH, h / height])

    fig = plt.figure(figsize=(WIDTH, height))
    row_y = [4.75, 2.2]
    letters = iter(range(7))
    for row, items in enumerate(rows):
        limits, cmap, unit, ticks = [
            ((-1, 1), "RdBu_r", "Pearson r", [-1, -0.5, 0, 0.5, 1]),
            ((0, 1), "magma_r", "Jaccard index", [0, 0.25, 0.5, 0.75, 1]),
        ][row]
        for n, (arr, label) in enumerate(items):
            x = left + n * (side + gap)
            ax = axes_at(x, row_y[row], side, side)
            im = matrix(ax, arr, limits, cmap, fontsize=5.2, short=True)
            if n:
                ax.tick_params(labelleft=False)
            title(ax, next(letters), label)
        cax = axes_at(x + side + 0.09, row_y[row] + 0.1 * side, 0.1, 0.8 * side)
        cb = fig.colorbar(im, cax=cax, ticks=ticks)
        cb.set_label(unit, labelpad=2)
        cb.outline.set_linewidth(0.45)
        cb.ax.tick_params(labelsize=7)
        if row == 0:
            ranked = axes_at(5.7, row_y[0], 1.45, side)
            for r in RESOURCES:
                s = pairs[pairs.resource == r].sort_values("value")
                rank = np.arange(1, len(s) + 1)
                ranked.fill_between(rank, s.lo, s.hi, color=COLOUR[r], alpha=0.23, lw=0)
                ranked.plot(rank, s.value, color=COLOUR[r], lw=1.2, label=r.capitalize())
            ranked.set(ylabel="Jaccard index", ylim=(0, 1), xlim=(1, len(s)),
                       xticks=[1, 33, len(s)], xlabel="Region-pair rank")
            ranked.legend(loc="upper left", fontsize=6.8, handlelength=1.2, labelspacing=0.2)
            title(ranked, next(letters), "Ranked pairs")
    partner_panel(axes_at(0.62, 0.42, 6.15, 1.25), pairs)
    title(fig.axes[-1], next(letters), "Least- and most-shared partners")
    return fig


def partner_panel(ax, pairs):
    """Tiles name each focal region's highest- and lowest-overlap partner."""
    code = {int(k[1:]): v for k, v in REGION_CODES.items()}
    rows = {"most": (4.6, 3.8, 3.0), "least": (1.6, 0.8, 0.0)}
    for r, y_most, y_least in zip(RESOURCES, rows["most"], rows["least"]):
        s = pairs[pairs.resource == r].sort_values("value")
        for n in range(1, 13):
            mine = s[(s.region_left == n) | (s.region_right == n)]
            for y, row in ((y_least, mine.iloc[0]), (y_most, mine.iloc[-1])):
                partner = int(row.region_right if row.region_left == n else row.region_left)
                ax.text(n, y, code[partner], ha="center", va="center", fontsize=6.3, color="white",
                        bbox=dict(boxstyle="round,pad=.18", fc=COLOUR[r], ec="none"))
    ax.set(xlim=(0.5, 12.5), ylim=(-0.5, 5.1), xticks=range(1, 13), xlabel="Focal region",
           yticks=[np.mean(rows["most"]), np.mean(rows["least"])], yticklabels=["Most", "Least"])
    ax.set_xticklabels([code[n] for n in range(1, 13)])
    ax.axhline(2.3, color=".82", lw=0.6)
    ax.tick_params(length=0, labelsize=7)
    ax.spines["left"].set_visible(False)


def pair_table(cat):
    t = cat.table("pairs").rename(
        columns={
            "drought_jaccard": "value",
            "drought_jaccard_ci_low": "lo",
            "drought_jaccard_ci_high": "hi",
        }
    )
    c = cat.table("compound_pairs").rename(
        columns={"compound_drought_jaccard": "value", "ci_low": "lo", "ci_high": "hi"}
    )
    return pd.concat([t, c.assign(resource="compound")], ignore_index=True)
