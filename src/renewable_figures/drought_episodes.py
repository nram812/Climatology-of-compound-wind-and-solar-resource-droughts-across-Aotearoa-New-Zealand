"""National drought episode rates, record durations and geographic extent."""

import numpy as np
import pandas as pd

from .regions import extent_heatmaps
from .style import COLOUR, RESOURCES, SEASONS, panels, plt, title


def national_extent(cat):
    timeline = cat.table("timeline").query("threshold_family == 'annual_p25'")
    extent = timeline.pivot(index="date", columns="resource", values="affected_regions")
    complete = timeline.pivot(index="date", columns="resource", values="complete_national_day")
    return extent.where(complete).asfreq("D")


def national_episodes(extent, minimum_regions=1):
    """Identify runs on a daily index and date each peak at its first occurrence."""
    rows = []
    for resource in RESOURCES:
        series = extent[resource]
        active = series.ge(minimum_regions).fillna(False).to_numpy(dtype=bool)
        boundaries = np.flatnonzero(np.diff(active, prepend=False, append=False))
        for begin, end in boundaries.reshape(-1, 2):
            run = series.iloc[begin:end]
            peak = run.idxmax()
            rows.append({
                "resource": resource,
                "start": run.index[0],
                "end": run.index[-1],
                "duration_days": len(run),
                "peak_date": peak,
                "peak_regions": int(run.loc[peak]),
                "peak_season": SEASONS[(peak.month % 12) // 3],
            })
    return pd.DataFrame(rows)


def seasonal_extent_days(extent):
    """Count drought days per season for each exact number of regions (1..12)."""
    counts = np.arange(1, 13)
    grids = {r: np.zeros((4, 12), dtype=int) for r in RESOURCES}
    season_idx = (extent.index.month % 12) // 3
    for season in range(4):
        block = extent.loc[season_idx == season]
        for resource in RESOURCES:
            grids[resource][season] = (block[resource].to_numpy()[:, None] == counts).sum(axis=0)
    return grids


def events_per_year(cat):
    extent = national_extent(cat)
    counts = seasonal_extent_days(extent)
    grids = {r: count / extent.index.year.nunique() for r, count in counts.items()}
    top = max(grid.max() for grid in grids.values())
    fig = plt.figure(figsize=(7.2, 7.15), layout="constrained")
    upper, lower = fig.subfigures(2, 1, height_ratios=(1.35, 1), hspace=0.04)
    extent_heatmaps(
        grids, top, lambda value: "<0.1" if value < 0.1 else f"{value:.1f}",
        "Regions simultaneously in drought",
        heading="Seasonal drought days (per year)", fig=upper,
        xticklabels=[str(k) for k in range(1, 13)],
        yticklabels=SEASONS,
    )
    axes = lower.subplots(1, 3, squeeze=False, sharex=True, sharey=True)
    draw_duration_spread(lower, axes, extent, first_panel=3)
    return fig


def longest_episodes(cat):
    extent = national_extent(cat)
    episodes = national_episodes(extent)
    longest = episodes.loc[episodes.groupby("resource").duration_days.idxmax()].set_index("resource")
    fig, axes = panels(3, 1, 4.75, width=6.5, sharex=True, sharey=True)
    fig.suptitle("Longest drought episode for each resource", fontweight="semibold")
    for i, resource in enumerate(RESOURCES):
        ax = axes[i, 0]
        record = longest.loc[resource]
        affected = extent.loc[record.start:record.end, resource].to_numpy()
        elapsed = np.arange(record.duration_days + 1)
        ax.stairs(affected, elapsed, fill=True, color=COLOUR[resource], alpha=0.19)
        ax.stairs(affected, elapsed, baseline=None, color=COLOUR[resource], lw=1.25)
        ax.set(ylim=(0, 12.6), yticks=[0, 4, 8, 12])
        ax.grid(axis="y", color=".89", linewidth=0.6)
        ax.set_axisbelow(True)
        title(ax, i, f"{resource.capitalize()}  ·  {record.duration_days} days")
        ax.set_title(f"{record.start:%d %b %Y} – {record.end:%d %b %Y}", loc="right",
                     fontsize=8, color=".27", fontweight="normal")
    axes[-1, 0].set(xlabel="Elapsed days", xlim=(0, int(longest.duration_days.max()) + 1))
    fig.supylabel("Regions in drought", fontsize=9)
    return fig


def simultaneous_spell_durations(extent):
    """Count consecutive-day spell lengths for each minimum simultaneous extent (1..12)."""
    rows = []
    for k in range(1, 13):
        episodes = national_episodes(extent, minimum_regions=k)
        if not episodes.empty:
            counts = episodes.groupby(["resource", "duration_days"]).size().reset_index(name="count")
            counts["min_regions"] = k
            rows.append(counts)
    return pd.concat(rows, ignore_index=True)


def duration_spread(cat):
    extent = national_extent(cat)
    fig, axes = panels(1, 3, 3.35, width=7.2, sharex=True, sharey=True)
    draw_duration_spread(fig, axes, extent)
    return fig


def draw_duration_spread(fig, axes, extent, first_panel=0):
    fig.suptitle("Spell duration by simultaneous extent", fontweight="semibold")
    spells = simultaneous_spell_durations(extent)
    for i, resource in enumerate(RESOURCES):
        ax = axes[0, i]
        sample = spells[spells.resource == resource]
        ax.scatter(sample.min_regions, sample.duration_days, s=5.5 * np.sqrt(sample["count"]),
                   facecolors=COLOUR[resource], edgecolors="none", alpha=0.78,
                   zorder=3)
        ax.set(yscale="log", xlim=(0.35, 12.65), ylim=(0.83, 150),
               xticks=range(1, 13), yticks=[1, 2, 4, 8, 16, 32, 64, 128])
        ax.set_yticklabels([1, 2, 4, 8, 16, 32, 64, 128])
        ax.tick_params(which="minor", left=False)
        ax.tick_params(axis="x", labelsize=6.5)
        ax.grid(color=".9", linewidth=0.55)
        title(ax, first_panel + i, resource.capitalize())
    axes[0, 0].set_ylabel("Spell duration (days)")
    axes[0, 1].set_xlabel("Minimum regions simultaneously in drought", fontsize=9)
    handles = [
        axes[0, 0].scatter([], [], s=5.5 * np.sqrt(count), color=".4", label=str(count))
        for count in (1, 10, 100, 500)
    ]
    fig.legend(handles=handles, title="Spell count",
               loc="outside lower center", ncols=4)
