"""Operating conditions and distributions across sites."""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator
from .style import WIDTH, draw_map

WIND = [
    ("hours_below_3m_s_pct", "Wind < 3 m s⁻¹"),
    ("hours_between_3_and_25m_s_pct", "Wind 3–25 m s⁻¹"),
    ("hours_between_12_and_25m_s_pct", "Wind 12–25 m s⁻¹"),
    ("mean_annual_longest_below_3m_s_lull_hours", "Longest wind lull"),
]
SOLAR = [
    ("low_solar_daylight_hours_pct", "Solar k < 0.20"),
    ("attenuated_solar_daylight_hours_pct", "Solar 0.20 ≤ k < 0.80"),
    ("near_clear_solar_daylight_hours_pct", "Solar k ≥ 0.80"),
    ("mean_annual_longest_low_solar_run_hours", "Longest solar lull"),
]


def operating_states(cat):
    sites = cat.table("verified_sites")
    wind = cat.open("wind_states")
    solar = cat.open("solar_states").sel(season="ANN")
    fig = plt.figure(figsize=(WIDTH, 4.65), layout="constrained")
    grid = fig.add_gridspec(2, 4)
    for row, (resource, ds, specs, cmap) in enumerate(
        [("wind", wind, WIND, "viridis"), ("solar", solar, SOLAR, "magma")]
    ):
        cells = sites[sites.resource == resource]["source_cell"].to_numpy(dtype=int)
        for col, (variable, label) in enumerate(specs):
            letter = "abcdefgh"[row * 4 + col]
            tile = grid[row, col].subgridspec(2, 1, height_ratios=[9, 1], hspace=0.05)
            ax = fig.add_subplot(tile[0])
            field = ds[variable].values
            points = np.sort(field[cells])
            points = points[np.isfinite(points)]
            low, high = np.nanquantile(field, [0.005, 0.995])
            low, high = min(low, points.min()), max(high, points.max())
            ticks = MaxNLocator(3, steps=[1, 2, 2.5, 5, 10]).tick_values(low, high)
            limits = ticks[0], ticks[-1]
            im = draw_map(ax, field, ds, cmap, limits)
            cb = fig.colorbar(im, ax=ax, location="right", fraction=0.11, pad=0.01,
                              shrink=0.95, aspect=11, ticks=ticks)
            cb.ax.tick_params(labelsize=7.6, pad=1.5, length=2.5, width=0.5)
            cb.set_label(
                "Hours" if col == 3 else ("% half-hours" if row == 0 else "% daylight hours"),
                fontsize=7.6,
                labelpad=2,
            )
            cb.outline.set_linewidth(0.45)
            ax.set_title(f"{letter}  {label}", fontsize=8.2, pad=1.5)
            # Site histograms share units with the adjacent colourbar.
            strip = fig.add_subplot(tile[1])
            n, _, _ = strip.hist(points, bins="sturges", color="#647989", edgecolor="white", lw=0.3)
            strip.set(ylim=(0, n.max()), yticks=[])
            strip.xaxis.set_major_locator(MaxNLocator(4))
            for side in ("top", "left", "right"):
                strip.spines[side].set_visible(False)
            strip.spines["bottom"].set_linewidth(0.4)
            strip.tick_params(axis="x", length=1.5, width=0.4, pad=0.8, labelsize=6.2)
    return fig
