"""Named locations and pairwise geography behind the regional summaries."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap
from .regions import pair_table
from .style import COLOUR, RESOURCES, panels, title, draw_map


def pair_geography(cat):
    t = pair_table(cat)
    regions = cat.open("regions")
    names = cat.table("region_names").set_index("region_number")
    fig, axes = panels(2, 3, 4.25, width=5.7)
    for j, r in enumerate(RESOURCES):
        s = t[t.resource == r].sort_values("value")
        for i, (sub, label) in enumerate([(s.head(3), "Least shared"), (s.tail(3), "Most shared")]):
            ax = axes[i, j]
            draw_map(
                ax,
                regions.reporting_region % 2,
                regions,
                ListedColormap(["#d5dcd8", "#e4e8e5"]),
                (-0.5, 1.5),
            )
            nodes = set()
            for row in sub.itertuples():
                ids = [int(row.region_left), int(row.region_right)]
                p = names.loc[ids]
                nodes.update(ids)
                ax.plot(p.centroid_longitude, p.centroid_latitude, lw=1.15, color=COLOUR[r])
            for n in nodes:
                p = names.loc[n]
                ax.text(
                    p.centroid_longitude,
                    p.centroid_latitude,
                    str(n),
                    ha="center",
                    va="center",
                    fontsize=7,
                    bbox=dict(boxstyle="round,pad=.08", fc="white", ec=".5", lw=0.4),
                )
            title(ax, 3 * i + j, f"{r.capitalize()} · {label.lower()}")
    return fig


def site_states(cat):
    wind = cat.table("wind_sites").set_index("name")
    solar = cat.table("solar_sites").query("complete_day")
    grouped = solar.groupby("site_name")
    daily = (
        cat.table("site_drought")
        .query("scope=='annual' and resource=='solar'")
        .set_index("site_name")
    )
    sol = pd.DataFrame(
        {
            "low_pct": 100
            * grouped.low_solar_hour_count.sum()
            / grouped.eligible_daylight_hour_count.sum(),
            "days_pct": 100 * daily.drought_probability,
            "record": daily.longest_spell_days,
        }
    )
    win = wind[
        [
            "hours_below_3m_s_pct",
            "hours_between_3_and_25m_s_pct",
            "hours_between_12_and_25m_s_pct",
            "mean_annual_longest_below_3m_s_lull_hours",
        ]
    ]
    fig = plt.figure(figsize=(183 / 25.4, 7.5), layout="constrained")
    grid = fig.add_gridspec(2, 1, height_ratios=[len(win), len(sol)])
    for i, (table, resource, labels) in enumerate(
        [
            (
                win,
                "wind",
                ["<3 m s⁻¹\n(%)", "3–25 m s⁻¹\n(%)", "12–25 m s⁻¹\n(%)", "Annual max\nlull (h)"],
            ),
            (
                sol,
                "solar",
                ["Low daylight\nhours (%)", "Drought\ndays (%)", "Record daily\nspell (d)"],
            ),
        ]
    ):
        table = table.sort_values(table.columns[0], ascending=False)
        table.to_csv(cat.roots["local"] / f"{resource}_site_states.csv")
        layout = grid[i].subgridspec(1, len(labels))
        for j, (var, label) in enumerate(zip(table, labels)):
            ax = fig.add_subplot(layout[0, j])
            y = np.arange(len(table))
            ax.hlines(y, 0, table[var], color=".85", lw=0.65)
            ax.scatter(table[var], y, s=9, color=COLOUR[resource])
            ax.set(
                yticks=y,
                yticklabels=table.index if j == 0 else [],
                ylim=(len(table) - 0.5, -0.5),
                xlim=(0, None),
            )
            ax.tick_params(axis="y", length=0, labelsize=6.6)
            if j == 0:
                ax.set_title(resource.capitalize() + " · " + label, fontsize=8)
            else:
                ax.set_title(label, fontsize=8)
    return fig
