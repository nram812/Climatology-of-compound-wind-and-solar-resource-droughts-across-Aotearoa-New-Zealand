"""Supplementary comparisons with the Virtual Climate Station Network (including rain_bc)."""

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .style import WIND_UNIT, SUN_UNIT, panels, title, scale, draw_map


def climatology(cat):
    """Compare 1990–2018 NZRA climatologies with VCSN (using rain_bc for rainfall)."""
    ds = cat.open("vcsn_rainbc")
    fig = plt.figure(figsize=(5.10, 8.15), layout="constrained")
    fig.get_layout_engine().set(h_pad=0.022, w_pad=0.008, hspace=0.032, wspace=0.008)
    grid = fig.add_gridspec(4, 3, hspace=0.036, wspace=0.015)

    specs = [
        ("wind_speed_10m", "nzra_wind_speed_10m", "vcsn_wind_speed_10m", "bias_wind_speed_10m",
         "10 m wind", WIND_UNIT, "YlGnBu", (0, 8), "RdBu_r", 2.5, ".2f"),
        ("temperature", "nzra_temperature", "vcsn_temperature", "bias_temperature",
         "Air temperature", "°C", "viridis", (2, 18), "RdBu_r", 4.0, ".2f"),
        ("rainfall_bc", "nzra_rainfall", "vcsn_rainfall_bc", "bias_rainfall_bc",
         "Annual rainfall", "mm yr⁻¹", "GnBu", (500, 6500), "BrBG", 1800, ".0f"),
        ("surface_downward_shortwave", "nzra_surface_downward_shortwave",
         "vcsn_surface_downward_shortwave", "bias_surface_downward_shortwave",
         "Shortwave", SUN_UNIT, "inferno", (80, 190), "RdBu_r", 30, ".1f"),
    ]
    col_headers = ["NZRA", "VCSN", "NZRA − VCSN"]

    for i, (var, nkey, vkey, bkey, label, unit, cmap, limits, bcmap, bias, fmt) in enumerate(specs):
        axes_row = []
        for j, (field_key, is_bias) in enumerate([(nkey, False), (vkey, False), (bkey, True)]):
            ax = fig.add_subplot(grid[i, j])
            axes_row.append(ax)
            im = draw_map(
                ax,
                ds[field_key],
                ds,
                bcmap if is_bias else cmap,
                (-bias, bias) if is_bias else limits,
                coastline=True,
            )
            letter = chr(97 + 3 * i + j)
            if i == 0:
                ax.set_title(f"{letter}   {col_headers[j]}", loc="left", fontsize=9.0, weight="semibold", pad=3)
            else:
                ax.set_title(f"{letter}", loc="left", fontsize=8.6, weight="semibold", pad=2)

            if j == 0:
                ax.text(
                    -0.06, 0.5, label, transform=ax.transAxes, rotation=90,
                    ha="center", va="center", fontsize=8.4, weight="semibold", color="#1f2d38",
                )
            if j == 1:
                cb = scale(fig, im, axes_row[:2], f"{label} ({unit})", "both")
                cb.ax.tick_params(labelsize=6.8)
                cb.set_label(f"{label} ({unit})", fontsize=7.4, labelpad=1.5)
            if j == 2:
                cb = scale(fig, im, ax, f"Bias ({unit})", "both")
                cb.ax.tick_params(labelsize=6.8)
                cb.set_label(f"Bias ({unit})", fontsize=7.4, labelpad=1.5)
                # Spatial (pattern) Pearson correlation, RMSE and mean bias across all common land cells
                m = ds[nkey].values.astype(float)
                r_arr = ds[vkey].values.astype(float)
                ok = np.isfinite(m) & np.isfinite(r_arr)
                diff = m[ok] - r_arr[ok]
                r_val = float(np.corrcoef(m[ok], r_arr[ok])[0, 1])
                rmse_val = float(np.sqrt(np.mean(diff ** 2)))
                bias_val = float(np.mean(diff))
                stat_txt = (
                    f"r = {r_val:.2f}\n"
                    f"RMSE = {rmse_val:{fmt}}\n"
                    f"Δ = {bias_val:+{fmt}}"
                ).replace("-", "−")
                ax.text(
                    -0.05, 0.97, stat_txt, transform=ax.transAxes, ha="left", va="top",
                    fontsize=6.1, color="#1a2733", linespacing=1.24,
                    bbox=dict(boxstyle="round,pad=0.20", facecolor="white", alpha=0.90, edgecolor="#cad3da", lw=0.45),
                )
    return fig


def daily_comparison(cat, group, year):
    """Compare NZRA and VCSN (including rain_bc) across wind, temperature, shortwave and rainfall."""
    d = cat.table("vcsn_daily_all")
    d = d[(d.point_type == group) & (d.year == year)].copy()
    names = list(dict.fromkeys(d.point_name.tolist()))
    variables = ["wind_speed_10m", "temperature", "surface_downward_shortwave", "rainfall"]
    labels = {
        "wind_speed_10m": f"10 m wind ({WIND_UNIT})",
        "temperature": "Temperature (°C)",
        "surface_downward_shortwave": f"Shortwave ({SUN_UNIT})",
        "rainfall": "Precipitation (mm d⁻¹)",
    }
    stat_fmts = {
        "wind_speed_10m": ".1f",
        "temperature": ".1f",
        "surface_downward_shortwave": ".0f",
        "rainfall": ".1f",
    }

    fig, axes = panels(
        len(names), len(variables), 1.38 * len(names) + 0.85,
        width=7.55, sharex=True, sharey="col",
    )
    fig.get_layout_engine().set(h_pad=0.04, w_pad=0.035, hspace=0.08, wspace=0.06)

    for j, v in enumerate(variables):
        # Compute column-wide y-limits with headroom so stats badges never cover peaks
        col_vals = []
        col_frames = {}
        for point in names:
            raw_df = (
                d[(d.point_name == point) & (d.variable == v)]
                .set_index("date")
                .sort_index()[["nzra", "vcsn"]]
            )
            plot_df = raw_df.asfreq("D").rolling(7, center=True, min_periods=7).mean() if group == "sites" else raw_df
            col_frames[point] = (raw_df, plot_df)
            vals = plot_df.to_numpy().ravel()
            vals = vals[np.isfinite(vals)]
            if len(vals):
                col_vals.append(vals)
        all_v = np.concatenate(col_vals) if col_vals else np.array([0.0, 1.0])
        ymin, ymax = float(np.min(all_v)), float(np.max(all_v))
        span = max(ymax - ymin, 1e-3)
        if v in ("wind_speed_10m", "surface_downward_shortwave", "rainfall"):
            ylo = 0.0
            yhi = ymax + 0.28 * span
        else:
            ylo = ymin - 0.08 * span
            yhi = ymax + 0.28 * span

        for i, point in enumerate(names):
            ax = axes[i, j]
            raw_df, plot_df = col_frames[point]

            if v == "rainfall" and group != "sites":
                ax.vlines(plot_df.index, 0, plot_df["vcsn"], color="#c96a24", lw=0.75, alpha=0.72, label="VCSN (rain_bc)")
                ax.vlines(plot_df.index, 0, plot_df["nzra"], color="#185f87", lw=0.65, alpha=0.78, label="NZRA")
            else:
                ax.plot(plot_df.index, plot_df["vcsn"], lw=0.78, color="#c96a24", alpha=0.86, label="VCSN (rain_bc)" if v == "rainfall" else "VCSN")
                ax.plot(plot_df.index, plot_df["nzra"], lw=0.82, color="#185f87", alpha=0.92, label="NZRA")

            # Stats always computed on raw daily paired observations
            paired = raw_df.dropna()
            if len(paired) > 2:
                diff = paired["nzra"].to_numpy() - paired["vcsn"].to_numpy()
                r_val = float(paired["nzra"].corr(paired["vcsn"]))
                rmse_val = float(np.sqrt(np.mean(diff ** 2)))
                bias_val = float(np.mean(diff))
                fmt = stat_fmts[v]
                stat_txt = f"r={r_val:.2f}  RMSE={rmse_val:{fmt}}  Δ={bias_val:+{fmt}}".replace("-", "−")
                ax.text(
                    0.025, 0.96, stat_txt, transform=ax.transAxes, ha="left", va="top",
                    fontsize=5.4, color="#1a2733",
                    bbox=dict(boxstyle="round,pad=0.18", facecolor="white", alpha=0.86, edgecolor="#d0d8de", lw=0.35),
                )

            ax.set_ylim(ylo, yhi)
            ax.grid(axis="y", color="#cfd8df", lw=0.45, alpha=0.55)
            ax.set_axisbelow(True)
            ax.spines["left"].set_color("#7d8b96")
            ax.spines["bottom"].set_color("#7d8b96")
            ax.tick_params(labelsize=6.6, length=2.2, width=0.5, pad=2)

            if i == 0:
                ax.set_title(labels[v], fontsize=8.2, weight="semibold", pad=4)
            if j == 0:
                short_pt = (
                    point.replace(" high country", "\nhigh country")
                    .replace(" (I–III)", "\n(I–III)")
                    .replace("Central Southern Alps", "Central\nSouthern Alps")
                )
                ax.set_ylabel(short_pt, fontsize=7.0, fontweight="semibold", color="#202e3a", labelpad=4)
            ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 4, 7, 10]))
            ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))

    from matplotlib.lines import Line2D
    handles = [
        Line2D([], [], color="#185f87", lw=1.35, label="NZRA"),
        Line2D([], [], color="#c96a24", lw=1.35, label="VCSN (precip: rain_bc)"),
    ]
    group_label = (
        "Wind-farm locations (7-day means plotted; raw daily r, RMSE, Δ)"
        if group == "sites"
        else f"{group.replace('_', ' ').title()} points (daily means; raw daily r, RMSE, Δ)"
    )
    fig.suptitle(f"{year}  ·  {group_label}", fontsize=9.2, fontweight="semibold")
    fig.legend(handles=handles, ncol=2, loc="outside lower center", fontsize=7.6)
    return fig
