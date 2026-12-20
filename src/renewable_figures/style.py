"""Shared print dimensions, map geometry, labels and export."""

from functools import cache
import json
import string

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
import numpy as np
from matplotlib.ticker import MaxNLocator

from .catalog import ROOT

WIDTH = 183 / 25.4
COLOUR = {"wind": "#186b94", "solar": "#bb5809", "compound": "#754c88"}
RESOURCES = tuple(COLOUR)
WIND_UNIT, SUN_UNIT = "m s⁻¹", "W m⁻²"
PHASES = {"positive": "El Niño", "negative": "La Niña", "neutral": "Reference"}
SEASONS = ("DJF", "MAM", "JJA", "SON")
REGION_CODES = dict(zip(
    (f"R{i:02d}" for i in range(1, 13)),
    ("Nth", "Akl", "Wai", "BoP", "GHB", "TMW", "WWa", "NTM", "WCS", "Can", "Ota", "Sth"),
))


def stipple(ax, mask, grid):
    """Mark every selected native cell; keep dense overlays faint at print size."""
    keep = np.asarray(mask, dtype=bool)
    return ax.scatter(grid.longitude.values[keep], grid.latitude.values[keep], s=0.015,
                      c=".12", alpha=0.035, linewidths=0, rasterized=True)


def style():
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8.5,
            "axes.titlesize": 9,
            "axes.titleweight": "semibold",
            "axes.titlepad": 4,
            "axes.labelsize": 8.5,
            "xtick.labelsize": 7.5,
            "ytick.labelsize": 7.5,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.linewidth": 0.6,
            "lines.linewidth": 1.25,
            "legend.frameon": False,
            "legend.fontsize": 7.5,
            "figure.constrained_layout.w_pad": 0.03,
            "figure.constrained_layout.h_pad": 0.026,
            "figure.constrained_layout.hspace": 0.012,
            "figure.constrained_layout.wspace": 0.012,
            "pdf.fonttype": 42,
            "savefig.facecolor": "white",
            "axes.unicode_minus": True,
        }
    )


def panels(rows, columns, height, width=WIDTH, **kwargs):
    return plt.subplots(
        rows, columns, figsize=(width, height), layout="constrained", squeeze=False, **kwargs
    )


def title(ax, i, label):
    ax.set_title(f"{string.ascii_lowercase[i]}   {label}", loc="left")


@cache
def _coastline_segments():
    return json.loads((ROOT / "data/nz_coastline.geojson").read_text())["coordinates"]


def draw_map(ax, values, geometry=None, cmap="viridis", limits=(None, None), *, coastline=False):
    """Draw native regular-grid pixels. Compact arrays carry their own grid indices."""
    if geometry is None:
        geometry = values
    data = np.asarray(values)
    if data.ndim == 1:
        y, x = geometry.y_index.values, geometry.x_index.values
        if data.shape != x.shape:
            raise ValueError("Map and compact grid have different sizes")
        data_grid = np.full(
            (int(y.max() - y.min()) + 1, int(x.max() - x.min()) + 1), np.nan, dtype="float32"
        )
        data_grid[y - y.min(), x - x.min()] = data
        lats, lons = geometry.latitude.values, geometry.longitude.values
        yspan, xspan = (lats.min(), lats.max()), (lons.min(), lons.max())
        data = data_grid
    else:
        lat = geometry["latitude" if "latitude" in geometry.coords else "lat"].values
        lon = geometry["longitude" if "longitude" in geometry.coords else "lon"].values
        xspan, yspan = (lon[0], lon[-1]), (lat[0], lat[-1])
    dx = (xspan[1] - xspan[0]) / (data.shape[1] - 1)
    dy = (yspan[1] - yspan[0]) / (data.shape[0] - 1)
    extent = (xspan[0] - dx / 2, xspan[1] + dx / 2, yspan[0] - dy / 2, yspan[1] + dy / 2)
    artist = ax.imshow(
        data,
        origin="lower",
        extent=extent,
        aspect=1.32,
        cmap=cmap,
        vmin=limits[0],
        vmax=limits[1],
        interpolation="none",
    )
    ax.set(xlim=(166.2, 178.75), ylim=(-47.55, -34.1 if coastline else -34.25))
    if coastline:
        ax.add_collection(
            LineCollection(_coastline_segments(), colors="#303b42", linewidths=0.24,
                           alpha=0.62, zorder=2),
            autolim=False,
        )
    ax.set_axis_off()
    return artist


def scale(fig, artist, axes, label, extend="neither"):
    cb = fig.colorbar(
        artist,
        ax=axes,
        location="bottom",
        shrink=0.90,
        pad=0.02,
        fraction=0.07,
        aspect=25,
        extend=extend,
    )
    cb.ax.xaxis.set_major_locator(MaxNLocator(4))
    cb.set_label(label, labelpad=1)
    cb.outline.set_linewidth(0.45)
    return cb


def symmetric(values, q=0.98):
    limit = float(np.nanquantile(np.abs(values), q))
    return (-limit, limit)


def nice_name(name):
    return (
        name.replace("--", "–")
        .replace("Manawatu", "Manawatū")
        .replace("West Coast", "West-central South Island")
    )
