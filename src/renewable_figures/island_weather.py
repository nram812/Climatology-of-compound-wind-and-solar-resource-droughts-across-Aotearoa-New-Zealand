"""Widespread-event weather maps, ERA5 circulation and island land means."""
import numpy as np
import pandas as pd
from matplotlib.collections import LineCollection
from matplotlib.colors import ListedColormap, TwoSlopeNorm
from matplotlib.ticker import MaxNLocator
from scipy.interpolate import RegularGridInterpolator
from scipy.ndimage import label

from .style import (RESOURCES, SUN_UNIT, WIND_UNIT, _coastline_segments, draw_map,
                    plt, symmetric, title)
from .regions import event_timeline

FIELDS = (
    ('mslp', 'MSLP & 850 hPa wind', 'hPa', 'PuOr_r', 1),
    ('wind_speed_100m', '100 m wind', WIND_UNIT, 'RdBu_r', 2),
    ('surface_downward_shortwave', 'Shortwave', SUN_UNIT, 'RdBu_r', 1),
    ('temperature', 'Air temperature', '°C', 'RdBu_r', 2),
    ('rainfall', 'Rainfall', '% of normal', 'BrBG', 0),
)

SEASON_NAMES = {
    'DJF': 'Summer',
    'MAM': 'Autumn',
    'JJA': 'Winter',
    'SON': 'Spring',
}


def island_weights(source):
    """Identify continuous land on each main island, including diagonal neighbours."""
    y, x = source.y_index.values, source.x_index.values
    land = np.zeros((y.max()+1, x.max()+1), bool)
    land[y, x] = True
    parts = label(land, np.ones((3, 3)))[0][y, x]
    largest = np.argsort(np.bincount(parts))[-2:]
    lat = source.latitude.values.astype(float)
    north, south = sorted(largest, key=lambda i: -lat[parts == i].mean())
    assert lat[parts == north].max() > -35 and lat[parts == south].min() < -46
    return {name: np.cos(np.deg2rad(lat)) * (parts == i)
            for name, i in [('NI', north), ('SI', south)]}


def inputs(cat, seasonal=False):
    if seasonal:
        land = cat.open('seasonal_peak_land')
        era = cat.open('seasonal_peak_era5')
        for k in ('season', 'resource', 'single_peak_date', 'widespread_event_count'):
            np.testing.assert_array_equal(land[k].values, era[k].values)
        return land, era
    land = cat.open('widespread')
    for field in ('temperature', 'rainfall', 'circulation'):
        land = land.merge(cat.open('widespread_' + field), join='exact', compat='no_conflicts')
    era = cat.open('widespread_era5')
    for k in ('resource', 'case_peak_date', 'widespread_event_count'):
        np.testing.assert_array_equal(land[k], era[k])
    return land, era


def island_means(land, era, composite):
    """Area averages at NZRA cells. Interpolate ERA5 to avoid coastline sampling bias."""
    weights = island_weights(land)
    suffix = '_widespread_composite_anomaly' if composite else '_case_anomaly'
    normal_suffix = '_widespread_composite_normal' if composite else '_case_normal'
    rows = []
    for resource in RESOURCES:
        s = land.sel(resource=resource)
        e = era.sel(resource=resource)
        data = {v: s[v + suffix].values for v in
                ['wind_speed_100m', 'surface_downward_shortwave', 'temperature', 'rainfall',
                 'mslp', 'u10', 'v10']}
        data['nzra_mslp'] = data.pop('mslp')
        has_rain_normal = ('rainfall' + normal_suffix) in s
        if has_rain_normal:
            rain_normal = s['rainfall' + normal_suffix].values
        for v in ['mslp', 'u_850', 'v_850']:
            interpolator = RegularGridInterpolator((e.latitude.values, e.longitude.values),
                                                   e[v + suffix].values)
            data[v] = interpolator((s.latitude.values, s.longitude.values))
        for island, weight in weights.items():
            row = dict(resource=resource, island=island, cells=np.count_nonzero(weight),
                       sample='composite' if composite else str(pd.Timestamp(s.case_peak_date.item()).date()),
                       events=int(s.widespread_event_count) if composite else 1)
            for key, values in data.items():
                if not np.isfinite(values[weight > 0]).all():
                    raise ValueError(f'Incomplete {resource} {island} {key}')
                row[key] = np.average(values[weight > 0], weights=weight[weight > 0])
            if has_rain_normal:
                norm_mean = np.average(rain_normal[weight > 0], weights=weight[weight > 0])
                row['rainfall_normal'] = norm_mean
                row['rainfall_pct'] = 100.0 * (norm_mean + row['rainfall']) / norm_mean
            rows.append(row)
    return pd.DataFrame(rows).set_index(['resource', 'island'])


def circulation(ax, ds, suffix, limits, composite, cmap, season=None):
    """MSLP shading and 850 hPa vector departures in geographic east/north."""
    p = ds['mslp' + suffix]
    # Preserve contrast for arrows over extreme pressure departures.
    cmap = ListedColormap(plt.get_cmap(cmap)(np.linspace(.16, .84, 256)))
    im = ax.pcolormesh(p.longitude, p.latitude, p, shading='nearest',
                       cmap=cmap, vmin=limits[0], vmax=limits[1], rasterized=True)
    ax.add_collection(LineCollection(_coastline_segments(), colors='#26252a', linewidths=.52))
    ax.set(xlim=(161.5, 183.5), ylim=(-50, -31), aspect=1.32)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    sub = ds.sel(latitude=slice(-49, -32), longitude=slice(162, 183)).isel(
        latitude=slice(None, None, 9), longitude=slice(None, None, 12))
    if not composite:
        ref = 15
    elif season in ('DJF', 'SON'):
        ref = 10
    else:
        ref = 5
    q = ax.quiver(sub.longitude.values, sub.latitude.values,
                  sub['u_850'+suffix].values, sub['v_850'+suffix].values,
                  angles='uv', units='width', scale=ref*9, pivot='middle', width=.0065,
                  headwidth=3.5, headlength=4.3, color='#16181d', minlength=.5)
    return im, q, ref


def figure(cat, composite=False, season=None, *, rainfall_pct=True):
    if season and not composite:
        raise ValueError('Seasonal selection requires peak-day composites')
    land, era = inputs(cat, seasonal=bool(season))
    suffix = '_widespread_composite_anomaly' if composite else '_case_anomaly'
    normal_suffix = '_widespread_composite_normal' if composite else '_case_normal'
    if not composite:
        timeline = cat.table('timeline').query("threshold_family == 'annual_p25'")
    widths = ([] if composite else [2.08]) + [1.84, 1.45, 1.45, 1.45, 1.45]
    gap = .18
    left = .55 if composite else .48
    width = sum(widths) + left + gap*(len(widths)-1) + .10
    row_step = 2.34
    top_bottom = 5.44
    height = 8.28 if season else 8.02
    fig = plt.figure(figsize=(width, height))
    if season:
        name = SEASON_NAMES[season]
        fig.text(.5, (height - .22)/height, f'{name} ({season}) Widespread drought anomalies',
                 ha='center', va='center', size=13.5, weight='bold', color='#253347')

    def axes(col, bottom, h, inset=0):
        x = left + sum(widths[:col]) + gap*col
        return fig.add_axes([(x+inset)/width, bottom/height, (widths[col]-2*inset)/width, h/height])

    if season:
        land, era = land.sel(season=season), era.sel(season=season)

    fields = tuple(
        (k, h, ('% of normal' if (k == 'rainfall' and rainfall_pct) else ('mm day⁻¹' if k == 'rainfall' else u)),
         c, (0 if (k == 'rainfall' and rainfall_pct) else (2 if k == 'rainfall' else d)))
        for k, h, u, c, d in FIELDS
    )

    limits = {}
    for key, *_ in fields:
        if key == 'rainfall' and rainfall_pct:
            limits[key] = (20.0, 250.0)
            continue
        field = (era if key == 'mslp' else land)[key + suffix]
        if key == 'mslp':
            field = field.sel(longitude=slice(160.5, 184.5), latitude=slice(-50, -31))
        q = 0.95 if key == 'surface_downward_shortwave' else 0.98
        limits[key] = symmetric(field, q=q)

    means = island_means(land, era, composite)
    for i, resource in enumerate(RESOURCES):
        bottom = top_bottom - i*row_step
        ds = land.sel(resource=resource)
        if not composite:
            ax = axes(0, bottom+.10, 1.92)
            event_timeline(ax, ds, timeline, resource, i*len(widths), show_peak=True)
            ax.set_title(ax.get_title(loc='left'), loc='left', fontsize=9.2, weight='semibold')
            start = pd.Timestamp(ds.case_start.item()) - pd.Timedelta(days=6)
            stop = pd.Timestamp(ds.case_end.item()) + pd.Timedelta(days=6)
            ax.set_xticks([start, start + (stop-start)//2, stop])
        else:
            count = int(ds.widespread_event_count)
            sample = f'n = {count:,}'
            singleton = season and count == 1
            if singleton:
                sample = f'Single event\n{pd.Timestamp(ds.single_peak_date.item()):%d %b %Y}'
            label_x = .27 if singleton else .21
            fig.text(label_x/width, (bottom+1.04)/height, f'{resource.capitalize()}\n{sample}',
                     va='center', ha='center', rotation=90, size=10.0, weight='bold')
        for j, (key, heading, unit, cmap, decimals) in enumerate(fields):
            col = j + int(not composite)
            ax = axes(col, bottom, 2.08)
            if j == 0:
                im, q, ref = circulation(ax, era.sel(resource=resource), suffix, limits[key],
                                         composite, cmap, season=season)
                if i == 0:
                    ax.quiverkey(q, .72, 1.16, ref, f'{ref} m s⁻¹', labelpos='E',
                                 labelsep=.04, fontproperties={'size': 7.8})
                    ax.text(.72, 1.21, ' ', transform=ax.transAxes, fontsize=7.8)
            elif key == 'rainfall' and rainfall_pct:
                rain_norm = ds['rainfall' + normal_suffix]
                rain_pct = 100.0 * (rain_norm + ds['rainfall' + suffix]) / rain_norm
                im = draw_map(ax, rain_pct, ds, cmap, limits[key], coastline=True)
                im.set_norm(TwoSlopeNorm(vmin=20.0, vcenter=100.0, vmax=250.0))
            else:
                im = draw_map(ax, ds[key+suffix], ds, cmap, limits[key], coastline=True)
            panel_idx = i*len(widths) + col
            if i == 0:
                ax.set_title(f'{chr(97 + panel_idx)}  {heading}', loc='left', fontsize=9.4, weight='semibold', pad=5)
            else:
                ax.set_title(chr(97 + panel_idx), loc='left', fontsize=9.4, weight='semibold', pad=3)

            val_key = 'rainfall_pct' if (key == 'rainfall' and rainfall_pct) else key
            ni_v = means.loc[(resource, 'NI'), val_key]
            si_v = means.loc[(resource, 'SI'), val_key]
            if key == 'rainfall' and rainfall_pct:
                label_txt = f'NI = {ni_v:.0f}%\nSI = {si_v:.0f}%'
            else:
                label_txt = f'NI = {ni_v:+.{decimals}f}\nSI = {si_v:+.{decimals}f}'.replace('-', '−')

            if j == 0:
                ax.text(0.96, 0.04, label_txt, transform=ax.transAxes, ha='right', va='bottom',
                        fontsize=7.1, weight='normal', color='#253347', linespacing=1.32,
                        bbox=dict(facecolor='white', alpha=0.82, edgecolor='none', pad=1.4))
            else:
                ax.text(0.55, 0.05, label_txt, transform=ax.transAxes, ha='left', va='bottom',
                        fontsize=7.1, weight='normal', color='#253347', linespacing=1.32)

            if i == 2:
                cb = fig.colorbar(im, cax=axes(col, .42, .082, .05),
                                  orientation='horizontal', extend='both')
                if key == 'rainfall' and rainfall_pct:
                    cb.set_ticks([20, 60, 100, 175, 250])
                else:
                    cb.ax.xaxis.set_major_locator(MaxNLocator(4))
                cb.ax.tick_params(length=2, pad=2)
                if j == 0:
                    cb.set_label('MSLP anomaly (hPa)', labelpad=1)
                elif key == 'rainfall' and rainfall_pct:
                    cb.set_label('Rainfall (% of normal)', labelpad=1)
                else:
                    cb.set_label(f'Anomaly ({unit})', labelpad=1)
                cb.outline.set_linewidth(.45)
    return fig
