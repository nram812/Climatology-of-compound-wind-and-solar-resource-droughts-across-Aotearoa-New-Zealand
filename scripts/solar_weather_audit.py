"""Compare peak selection, daily background and independent temperature extremes."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from renewable_figures.catalog import Catalog

cat = Catalog()
root = cat.roots['local']
events = cat.table('widespread_events').query("resource == 'solar'").sort_values('start_date')
timeline = cat.table('timeline').query("resource == 'solar' and threshold_family == 'annual_p25'").set_index('date')
active = timeline.affected_regions >= 5
peaks = pd.DatetimeIndex(events.peak_date)
ids = (~active).cumsum()[active]
values = timeline.affected_regions[active]
tied = values == values.groupby(ids).transform('max')
case = cat.open('widespread').sel(resource='solar')
start, end, peak = (pd.Timestamp(case[k].item()) for k in ['case_start','case_end','case_peak_date'])


def read(name):
    return pd.read_csv(root / f'widespread_{name}_daily.csv', parse_dates=['date'], index_col='date')


daily = read('temperature')[['temperature_C']]
for name in ['rainfall', 'vcsn', 'flow']:
    if not (root / f'widespread_{name}_daily.csv').exists():
        continue
    data = read(name)
    if name == 'rainfall':
        daily['rainfall_mm'] = data.rainfall
    if name == 'vcsn':
        daily['VCSN_min_C'] = data.tmin
        daily['VCSN_max_C'] = data.tmax
    if name == 'flow':
        daily['northward_wind_ms'] = data.filter(like='v10_').mean(axis=1)
        daily['RH_pct'] = 100 * data.filter(like='humidity_').mean(axis=1)
assert daily.index.equals(timeline.index)
anomaly = daily - daily.groupby(daily.index.month).transform('mean')
doy = daily - daily.groupby(daily.index.strftime('%m-%d')).transform('mean')
sample = anomaly.loc[peaks]
print('Peak dates with data', sample.count())
print('Peak date actual, normal', daily.loc[peak], daily.loc[peak]-anomaly.loc[peak])
print('Positive temperature fraction', (sample.temperature_C>0).mean())
print('Annual means above zero', (sample.temperature_C.groupby(peaks.year).mean()>0).sum())
print('Solar day coverage',anomaly.loc[active].count())
print('Temperature and rain by month',sample.groupby(peaks.month).mean().round(2))
summary = {
    str(peak.date()): anomaly.loc[peak],
    'Whole 60-day case': anomaly.loc[start:end].mean(),
    'Earliest peaks': sample.mean(),
    'Latest peaks': anomaly.loc[values[::-1].groupby(ids).idxmax()].mean(),
    'All tied peaks, equal episode weight': anomaly.loc[tied.index[tied]].groupby(ids).mean().mean(),
    'All days, equal episode weight': anomaly.loc[active].groupby(ids).mean().mean(),
    'All days, equal day weight': anomaly.loc[active].mean(),
    'Earliest peaks, calendar-date reference': doy.loc[peaks].mean(),
    'All days, calendar-date reference': doy.loc[active].mean(),
}
if 'northward_wind_ms' in sample:
    for label, mask in [('Northerly anomaly',sample.northward_wind_ms < 0),
                        ('Southerly anomaly',sample.northward_wind_ms > 0)]:
        print(label,mask.sum(),sample[mask].mean())
result = pd.DataFrame(summary).T
print(result.round(3).to_string())
result.to_csv(root / 'solar_weather_check.csv', index_label='sample')

# Compare the selected date with the same episode, using the same national grid.
import matplotlib.dates as mdates
from renewable_figures.style import plt, style, title, ROOT

style()
fig, axes = plt.subplots(3, 1, figsize=(7.2, 5.05), sharex=True, layout='constrained',
                         height_ratios=[0.8, 1.1, 1.1])
fig.suptitle('Widespread solar drought   ·   19 May to 17 July 2002', fontsize=11, weight='bold')
s = timeline.affected_regions.loc[start:end]
axes[0].step(s.index, s, where='mid', color='#99550a')
axes[0].plot(peak, s.loc[peak], 'o', color='.15', ms=4)
axes[0].set(ylim=(3.8, 13.2), yticks=[5, 8, 12], ylabel='Regions')
axes[0].axhline(5, color='.5', ls='--', lw=.7)
title(axes[0], 0, 'Regions affected   ·   First maximum on 21 May')
for i, (col, heading, unit, pos, neg) in enumerate([
    ('temperature_C', 'Daily mean air temperature', '°C', '#b53a29', '#2874ad'),
    ('rainfall_mm', 'Daily rainfall', 'mm', '#087d77', '#a76528')], start=1):
    ax = axes[i]
    series = anomaly.loc[start:end, col]
    ax.axhline(0, lw=.65, color='.25')
    ax.bar(series.index, series, width=.88, color=np.where(series > 0, pos, neg))
    ax.set_ylabel(f'Anomaly ({unit})')
    title(ax, i, f'{heading}   ·   21 May {series.loc[peak]:+.2f} {unit}   /   60-day mean {series.mean():+.2f} {unit}')
for ax in axes:
    ax.axvspan(peak-pd.Timedelta(hours=12), peak+pd.Timedelta(hours=12),
               edgecolor='.25', facecolor='none', lw=.9, zorder=4)
    ax.set_xlim(start-pd.Timedelta(days=1), end+pd.Timedelta(days=1))
axes[-1].set_xticks(pd.date_range(start, end, freq='7D'))
axes[-1].xaxis.set_major_formatter(mdates.DateFormatter('%d %b'))
axes[-1].set_xlabel('NZRA land-cell means relative to each calendar month, 1990–2018', labelpad=8)
for ext in ['pdf','png']:
    fig.savefig(ROOT / 'figures' / f'solar_drought_weather_check.{ext}', dpi=250, bbox_inches='tight')
