"""Export the island means and cross-check ERA5 pressure against NZRA."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.interpolate import RegularGridInterpolator

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from renewable_figures.catalog import Catalog
from renewable_figures.island_weather import inputs, island_means


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seasonal', action='store_true', help='Export DJF and JJA peak-day means')
    seasonal = parser.parse_args().seasonal
    cat = Catalog()
    land, era = inputs(cat, seasonal=seasonal)
    frames = []
    samples = [(s, True) for s in land.season.values] if seasonal else [(None, False), (None, True)]
    for season, composite in samples:
        lds = land.sel(season=season) if seasonal else land
        eds = era.sel(season=season) if seasonal else era
        frame = island_means(lds, eds, composite)
        if seasonal:
            frame.insert(0, 'season', season)
            singleton = lds.single_peak_date.to_series().dropna()
            for key, date in singleton.items():
                frame.loc[(key, slice(None)), 'sample'] = str(date.date())
        frames.append(frame)
        suffix = '_widespread_composite_anomaly' if composite else '_case_anomaly'
        for resource in land.resource.values:
            nz = lds.sel(resource=resource)
            e = eds.sel(resource=resource)
            pressure = RegularGridInterpolator((e.latitude.values, e.longitude.values),
                                               e['mslp' + suffix].values)
            a = pressure((nz.latitude.values, nz.longitude.values))
            b = nz['mslp' + suffix].values
            print(season or 'Annual', resource, suffix, 'MSLP spatial r, MAE (hPa)',
                  round(np.corrcoef(a, b)[0,1], 3), round(np.mean(np.abs(a-b)), 3))
    table = pd.concat(frames).rename(columns={
        'mslp': 'ERA5_MSLP_hPa', 'nzra_mslp': 'NZRA_MSLP_hPa',
        'u10': 'NZRA_eastward_10m_m_s', 'v10': 'NZRA_northward_10m_m_s',
        'u_850': 'ERA5_eastward_850hPa_m_s', 'v_850': 'ERA5_northward_850hPa_m_s',
        'wind_speed_100m': 'NZRA_100m_speed_m_s', 'temperature': 'NZRA_1.5m_temperature_degC',
        'surface_downward_shortwave': 'NZRA_shortwave_W_m2', 'rainfall': 'NZRA_rainfall_mm_day',
        'rainfall_normal': 'NZRA_rainfall_normal_mm_day', 'rainfall_pct': 'NZRA_rainfall_pct_of_normal',
    }).reset_index()
    table['island'] = table.island.map({'NI': 'North Island', 'SI': 'South Island'})
    print(table.round(3).to_string(index=False))
    output = 'seasonal_island_anomalies' if seasonal else 'island_anomalies'
    table.to_csv(cat.path(output), float_format='%.5f', index=False)


if __name__ == '__main__':
    main()
