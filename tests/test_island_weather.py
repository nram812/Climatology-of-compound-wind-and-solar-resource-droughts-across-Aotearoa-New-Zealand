import numpy as np
import pandas as pd
from renewable_figures.catalog import Catalog
from renewable_figures.island_weather import island_weights, island_means, inputs


def test_island_geography():
    s = Catalog().open('widespread')
    w = island_weights(s)
    assert not np.any(w['NI'] * w['SI'])
    assert np.count_nonzero(w['NI']) == 64677
    assert np.count_nonzero(w['SI']) == 92572
    # Cook Strait makes a single latitude division ambiguous.
    for lat, lon, key in [(-41.29, 174.78, 'NI'), (-41.27, 173.28, 'SI'),
                          (-36.88, 174.75, 'NI'), (-45.88, 170.50, 'SI')]:
        i = np.argmin((s.latitude.values-lat)**2 + (s.longitude.values-lon)**2)
        assert w[key][i] > 0


def test_island_weather_anomalies():
    land, era = inputs(Catalog())
    for field in ('mslp', 'u10', 'v10', 'temperature', 'rainfall'):
        counts = land[field + '_widespread_composite_n_days'].values
        assert (counts == land.widespread_event_count.values[:, None]).all()
    for composite in (False, True):
        m = island_means(land, era, composite)
        assert len(m) == 6 and m.notna().all().all()
        np.testing.assert_allclose(m.loc['solar'].temperature, [.969, .224] if composite
                                   else [2.582, 2.808], atol=.001)
        assert (m.mslp * m.nzra_mslp > 0).all()


def test_seasonal_peaks_and_land_anomalies():
    """Reconstruct peaks from daily region counts independently of the events file."""
    cat = Catalog()
    land, era = inputs(cat, seasonal=True)
    timeline = cat.table('timeline').query("threshold_family == 'annual_p25'")
    daily = {}
    for key, column in [('rainfall', 'rainfall'), ('temperature', 'temperature_C')]:
        path = cat.roots['local'] / f'widespread_{key}_daily.csv'
        series = pd.read_csv(path, index_col='date', parse_dates=['date'])[column]
        daily[key] = series - series.groupby(series.index.month).transform('mean')
    for resource, frame in timeline.groupby('resource'):
        x = frame.set_index('date').sort_index()
        active = x.complete_national_day & x.affected_regions.ge(5)
        peaks = x.affected_regions[active].groupby((~active).cumsum()[active]).idxmax()
        for season, months in [('DJF', [12, 1, 2]), ('JJA', [6, 7, 8])]:
            dates = peaks[peaks.dt.month.isin(months)]
            sample = land.sel(resource=resource, season=season)
            assert sample.widespread_event_count.item() == len(dates)
            if len(dates) == 1:
                assert pd.Timestamp(sample.single_peak_date.item()) == dates.iloc[0]
            else:
                assert np.isnat(sample.single_peak_date.values)
            for key, anomalies in daily.items():
                assert anomalies.loc[dates].notna().all()
                values = sample[key + '_widespread_composite_anomaly'].values
                np.testing.assert_allclose(values.mean(dtype='f8'), anomalies.loc[dates].mean(), atol=1e-5)
    for season in ('DJF', 'JJA'):
        means = island_means(land.sel(season=season), era.sel(season=season), True)
        assert len(means) == 6 and means.notna().all().all()
