# Figure index

[Download the complete figure atlas](figure_atlas.pdf). Individual links open a print PDF. Each has a PNG with the same filename stem. The catalogue retains the original figure IDs even where figures have moved to the supplement.

## Main manuscript

| Supplied figure | Revised figure and reading guide |
| --- | --- |
| 3 (opening overview) | [Infrastructure, mean resources and monthly cycles](f03_resources_with_cycles.pdf). The infrastructure panel shows 16 wind entries, 14 utility-scale solar entries, 16 distributed-solar centroids and 41 hydroelectric entries. Some entries share coordinates. Plant locations use grid-connection coordinates where needed. Below the climatology maps, the labelled monthly curves show the 12 regional cycles and their equally weighted mean. [Maps only](f03_resources.pdf) |
| 1 | [Persistent events](f01_events.pdf). Shading marks consecutive drought days in the selected region. The dashed line marks the fixed pooled resource threshold. The compound example shows both resources for the same dates. |
| 2 | [Solar intermittency on three days](f02_solar_days.pdf). Lines give irradiance and the hourly envelope G₉₉ (left axis). Translucent bars give the absolute change in G/G₉₉ since the preceding eligible clock hour (right axis); missing hours and nights are not bridged. |
| 4 (formerly 4–5i and 7d) | [Annual and seasonal regional resources](f04_regional_resources_seasonal.pdf). Rows show annual, DJF, MAM, JJA and SON values. (a) Rated-power wind hours and eligible daylight hours with G/G₉₉ > 0.80. (b) Regional wind- and solar-drought percentages with least-squares fits and Pearson correlations. Colour shows compound-drought frequency on a common scale. [Original annual figure](f04_regional_resources.pdf) · [Regional climatologies](../data/regional_cycle.csv) |
| 6 | [Hourly variability](f06_intermittency.pdf). Columns show annual, summer and winter means. The rows show absolute changes between adjacent hourly wind speeds or adjacent eligible daylight irradiance ratios. |
| 7 | [Drought geography](f07_regional_conditions.pdf). Wind, solar and compound drought maps show (a) percent of valid days, (b) mean annual longest spell and (c) record-longest spell. Map colour scales show their endpoints and expand the shorter solar spells. Triangles mark values outside the colour range. Annual spells stop at year-end; record spells may cross it. Missing days end both. The corresponding densities (d–f) include all finite cells; duration axes compress the tail above 20 days. |
| 8 | [Widespread drought episodes](f08_widespread_events.pdf). Shading marks an episode with at least five affected regions. Maps show deviations from the matching calendar-month climatology on the day of maximum affected-region count. All three cases reached twelve regions. |
| 9 | [Seasonal drought spells and event duration](f09_drought_events_per_year.pdf). Heatmaps give the number of spells active per year at each minimum regional extent. The lower panels show the duration and peak extent of all episodes affecting at least one region. [Original distribution of drought days by exact extent](f09_drought_extent.pdf) |
| 10 | [ENSO and drought days](f10_enso_drought.pdf). Differences in mean drought days per season, using annual P25. Of 28 complete summers, 7 were El Niño, 7 La Niña and 14 neither; in winter the counts were 5, 5 and 19. Each phase is compared with the third group for that same season. These reference groups also apply to Figures 11 and 12. |
| 11 | [ENSO and physical resources](f11_enso_resources.pdf). Rows give differences in seasonal mean 100-m scalar speed, shortwave radiation and daily rainfall (mm/day). S24 gives the other two seasons on the same scales. |
| 12 | [ENSO change in drought days](f12_regional_enso.pdf). Percent change in mean drought days per summer (DJF) or winter (JJA) relative to the reference group, 100 × (phase − reference) / reference, at each native land cell using the fixed annual P25. Columns are El Niño and La Niña in each season; each row has its own symmetric scale. Grey cells have fewer than one reference drought day per season, where a ratio is unstable. Figure 10 gives the same comparison in days. |
| 13 | [Resource correlation, drought overlap and regional partners](f13_dependence.pdf). Each off-diagonal matrix cell is labelled with its value. (a, b) Pearson correlations of regional daily wind and solar anomalies. (c) Jaccard overlap of the 66 region pairs for each resource, ranked, with five-year block-bootstrap intervals. (d–f) Jaccard overlap of wind, solar and compound drought days. (g) The most- and least-shared drought partner of each focal region; tile colour gives the resource. Region abbreviations follow the opening overview. [Pair values](../data/pair_overlap.csv) |

## Supplementary figures

| Figure | Revised figure and reading guide |
| --- | --- |
| Former 4–5 (manuscript S10) | [Hourly operating conditions](f04_05_operating_conditions.pdf). Two rows show wind (a–d) and solar (e–h) states and mean annual longest lulls. Beneath each map is a histogram of values at wind (16) or solar (30) sites. |
| S01 | [NZRA and VCSN climatologies](s01_vcsn_climatology.pdf). Rows compare 10-m wind, temperature, rainfall and shortwave radiation. The third column gives NZRA minus the gridded station-based Virtual Climate Station Network (VCSN) product. |
| S02–03 | Operating wind locations in [2011](s02_wind_sites_2011.pdf) and [2013](s03_wind_sites_2013.pdf). Traces are centred seven-day means for NZRA and VCSN. |
| S04–05 | High-elevation diagnostic points in [2011](s04_high_elevation_2011.pdf) and [2013](s05_high_elevation_2013.pdf). Traces give daily wind, temperature and radiation at the labelled locations. [Paired counts, correlations and mean differences](../data/vcsn_daily_agreement.csv) |
| S06–07 | Urban diagnostic points in [2011](s06_urban_2011.pdf) and [2013](s07_urban_2013.pdf). Daily series use the native units shown above each column. [Paired statistics](../data/vcsn_daily_agreement.csv) |
| S08 | [Distributions at infrastructure locations](s08_site_distributions.pdf). A point is the median for one entry and its line spans the 10th to 90th percentiles. Entries are ranked by median within each panel. Wind and radiation use daily values. Rainfall uses complete July–June totals for 41 hydroelectric entries. [Named values](../data/site_distributions.csv) |
| S09 | [Seasonal winds and site cycles](s09_seasonal_wind.pdf). All four maps share a scale. The curves below show each wind site's monthly climatology and their median. |
| S10 | [Extent and persistence](s10_extent_persistence.pdf). Monthly maximum affected-region count, conditional winter extent and cumulative event deficits versus duration. |
| S11 | [Individual event environments](s11_synoptic.pdf). Regional time series are scaled by the pooled annual threshold. Maps show wind-speed and radiation anomalies at the central date of the selected regional event. |
| S12 | [Engineering sensitivity](s12_event_environment.pdf). Columns show a representative site for each selected output-defined event. Rows show physical resources, generic capacity factors, rainfall and temperature. Shading gives event dates. |
| S13 | [Widespread event composites](s13_event_composites.pdf). Each independent episode with at least five affected regions contributes one peak-day anomaly. Wind, solar and compound rows contain 1,324, 841 and 224 episodes respectively. |
| S14 | [ENSO rainfall](s14_enso_rainfall.pdf). Percentage difference in seasonal mean rainfall relative to the reference group in Figure 10. |
| S15 | [ENSO drought at named sites](s15_site_enso.pdf). Points show percentage-point changes relative to the reference summers or winters. Bars give 95% season-bootstrap intervals. |
| S16 | [Seasonal regional correlations](s16_seasonal_dependence.pdf). Seasonal matrices of Pearson correlations of regional daily anomalies after removing the calendar-month mean and linear trend: wind (a–d) and solar (e–h). F13 gives the annual values. |
| S17 | [Geography of shared droughts](s17_drought_pair_maps.pdf). Lines connect the three pairs with the lowest and highest overlaps for each resource. All 66 pair estimates and uncertainty ranges appear in Figure 13c. |
| S18 | [Gridded drought frequency and persistence](s18_drought_persistence_maps.pdf). Percent of valid days, average of annual longest daily spells and longest daily spell in the record. These maps retain the spatial analysis from original Figure 7. |
| S19 | [Drought exposure at named sites](s19_site_exposure.pdf). Percentage of valid daily means below the resource threshold at the land cell of each site. |
| S20 (current supplement) | [Southland output spells](s20_southland_output.pdf). Regional and local capacity factors with local weather. Shading follows regional output thresholds. |
| S20 (legacy numbering) | [Operating conditions at named sites](s20_named_site_states.pdf). Each labelled site appears across the columns for its resource. [Wind values](../data/wind_site_states.csv) · [Solar values](../data/solar_site_states.csv) |
| S21 | [Season-specific drought thresholds and ENSO](s21_seasonal_enso_drought.pdf). Counterpart to Figure 10 using a pooled P25 specific to each season. |
| S22 | [Season-specific P25 drought extent](s22_seasonal_drought_extent.pdf). Seasonal distributions of drought days by exact extent using season-specific thresholds. |
| S23 | [Summer wind audit](s23_summer_wind_audit.pdf). Individual summers and bootstrap intervals for scalar speed and eastward wind, including the persistent-ONI sensitivity. |
| S24–25 | [ENSO resources](s24_enso_resources_mam_son.pdf) and [physical drought](s25_enso_drought_mam_son.pdf) in autumn and spring. El Niño, La Niña and reference groups contain 5, 4 and 20 autumns, and 8, 6 and 15 springs. |
| S26 | [Regional monthly cycles](s26_regional_seasonal_cycle.pdf). Standalone version of the monthly curves in Figure 3. |

## Drought event variants of Figure 9

The event plots use the fixed annual thresholds over 1990–2018. An episode is a run of complete days with at least one region in drought. The affected regions can change during the episode. An incomplete day ends the run. The peak is the first day with the maximum number of regions in drought at the same time.

- [Seasonal drought spells and event duration](f09_drought_events_per_year.pdf). Each heatmap column counts runs with at least the indicated number of regions in drought. A run counts once in each season it overlaps. Counts are divided by 29 years. The lower panels count each whole episode once, including episodes that cross seasons.
- [Longest drought episodes](f09_drought_event_longest.pdf). The daily number of regions in drought is shown for the longest wind, solar and compound episodes on common elapsed-day and region-count axes.
- [Event duration and geographic spread](f09_drought_event_spread.pdf). Each bubble represents the events with the same duration and peak number of affected regions. Bubble area scales with the square root of the event count. All panels use a logarithmic duration axis.

## Historical climate signal

| Figure | Revised figure and reading guide |
| --- | --- |
| C01 | [Native-grid trend maps](c01_historical_trends.pdf). Each land cell has its own slope per decade in annual mean wind, radiation and observed drought-day counts. Black dots identify areas where the cell’s individual 95% block-bootstrap interval includes zero. Dots are spaced for print; colours show all land cells. [Cell slopes and intervals](../data/grid_trends.nc) |
| C02 | [Seasonal wind and ENSO](c02_summer_wind.pdf). Mean 100-m wind-speed difference from the same season's reference group (F10, S24–25), at each native land cell. Both phases and all four seasons share a symmetric scale. Marks have the same significance definition as F11. |
| C04 | [National annual series](c04_national_series.pdf). Equally weighted regional means and drought-day percentages. [Annual series](../data/historical_annual.csv) · [Trend intervals](../data/historical_trends.csv) |

The [historical manuscript](../paper/climate_signal.pdf) uses the climatology overview, drought geography, seasonal ENSO wind maps and native-grid trends as Figures 1–4.

## Circulation and island means for widespread droughts

[Selected cases](v08_island_circulation.pdf) · [All-event composites](v13_island_circulation.pdf) · [Island means and wind components](../data/widespread_island_anomalies.csv)

The dot marks the first day with the largest number of affected regions in each episode. Composites give one such day per episode equal weight. Every anomaly uses the local calendar month's 1990–2018 mean. The circulation panels show ERA5 mean sea-level pressure departures in hPa and wind vector departures at 850 hPa. Arrows point towards the anomalous flow. The reference arrow differs between figures. Six-hourly ERA5 fields are integrated from midnight to midnight in fixed NZST by the trapezoidal rule. The other maps show NZRA daily 100 m wind speed, surface downward shortwave radiation, 1.5 m air temperature and rainfall.

NI and SI give area-weighted means of the shaded field over the North and South islands. Each mean uses the corresponding connected land mass on the NZRA grid, including diagonal neighbours and excluding smaller islands. Weights are proportional to the cosine of latitude. ERA5 pressure and wind components are bilinearly interpolated to those same cells before averaging. The CSV includes NZRA sea-level pressure and 10 m wind components for comparison. Positive components point east and north.

To rebuild with the project Python environment, run the following commands from the repository root. The first four commands require the raw archives and can be skipped when the derived NetCDFs are available.

```bash
"$PY" scripts/widespread_temperature.py temperature
"$PY" scripts/widespread_temperature.py rainfall
"$PY" scripts/widespread_circulation.py
OPENBLAS_NUM_THREADS=1 "$PY" scripts/widespread_era5.py
"$PY" scripts/island_weather_summary.py
"$PY" scripts/make_figures.py v08_island_circulation v13_island_circulation
```

### Summer and winter peaks

[Summer (DJF)](v13_island_circulation_summer.pdf) · [Winter (JJA)](v13_island_circulation_winter.pdf) · [Seasonal island means](../data/seasonal_island_anomalies.csv)

The seasonal panels retain the annual drought thresholds and group episodes by the NZST month of their first maximum. Each peak is compared with its own 1990–2018 calendar-month mean. Both figures use the same arrow scale and colour limits for each field, calculated from the 98th percentile of absolute anomalies across all six maps. The summer compound row shows a single event on 17 February 2010. It cannot establish a typical summer compound pattern.

| Season | Wind | Solar | Compound |
| --- | ---: | ---: | ---: |
| December–February | 305 | 81 | 1 |
| June–August | 390 | 306 | 164 |

The first two commands rebuild the seasonal NetCDFs from the source archives and check the full-year maps against the original composites.

```bash
OPENBLAS_NUM_THREADS=1 "$PY" scripts/seasonal_peaks.py land
OPENBLAS_NUM_THREADS=1 "$PY" scripts/seasonal_peaks.py era5
"$PY" scripts/island_weather_summary.py --seasonal
"$PY" scripts/make_figures.py v13_island_circulation_summer v13_island_circulation_winter
```
