# End-to-End Processing Pipeline

This folder organises the workflow from raw 30-minute New Zealand Reanalysis (NZRA) surface files through to the daily and hourly analysis products used by the paper figures. Every script resolves archive paths through `config/datasets.yaml` overlaid with your gitignored `config/paths.local.yaml` file (copied from `config/paths.example.yaml`), so no machine-specific paths are embedded in the code.

## Data flow overview

```text
Raw archives (configured in config/paths.local.yaml)
  ├─ NZRA 30-min surface NetCDFs (1990–2018, 1.5 km)
  ├─ ERA5 6-hourly MSLP & 850 hPa winds (0.25°)
  └─ VCSN 5-km daily observations (including rain_bc)
        │
        ▼  Stage 1: pipeline/01_daily_nzra/          [PBS >20 GB RAM]
Intermediate daily store
  ├─ nzra_onshore_mask.nc (158,932 land cells)
  ├─ interim/monthly/{wind,solar,rain,synoptic}/YYYYMM.zarr
  └─ processed/nzra_daily_core.zarr (fixed NZST, complete days)
        │
        ├──▶ Stage 2: pipeline/02_regions_and_droughts/   [Interactive <20 GB]
        │      ├─ nzra_reporting_regions.nc (12 north–south regions)
        │      ├─ nzra_physical_first_region_daily.nc (pooled P25 thresholds)
        │      ├─ nzra_physical_drought_duration_metrics.nc
        │      ├─ seasonal_drought_frequency.nc (DJF, MAM, JJA, SON, ANN)
        │      ├─ nzra_widespread_physical_event_catalog.parquet (>=5 regions)
        │      └─ nzra_physical_region_dependence.nc & compound Jaccard
        │
        ├──▶ Stage 3: pipeline/03_hourly_intermittency/   [PBS >20 GB RAM]
        │      ├─ nzra_empirical_clear_sky_reference.zarr (G99 envelope)
        │      ├─ nzra_solar_intermittency_metrics.nc (kc & |Δ(G/G99)|)
        │      └─ nzra_wind_hourly_intermittency_metrics.nc & hourly_counts.nc
        │
        └──▶ Stage 4: pipeline/04_synoptic_and_sites/     [Interactive <20 GB]
               ├─ widespread_era5.nc & seasonal_peak_{land,era5}.nc
               ├─ verified_site_daily.nc, verified_hydro_rainfall.parquet
               └─ vcsn_climatology_rainbc.nc & vcsn_site_daily_all.parquet
                     │
                     ▼  Figure generation: scripts/make_figures.py [Interactive <8 GB]
               Publication figures (figures/*.pdf, figures/*.png)
```

## Compute guidance (PBS vs interactive)

- **Large memory jobs (>20 GB RAM — submit via PBS):**
  - `01_daily_nzra/02_reduce_month.py` reads 30-minute NetCDF grids across a calendar month (`~32–48 GB RAM`). Use `pipeline/pbs/01_reduce_nzra_month.pbs` as a PBS array job across the 348 months (1990–2018).
  - `01_daily_nzra/03_consolidate_daily.py` rechunks 29 years of daily 1.5-km arrays into `nzra_daily_core.zarr` (`~48–64 GB RAM`). Use `pipeline/pbs/02_consolidate_and_hourly.pbs`.
  - Stage 3 hourly clear-sky and hourly operating-count passes across 348 months should also be submitted via PBS (`scripts/hourly_counts.pbs`).
- **Interactive jobs (<20 GB RAM):**
  - `01_daily_nzra/01_build_land_mask.py` (~2 GB RAM, <1 min)
  - All scripts in `02_regions_and_droughts/` (cell-blocked processing, ~2–8 GB RAM, 1–3 min each)
  - All scripts in `04_synoptic_and_sites/` (~4–8 GB RAM, 1–3 min each)
  - Figure rendering via `scripts/make_figures.py` (~2–6 GB RAM)

## Stage-by-stage commands

First configure local paths:

```bash
cp config/paths.example.yaml config/paths.local.yaml
# Edit config/paths.local.yaml to point at your raw NZRA, ERA5 and VCSN archives.
```

### Stage 1: Raw 30-minute NZRA to fixed-NZST daily Zarr

```bash
# 1.1 Build the 1.5-km onshore land mask (interactive)
python pipeline/01_daily_nzra/01_build_land_mask.py

# 1.2 Reduce monthly 30-minute fields to fixed NZST (UTC+12) complete days (PBS array)
for GROUP in wind solar rain synoptic; do
    qsub -v GROUP=$GROUP pipeline/pbs/01_reduce_nzra_month.pbs
done

# 1.3 Consolidate monthly shards into nzra_daily_core.zarr (PBS)
qsub pipeline/pbs/02_consolidate_and_hourly.pbs
```

### Stage 2: Reporting regions, drought durations, widespread episodes and dependence

All Stage 2 scripts run interactively in under 10 minutes total:

```bash
python pipeline/02_regions_and_droughts/01_build_reporting_regions.py
python pipeline/02_regions_and_droughts/02_build_drought_durations.py
python pipeline/02_regions_and_droughts/03_build_seasonal_frequency.py
python pipeline/02_regions_and_droughts/04_build_widespread_catalog.py
python pipeline/02_regions_and_droughts/05_build_regional_dependence.py
```

### Stage 3: Hourly clear-sky envelope and wind/solar intermittency

```bash
# Inspect configured hourly intermittency stores
python pipeline/03_hourly_intermittency/01_build_clear_sky_envelope.py --check-inputs
python pipeline/03_hourly_intermittency/02_build_hourly_wind_and_counts.py

# Monthly operating-range hour counts (PBS array)
qsub scripts/hourly_counts.pbs
```

### Stage 4: Synoptic weather composites, site extractions and VCSN evaluation

```bash
python pipeline/04_synoptic_and_sites/01_build_widespread_weather.py
python pipeline/04_synoptic_and_sites/02_build_site_datasets.py
python pipeline/04_synoptic_and_sites/03_build_vcsn_evaluation.py
```

## Key methodological choices preserved in code

- **Time basis:** All 30-minute NZRA timestamps are shifted from UTC to fixed New Zealand Standard Time (NZST, UTC+12, no daylight saving). Daily means require all 48 half-hours to be finite.
- **Hub-height wind speed:** 10-m wind speeds are extrapolated to 100 m at 30-minute resolution using a power law with shear exponent $\alpha = 1/7$ before daily averaging.
- **Drought thresholds:** Cosine-latitude-weighted daily regional means over 1990–2018 are pooled across all 12 reporting regions, and the 25th percentile is taken separately for 100-m wind speed ($3.81~\mathrm{m\,s^{-1}}$) and 24-hour mean shortwave irradiance ($89.0~\mathrm{W\,m^{-2}}$).
- **Widespread episodes:** Uninterrupted sequences of complete days on which at least five of the 12 reporting regions are simultaneously in drought, with the peak day defined as the first day attaining the episode's maximum affected-region count.
- **VCSN rainfall evaluation:** Uses the bias-corrected `rain_bc` product to better represent rainfall over high-elevation terrain.
