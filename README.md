# Aotearoa New Zealand Compound Wind and Solar Resource Droughts

Code and reproducible workflow accompanying *"High-resolution climatology of compound wind and solar resource droughts across Aotearoa New Zealand"* (Rampal et al.).

The repository provides:
1. An end-to-end processing pipeline (`pipeline/`) converting 30-minute 1.5-km New Zealand Reanalysis (NZRA) surface fields, 6-hourly ERA5 synoptic circulation fields, and daily Virtual Climate Station Network (VCSN) observations into the daily, hourly, regional and site-level analysis products used in the study.
2. Publication figure builders (`src/renewable_figures/` and `scripts/make_figures.py`) for all main-text and supplementary figures.
3. Automated scientific and provenance tests (`tests/`).

## Repository layout

```text
.
├── config/
│   ├── datasets.yaml          # Dataset catalog and generic default roots (tracked)
│   ├── paths.example.yaml     # Template for local archive paths (tracked)
│   └── paths.local.yaml       # Your machine-specific paths (gitignored)
├── pipeline/
│   ├── README.md              # Step-by-step data flow and PBS vs interactive guide
│   ├── common.py              # Shared config loader, NZST aggregation, atomic I/O
│   ├── 01_daily_nzra/         # Stage 1: raw 30-min NZRA -> fixed-NZST daily Zarr
│   ├── 02_regions_and_droughts/ # Stage 2: 12 regions, P25 droughts, durations, dependence
│   ├── 03_hourly_intermittency/ # Stage 3: empirical G99 clear-sky index & hourly ramps
│   ├── 04_synoptic_and_sites/ # Stage 4: ERA5 circulation, infrastructure sites, VCSN check
│   └── pbs/                   # PBS job templates for >20 GB RAM stages
├── src/renewable_figures/     # Modular matplotlib figure library
├── scripts/                   # Figure CLI (make_figures.py) and specialised builders
├── tests/                     # Unit, method, pipeline and provenance tests
├── environment.yml            # Conda/Mamba Python 3.13 environment specification
└── pyproject.toml             # Package metadata
```

## Quick start

### 1. Create the Python environment

```bash
conda env create -f environment.yml
conda activate nz-renewable-droughts
```

### 2. Configure local archive paths

Copy the example path file and point it to your local copies of NZRA, ERA5 and VCSN. `config/paths.local.yaml` is gitignored so HPC or personal filesystem paths are never committed.

```bash
cp config/paths.example.yaml config/paths.local.yaml
```

You can also point to a path file stored outside the repository by setting the `RENEWABLE_PATHS_CONFIG` environment variable.

### 3. Run the processing pipeline (if building from raw data)

See [pipeline/README.md](pipeline/README.md) for the complete stage-by-stage workflow, including PBS submission templates for multi-year 30-minute processing (>20 GB RAM) and interactive commands for regional, synoptic and site analyses (<20 GB RAM).

### 4. Render figures

```bash
# List all available figure IDs
python scripts/make_figures.py --list

# Render selected figures (outputs written as both PDF and PNG under figures/)
python scripts/make_figures.py v03_july_june f07_seasonal_frequency_boxes \
    f08_widespread_events_island_circulation v13_island_circulation_winter

# Render a full group: main, supplement, or all
python scripts/make_figures.py main
```

### 5. Run tests

```bash
pytest -q
```

## Data sources and provenance

- **NZRA (1990–2018):** 1.5-km convection-permitting regional atmospheric reanalysis (30-minute surface fields converted from UTC to fixed NZST, UTC+12; Pirooz et al., 2023).
- **ERA5 (1990–2018):** 0.25° 6-hourly mean sea-level pressure and 850-hPa winds integrated to fixed NZST days for widespread drought circulation composites (Hersbach et al., 2020; CDS DOIs `10.24381/cds.adbb2d47` and `10.24381/cds.bd0915c6`).
- **VCSN (1990–2018):** 5-km station-interpolated daily gridded observations used for climatological and daily evaluation, using the bias-corrected `rain_bc` product for rainfall (Tait et al., 2006, 2012).
- **Infrastructure and urban sites:** Operating wind farms (19), utility-scale solar farms (22) and hydroelectric schemes (31, deduplicated and grouped by closely spaced same-river cascades) compiled from Electricity Authority generation datasets combined with physical coordinates from Land Information New Zealand (LINZ) mapping and public project records (`data/nz_renewable_sites.csv`); urban solar exposure is evaluated across all 32 New Zealand urban areas with populations above 20,000 (Stats NZ June 2026 estimates) matched to LINZ New Zealand Gazetteer coordinates (`data/nz_cities_towns.csv`).
