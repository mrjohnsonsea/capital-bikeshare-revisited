# Capital Bikeshare Revisited

Forecasting **hourly bike departures at every active Capital Bikeshare station** in
the Washington, DC system, using a gradient-boosted model trained on trip history,
weather, and the built environment around each dock.

A naive "same hour last week" forecast is hard to beat for periodic demand data so
that is exactly what this project measures itself against. The final model
(**LightGBM with a Poisson objective**) beats that baseline by **~18% on validation
and ~20% on the held-out test set** - capturing structure a single weekly lag misses
(a daily lag, a rolling-demand trend, and the daily commute cycle), with weather and
station context adding smaller, secondary contributions.

---

## Why "Revisited"

This is a second pass at my first machine learning project, originally built during
my Georgetown MSBA program. The original was a linear-regression exercise and lacked station-level context.

With the degree finished, I wanted to rebuild it end to end through a more complete
lens by owning the full pipeline from raw data extraction and cleaning through model
training and evaluation, rather than starting from a pre-cleaned dataset. The two
substantive modeling improvements over the original:

- **Station context features** — points-of-interest counts and street-network
  connectivity describing the kind of place each station sits in.
- **Lag and rolling features** — encoding each station's recent demand history, which
  turned out to be the single most important signal.

---

## Problem Statement

> Given a station and an hour, **how many bikes will depart from it?**

The unit of prediction is a **station-hour**: one row per active station per hour. The
target is `departures`, a non-negative count. The horizon is short-term (the model
relies on recent-history lags), and the goal is system-wide accuracy across
**839 active stations** and **~16.5 million station-hour observations** spanning
**January 2024 – May 2026**.

---

## Data Sources

| Source | What it provides | Acquired via |
|---|---|---|
| **Trip history** | Every individual trip (start/end station, timestamps) | Capital Bikeshare public S3 archive (monthly zips) |
| **Station information** | Active stations, coordinates, capacity, kiosk flag | Capital Bikeshare GBFS feed |
| **Weather** | Hourly DC observations (temp, humidity, precip, wind, condition) | [Meteostat](https://meteostat.net/) |
| **Built environment** | POI counts and street-network connectivity per station | [OpenStreetMap via OSMnx](https://osmnx.readthedocs.io/) |
| **Holidays** | US/DC public holiday flags | `holidays` package |

---

## Pipeline

The project is organized as a sequence of numbered notebooks, each writing its output to
a `data/` stage (`raw` → `external`/`interim` → `processed`) so steps are reproducible
and independently re-runnable.

| Notebook | Purpose | Key output |
|---|---|---|
| `01_get_trips.ipynb` | Download & combine monthly trip zips; pull station info | `data/raw/trips.parquet` |
| `02_get_weather.ipynb` | Fetch hourly DC weather; decode condition codes; drop sparse columns | `data/external/weather.csv` |
| `03_get_geographic.ipynb` | Build per-station POI and street-network features | `data/interim/station_features.csv` |
| `04_data_prep.ipynb` | Clean, aggregate to station-hour grid, engineer features, split | `data/processed/{train,dev,test}.parquet` |
| `05_eda.ipynb` | Exploratory analysis on the training set | (analysis) |
| `06_model.ipynb` | Train, select, and evaluate the model | (model + metrics) |

### Geographic feature engineering (notebook 03)

Each station gets features describing its surroundings within a **500m catchment**
(~a 5–6 minute walk — roughly how far someone will travel to or from a dock):

- **POI counts** in five demand-relevant categories — `transit`, `food`, `retail`,
  `recreation`, `education` — each proxying a distinct land use (e.g., transit drives
  first/last-mile commute peaks; recreation drives weekend/leisure demand).
- **Intersection density** — count of real intersections (street_count ≥ 3) in the
  catchment, derived from the OSM bike network. This proxies street-grid connectivity
  and walkability, which supports the short, spontaneous trips bikeshare depends on.

All spatial work is done in a **metric CRS (EPSG:32618, UTM 18N)** so that "500m"
genuinely means 500 meters rather than degrees.

### Data preparation (notebook 04)

The core modeling decision lives here — turning raw trips into a dense, leakage-aware
panel:

1. **Station reconciliation.** Reconciled stations seen in trips against the live
   station feed: dropped **42 stations** with trip history but no longer active, and
   **9 active stations** with no trip activity.
2. **Duration filtering.** Although the provider claims to strip sub-60-second and test
   trips, the raw data still contained short and even **negative-duration** trips, which
   were removed.
3. **Station-hour grid with active-window masking.** Departures are aggregated to the
   hour, then **crossed against every hour in the range** so that hours with *zero*
   trips are represented as real `0`s (not missing rows). Critically, each station's grid
   is **masked to its own active window** (first-seen → last-seen), so a station isn't
   credited with zero-demand hours before it existed or after it was retired.
4. **Feature joins.** Station, weather, and holiday features are merged onto the grid.
5. **Lag / rolling features.** Per station: `lag_24` (yesterday, same hour),
   `lag_168` (last week, same hour), and `roll_24` (trailing 24-hour mean, shifted to
   avoid leaking the current hour).
6. **Chronological split.** An **80 / 10 / 10 split by time** (not random) to respect the
   temporal structure and prevent leakage from future into past.

---

## Exploratory Insights (notebook 05)

- **Past demand is the best signal for future demand.** Lag/rolling features dominate the correlation analysis; everything else is secondary.
- **Two distinct demand regimes.** Weekdays show a **bimodal commuter curve** (peaks ~8 AM and 4–6 PM); weekends show a **midday hump** consistent with leisure/errand trips.
- **Strong seasonality.** Demand is low in winter (Q1), ramps sharply in spring (Q2), peaks in summer (Q3), and declines in fall (Q4).
- **Temperature has the clearest weather relationship** — demand rises with temperature but **turns over around ~30 °C**, where it gets too hot to ride.
- **Dry conditions mean higher demand.** Rain and snow suppress it with a telling exception for *Heavy Rain Shower* (brief, intermittent summer-afternoon storms that don't deter riders the way sustained rain does).
- **Station features are individually weak and noisy** at the row level they describe *what kind of place* a station is rather than predicting demand on their own.

---

## Modeling (notebook 06)

### Baseline

The benchmark to beat is the **naive forecast: predict `lag_168`** (same station, same
hour, one week ago). For weekly-periodic commute data this is a strong baseline,
so improvement over it is the real measure of skill.

### Model selection

A LightGBM model was trained under two objectives and compared on the validation (dev) set:

| Model | Dev MAE |
|---|---|
| Naive (`lag_168`) | 0.391 |
| **LightGBM — Poisson** | **0.321** |
| LightGBM — L2 (regression) | 0.326 |

**Poisson was selected.** Beyond the marginally better MAE, it's the principled choice for
**count data**: it yields non-negative predictions and lets variance scale with the mean,
matching how departure counts actually behave.

### Test results

| Metric | Naive | Poisson model |
|---|---|---|
| MAE | 0.681 | **0.543** |

The model beats the naive baseline by **~18% on dev and ~20% on test**.

> **On reading the absolute numbers:** MAE is *not* comparable across splits, because the
> chronological split places **dev in winter** (mean 0.37 departures/hr) and **test in
> spring** (mean 0.79). MAE scales with demand volume, so the higher test MAE is a
> **seasonal artifact, not model degradation**  which is exactly why skill is assessed
> *relative to the naive baseline within each slice*.

### Diagnostics

Based on the diagnostics, the model excels at predictions for the bulk of demand with mean residuals being near zero. However, the model does not do well in high-demand situations (>20 departures) and sees wild swings in mean residuals. The high-volume under-prediction and overdispersion suggest two gaps:
- Missing demand drivers
- Poisson's variance assumption


### What the model learned (feature importance)

- **The lag/rolling trio dominates** — `lag_168`, `roll_24`, and `lag_24` carry roughly an
  order of magnitude more gain than anything else. `lag_168` being strongest reflects the
  weekly periodicity of commute demand.
- **Cyclical hour encoding earned its place.** `hour_sin`/`hour_cos` rank just below the
  lags - capturing the daily commute double-peak the weekly lag can't fully express.
- **Static station context is individually weak but non-redundant.** POI and intersection
  features cluster mid-pack; notably **intersection density registers as its own signal**
  (connectivity), not a restatement of commercial density.
- **A few derived features are near-inert** (`hot_weather`, redundant with continuous
  `temp`; and `has_kiosk`) — flagged as prune candidates.

### A deliberate choice: no `station_id`

The model **excludes `station_id` as a feature on purpose**, in favor of *transferable*
features (location context, capacity, history) and a cleaner generalization story - a model
that reasons about *what a station is like* rather than memorizing each dock. 

---

## Limitations & Proposed Improvements

- **Model struggles with high-demand scenarios (departures > 20).** Adding additional demand features (e.g., events) or testing with a Tweedie objective would be worth exploring in the next iteration.
- **Single-season validation set.** The chronological split leaves dev entirely in winter,
  making model selection fragile. **Time-series cross-validation** (rolling-origin) would
  give a more robust estimate.
- **No system-level trend feature.** A feature capturing the overall seasonal ramp would
  help the model anticipate spring/summer growth rather than leaning on lags alone.
- **Station clustering**: grouping stations by behavior/context could capture
  shared demand shapes without overfitting individual docks.
- **Prune inert features** (`hot_weather`, `has_kiosk`).

---

## Project Structure

```
capital-bikeshare-revisted/
├── data/
│   ├── raw/         # trips.parquet (downloaded trip history)
│   ├── external/    # stations.csv, weather.csv, weather_codes.csv
│   ├── interim/     # station_features.csv (POI + network features)
│   └── processed/   # train / dev / test .parquet (model-ready)
├── notebooks/
│   ├── 01_get_trips.ipynb
│   ├── 02_get_weather.ipynb
│   ├── 03_get_geographic.ipynb
│   ├── 04_data_prep.ipynb
│   ├── 05_eda.ipynb
│   └── 06_model.ipynb
├── pyproject.toml
├── uv.lock
└── README.md
```

> `data/` contents are git-ignored (raw trip history is ~600 MB); the directory structure
> is preserved via `.gitkeep` files. Re-run notebooks `01`–`04` to regenerate them.

---

## Reproducing

This project uses [**uv**](https://docs.astral.sh/uv/) for dependency management and
**Python 3.13**.

```bash
# Install dependencies into a local virtual environment
uv sync

# Launch Jupyter and run the notebooks in order (01 → 06)
uv run jupyter lab
```

Notebooks are designed to run **in numerical order** — each stage reads the previous
stage's output from `data/`.

### Key dependencies

`pandas` · `numpy` · `lightgbm` · `scikit-learn` · `osmnx` / `geopandas` ·
`meteostat` · `holidays` · `seaborn` / `matplotlib`

---

## Author

**Mike Johnson** A revisit of my first ML project, rebuilt end to end.
