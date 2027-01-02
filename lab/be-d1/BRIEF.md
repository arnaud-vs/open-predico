# be-d1: Belgian solar, D+1

Frozen. Read `lab/README.md` first; this is your target.

## Target

- `belgium_solar_opendata_elia`, column `solar_be`: Elia's measured PV, Belgium total (TSO +
  DSO), MW, 15 min (ods032 to 2026-10-25, then ods209/ods210). Generation: clip to
  [0, capacity]; `capacity_be` (Elia's monitored capacity, published ahead) grows over time.
- Product **D+1 only** (`dayahead`): origin 09:00 Brussels on D-1 (gate 10:00), scored on the
  local day D (92/96/100 quarter-hours). `experiment.py` with `product = "dayahead"` does it.
- Test year 2025-11-01..2026-10-31. Holdout Nov-Dec 2026 hidden (README).

## Baselines to beat (test year, mean of daily scores, MW)

| config | RMSE | MWI | note |
|---|---|---|---|
| `chronos3_cov_wn3_ctx90` | 325.8 | 813.5 | **live model**: Chronos-3, all weather groups + WN3, 90-day context |
| `elia_dayahead11h` | 315.4 | 907.7 | Elia's own forecast (the TSO): better RMSE, worse MWI |
| `chronos3_cov_wn3_spreadmean_ctx90` | 323.2 | 813.3 | + weather spread features: noise-level gain |
| `t0chronos2_cov_wn3_ctx90` | 340.7 | 889.1 | mean of two TSFMs |
| `timesfm3_cov_wn3_ctx90` | 340.8 | 905.2 | |
| `slot_climatology_28d` | 824.6 | 1937.9 | |

Per month: `lab/be-d1/baselines_monthly.csv` (live, climatology, Elia, and Predico's
participants). **Predico participants, May-Oct 2026** (anonymous aggregates, D+1, 22-32
forecasters; we weren't in it yet; Predico scores on its own truth vintage, so compare loosely):

| month | live RMSE | Elia | Median forecaster | Best forecaster | live MWI | Median | Best |
|---|---|---|---|---|---|---|---|
| 2026-05 | 369 | 363 | 424 | 349 | 991 | 1252 | 1029 |
| 2026-06 | 343 | 394 | 436 | 374 | 990 | 1367 | 1185 |
| 2026-07 | 265 | 313 | 351 | 295 | 700 | 1072 | 830 |
| 2026-08 | 354 | 392 | 426 | 381 | 986 | 1292 | 1050 |
| 2026-09 | 348 | 352 | 385 | 333 | 918 | 1026 | 868 |
| 2026-10 | 319 | 331 | 318 | 270 | 747 | 777 | 731 |

May-Oct means: Median 389.7 / MWI 1130.8, Best forecaster 333.4 / 948.4, live 332.8 / 887.7.
Daily aggregates (best of the day, p25, median, best forecaster): HF `open-predico/lab`,
`baselines/predico_be_d1_2026-05_10.parquet`. The live model sits around the best forecaster on
RMSE and beats it on MWI; the best single day-scores (~200) show there is room.

## Data

- Benchmark groups (targets.toml `groups`): `target_elia`, `capacity_be`, `calendar`, weather at
  the 00/03 UTC runs of D-1, capacity-weighted over 11 provinces: `weather_be` (ECMWF IFS),
  `weather_be_d2` (ICON-D2), `weather_be_knmi` (HARMONIE-AROME), `weather_be_aifs`,
  `weather_be_arome` (benchmark v7, from 2026-04-01), `weather_be_wn3` (WeatherNext 3,
  **private**), `tso_forecast_be` (Elia's forecasts: a reference and a possible input).
- Run archive (`weather-private/archive/runs/<area>.parquet`, data/weather/runs.py): every run
  since ~2026-04-02 for the short-range models, so intraday-fresh weather exists only from April.
- Local files (read-only, this Mac): `~/Data/historical_db/V2/openmeteo_runs_long/
  <model>/<day>.parquet` (00 UTC long runs, hourly, 11 provinces, from 2026-04-02; 11 global
  models) and `.../openmeteo_runs/<model>/<day>.parquet` (short regional models, all cycles,
  first 60 h, 15 min, to 2026-12-16; more points than the provinces: filter `location`).
- Elia's measured PV goes back years (data/tso/elia.py); weather forecasts don't.

## Pointers (the maintainer's)

- **Little weather history** is the core problem: the run archives start 2026-04, so a model
  trained only on them sees one spring-autumn. Options: train on the longer D-1 benchmark
  weather (`weather_be`, check its first date), on reanalysis or past weather (ERA5 via
  Open-Meteo's historical API, or its Historical Forecast API, which stitches past runs back
  years), transfer learning (pretrain on long data or other regions, fine-tune on recent),
  physics (clear-sky / PV-model features from GHI, sun position, capacity), or TSFMs that need
  little training. Up to you; say in the journal why you chose what you chose.
- Look at where the live model fails (Elia beats it on RMSE, mostly winter: Nov-Feb 290 vs
  Elia 232): regimes, snow, fog, partly cloudy days, weather model disagreement.
- Diversity: a model with different errors from Chronos-3 (e.g. a tree model on physical
  features) may win in an ensemble even if it loses alone. Try ensembles with the live model
  (its predictions: HF `benchmark`, `predictions/dayahead/chronos3_cov_wn3_ctx90/`).
- **Score every test month you can and never drop a bad month.** A model that needs the run
  archive may cover only May-Oct: that's fine, `log_attempt.py` compares it with the live model
  on the same days (`rmse_rel`, `mwi_rel`).

## Pitfalls

- Quantile crossing: sort q10 <= q50 <= q90 after any model that fits them separately.
- Night: truth is 0; clip and don't let night steps dominate a loss.
- DST days have 92/100 quarter-hours; UTC everywhere, local only for calendar features.
- WN3 values are licensed: never in a public place, never in a Telegram message.
