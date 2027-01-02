# es-price: Spanish mFRR price, D+1

Frozen. Read `lab/README.md` first; this is your target.

## Target

- `spain_mfrr_price`, column `mfrr_price`: the Spanish mFRR marginal price, EUR/MWh, per
  quarter-hour (ESIOS 2197). **No activation, no price:** those quarter-hours have no truth and
  are left out of the day's scores (metrics.py; Predico's exact rule unconfirmed). Market: no
  clip, spikes happen.
- Product D+1 (`dayahead`): origin 14:00 Madrid on D-1 (gate 17:00), scored on the local day.
- Spain joined MARI on 2024-12-10: the benchmark starts there; data before is another regime.
- Test year 2025-11-01..2026-10-31. Holdout Nov-Dec 2026 hidden (README).

## Baselines to beat (test year, mean of daily scores, EUR/MWh)

| config | RMSE | MWI | note |
|---|---|---|---|
| `t0chronos2_cov_ctx90` | 36.48 | 117.71 | **live model**: mean of t0 and Chronos-2, all groups, 90 days |
| `timesfm3_cov_ctx90` | 35.89 | 116.27 | best single TSFM (non-commercial weights: benchmark only) |
| `chronos2_cov_ctx90` | 37.48 | 124.25 | |
| `t0gamma_cov_ctx90` | 37.58 | 118.15 | |
| `timestral5m_cov_ctx90_o1630` | 39.96 | 130.89 | |
| `t0gamma_uni_ctx90` | 45.27 | 145.71 | no covariates: covariates matter a lot here |
| `slot_climatology_28d` | 48.85 | 161.23 | |

Per month: `lab/es-price/baselines_monthly.csv`. Covariates (day-ahead prices above all) cut
the error by ~20% over univariate models.
**Predico participants** (Nov-Dec 2026 only, the holdout, so one level, not for selection):
Median forecaster RMSE 54.4 / MWI 192.7, Best forecaster 51.3 / 180.3 (25-26 forecasters;
different months from the test year, so don't compare numbers one to one).

## Data

- Benchmark groups: `target`, `mfrr` (activation components), `da_market` (day-ahead prices ES,
  PT, FR, DE, BE, NL: known ahead), `ree_forecasts` (REE's demand, wind, solar, residual demand
  forecasts: known ahead), `balancing` (aFRR, imbalance: past only, published late), `xborder`
  (schedules, NTCs, P48), `calendar`, `calendar_es`. Columns and lags: `configs/groups.toml`.
- More TSO data: the ESIOS catalog (`data/catalog.py`, hundreds of indicators; **one request a
  second**, bulk ranges rather than paging) and ENTSO-E (one request per 2 s), e.g. mFRR bids
  (`mfrr_bids`, published after delivery: past only), cross-border balancing, generation.

## Pointers (the maintainer's)

- There's lots of TSO data: feature analysis first (what drives the price: the day-ahead price,
  the direction and size of activation, bid curves (`mfrr_bids`, past only), scarcity, hour
  changes, neighbours' prices), then models that exploit it. Gradient boosting with
  well-designed lags is a strong simple start.
- The price depends on whether and which way activation goes: conditional or mixture models
  (per direction), quantile losses, heavy-tail handling; the MWI rewards well-placed intervals.
- The energy agent works on activation: its findings in `$LAB_HOME/FINDINGS.md` may help you.
- Diversity: tree and linear models err differently from TSFMs; an ensemble with the live
  members (HF `benchmark`, `predictions/dayahead/t0chronos2_cov_ctx90/`) may be the win.
- Score every test month and never drop a bad one.

## Pitfalls

- Past columns only up to the origin minus their lag (`backtest.cut_past`; groups.toml `lag`).
  Balancing data arrives ~1-2 h late; some ESIOS series are revised.
- ESIOS blocked our IP once: respect one request per second and cache everything.
