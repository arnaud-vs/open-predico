# es-energy: Spanish mFRR energy, D+1

Frozen. Read `lab/README.md` first; this is your target.

## Target

- `spain_mfrr_energy`, column `mfrr_energy`: net activated mFRR energy in Spain, MWh per
  quarter-hour, upward positive (ESIOS 10250; up 10395 minus down 10394). Missing = no
  activation = 0 (Predico's rule, groups.toml `fill`). Market: values can be negative, no clip.
- Product D+1 (`dayahead`): origin 14:00 Madrid on D-1 (gate 17:00), scored on the local day.
- Spain joined MARI on 2024-12-10: the benchmark starts there; data before is another regime.
- Test year 2025-11-01..2026-10-31. Holdout Nov-Dec 2026 hidden (README).

## Baselines to beat (test year, mean of daily scores, MWh)

| config | RMSE | MWI | note |
|---|---|---|---|
| `t0chronos2_cov_ctx90` | 227.5 | 834.5 | **live model**: mean of t0 and Chronos-2, all groups, 90 days |
| `timesfm3_cov_ctx90` | 226.8 | 828.4 | best single TSFM (non-commercial weights: benchmark only) |
| `chronos2_cov_ctx90` | 232.4 | 861.4 | |
| `t0gamma_cov_ctx90` | 233.4 | 862.6 | |
| `timestral5m_cov_ctx90_o1630` | 243.5 | 900.7 | |
| `t0gamma_uni_ctx90` | 252.6 | 924.0 | no covariates |
| `slot_climatology_28d` | 262.6 | 971.4 | |

Per month: `lab/es-energy/baselines_monthly.csv`. TSFMs gain only ~13% over climatology:
this target is noisy, and the room is in the tails and the regimes.
**Predico participants** (Nov-Dec 2026 only, the holdout, so one level, not for selection):
Median forecaster RMSE 213.8 / MWI 773.4, Best forecaster 206.5 / 752.3 (25-26 forecasters;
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

- There's lots of TSO data: feature analysis first (what drives activation: imbalance, forecast
  errors of wind/solar/demand, ramps at hour changes, price spreads, interconnection), then
  models that exploit it. Gradient boosting with well-designed lags is a strong simple start.
- Activation is intermittent (many zeros, bursts): consider two-part models (will it activate?
  how much?), quantile losses, or distributional models; the MWI rewards well-placed intervals.
- Diversity: tree and linear models err differently from TSFMs; an ensemble with the live
  members (HF `benchmark`, `predictions/dayahead/t0chronos2_cov_ctx90/`) may be the win.
- Score every test month and never drop a bad one.

## Pitfalls

- Past columns only up to the origin minus their lag (`backtest.cut_past`; groups.toml `lag`).
  Balancing data arrives ~1-2 h late; some ESIOS series are revised.
- ESIOS blocked our IP once: respect one request per second and cache everything.
