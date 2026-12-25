# open-predico — plan

Open-source forecasting for the [Predico](https://predico-elia.inesctec.pt/docs/) collaborative forecasting platform, and an open benchmark built from it. Anyone can contribute data, features, models or improvements to the repo itself. Prize money is reinvested in better data.

This document records the decisions made before coding and why. Change it via PR like anything else.

## Scope

- **Launch target:** Spain mFRR (EDP program) — `spain_mfrr_energy` (MWh, signed) and `spain_mfrr_price` (EUR/MWh, ~7% exact zeros, almost all in quarter-hours with net downward activation). Day-ahead, 15-min resolution, gate closure 17:00 CET D-1. Ground truth: ESIOS indicators 10250 and 2197.
- **Next:** 50Hertz wind and solar (`germany_wind_50hertz_ca`, `germany_solar_50hertz_ca`, gate 15:00 CET D-1; see Adding a target). More targets are configuration, not code.
- **Main forecasting engines:** time-series foundation models (TSFMs). ML models (LightGBM) and simple baselines are benchmarked alongside.
- No public benchmark exists for Spanish mFRR. Building one is part of the goal.

## Structure

```
open-predico/
├── src/openpredico/
│   ├── config.py         # read + validate TOML configs
│   ├── data/             # sources (esios.py, hf.py), groups.py runner, transforms.py
│   ├── models/           # baselines.py, ml/, tsfm/
│   ├── evaluation/       # backtest.py, metrics.py, score.py
│   └── live/             # predico.py, submit.py, forecast.py, archive.py, schedule.py, publish.py
├── configs/
│   ├── targets.toml
│   ├── groups.toml
│   ├── experiments/*.toml
│   └── live/<target>.toml
├── results/<config>.csv  # official benchmark results, one file per config
└── tests/
```

`live/` is the only code that touches secrets or the Predico API.

## Targets

Each target is an entry in `configs/targets.toml`: Predico resource name, truth source, kind (`market` = no clipping, may be negative; `generation` = clip to [0, capacity]), timezone, forecast origin, test period. Models, metrics and backtest are target-agnostic.

## Data and features

- **Feature groups** are declared in `configs/groups.toml`: one table per group, one line per column (`source = "esios:<id>"`, optional `geo`, `fill`, and the column's **maximum availability**: `future` = known for the target day before the gate, e.g. day-ahead price; `past` = only known up to the origin, e.g. mFRR actuals). One generic runner (`data/groups.py`) builds any group on the 15-min UTC grid; hourly series are repeated per quarter-hour. A new ESIOS feature is one TOML line; a new source is one fetch module (`entsoe:`, `calendar:` for computed columns).
- The same `build()` produces benchmark history and live inputs, so there is no train/serve skew.
- Groups hold cleaned, near-raw signals. Feature engineering lives in `data/transforms.py` and is selected per experiment.
- **No duplicates:** CI fails if two groups share a source id or a column name.
- **v1 groups (ESIOS):** target history, day-ahead market (OMIE price), REE D+1 forecasts (demand, wind, solar), balancing (aFRR, imbalance; RR dropped: Spain left TERRE end of 2025, no data after 2025-12-30), REE cross-border exchanges (future: PBF net schedule FR/PT/total 10104/10113/10186 and NTC D-1 forecasts 1844/1848/1845/1849; past: P48 net 10015/10014; skip Morocco, Andorra and revised NTC 488), calendar (computed: quarter-hour, weekday, DST-switch days) and calendar_es (Spanish national holidays; part of `calendar` until 2026-11-15, so backtests before then gave every target holiday_es). Weather and other countries' TSO data later.
- **Time:** UTC everywhere; local time only inside calendar features.

## Experiment configs

One TOML file per experiment; one experiment = one leaderboard row. Each feature is listed individually as `group.column` with its own transforms and a required `availability`:

```toml
target = "spain_mfrr_price"

[model]
name = "chronos2"
context_days = 85

[[features]]
column = "da_market.price"
availability = "future"

[[features]]
column = "target.mfrr_price"
availability = "past"

[[features]]
column = "target.mfrr_price"
transforms = ["lag(7d)"]
availability = "future"   # legal: a 7-day lag is known before the gate
```

Rules enforced by the harness:

- Requesting `future` on a column that is only `past`-available is an error. Requesting `past` on a `future` column is allowed.
- Availability is checked after transforms (`lag(7d)` of a past column can be future; `lag(1d)` cannot).
- **Mask first, transform second:** past values after the origin are set to NaN before any transform runs.
- `group.*` selects a whole group. Raw columns are kept alongside transforms unless `raw = false`.
- TSFM configs normally use no transforms; transforms are mainly for ML models.

## Models

- Every model is a class with `fit(history)` and `predict(past, future) -> q10, q50, q90`. TSFMs load weights in `__init__`; their `fit` does nothing.
- `retrain_every` in the config controls retraining during the backtest.
- Output is always sorted (no quantile crossing); clipping follows the target kind.
- TSFMs forecast from the end of their context, so they roll through the gap between origin and target day; those steps are discarded. ML models predict the target day directly.
- `context_days` is a config choice, capped by each model's maximum context.
- Each TSFM is an optional install (`pip install openpredico[chronos2]`) because their dependencies conflict. Every TSFM runs with covariates (past + known-future); models without covariate support are not in v1. No univariate TSFM runs; baselines are the reference.
- **v1 TSFMs:** Chronos-2, TimesFM 3, Timestral-5M and T0-gamma run (ctx90, with covariates; scores on the dashboard). TimesFM 3 weights are non-commercial: benchmark only, never live. Toto skipped (no zero-shot covariates). Timestral-209M parked: over 5 h per target on a laptop CPU; run it on a cloud GPU.
- **Leakage review (2026-11-02):** 1775/1777/1779 are REE "D+1" forecasts: fine as `future`. 10249 (residual demand forecast) is not D+1 and already holds values two days ahead, so it is probably overwritten: suspect, ablation pending. Imbalance 686/687/1338 appear on ESIOS ~25-40 min after the quarter-hour and aFRR 10252 ~70 min, so the 2 h lag holds (later revisions not checked).
- **Missing price:** quarter-hours without truth drop out of the daily means. Bid mid-price fill (100 MW): ladder built from the ENTSO-E File Library (group `mfrr_bids`, `data/entsoe_bids.py`); `bid_mid_p100` exists on 431 of the 538 test-year quarter-hours without price (80%). Bids are missing 2026-05-03..07-29 (not yet archived by ENTSO-E) and on quarter-hours where every Spanish bid is flagged unavailable (1-3%). Fill not applied yet.
- **Next benchmark:** simple ML (e.g. gradient boosting on the same features) once the leakage review is done.
- **Baselines:** persistence, slot climatology (quantiles per local 15-min slot, last 28 days, weekdays pooled: per-weekday scored worse on 2026 data), zero-inflated climatology.

## Benchmark

- **History start:** 10 Dec 2024 (Spain joins MARI; mFRR price 2197 starts that day). Earlier data is a different market design (old tertiary prices 676/677, ~20% no-activation quarter-hours); optional for volume pretraining only. Day-ahead price is hourly-repeated until 30 Sep 2025. All 15-min series have a gap 28 Apr – 6 May 2025 (Iberian blackout).
- **Test period:** 1 Nov 2025 – 31 Oct 2026, one year, no validation split. Report results per month too: levels and spread shift inside the year (price mean ~100 → ~157 EUR/MWh in Jul–Oct 2026). ML models handle their own train/validation split without leakage.
- **Rolling origin:** for each target day, origin = 14:00 Madrid on D-1 (after OMIE results and PBF at ~13:45). Live runs later (16:15), so it sees at least what the backtest saw; a 16:30-origin test scored slightly better.
- **Storage:** Parquet on Hugging Face (`open-predico/benchmark`), versioned (`v1`, `v2`, …). New feature groups are contributed as build scripts; the maintainer publishes the next dataset version. No data files in git. A version only adds groups and never rewrites an earlier one; `experiment.load_benchmark` takes each group from the latest version folder that holds it. **v1** (2024-12-10 to 2026-10-31): the Spain groups. **v2** (same span, 2026-11-08): the 50Hertz groups `target_50hertz`, `entsoe_forecasts_50hertz`, `weather_50hertz`, `calendar_de`; the German targets reuse v1's `calendar` (Madrid and Berlin share their UTC offsets) and `da_market`.
- **Known limitation:** some ESIOS forecast indicators are overwritten after publication, so their historical values are approximate. Flagged per feature. Live runs store their exact inputs, which gives true vintages going forward.
- **Target data quality (ESIOS, 2025-11 to 2026-10):** ~1.5% of quarter-hours missing in both 10250 and 2197 (263 in Nov 2025, rest scattered, gaps ≤ 2 h). Treated as no activation: volume = 0. Price: fill with the mid-price at 100 MW depth ((price to cover 100 MW up + price to cover 100 MW down) / 2, available bids only) from ENTSO-E Balancing Energy Bids (12.3.B/C, Spanish bids only; see Missing price above). Until the fill is applied, price = NaN (baseline ignores it). Predico's scoring of missing truth is unknown; to confirm. Values hit 1500 (MWh and EUR/MWh) once each in the year; read as a cap, kept as is.

## Evaluation

- **Predico-exact metrics** (from the [evaluation docs](https://predico-elia.inesctec.pt/docs/evaluation/)), per target day:
  - Q50: RMSE = `sqrt(mean_t (o − q50)²)`
  - Q10/Q90: MWI = `mean_t [(q90 − q10) + 10·max(0, q10 − o) + 10·max(0, o − q90)]` (α = 0.2)
- **Diagnostics:** MAE, pinball loss per quantile, interval coverage, max error, skill vs climatology.
- `backtest` writes predictions; `score` writes per-step errors. They are separate so predictions from anywhere can be scored, and live forecasts are scored the same way.
- **Official results** come from the maintainer's full-year runs: `results/<config>.csv` in git, predictions on HF. Anyone can run the backtest locally.

## Live operations

- **Continuous submission only:** one forecast per day covering D+1 to D+10 (Belgium: every hour, from now). Predico slices it at each gate closure. If a run fails, yesterday's forecast still covers tomorrow. D+1 comes from the live config (`t0gamma_cov_ctx90`: best Apache-2.0 model in the backtest, 2026-11-03; Spain from 2026-12-20 `t0chronos2_cov_ctx90`, the mean of t0-gamma's and Chronos-2's quantiles: test year RMSE 0.975 / 0.971 and Winkler 0.967 / 0.996 of t0 alone for energy / price, while live Spain ranked #1-2 of 22 on Predico 14 Nov-19 Dec; `analysis/mfrr_ensemble.py`), D+2 to D+10 from the slot-climatology baseline. EDP program pays D+1 only (Predico programs page, Nov 2026), so D+2 to D+10 exist only as a fallback. The fallback is not harmless: on 2026-11-08 the run crashed (HF 429 before submitting) and Predico scored the previous day's climatology D+2 as our D+1. Next: backtest t0 at a D+2 origin (14:00 on D-2) and use it for the tail if it beats climatology there.
- **Scheduler: Modal** (`live/modal_app.py`, Starter plan: 5 crons, $30/month free credit). GitHub Actions cron was dropped (2026-11-05): scheduled runs started 5-7 h late. Two crons serve every target, in Madrid time (Berlin and Brussels share the offsets); the wind-pair app has a third. `tick` (2026-11-22, replaced the `submit` and `check` crons) runs at :15, :30 and :45 of every hour on one container (`max_containers=1`: an overlapping tick queues instead of submitting twice) and submits the targets `schedule.missing` lists: in session (`schedule.in_session`: the hour before the gate, so Belgium at 09:15, Germany at 14:15 and Spain at 16:15; `intraday` targets every hour) and either without a run in `live-private` today (this hour for intraday) or with an open challenge not `ready` in `market/session/coverage` (coverage alone counts yesterday's climatology tail as ready). The first tick of a session submits, the later ones retry. A tick with nothing to do logs in to Predico and lists `live-private` (seconds; no torch import, no model load, so it shares the forecast image). `publish` at 09:30, 15:30, 17:30 and 21:30 publishes everything gated and rebuilds the dashboard. `gate_closure` in the API is authoritative. Cost: ~72 ticks plus ~28 forecast runs a day (Belgium hourly), a few $/month.
- **Feature archive:** every non-calendar group lives in `benchmark/archive/<group>.parquet` (`archive.archived`), seeded from the backfill, extended each run from its frontier (first local day not fully held) minus a revision window per source (`archive.REVISE`: ESIOS 7 days, Elia 7, ENTSO-E 35, Open-Meteo 0); refetched values win. Saved only when the frontier reaches a later day: about one commit per group a day (15 groups). Only a missing file reseeds; any other HF error fails the run, so an outage never overwrites the archive.
- **HF commits a day:** `live-private` one per run (forecast + inputs in one commit): ~24 Belgium + 4 Spain/Germany, plus retries; archives ~15; `publish` 4 runs x ~11. ~90 a day, at most ~15 in one hour: far from HF's rate limits. Hourly inputs grow `live-private` by ~24 files a day.
- **Late or failed features:** left out of the live run (`groups.build(lenient=True)`; known-future columns with gaps on D+1 are dropped in `forecast.forecast`; intraday runs: see Elia solar), names logged. TSFMs take any covariate set; only the target's own history is required. The latest submission counts.
- **`submit`:** build features → predict → validate (full grid, no NaN, sorted, ≤ 240 h) → submit → save forecast and exact inputs to HF `live-private`. Never prints forecast values (logs may be shared; the repo is public).
- **`publish`:** after gate closure, copy closed days to public HF `live`; fetch actuals and Predico's official scores for us; recompute scores until the month freezes (day 7 of the next month); fail if today's submission is missing.
- **Monitoring:** Modal failure alerts (enable in workspace settings) plus the `publish` check (which catches skipped runs), and a daily Telegram digest at 08:00 Brussels (`live/telegram.py`, docs/telegram.md): last closed day per target vs the TSO, runs that went missing, input groups that dropped out; replies are stored, never executed.
- **Secrets:** Modal secret `open-predico`: `HF_TOKEN` (fine-grained, org-scoped), `ESIOS_TOKEN`, `ENTSOE_API_KEY` (German targets), `PREDICO_EMAIL`, `PREDICO_PASSWORD`, `PREDICO_PLAYGROUND_URL` and `PREDICO_URL` (scheme optional). `URL_VAR` in `live/predico.py` picks one: production since 2026-11-13.
- **Before go-live:** dry run on the Predico playground; historical forecast export from the backtest if required.
- **Playground:** production unlocks after 5 days of good playground predictions, so the live record starts on the playground. Every run is stored and published with `env` = `playground` or `production`. Both Spain resources and `germany_wind_50hertz_ca` exist there (checked 2026-11-03). Auth: access token ~1 h, refresh 24 h, no long-lived API key, so the password stays a secret.

## Optional 50Hertz wind pair rollout (2026-11-11)

The operator-selected alternative is T0-gamma + Timestral-209M on separate six-point
speed-blended/T100 component inputs, with total-wind conformal Q10/Q90. The new isolated
`live/modal_wind_pair.py` producer runs at 13:00/13:15 Berlin, freezes information at 13:30
and must finish candidate computation before 14:00. Existing `submit.py` prefers a checked
same-day private bundle at 14:15, otherwise retains its incumbent. Existing checks can upgrade
a fallback run before the gate if the pair becomes readable. Solar, Spain, the existing crons,
public publishing and climatology D+2..D+10 remain unchanged.

This is a reviewed-code rollout path, not a claim of deployment or a fresh performance win.
The maintainer must bootstrap private state, verify cloud smoke execution, and deploy both
apps explicitly. Producer dependencies/checkpoints are pinned separately; the incumbent's
production dependency versions are not changed. The legacy TimesFM3-derived seed remains rejected. The clean replacement uses
fresh T0 raw-weather utility forecasts to fit speed-band banks and regenerated T0/Timestral
members, pair totals and conformal residuals; its checksummed provenance is verified on packaging. See [the operator guide](docs/wind-pair-operations.md)
for source licences, data lineage, known seed-vintage limits, timing checks and rollback.
The reviewed historical bootstrap fixture at `assets/wind-pair/wind-pair-clean-seed.zip`
is explicitly public, with a checksum, audit and attribution. It contains historical
hindcasts through 5 November, not live contest submission records; runtime state and
candidate bundles continue using private storage.

## Adding a target

A target is an entry in `targets.toml` (`column`, `groups`, `truth`, `timezone`, `gate`, ...) plus
its feature groups in `groups.toml`. Remaining Spain-specific code: `to_grid` (ESIOS hourly to
15-min switch at Madrid midnight) and the mFRR zero fill in `experiment.features`. Past columns
published faster than the 2 h `PUBLICATION_LAG` set their own `lag` in groups.toml. No new cron:
`tick` (every 15 min) acts on every target's session; `intraday = true` adds hourly runs.

### 50Hertz wind and solar (`germany_wind_50hertz_ca`, `germany_solar_50hertz_ca`)

- **Truth:** exactly Predico's: ENTSO-E A75 in `10YDE-VE-------2`, B18 + B19 for wind, B16 for
  solar, each series carried forward on the 15-min grid (curve type A03) before summing
  (`entsoe:` sources, `data/entsoe.py`, DATA_SOURCES.md). ENTSO-E revises it over 35 days.
  The 50Hertz website connector was dropped (2026-11-08): same data, not the scored series.
- **Origin:** 14:00 Berlin, like Spain's 14:00 Madrid; the live run is at 14:15.
- **Capacity:** ENTSO-E A68 installed capacity for 2026 (wind 24.5 GW, solar 25.2 GW); only
  used to clip, the 2025-26 maxima are ~17 GW and ~15 GW.
- **Features:** `target_50hertz` (both targets and the wind components, past; A75 shows up
  ~25-40 min after real time), `entsoe_forecasts_50hertz` (A65 day-ahead load: future, due
  10:00 D-1; A69 day-ahead wind/solar: past, due 18:00 D-1, after the gate), `weather_50hertz`
  (Open-Meteo ECMWF IFS, 00 UTC run of D-1, area means: future), `calendar` (shared) and `calendar_de` (`holiday_de`); `holiday_es` came along with `calendar` until 2026-11-15. `da_market` was
  dropped (2026-11-09): it is Spain's group (ES/PT/FR prices, REE forecasts) and the DE price
  only lands on ESIOS ~14:05. See DATA_SOURCES.md for the availability evidence.
- **Backtest (2026-11-08, test year, ratio to `slot_climatology_28d`):** `t0gamma_cov_ctx90`
  wind RMSE 0.41, Winkler 0.39, coverage 84% (climatology 73%); solar RMSE 0.48, Winkler 0.52,
  coverage 90% (78%). The weather covariates carry it; ablations and the other TSFMs are next.
- **Live:** `t0gamma_cov_ctx90` D+1 (Spain's config until 2026-12-20), climatology D+2..D+10. `tick`
  submits at 14:15 (session 14:00-15:00) and retries at 14:30/14:45, `publish` at 15:30, all
  crons shared with Spain. Needs `ENTSOE_API_KEY` in the Modal secret, and Open-Meteo's commercial licence before
  production. Risk: ESIOS published the DE-LU/BE/NL prices between 13:15 and 14:05 on
  2026-11-08, close to the 14:15 run; if they arrive late the run logs them as late (NaN). Switch
  `da_price_de` to ENTSO-E A44 (out by 13:16) if that happens.

### Elia solar (`belgium_solar_opendata_elia`)

- **Truth:** Predico's (its raw-measurements endpoint matched exactly, 2026-11-15): Elia ods032
  `measured` (region Belgium) up to 2026-10-25, then ods209 `measured_upscaled` with
  gridconnectiontype Total (TSO + DSO; DSO alone is ~4% lower), ods210 for the latest hours
  (`elia:solar.*`, `data/elia.py`).
- **Elia's own forecasts as features:** its day-ahead runs (11:00 and 18:00 D-1) come after the
  10:00 D+1 gate, so never for D+1. Candidates: `mostrecentforecast` for intraday (needs our own
  archive: Elia overwrites it) and the week-ahead forecast for D+N (gate 00:00).
- **Origin:** 09:00 Brussels for the 10:00 D+1 gate; hourly intraday runs (see Intraday below).
- **Publication lag:** 30 min for `solar_be` (`lag` in groups.toml: ods210 is near-real-time),
  in the backtest (`backtest.cut_past`) and live alike; backtests before 2026-11-22 used 2 h.
- **Capacity:** Elia monitored capacity 12.1 GW (2026-10-25), clip at 12.2 GW; max seen 8.6 GW.
- **Features:** `target_elia` (past); future: `weather_be` (Open-Meteo ECMWF IFS 00 UTC run of
  D-1, out ~06:40 UTC), `weather_be_d2` (ICON-D2 03 UTC run of D-1, out ~05:00 UTC; archived since
  2026-04-02), `weather_be_knmi` (KNMI HARMONIE-AROME 03 UTC run of D-1, out ~05:40 UTC; since
  2026-04-06) and `weather_be_aifs` (ECMWF AIFS 00 UTC run of D-1, out ~05:40 UTC; since
  2026-04-03), all over 11 province points weighted by PV capacity; `capacity_be` (Elia monitored
  capacity, published ahead); `calendar`. Backtest only (not in targets.toml): `weather_be_wn3`
  (WeatherNext 3, see below).
- **Benchmark:** Elia's own forecast (`tso_forecast_be`, issued 11:00 D-1), Predico's owner
  benchmark, scored as config `elia_dayahead11h` (`experiment ... tso`).
- **Backtest (2026-11-15, vs Elia's forecast `elia_dayahead11h`, ratio of mean RMSE / Winkler):**
  full year (2025-11-01 to 2026-10-25): t0 + ECMWF 18 UTC D-2 1.28 / 1.15 (benchmark v3), ECMWF
  00 UTC 1.24 / 1.10 (`t0gamma_cov_noicond2_ctx90`). 2026-04-03 to 2026-10-25 (ICON-D2 days):
  both runs 1.11 / 1.03 (`t0gamma_cov_ctx90`), ECMWF 00 UTC 1.21 / 1.07, ICON-D2 alone 1.29 /
  1.24 (`t0gamma_cov_noecmwf_ctx90`); climatology 2.65 / 2.07. Elia issues at 11:00 D-1, after
  the gate. Coverage ~88% (Elia 85%), daylight alone too: our bands look wide, but Winkler
  says otherwise (2026-11-22, `t0gamma_cov_wn3_ctx90`, 7 Apr to 25 Oct): scaling every band
  around Q50 by one factor (in-sample oracle) gives 0.95x +0.5%, 1.0x best, 1.1x +0.1%, 0.8x
  +3.5% Winkler; rolling per-slot conformal (`models/conformal.recalibrate`, 60 days up to
  D-2) scores Winkler 0.926 (CQR on our band, coverage 87%) and 1.022 (around Q50 as the wind
  pair, 83%) vs 0.912 uncalibrated. Misses are large when they happen, so no recalibration.
- **Ablation (2026-11-15, no holiday_es; 7 Apr to 25 Oct, 202 days / full year, RMSE / Winkler
  ratio to Elia):** ECMWF + ICON-D2 1.143 / 1.026, full year 1.196 / 1.072
  (`t0gamma_cov_ecmwfd2_ctx90`); + capacity 1.138 / 1.021 (`..._cap_`); + KNMI 1.102 / 0.989
  (`..._knmi_`); + AIFS 1.102 / 0.976 (`..._aifs_`); all 1.076 / 0.958, full year 1.155 / 1.022
  (`t0gamma_cov_ctx90`, live). Capacity alone barely helps; KNMI and AIFS each ~4%.
- **Ablation (2026-11-22, Elia lag 30 min; RMSE / Winkler ratio to Elia, coverage; 7 Apr to 25
  Oct / 28 Aug to 25 Oct (WN3 real-time runs) / full year):** all (live, rerun)
  1.079 / 0.945 / 89%, 1.088 / 0.911, 1.186 / 1.029 (`t0gamma_cov_ctx90`); all + WN3
  1.047 / 0.912 / 89%, 1.062 / 0.896, 1.165 / 1.003 (`t0gamma_cov_wn3_ctx90`); WN3 instead of IFS
  1.140 / 0.963, 1.039 / 0.881 (`noifs` run, removed 2026-11-22: an odd ablation). The 30 min
  lag alone moved all from 1.076 / 0.958 to 1.079 / 0.945. WN3 adds ~3% on both scores; it
  doesn't replace IFS. WN3 as the only weather 1.136 / 1.024, 1.152 / 0.944
  (`t0gamma_cov_wn3only_ctx90`): alone it's worse than the four Open-Meteo models together.
- **Other TSFMs (2026-11-23, all weather incl. WN3, 7 Apr to 25 Oct, RMSE / Winkler ratio to
  Elia):** t0-gamma 1.023 / 0.912, Chronos-2 0.977 / 0.904, TimesFM 3 0.985 / 0.899 (weights
  non-commercial), TimeH2O 1.057 / 1.009 (weights non-commercial); CI Proto swapped on a 16 GB
  laptop (stopped after 14 h; run alone or on Modal). Equal-weight quantile averages beat each
  member: t0 + Chronos-2 0.946 / 0.865 (best live-eligible pair), + TimesFM 3 0.934 / 0.851, all
  four 0.927 / 0.856.
- **WeatherNext 3 (`weather_be_wn3`, `weather_50hertz_wn3`; DATA_SOURCES.md):** Google DeepMind's
  ensemble mean from BigQuery (`data/weathernext.py`), nearest 0.1 deg cell per point, same
  weights. Belgium reads the 23 UTC run of D-2 (lands ~6h15-7h00 after init, assumed 7h45: out by
  06:45 UTC, before the 07:00 UTC summer origin; covers through 23 UTC of D); Germany the 04 UTC
  run of D-1 (out by 11:45 UTC, origin 12:00 UTC in summer). Runs before 2026-08-28 are
  reforecasts written on 2026-08-27, hence the separate real-time window above. Licence: no
  redistribution, so both groups live in the private HF dataset `weather-private` (v6, 2026-04-03
  to 2026-11-21); `load_benchmark` reads it when the login can. Cost rules: one `init_time` per
  query, `ST_DWITHIN` on the points, lead from the array offset, `maximum_bytes_billed` = dry-run
  estimate + 10% (the estimate is ~750 GB, a run bills up to ~230 MB), stop above 1 GB billed. The
  backfill billed 32 GB (plus 14 GB for an aborted first try).
- **WeatherNext 3 live (on since 2026-11-22; licence signed off by the maintainer, dry run OK):** on Modal, `weathernext.credentials` uses keyless
  Workload Identity Federation (service-account keys are blocked by org policy): Modal's OIDC
  identity token is exchanged for service account `open-predico-wn` (pool and provider `modal`,
  restricted to our workspace id, environment `main`, app `open-predico`); elsewhere ADC. The
  image has the `weathernext` extra (~60 MB, imported only when used). Its archive goes to
  `weather-private/archive/` (`groups.repo`, the same routing as the backfill; never
  `benchmark`). Switch on: add `weather_be_wn3` to Belgium's groups in targets.toml, after the
  GCP setup and a dry run ([docs/weathernext-live.md](docs/weathernext-live.md)) and once
  commercial use is confirmed (DATA_SOURCES.md: to verify). If BigQuery fails, the lenient build
  leaves the group out and `forecast` drops it on D+1; the run submits without it.
- **WeatherNext licence:** WN3 values, above all those valid in the future, are never published.
  They live only in `weather-private` and in `live-private/inputs/` (exact model inputs), which
  must stay private. `publish` copies forecasts and only the input column names (`runs.parquet`
  `features`); the dashboard shows names and groups.toml metadata, no input values (checked
  2026-11-22). Any future publishing of inputs must skip `groups.repo(g) == hf.PRIVATE` groups.
- **Live (production) since 2026-11-16:** `t0gamma_cov_ctx90` D+1 with all four weather runs and
  capacity (since 2026-11-15), climatology D+2..D+10. From 2026-11-22 `t0gamma_cov_wn3_ctx90`
  (+ WN3; `live_config` in targets.toml names the backtest config the live model matches, which
  runs record as `model` and the dashboard marks live). From 2026-12-02 `t0chronos2_cov_wn3_ctx90`:
  the mean of t0-gamma's and Chronos-2's quantiles (`members` in targets.toml, `forecast.predictor`;
  backtest 0.946 / 0.865 vs Elia, t0 alone 1.023 / 0.912). Trigger: 1 Dec, after the very dark
  29 Nov t0 scaled output down to 0.65 of actual (RMSE 314 vs Elia 121); Chronos-2 alone 172, the
  pair 236 on the archived inputs. From 2026-12-21 `chronos3_cov_wn3_ctx90`: Chronos-3 alone
  (Apache-2.0, chronos-forecasting 3.0 runs it through the Chronos-2 adapter). Test year mean daily
  RMSE / Winkler 326 / 817 vs 342 / 893 for t0 + Chronos-2 (Elia day-ahead 316 / 912); no average
  of t0, Chronos-2 and Chronos-3 beat it. The intraday backtest agrees (Chronos-3 283 vs t0 +
  Chronos-2 295, `analysis/be_intraday_backtest.py`).
- **Intraday (2026-11-22):** Predico opens a challenge every hour (gate at the next full hour,
  the next 24 h) and fills its slots with our latest submission. `intraday = true` in
  targets.toml: `tick` submits every hour at :15 (retries :30/:45), t0 from now through the end
  of D+1 (the 09:15 run is the D+1 one), climatology after. From 2026-12-21 the Open-Meteo weather
  is fresh (`fresh_weather = true`, `live/fresh_weather.py`): every run archived in
  `weather-private/archive/runs/` (seeded from the OneDrive backfill), the context reads the
  latest run out an hour before each step and the horizon the latest run out now, a run
  counting 30 min after it usually lands. Backtest (`analysis/be_intraday_backtest.py`,
  `fresh_live`, Chronos-3, 238 days, Predico pooling): mean daily RMSE 302 vs 332 MW for the
  D-1 runs. WN3 stays on its D-1 run (each BigQuery query costs); with AROME and a fresh WN3
  too the backtest reached 283. Next: AROME as a group, WN3 fresh if its cost allows.
  Elia's most recent forecast (ods210) keeps only its latest vintage, so since 2026-12-20
  `live/modal_elia_mr.py` snapshots it every 15 min (now-1 h to +48 h) into
  `benchmark/archive/elia_mr/<day>.parquet`: the vintages to score it at every lead and to
  test it as a covariate once a few months have piled up. Before ~07 UTC the D-1 runs of D+1 aren't out: those
  runs take D+1 from the run a day older (`archive.older_run`, live only, never archived; IFS
  and AIFS reach all of D+1, ICON-D2 and KNMI don't), and a model still missing steps through
  D+1 is left out (t0 never gets NaN known-future inputs). Runs outside the D+1 session hour go
  to `live-private/intraday/`; `publish` writes `live/intraday/<target>.parquet`: per
  quarter-hour our freshest forecast (latest run before its hourly gate, Predico's lead-0
  slot) and obs. Not backtested intraday: the backtest covers the 09:00 D-1 origin only.
- **Open-Meteo:** with the archive, a run fetches only days not archived yet: one request per
  missing model-day (11 points each), so ~44 calls per run while the D+1 runs are pending
  (hours 00-07) and 0 after; ~400 calls a day, far under the free tier (5000/h).
  `live = false` in targets.toml keeps a target out of live/.

## Predico rules that shape the repo

- Only the maintainer holds Predico credentials. Contributors never need platform access.
- One team, one account. Anyone else submitting with this repo's models does so openly, with their own model.
- Forecasts are published only after gate closure. Platform information about other forecasters (scores, ranks, ensemble) is never published.
- Every data source used live must allow commercial use (prize money). Each source is documented in `DATA_SOURCES.md`.

## Dashboard

Hugging Face Space (`open-predico/dashboard`), a free static Space: `index.html` + `app.js` (uPlot, no framework) draw JSON that `dashboard/build.py` precomputes from the HF datasets (2026-11-05: replaced the stlite/Streamlit app, which was slow). The GitHub `dashboard` workflow pushes page and data from `main` every hour; Modal's `publish` pushes `data/` only (`build.py --upload --data-only`), so a stale Modal deploy never overwrites a newer `app.js`. Gridual palette. Navigation (2026-11-22): countries as main tabs (Spain, Germany, Belgium), variables as subtabs (Spain: mFRR energy, mFRR price; Germany: wind, solar (50Hertz); Belgium: solar D+1, solar intraday), then the four sections below; the hash `#<country>/<variable>/<section>` links to each. Belgium solar intraday shows a placeholder for Live and Backtest until hourly intraday submissions run (benchmark: Elia's `mostrecentforecast` in ods032/ods209/ods210); its target data and inputs are the D+1 ones. Sections:

- **Backtest:** configs discovered from `predictions/backtest/*/` on HF. Leaderboard modelled on GIFT-Eval: one row per config, its name split by `app.js` into model, covariates, context, weather models (a plain `cov` config reads all of the market's, from `weather.json`) and notes (unknown name parts as they are), sortable by any column; type (baseline / TSO forecast / foundation model / ML), RMSE and Winkler per target normalised to `slot_climatology_28d` (ratio of mean daily scores on common days), coverage, aggregate score (geometric mean of the normalised scores) and rank. Win-rate matrix per metric (share of common days where A beats B), errors by month/hour/weekday, day viewer (line styles of the selected configs, no names repeated in the chart).
- **Target data:** the target columns (`v1/target.parquet`, `v2/target_50hertz.parquet`) explored: time series (daily or 15-min window), patterns by quarter-hour/weekday/month, distribution, missing values and zeros per day, price vs energy (Spain).
- **Input features:** Spain: the ESIOS catalog. Germany and Belgium: the feature columns of `groups.toml` with source, availability and a description, a map of the weather points (no tiles: geoBoundaries country and region outlines, a few city labels, theme colours), and a weather-runs timeline (`weather.json`, axis in the market's local time like the origin and gate; runs slower than their cycle on alternating lanes): per model the archived runs from init to availability on Open-Meteo (`openmeteo.CYCLE`, `LATENCY`), the run we read, and origin, live run and Predico gate of today's D+1 session (hourly gates on the intraday subtab).
- **Live:** from HF `live` (written by `live/publish.py` at 17:30 Madrid, after the gate): continuous forecast dotted, days Predico confirmed as submitted solid underneath, actuals, submission record per day, scores vs the same-run climatology baseline, Predico's official scores with our own rank only, model and input features.
- **Refresh:** Modal's `publish` rebuilds after each gate; GitHub Actions (`dashboard.yml`) every hour. Both are cheap when nothing changed: `publish` is incremental (the published `live` files are the cursor; it recomputes the first unpublished day onwards and at least the last 7 days, for truth revisions and late Predico scores, and reads only the runs Predico sliced for them; `--full` rebuilds), the workflow caches HF downloads keyed on the benchmark commit, and `build.py --upload` skips the Space commit when only the build time would change.

## Repo meta

- **License:** Apache-2.0 for code. Data licenses documented separately.
- **DCO:** commits are signed off (`git commit -s`), checked by the DCO GitHub app.
- **Contributions:** any improvement is welcome, including structure, docs, tests and bug fixes. CONTRIBUTING has two example recipes: add data (feature group) and add a model (adapter + config). Open a draft PR early so others see what you're working on.
- **CI (every PR, no secrets):** ruff, offline pytest (metrics, leakage, duplicates, config validation), `backtest --days 2` smoke test on baselines and LightGBM.
- **GitHub settings:** branch protection on `main`, approval required for workflows from outside contributors, CODEOWNERS on `live/`, workflows and live configs.
- **Tooling:** Python 3.12, uv, ruff, pytest.

## Build order

1. Skeleton and repo meta.
2. ESIOS data and benchmark v1.
3. Metrics, baselines, backtest.
4. TSFM adapters.
5. Live submission (after Predico access).

## Open items

Done items are in the sections above. As of 2026-11-22:

- Predico: score endpoint returns 0 metrics on every challenge (maintainer asked Predico);
  their rule for quarter-hours without truth; full Elia D+N rules once published.
- Elia D+N (paid from January 2026 challenges): check all of D+10 lies inside the 240 h cut at
  the 23:15 run; then a D+N model (weather runs to 360 h).
- Open-Meteo: commercial licence for live use; refund of the Standard plan (no Single Runs API).
- WeatherNext 3: hourly run archive (48 h) for the intraday backtest; 00/12 UTC 360 h runs for D+N.
- Belgian PV, more weather models (2026-12-09): never tested, no recorded reason. First check
  which runs Open-Meteo archives for Belgium and since when, then backtest
  `t0chronos2_cov_wn3_arome_ctx90` (+ Météo-France AROME, maybe + ICON-EU); keep a model only if it
  gains >= 2%. Expected low value: ICON-EU (ICON-D2 nests in it), GFS (0.25 deg, weak on
  radiation), UKMO 2 km (UK domain, Belgium likely outside: check).
- ESIOS: reuse terms for a published data snapshot. ENTSO-E: reuse terms for the bid archive.
