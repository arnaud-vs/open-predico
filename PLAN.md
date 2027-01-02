# open-predico — plan

Open-source forecasting for the [Predico](https://predico-elia.inesctec.pt/docs/) collaborative
forecasting platform, and an open benchmark built from it. Prize money is reinvested in better
data. This file records decisions and why, the current state and what's next: update it with
every change of design or live model. Layout and commands: [AGENTS.md](AGENTS.md). Older detail
(ablation tables, data-availability evidence): this file's git history and DATA_SOURCES.md.

## Principles

- **Configuration over code.** A target is a targets.toml entry, a feature one groups.toml line.
  Models, backtest and metrics are target-agnostic. Products (D+1, intraday, later D+N) differ
  only in origins and scored window (`evaluation/backtest.py`).
- **One rule, live and backtest.** Same group builder (`groups.build`), same weather-run choice
  (`data/weather/runs.py`), same ensemble (`models/ensemble.py`), same publication lags.
- **TSFMs zero-shot with covariates** are the engines; baselines and the TSO's own forecast sit in
  every results table as references. No feature engineering: groups hold near-raw signals.
- **Live = only after a backtest win**, recorded below with numbers.

## Targets and live models

| Target | Gate (local) | Live D+1 config (since) | Reference |
|---|---|---|---|
| `spain_mfrr_energy`, `spain_mfrr_price` | 17:00 D-1 Madrid | `t0chronos2_cov_ctx90` (2026-12-20) | slot climatology |
| `germany_wind_50hertz_ca` | 15:00 D-1 Berlin | `t0gamma_cov_ctx90`, wind pair if ready | `entsoe_a69` |
| `germany_solar_50hertz_ca` | 15:00 D-1 Berlin | `t0gamma_cov_ctx90` | `entsoe_a69` |
| `belgium_solar_opendata_elia` | 10:00 D-1 + hourly intraday | `chronos3_cov_wn3_ctx90` (2026-12-21) | `elia_dayahead11h` |

D+2..D+10 of every submission: slot climatology (fallback only; scored by Predico as D+1 when a
day's run failed, 2026-11-08). `live_config` in targets.toml names the backtest config the live
model matches; `members` lists the averaged models.

## Data

- **Groups** (`configs/groups.toml`): per column a source (`esios:`, `entsoe:`, `elia:`,
  `openmeteo:`, `weathernext:`, `calendar:`, `entsoe_bids:`) and its maximum availability
  (`future`: known for the target day before the gate; `past`: only up to the origin, minus a
  publication `lag`, default 2 h). CI fails on duplicate sources or column names.
- **Benchmark** on HF `open-predico/benchmark`, versioned folders that only add groups
  (`benchmark.load` takes each from the latest). v1 Spain, v2 50Hertz, later Belgium; licensed
  groups (WN3) in the private `weather-private`. History from 2024-12-10 (Spain joins MARI).
  After a group's benchmark span, `benchmark.load` appends the live feature archive (exact
  vintages as live fetched them), so backtests can run up to yesterday.
- **Live feature archive** `<repo>/archive/<group>.parquet`, extended every run from its frontier
  minus a revision window (ESIOS 7 d, Elia 7, ENTSO-E 35, Open-Meteo 0); only a missing file
  reseeds, so an HF outage never overwrites it.
- **Weather runs**: `weather-private/archive/runs/<area>.parquet`, every Open-Meteo run for the
  Belgian areas, AROME and WN3 (seeded from the OneDrive backfill; live keeps all up to date
  since 2026-12-27, WN3 every 3 h). A run counts as out at its usual latency + 30 min.
- **Data quality, Spain:** ~1.5% of quarter-hours missing in 10250/2197: volume 0, price NaN
  (bid mid-price fill from `entsoe_bids` built, not applied). Some ESIOS forecasts are
  overwritten after publication (approximate history; live stores exact inputs). 10249 suspect.
- Every live source must allow commercial use (DATA_SOURCES.md). Open: Open-Meteo commercial
  licence, ESIOS/ENTSO-E reuse terms for published snapshots.

## Backtest

- **Products:** `dayahead` (origin per target, e.g. 14:00 D-1 Madrid, 09:00 Belgium; scored on D)
  and `intraday` (origin `<N>h`: a gate every N h, origin 45 min before it as live, scored on the
  next 24 h, all leads pooled per day as Predico does; weather from the run archive, freshest
  Open-Meteo run, WN3 on its D-1 run). `dn` (Belgium, 2026-12-28): from the D+1 origin on
  session day S, the local days S+2..S+11 (Predico's D+N league ranks D+2..D+10, from Jan 2027;
  D+11 is Ricardo's buffer), a row per day and `horizon`; weather only from the long-run archive
  (runs.LONG: IFS, AIFS, GFS, GEM 00/12 UTC runs, read 15 days), the run out at the origin, never
  the D-1 run (lookahead). A separate product with its own live config later (D+1 keeps its
  short-range models). Live (2026-12-30, NOT backtested: accuracy to check with the
  `belgium_dn` experiments): Predico's nightly D+N session (23:00-00:00 Brussels, gate on day G,
  asks G+2..G+10, ~265 h ahead; uploads reach 360 h) counts from the night closing 2027-01-01.
  Live forecasts 11 days (HORIZON_DAYS 11, 360 h cap); on the 23:15 tick (schedule.dn_session)
  D+2..D+11 come from Chronos-3 on IFS+AIFS+GFS+GEM long runs (`dn_config`
  chronos3_cov_dn_ctx90, `dn_groups`; forecast.dn_forecast, same `freshest` read as the dn
  backtest; GEM's NaN beyond 10 days masked by Chronos); any failure falls back to climatology.
  The DN archives are extended each D+N tick (fresh_weather.update_long), seeded with 00 UTC
  runs (`--every 24h`) over ~100 days for the context. Elia's week-ahead (ods032) then D+10
  (ods209/210) forecast is a reference only (`tso_dn`): one vintage per time, lead unknown.
- **Test periods:** D+1 2025-11-01 to 2026-10-31, one year, no validation split (Belgium was to
  10-25 until 2026-12-25; its weather ablations and t0gamma_cov_ctx90 keep that span: their group
  sets weren't recorded). Intraday Belgium 2026-04-09 to 2026-12-24 (run archive from 04-02).
- **Configs:** tables in configs/experiments.toml (model, context, product, origin/every, drop or
  ensemble members; lists = every combination), named `<model>_<cov|uni>[_<variant>]_ctx<days>
  [_intraday<N>h]`; each run's resolved settings sit next to its scores as `<config>.toml`.
  Model `tso` scores the TSO's forecast, `slot_climatology` the baseline.
- **Metrics** (Predico's): daily RMSE on q50, Winkler on q10/q90 (alpha 0.2); diagnostics MAE,
  pinball, coverage. Missing truth drops out of the day (Predico's rule unconfirmed).
- **Official results:** `results/<target>/<product>/<config>.csv` in git, predictions on HF
  (`predictions/<product>/<config>/`, the local layout too). GPU runs on Modal
  (`evaluation/modal_app.py`, separate app, ~$0.80/h L4: estimate before, check after).

## Models

- Adapters (`models/tsfm/`): `load(repo, device)`, `make_predict(model, context_days, categorical)`
  -> `predict(past, future, days)` -> sorted q10/q50/q90. Context 90 days by default. One optional
  extra per model (dependencies conflict). Chronos-2 and -3 share `chronos.py`.
- Licences: TimesFM 3 and TimeH2O weights are non-commercial (benchmark only). Toto skipped (no
  covariates). CI Proto swaps on a 16 GB laptop: Modal only.
- **Decisions (ratio to the reference unless MW):**
  - Spain 2026-12-20: t0 + Chronos-2 mean, RMSE 0.975 / 0.971 and Winkler 0.967 / 0.996 of t0
    alone (energy / price); live ranked #1-2 of 22 on Predico 14 Nov-19 Dec.
  - 50Hertz 2026-11-08: t0 vs climatology wind RMSE 0.41 / Winkler 0.39, solar 0.48 / 0.52.
  - Belgium weather: IFS + ICON-D2 + KNMI + AIFS + capacity (each of KNMI, AIFS ~4%), + WN3 ~3%
    (doesn't replace IFS). Band rescaling and conformal recalibration don't help (2026-11-22).
  - Belgium model 2026-12-21: Chronos-3 alone RMSE / Winkler 326 / 817 MW vs t0 + Chronos-2
    342 / 893 (Elia 316 / 912); no mean of t0, Chronos-2, Chronos-3 beats it. Full year to
    10-31 (2026-12-25, GPU reruns): 326 / 814 vs Elia 315 / 908; TimesFM 3 341 / 905.
  - Belgium weather spread 2026-12-25 (`derive`, std/mean across the 5 GHI sources, + cloud
    spread): 323-326 / 813-816 vs 326 / 814; winter (Nov-Feb) 290 / 599-605 vs Elia 232 / 574.
    Noise: not live. Live December: misses are the weather models' (Dec 15 all overcast, Dec
    24 only IFS sunny); conformal on Chronos-3 again no gain (lit-step coverage already 86%).
  - Belgium intraday 2026-12-21 (Chronos-3, 238 days): fresh Open-Meteo runs 302 vs 332 MW for
    the D-1 runs; with AROME and fresh WN3 283.

## Live operations

- **Modal apps** (one per `live/*/modal_app.py`): `open-predico` (submission: `tick` at :15/:30/:45,
  `publish` at 09:30, 15:30, 17:30, 21:30 Madrid), `open-predico-elia-mr` (Elia most-recent
  forecast every 15 min to `benchmark/archive/elia_mr/`), `open-predico-telegram` (digest 08:00
  Brussels), `open-predico-wind-pair`. Secret `open-predico` (tokens, Predico login).
- **tick:** submits targets in session (the hour before the gate; intraday targets every hour)
  without a run yet or with a Predico challenge not covered; later ticks retry. One container,
  overlapping ticks queue. A tick with nothing to do loads no model.
- **submit:** build features (lenient: a failed source is left out and logged) -> fresh weather
  (intraday) -> predict from now -> validate (full grid, no NaN, sorted, <= 240 h) -> submit ->
  save forecast and exact inputs to `live-private`. Night runs read D+1 from the previous run
  where the D-1 run isn't out (`archive.older_run`).
- **publish:** after the gate, copy closed days to public `live` with actuals and Predico's scores
  (own score and rank, plus the anonymous Median forecast, Best forecaster and month standing from
  the leaderboard endpoints since Predico v0.7.28), recompute until the month freezes, rebuild the dashboard; fails if today's
  submission is missing.
- **Monitoring:** Modal failure alerts, publish's check, Telegram digest (last closed day vs TSO,
  missing runs, dropped inputs). Predico API retries on 502-504 and connection resets.
- **Predico:** continuous submission (one forecast covers D+1..D+10; Predico slices at each gate).
  Production since 2026-11-13; playground first for new resources. Only the maintainer holds
  credentials; one team, one account.
- **Belgian weather live** (2026-12-27, maintainer's call on the intraday study, no D+1
  ablation): IFS, ICON-D2, KNMI, AIFS, AROME (group `weather_be_arome`, benchmark v7 from
  2026-04-01) and WN3, each overwritten by its freshest run (`fresh_weather`).
- **WN3 live** (Belgium D+1, since 2026-11-22): keyless Workload Identity Federation from Modal
  (docs/weathernext-live.md); BigQuery cost rules in `data/weather/weathernext.py`.
- **Wind pair** (50Hertz wind): separate research workflow, `src/openpredico/wind_pair/README.md`.
- **Germany ended** (2027-01-02): Predico's 50Hertz challenge closed after 2026-12-31 (last target
  day 2027-01-01, no challenge since). Both targets `live = false`, the wind-pair Modal app stopped;
  code, backtests and the dashboard (with a notice) stay.

## Dashboard

HF Space `open-predico/dashboard`: static `index.html` + `app.js` (uPlot) over JSON precomputed
by `dashboard/build.py`; pushed hourly by GitHub Actions and after each publish by Modal (data
only). Tabs per country and variable; sections Backtest (leaderboard normalised to slot
climatology, win rates, errors by month/hour, day viewer), Target data, Input features (ESIOS
catalog for Spain; groups.toml columns, weather points and run timeline elsewhere), Live
(month scores against the TSO or else climatology, plus Predico's anonymous Median forecast and
Best forecaster; Predico ranking and standing; submission calendar), Belgian intraday (lead-0
forecast vs Elia's most recent forecast at the same gate, from `archive/elia_mr`; intraday
backtest table), Stats (repo traffic). No input values or individual forecasters' data are shown.

## Adding a target

An entry in targets.toml plus its groups in groups.toml; `live = false` keeps it out of live.
Spain-specific code left: `groups.to_grid` (ESIOS hourly to 15-min). Areas are groups.toml `geo`
(ESIOS geo id, ENTSO-E EIC), zero fills groups.toml `fill`. Fast past columns set their own `lag`. No new cron: `tick` acts on every
target's session. A new product needs a backtest wrapper, a `--product` choice and a session
rule (AGENTS.md > Workflows).

## Lab

- **Autonomous agents** (2027-01-02, lab/README.md): three Claude Code agents (be-d1, es-energy,
  es-price) for 24 h on the maintainer's Mac, local branches `lab/<agent>`, Modal CPU/L4 jobs
  ($3.33 each, enforced), token ledger with a cap calibrated on `/usage` at hour 1, Telegram
  check-ins. Selection on the test year; Nov-Dec 2026 is a hidden holdout
  (`OPENPREDICO_LAB=1` makes backtest and scoring refuse it), scored by the maintainer after.

## Next

1. Review live performance so far (all targets, vs the references and Predico's ranking).
2. Check the dashboard (backtest products per target, intraday).
3. Elia D+N (league from January 2027): live D+N model built (untested, see Backtest > dn);
   backfill the long-run archives
   (IFS from 2025-08, AIFS/GFS from 2026-04-02, GEM from 2026-05-28; the Professional key
   returns 403 on the Single Runs API, the free tier serves history but 10k calls/day), then the
   `belgium_dn` experiments.
4. Belgium: D+1 backtest with AROME (benchmark v7 starts 2026-04-01); Elia most-recent forecast
   as an intraday covariate once enough vintages exist; intraday model configs in the new backtest.
5. Spain: apply the bid mid-price fill; ablate 10249.
6. Predico: their rule for quarter-hours without truth; score endpoint returning 0 metrics.
