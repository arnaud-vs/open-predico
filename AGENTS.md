# Agent briefing

Open forecasts for the [Predico](https://predico-elia.inesctec.pt/docs/) platform and an open
benchmark. [PLAN.md](PLAN.md) holds the design decisions, the current state per target and the
open items: read the parts you touch before changing anything, and update it in the same commit.

## Map

```
configs/targets.toml     targets: Predico resource, truth, groups, origin/gate, test periods, live model
configs/groups.toml      feature columns, one line each: source, availability (future|past), lag
src/openpredico/
  data/                  groups.py (builds any group), hf.py (storage), catalog.py (ESIOS catalog)
    tso/                 esios.py, entsoe.py, entsoe_bids.py (File Library, Spain bids), elia.py
    weather/             openmeteo.py, weathernext.py (licensed: private only), runs.py (run archive,
                         which run a forecast may read)
  models/                baselines.py, ensemble.py (quantile mean, live and backtest), tsfm/ (adapters)
  evaluation/            backtest.py (loop + dayahead/intraday), experiment.py (one config),
                         ensemble.py, results.py, metrics.py, modal_app.py (an experiment on a GPU)
  live/                  the only code touching Predico or secrets; predico.py (API client)
    submission/          schedule.py (when) -> submit.py (run) -> forecast.py (model), fresh_weather.py,
                         hindcast.py; modal_app.py: the main app (tick, publish)
    archive/             features.py (live feature archive), elia_mr.py; modal_app.py (Elia vintages)
    publish/             publish.py: after the gate, scored runs + actuals to the public `live` dataset
    feedback/            telegram.py (daily digest, replies stored); modal_app.py
  wind_pair/             separate research workflow (README.md): leave it unless it breaks
results/<target>/<product>/<config>.csv   official daily scores (dayahead, intraday)
dashboard/               static HF Space, built by build.py from HF
analysis/                one-off plots (README.md); outputs in analysis/out/, gitignored
docs/                    operator guides (public: no secrets, ids only)
```

## Commands

```bash
uv sync [--extra t0 --extra chronos]          # TSFMs are optional extras
uv run pytest && uv run ruff check . && uv run ruff format --check .
# one backtest config -> predictions/<config>/<target>.parquet, then its scores
uv run python -m openpredico.evaluation.experiment <config> <repo|tso|slot_climatology> <ctx days> \
    predictions [cpu] [drop] [origin HH:MM | Nh for intraday] [targets]
uv run --with modal modal run src/openpredico/evaluation/modal_app.py --config ... --repo ...  # L4
uv run python -m openpredico.evaluation.results <config> predictions
uv run python -m openpredico.evaluation.ensemble <config> predictions <member> <member>
```

Live (maintainer's OK first; credentials only via the maintainer's shell): dry run
`modal run src/openpredico/live/submission/modal_app.py::dry_run --only <target>`, then
`modal deploy` of that one file. Each `live/*/modal_app.py` is its own app; deploy only the one
you changed. Never deploy `wind_pair/modal_app.py` without asking.

## Workflows

- **Backtest a model:** adapter in `models/tsfm/` (`load`, `make_predict`), map its HF org in
  `experiment.ADAPTERS`, run `experiment` (GPU: `evaluation/modal_app.py`; estimate the cost
  first), score with `results`, upload predictions to `benchmark/predictions/<backtest|intraday>/`.
  Config name: `<model>_<cov|uni>[_<variant>]_ctx<days>[_intraday<N>h]`.
- **Add a feature:** one line in groups.toml (new source kind: one client in `data/tso|weather/`
  plus a branch in `groups._column`); rebuild the benchmark version; ablate before going live.
- **Add a target or product:** PLAN.md > Adding a target. A new product (e.g. D+N) is a wrapper in
  `backtest.py` (origins + scored window), a name suffix in `results.product`, a session rule in
  `submission/schedule.py`.
- **Change the live model:** backtest it first; set `live_config`/`members` in targets.toml; dry
  run; deploy; record the decision with numbers in PLAN.md.

## Rules

- **No lookahead.** Past columns only up to the origin minus their publication lag
  (`backtest.cut_past`), future columns only from runs out at the origin. Never fill truth.
- **Rate limits.** ESIOS: one request per second, bulk over paging (it blocks IPs). ENTSO-E: one
  per 2 s. Open-Meteo free tier: 5000 calls/h. BigQuery (WN3): dry-run estimate before a query.
- **Secrets and privacy.** Never print secrets, forecast values or token-bearing URLs. Live
  forecasts stay private until the gate closes. WN3 values and other forecasters' platform data
  are never published (private HF datasets, `analysis/out/`). Never commit data, forecasts or
  PDFs; data lives on HF (`open-predico`). Exception: the reviewed public seed in `assets/wind-pair/`.
- **UTC everywhere**; local time only for calendar features and day boundaries (DST days: 92/100
  quarter-hours).
- **Keep it small.** Stdlib and pandas first, no speculative abstractions, one small test per
  non-trivial logic, `# ponytail:` on deliberate shortcuts naming their limit.
- Sign off commits (`git commit -s`).
