# Agent briefing

Read [PLAN.md](PLAN.md) before changing anything: it records every design decision and why.

## Map

- `configs/targets.toml`: forecasting targets (Predico resource, truth source, origin, test period).
- `configs/groups.toml`: feature columns, one line each, with `availability` = `future` | `past` (and an optional publication `lag`).
- `src/openpredico/data/`: API clients `esios.py`, `entsoe.py` (+ `entsoe_bids.py`), `elia.py`, `openmeteo.py` (weather runs), `weathernext.py` (WN3 via BigQuery, licensed: private HF only); `groups.py` (builds feature frames), `hf.py` (Hugging Face storage), `catalog.py` (input catalog for the dashboard).
- `src/openpredico/models/`: `baselines.py`, `tsfm/` (one adapter per foundation model, optional extras).
- `src/openpredico/evaluation/`: `backtest.py` (rolling origin), `metrics.py` (Predico's scores), `experiment.py` (one backtest config), `results.py` (scores into `results/<config>.csv`).
- `src/openpredico/live/`: the live service, the only code that touches Predico or secrets. `submit.py` (submit and save a run), `forecast.py` (live models, the forecast cut), `archive.py` (feature archive on HF), `schedule.py` (sessions, the 15-min tick), `hindcast.py`, `fresh_weather.py` (latest weather runs, intraday), `publish.py` (after the gate, dashboard), `telegram.py` (daily digest), `elia_mr.py` (Elia forecast vintages), `modal_*.py` (where and when).
- Wind pair (Germany wind, research): `live/wind_pair*.py`, `models/wind_pair.py`, `models/wind_timestral.py`, `models/conformal.py`, `data/wind_weather.py`, `assets/wind-pair/`, `requirements/wind-pair.*`. A separate system on purpose: see docs/wind-pair-operations.md, leave it unless it breaks.
- `results/`: daily scores per backtest config (`live_config` in targets.toml names the live one). `dashboard/`: static page built by `build.py` from HF.
- `analysis/`: one-off studies behind decisions (outputs gitignored: they may hold licensed or other forecasters' data). `tools/`: operational one-shot scripts (backfills, seed builds).

Adding a target? Read PLAN.md > Adding a target first: it lists the Spain-specific code left.

## Commands

```bash
uv sync [--extra timestral]
uv run pytest
uv run ruff check . && uv run ruff format --check .
```

## Rules

- **No lookahead.** A model may only see `past` columns published before the origin (14:00 Madrid on D-1, minus the publication lag) and `future` columns for the target day. Never fill or interpolate truth.
- **Respect API rate limits.** ESIOS blocks IPs that send bursts: at most one request per second, and budget the total. Prefer bulk downloads to paging. ENTSO-E: at most one request every two seconds.
- **Never print secrets or forecast values.** Tokens come from env vars (`ESIOS_TOKEN`, `ENTSOE_API_KEY`, `HF_TOKEN`; Predico credentials are maintainer-only). Don't log request URLs that carry tokens. The repo is public, and live forecasts stay private until the gate closes.
- **Never commit data, forecasts, PDFs or secrets.** Data lives on Hugging Face (`open-predico` org).
  **Scoped exception:** the reviewed historical bootstrap `assets/wind-pair/wind-pair-clean-seed.zip` is public for reproducible initialization; see its README, checksum and audit. This does not authorize committing runtime state, live candidates or credentials.
- **UTC everywhere**; local time (Europe/Madrid) only for calendar features and day boundaries. DST days have 92 or 100 quarter-hours.
- **Keep it small.** Stdlib and pandas first, no speculative abstractions, one small test for non-trivial logic. Mark deliberate shortcuts with a `# ponytail:` comment naming the limit.
- Sign off commits (`git commit -s`), see CONTRIBUTING.md.
