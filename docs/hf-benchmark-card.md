---
license: other
pretty_name: open-predico benchmark
tags:
- time-series
- forecasting
- electricity
- solar
- wind
- balancing
---

# open-predico benchmark

Inputs, truth and backtest predictions for quantile forecasts on [Predico](https://predico.inesctec.pt/docs/), INESC TEC's collaborative forecasting market, built by [open-predico](https://github.com/arnaud-vs/open-predico). All series are 15-min, UTC.

| Target | Truth | Gate |
|---|---|---|
| `spain_mfrr_energy`, `spain_mfrr_price` | ESIOS mFRR net activated energy (MWh) and price (EUR/MWh) | 14:00 Madrid, D-1 |
| `germany_wind_50hertz_ca`, `germany_solar_50hertz_ca` | ENTSO-E actual generation, 50Hertz area (MW) | 15:00 Berlin, D-1 |
| `belgium_solar_opendata_elia` | Elia measured PV, Belgium (MW) | 10:00 Brussels, D-1, and hourly intraday |

## Contents

- `v<N>/<group>.parquet`: feature and truth groups, one file per group (columns defined in `configs/groups.toml` in the repo). The newest version of a group wins: v1 Spain, v2 50Hertz, later ones Belgium and calendars.
- `archive/<group>.parquet`: the same groups as the live forecaster saw them, extended every run. `archive/elia_mr/`: Elia's most-recent PV forecast, snapshotted every 15 min.
- `archive_runs/<group>.parquet`: every Open-Meteo weather run, indexed (run, time), so a backtest reads only runs out at its origin.
- `predictions/<product>/<config>/<target>.parquet`: rolling-origin backtests, product `dayahead` (test year 1 Nov 2025 – 31 Oct 2026) or `intraday`. Columns `q10`, `q50`, `q90`, `obs`; `config.toml` holds the settings.
- `catalog/inputs.parquet`: the ESIOS indicators considered as inputs.

Daily scores (RMSE on q50, Winkler at alpha 0.2 on q10/q90) are in `results/` in the repo; the [dashboard](https://huggingface.co/spaces/open-predico/dashboard) shows them. Published live forecasts are in [open-predico/live](https://huggingface.co/datasets/open-predico/live).

## Sources and licences

ESIOS (Red Eléctrica), ENTSO-E Transparency Platform, Elia Open Data, and weather by [Open-Meteo.com](https://open-meteo.com/) (CC BY 4.0; models from ECMWF, DWD, KNMI, Météo-France). Data keeps its source licence: see DATA_SOURCES.md in the repo. Licensed weather (WeatherNext) is not included; configs named `*_wn3_*` were trained with it, and only their predictions are here.

## Caveats

- Missing mFRR energy is 0 (no activation); missing price stays NaN. Days with missing truth are skipped when scoring, as Predico does.
- Some ESIOS forecast indicators are overwritten after publication, so their history is approximate.

Independent project, not affiliated with INESC TEC, Red Eléctrica, EDP, Elia or 50Hertz.
