# analysis

One-off plotting and study scripts, with no guarantee they stay maintained. Anything scored per
config (models, TSO forecasts, ensembles) belongs in `src/openpredico/evaluation/` and the
`results/` tables, not here.

- `tso/`: TSO forecast accuracy over the years, Predico forecasters vs the TSO (`<target>`).
- `ensemble/`: which combinations of backtested configs are worth an ensemble config.
- `clones/`: `poll.py` appends GitHub's daily clone and page-view counts to `clones.csv`/`views.csv` in the public HF dataset `repo-stats` (dashboard Stats tab) (daily workflow `clones.yml`).
- `be_intraday_benchmark.py`: our live intraday runs vs persistence baselines.

Outputs go to `out/` (gitignored): some hold licensed (WN3) or other forecasters' data.
