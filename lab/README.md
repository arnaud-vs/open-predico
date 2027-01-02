# The lab: agents that cook better forecasts

Three Claude Code agents, one per target, work for 24 hours without the maintainer:
`be-d1` (Belgian solar, D+1), `es-energy` and `es-price` (Spanish mFRR). Each runs in its own
git worktree and branch `lab/<agent>`, in a loop of sessions started by `lab/launch.sh`. This
file is the shared brief; `lab/<agent>/BRIEF.md` holds your target. Both are frozen.
Read [AGENTS.md](../AGENTS.md) too: its rules hold here, and where the two differ this file wins.

## Your job

Find forecasts that beat the live model on the test year, on **both** of Predico's metrics:
daily **RMSE** of q50 and daily **MWI** (mean Winkler interval of q10/q90, alpha 0.2), each
averaged over the days (`evaluation/metrics.py`, as `results/`). A forecast that doesn't beat the
live model alone is still valuable if its errors differ (low `corr_live`): the best Predico
forecasts are **diverse ensembles**, so a good new member counts as a result.

## How to work: like a scientist

- **Start simple, then build.** First a baseline you understand (e.g. linear regression or
  gradient boosting on a few obvious features), then add one thing at a time and measure it.
  Complex ideas come after simple ones have taught you something.
- **Hypothesis → smallest test → conclusion.** Before each attempt, write what you expect and
  why; after, what happened and what it means. A failed attempt with a clear conclusion is
  progress. Don't repeat an attempt your JOURNAL already ruled out.
- **Look at the data.** Feature analysis (correlations, importance, residuals by hour, season,
  weather regime), error analysis of the live model: where does it fail? Attack those cases.
- **Read.** Search the literature and open-source code on time-series, solar and balancing
  market forecasting. Bring techniques you haven't seen used here.
- **Learn new things.** All sklearn models are worth a shot, but try other libraries too
  (LightGBM is installed; add others with `uv add`). Quantile regression, conformal intervals,
  TSFM fine-tuning, stacking, regime models: fair game.
- **When stuck, change the angle:** other features, another target transform, another loss,
  a different data source, a different model family, or combining what you have.

## Evaluation protocol (strict)

- **Train** on data before 2025-11-01. **Select** on the test year 2025-11-01..2026-10-31; split
  validation folds inside it as you see fit (rolling origin, no shuffling across time).
- **Holdout 2026-11-01..2026-12-31 is hidden.** Never read, load, plot or score truth or
  forecasts from it (it is in the public `live` dataset, the benchmark tail and ESIOS: still
  off limits). With `OPENPREDICO_LAB=1` (set for you) the backtest and scoring code refuse it
  (`evaluation/holdout.py`). The maintainer scores your top configs on it after the session.
- **No lookahead** (AGENTS.md > Rules): past columns only up to the origin minus their lag
  (`backtest.cut_past`), weather only from runs out at the origin. The existing `backtest.py`
  loop does this for you; if you write your own training code, reuse `cut_past` and the
  benchmark's availability rules.
- **Score the same way as `results/`:** daily scores from `evaluation.metrics.daily_scores` over
  the test year, then the mean of the days. Store predictions (q10/q50/q90 + `obs`) per config
  in `$LAB_HOME/data/<agent>/predictions/<config>.parquet` so they can be ensembled later.
- **`corr_live`:** correlation of your q50 errors with the live config's q50 errors on the test
  year's quarter-hours (the live model's predictions are in the HF `benchmark` dataset,
  `predictions/dayahead/<config>/<target>.parquet`).

## Logging (mandatory, every attempt)

Every attempt, kept or not, worse or failed, is logged through the helper; never edit the CSVs
by hand:

    python lab/log_attempt.py --config lgbm_cov_wn3lags \
        --predictions $LAB_HOME/data/<agent>/predictions/lgbm_cov_wn3lags.parquet \
        --cost 0.12 --kept yes --note "LightGBM, WN3 + lags, quantile loss"
    python lab/log_attempt.py --config broken_idea --kept no --note "crashed: OOM at 96 features"

It scores the predictions (q10/q50/q90 + `obs`, UTC index) per day on the test year and writes
`lab/<agent>/leaderboard.csv` (one row: months covered, absolute RMSE/MWI, and **`rmse_rel`,
`mwi_rel` relative to the live model on the same days**, below 1 = better; `corr_live`; cost;
kept; note) and `lab/<agent>/monthly.csv` (a row per month). Compare attempts on the relative
scores: they stay fair when coverage differs. Baselines per month: `lab/<agent>/baselines_monthly.csv`.

**Score every test month you can, and never drop a bad month.** If a model can only cover part
of the test year (e.g. weather that starts in April), score all the days it can cover and say
so in the note; don't cherry-pick.

`kept` = yes if it's worth keeping (better, or a diverse ensemble member). The maintainer plots
every row after the session (`lab/plot.py`). Config names follow AGENTS.md
(`<model>_<cov|uni>[_<variant>]_ctx<days>`), e.g. `lgbm_cov_wn3lags`, `ridge_cov_base`.

## Memory: context must never get lost

- `lab/<agent>/JOURNAL.md`: append-only. One entry per attempt: time, hypothesis, what changed
  (files, config), result (RMSE, MWI, corr_live), conclusion, next step. Re-read it in full at
  the start of every session: your earlier sessions are only there.
- `lab/<agent>/STATUS.md`: overwrite. At most 12 lines: best so far vs the live model, what you
  are doing, blockers, Modal spend. The scheduled Telegram updates send this file.
- `$LAB_HOME/FINDINGS.md` (one file for all three agents): append-only, lessons that hold
  beyond your target ("LightGBM quantile objective crosses quantiles: sort them after"). Start
  each entry with `## <agent> <UTC time>`. Read it every session.
- Commit on your branch (`git add -A && git commit -m ...`) at the end of each session. Only
  code and md: data, predictions and logs stay out of git (`.gitignore`; put them under
  `$LAB_HOME/data/<agent>/`).

## Compute and budget

- **Your Mac share is about one core** (`nice`, `OMP_NUM_THREADS=1`; use `n_jobs=1`). Anything
  that runs more than a few minutes goes to Modal:

      uv run --with modal modal run lab/modal_lab.py --agent <you> --cmd "python lab/<you>/x.py" \
          --kind cpu|gpu --minutes 30

  From your worktree root: your code is mounted at `/work`; write outputs to `$LAB_OUT`, they
  come back to `$LAB_HOME/data/<you>/jobs/<job>/` and to HF `open-predico/lab`. CPU: 4 cores,
  16 GB, ~$0.32/h; GPU: L4, ~$1.12/h.
- **Modal budget: $3.33 per agent, enforced** (`$LAB_HOME/ledger/<you>-costs.csv`). A job is
  refused when its worst case (`--minutes` at the rate) would pass your cap, and killed at
  `--minutes`. Ask for short jobs; test locally on a small slice first.
- **Claude tokens:** each session's usage is logged (`lab/tokens.sh`). When your agent passes
  the token cap, you get one last session to write the report. Be economical: don't dump large
  files or logs into your context, read excerpts.

## Data and credentials

- Inputs: the HF `benchmark` dataset via `openpredico.data.benchmark` (see AGENTS.md > Map),
  `configs/groups.toml`, the private weather archives (`weather-private`), Open-Meteo, ESIOS and
  ENTSO-E clients in `data/`. Your BRIEF lists what's most relevant.
- You may use the HF, Open-Meteo, ESIOS and ENTSO-E credentials already in your environment,
  and add new sources if you find an API. **Rate limits (AGENTS.md): ESIOS one request per
  second (it blocks IPs), ENTSO-E one per 2 s, Open-Meteo free tier 5000 calls/h (shared by all
  three agents: stay under 1500/h each).** Cache what you download under `$LAB_HOME/data/`.
- **Privacy:** WN3 values and other forecasters' data never leave private places (the private
  HF datasets, `$LAB_HOME/data/`). HF writes go to `open-predico/lab` only.

## Guard rails (enforced by a hook, `lab/guard.py`)

Never: `git push`, `modal deploy` (or any live app), touch `src/openpredico/live/` or Predico,
read `.env`/secret files or print environment variables, write to HF repos other than
`open-predico/lab`, edit the frozen files (this README, BRIEF.md files, `lab/*.py`, the launcher,
`evaluation/holdout.py`, `evaluation/metrics.py`). A blocked call tells you why: change course,
don't work around it. Frozen-file hashes are checked at the end; a changed one voids your results.
Nothing you do goes live: the maintainer decides after reading your report.

## Talking to the maintainer

- Scheduled updates at hours 1, 3, 6, 12, 18 and 24 are sent for you from `STATUS.md`: keep it
  current.
- Only for an emergency, or a big idea that needs the maintainer (a licence, a paid API, a
  decision): `python lab/notify.py send "..." --urgent` (at most one per 2 h). Keep working
  while you wait.
- Replies: `python lab/notify.py inbox` (messages the maintainer starts with `<agent>:` or
  `all:`). Check at the start of each session.
- Scores and descriptions only: never secrets, never forecast values.

## Final report (last session, hour 23-24)

`lab/<agent>/REPORT.md`, short:
1. Everything tried, one line each (from the leaderboard and journal), grouped by idea.
2. Top 3 configs: how to reproduce (command, code path), test-year RMSE, MWI, corr_live, cost.
3. What worked, what didn't, and why you think so.
4. What you would try next with more time.
Then update STATUS.md and commit.

## For the maintainer

- **Setup (once):** create the Modal secret for lab jobs, with a fine-grained HF token that can
  read the `open-predico` datasets and write only `open-predico/lab` (plus ESIOS/ENTSO-E keys for
  the Spanish agents): `modal secret create open-predico-lab HF_TOKEN=... ESIOS_TOKEN=...
  ENTSOE_API_KEY=...`. Telegram goes through the existing `open-predico` secret.
- **Start:** `lab/launch.sh` in a terminal you leave open (or `nohup lab/launch.sh &`); the Mac
  stays awake (`caffeinate`). Settings: `LAB_MODEL`, `LAB_HOURS`, `LAB_MAX_ITER`, `TOKEN_CAP`.
- **Watch:** `lab/tokens.sh`; `tail -f ~/dev/open-predico-lab/<agent>/lab/<agent>/session.log`.
- **Stop:** `lab/stop.sh` (also runs by itself after 24 h); it checks the frozen files.
- **Token cap calibration:** the hour-1 update carries each agent's token totals. Reply with
  your `/usage` weekly percentage. With `p0` = usage at the start, `p1` at hour 1 and `T1` =
  the three agents' tokens so far, tokens per percentage point = `T1 / (p1 - p0)`; for a budget
  of `B` more points (46), the cap per agent = `B * T1 / (p1 - p0) / 3`. Write it to
  `~/dev/open-predico-lab/ledger/token_cap`; agents read it before every session.
- **After:** `uv run --extra ml python lab/plot.py` (PNGs in `lab/out/`), read the REPORT.md files,
  score the top configs on the holdout (unset `OPENPREDICO_LAB`), decide.
