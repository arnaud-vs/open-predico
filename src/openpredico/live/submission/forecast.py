"""Live forecast of one target: the D+1 model (the target's groups as covariates, 90-day context;
intraday targets from now) plus slot-climatology D+2..D+11, cut exactly as in the backtest. In the
nightly D+N session (schedule.dn_session) D+2..D+11 come from `dn_forecast` instead.

`members` in targets.toml picks the live models (MEMBERS, default t0); their quantiles are
averaged. Belgium runs Chronos-3.
"""

from collections.abc import Callable

import numpy as np
import pandas as pd

from openpredico.config import CONTEXT_DAYS, LIVE_CONFIG, live_targets
from openpredico.data.benchmark import CATEGORICAL, features
from openpredico.data.groups import load_groups
from openpredico.data.weather import runs as weather_runs
from openpredico.evaluation.backtest import clip, cut_past
from openpredico.models.baselines import slot_climatology
from openpredico.models.ensemble import mean
from openpredico.models.tsfm import chronos, t0

MODEL = "theforecastingcompany/t0-gamma"  # best Apache-2.0 model in the backtest

FALLBACK = "slot_climatology_28d"  # backtest config name

MEMBERS = {  # Apache-2.0 all; Chronos-3 runs through the Chronos-2 adapter (same API)
    "t0": (t0, MODEL),
    "chronos2": (chronos, "amazon/chronos-2"),
    "chronos3": (chronos, "amazon/chronos-3"),
}

# Predico's nightly D+N session (23:00-00:00 Brussels, from 2027-01-01) closing on day G asks for
# G+2..G+10, ~265 h from the session; uploads reach 360 h. 11 days from the next day covers it.
HORIZON_DAYS = 11
MAX_AHEAD = pd.Timedelta(hours=360)  # Predico's continuous-forecast limit (docs, 2026-12)


def forecast(
    target: str,
    frames: dict[str, pd.DataFrame],
    predict: Callable,
    now: pd.Timestamp,
    dn_runs: dict[str, pd.DataFrame] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(forecast D+1..D+11 within MAX_AHEAD, exact model inputs). Same cut as the backtest.

    `intraday` targets (hourly challenges) are forecast from now: the D+1 model covers the rest of
    today and D+1, climatology the days after. `dn_runs` (the long-run archives, D+N session):
    D+2..D+11 from `dn_forecast` instead, climatology if it can't run.
    """
    t = live_targets()[target]
    tz = t["timezone"]
    # ponytail: the >90%-missing column drop is decided on the live window, not the backtest's
    history, future_cols = features(frames, target)
    days = pd.date_range(
        now.tz_convert(tz).normalize() + pd.Timedelta(days=1), periods=HORIZON_DAYS, tz=tz
    )
    stop = (days[0] + pd.DateOffset(days=1)).tz_convert("UTC")
    past = cut_past(history, now)
    future = history.loc[history.index < stop, future_cols]
    # Known-future columns are needed on D+1, and for intraday runs also on the rest of today. A
    # model still missing steps (before its D-1 run lands, `archived` fills D+1 from the run a
    # day older where that run reaches) is left out: models never get NaN known-future inputs.
    intraday = t.get("intraday", False)
    lo, hi = (now if intraday else days[0]), stop
    needed = (future.index >= lo) & (future.index < hi)
    late = [c for c in future_cols if future.loc[needed, c].isna().any()]
    if late:  # left out rather than filled: TSFMs take any covariate set
        print(f"{target}: left out, known-future columns with gaps: {late}")  # names
        future_cols = [c for c in future_cols if c not in late]
        future, past = future[future_cols], past.drop(columns=late)
    past = past.drop(columns=future_cols)
    if intraday:
        d1 = predict(past, future, days[:1], start=now)
        d1 = d1[d1.index > now]
    else:
        d1 = predict(past, future, days[:1])
    dn = dn_forecast(t, past.iloc[:, [0]], dn_runs, days[1:], predict, now) if dn_runs else None
    if dn is None:
        rest = slot_climatology(past.iloc[:, 0], days[1:], tz=tz).assign(model=FALLBACK)
    else:
        rest, dn_inputs = dn
        future = pd.concat([future, dn_inputs], axis=1)
    fc = clip(pd.concat([d1.assign(model=t.get("live_config", LIVE_CONFIG)), rest]), t)
    return fc[fc.index <= now + MAX_AHEAD], pd.concat([past, future], axis=1)


def dn_forecast(
    t: dict, y: pd.DataFrame, runs: dict[str, pd.DataFrame], days, predict, now: pd.Timestamp
) -> tuple[pd.DataFrame, pd.DataFrame] | None:
    """(`days` (D+2..D+11) from `predict` on the target's `dn_groups`, those inputs), or None
    (climatology). Weather as the dn backtest (evaluation/experiment.py `dn_run`): the long runs'
    `freshest` over the context, the run out now ahead, never the D-1 run. A column no run
    reaches ahead is left out; partial ones keep their NaN (GEM ends at 10 days), which
    Chronos masks. ponytail: NaN would need dropping for a member that can't take it (t0)."""
    try:
        cols = [c for g in t["dn_groups"] for c in load_groups()[g]]
        stop = (days[-1] + pd.DateOffset(days=1)).tz_convert("UTC")
        idx = pd.date_range(y.index[0], stop, freq="15min", inclusive="left")
        empty = pd.DataFrame(np.nan, index=idx, columns=cols, dtype="float32")
        weather = weather_runs.overlay(empty, runs, now, t["timezone"])
        ahead = weather[weather.index >= days[0].tz_convert("UTC")]
        if dead := [c for c in cols if ahead[c].isna().all()]:
            print(f"D+N: left out, no run reaches ahead: {dead}")  # names only
            weather = weather.drop(columns=dead)
        if weather.empty or weather.columns.empty:
            print("D+N: no long run: climatology")
            return None
        fc = predict(y, weather, days)
        fc = fc[fc.index >= days[0].tz_convert("UTC")]
        return fc.assign(model=t["dn_config"]), weather
    except Exception as e:  # noqa: BLE001  never cost the submission: climatology instead
        print(f"D+N: {type(e).__name__}: climatology")
        return None


def predictor(members: list[str], loaded: dict) -> Callable:
    """`predict` of the members' ensemble (models/ensemble.py `mean`). Models load once into
    `loaded`, on first use."""
    for m in members:
        if m not in loaded:
            module, repo = MEMBERS[m]
            loaded[m] = module.make_predict(module.load(repo), CONTEXT_DAYS, CATEGORICAL)
    fs = [loaded[m] for m in members]
    return lambda *a, **kw: mean([f(*a, **kw) for f in fs])


def validate(fc: pd.DataFrame, now: pd.Timestamp) -> None:
    assert fc.notna().all().all(), "NaN in forecast"
    assert (fc.q10 <= fc.q50).all() and (fc.q50 <= fc.q90).all(), "quantiles cross"
    assert fc.index.min() > now and fc.index.max() - now <= MAX_AHEAD, "outside horizon"
    assert (fc.index.to_series().diff().dropna() == pd.Timedelta("15min")).all(), "grid has gaps"
