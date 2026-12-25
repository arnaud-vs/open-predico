"""Rolling-origin backtests: forecast from what was known at each origin.

`backtest` is the loop; `dayahead` (D+1, one origin a day) and `intraday` (Predico's hourly
challenges) only choose the origins and the scored window. A D+N product is one more wrapper.
"""

from collections.abc import Callable, Sequence

import pandas as pd

from openpredico.data.groups import load_groups

# Default publication lag of past data (ESIOS balancing data shows up ~1-1.5 h late); a past
# column's `lag` in groups.toml overrides it (Elia's measured PV: 30 min).
PUBLICATION_LAG = pd.Timedelta(hours=2)
STEP = pd.Timedelta("15min")
LAGS = {
    c: pd.Timedelta(d.get("lag", PUBLICATION_LAG))
    for columns in load_groups().values()
    for c, d in columns.items()
    if d["availability"] == "past"
}


def cut_past(history: pd.Series | pd.DataFrame, cutoff: pd.Timestamp):
    """What of `history` was published before `cutoff`: each past column up to its own lag.

    Rows stop at the shortest lag; a slower column is NaN after its own. Other columns (future
    ones, dropped from `past` by the caller) follow the rows.
    """
    names = [history.name] if isinstance(history, pd.Series) else list(history.columns)
    lag = {c: LAGS[c] for c in names if c in LAGS}
    first = min(lag.values(), default=PUBLICATION_LAG)
    past = history[history.index < cutoff - first]
    if slower := [c for c, v in lag.items() if v > first]:
        past = past.copy()
        for c in slower:
            past.loc[past.index >= cutoff - lag[c], c] = float("nan")
    return past


def backtest(
    predict: Callable[..., pd.DataFrame],
    history: pd.Series | pd.DataFrame,
    origins: pd.DatetimeIndex,
    window: Callable[[pd.Timestamp], tuple[pd.Timestamp, pd.Timestamp]],
    tz: str,
    future_cols: Sequence[str] = (),
    weather: Callable[[pd.DataFrame, pd.Timestamp], pd.DataFrame] | None = None,
) -> pd.DataFrame:
    """Forecasts from each origin (UTC) for its scored `window(origin)` = [start, end), with an
    `origin` column. The model sees `past` cut at the origin (`cut_past`) and the `future_cols`
    through the end of the window's last local day; `weather(future, origin)` may swap in the
    weather runs out at the origin (data/weather/runs.py `overlay`). `predict(past, [future,]
    days)` gets the local days the window touches (Series `history`: no `future`).
    """
    cols = list(future_cols)
    out = []
    for o in origins:
        start, end = window(o)
        local = {start.tz_convert(tz).normalize(), (end - STEP).tz_convert(tz).normalize()}
        days = pd.DatetimeIndex(sorted(local))
        past = cut_past(history, o)
        if isinstance(history, pd.Series):
            fc = predict(past, days)
        else:
            stop = (days[-1] + pd.DateOffset(days=1)).tz_convert("UTC")  # calendar day: DST
            future = history.loc[history.index < stop, cols]
            if weather:
                future = weather(future, o)
            fc = predict(past.drop(columns=cols), future, days)
        out.append(fc[(fc.index >= start) & (fc.index < end)].assign(origin=o))
    return pd.concat(out)


def dayahead(
    predict: Callable[..., pd.DataFrame],
    history: pd.Series | pd.DataFrame,
    days: pd.DatetimeIndex,
    origin: str = "14:00",
    future_cols: Sequence[str] = (),
) -> pd.DataFrame:
    """D+1 forecasts for `days` (local midnights), each from `origin` (local) on D-1."""
    tz = str(days.tz)
    d1 = [(d - pd.DateOffset(days=1)).date() for d in days]  # calendar day: safe across DST
    origins = pd.DatetimeIndex([pd.Timestamp(f"{d} {origin}", tz=tz) for d in d1]).tz_convert("UTC")
    starts = dict(zip(origins, days, strict=True))

    def window(o):
        return starts[o].tz_convert("UTC"), (starts[o] + pd.DateOffset(days=1)).tz_convert("UTC")

    return backtest(predict, history, origins, window, tz, future_cols).drop(columns="origin")


def intraday(
    predict: Callable[..., pd.DataFrame],
    history: pd.DataFrame,
    origins: pd.DatetimeIndex,
    tz: str,
    future_cols: Sequence[str] = (),
    weather: Callable[[pd.DataFrame, pd.Timestamp], pd.DataFrame] | None = None,
) -> pd.DataFrame:
    """Predico's hourly challenges: from each origin, the 24 h from the next full hour (its
    gate). A time appears once per origin covering it."""

    def window(o):
        return o.ceil("h"), o.ceil("h") + pd.Timedelta(hours=24)

    return backtest(predict, history, origins, window, tz, future_cols, weather)


def clip(fc: pd.DataFrame, target: dict) -> pd.DataFrame:
    """Generation targets: q10/q50/q90 clipped to [0, capacity] (keeps them sorted).

    Market targets (may be negative) are returned unchanged.
    """
    if target["kind"] != "generation":
        return fc
    q = ["q10", "q50", "q90"]
    return fc.assign(**{c: fc[c].clip(0, target["capacity"]) for c in q})
