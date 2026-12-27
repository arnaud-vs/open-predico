"""Weather run archive and which run a forecast may read at a given moment.

Every archived run (15-min, capacity-weighted mean per area) sits at `weather-
private/archive/runs/<area>.parquet`, index (run, time): the Open-Meteo areas kept up to date by
live (live/submission/fresh_weather.py), WN3 `be_wn3` and AROME `be_arome` seeded from the
OneDrive backfill (2026-12-25) and kept up to date by live since 2026-12-27. `freshest`: at each
step t of the context, the latest run out an hour before t; from `now` on, the latest run out
now; a run counts as out `latency` (usual landing time + MARGIN) after its init. `overlay`
applies it to a feature frame, the same way live and in the intraday backtest
(evaluation/experiment.py `intraday_run`).
"""

import pandas as pd

from openpredico.data.groups import load_groups
from openpredico.data.weather import openmeteo, weathernext

AREAS = ["be", "be_aifs", "be_d2", "be_knmi", "be_arome", "be_wn3"]  # freshened, live and backtest
MARGIN = pd.Timedelta("30min")  # safety margin after a run's usual landing time
CONTEXT_LAG = pd.Timedelta("1h")  # a context step t reads the latest run out at t - 1 h
ARCHIVE = "archive/runs/{}.parquet"
VARS = ["shortwave_radiation", "direct_radiation", "diffuse_radiation", "cloud_cover"]
VARS += ["temperature_2m"]


def latency(area: str) -> pd.Timedelta:
    """How long after its init a run of `area` counts as out (usual landing time + MARGIN)."""
    if area in weathernext.AREAS:
        return weathernext.LATENCY + MARGIN
    return openmeteo.LATENCY[openmeteo.AREA_MODEL.get(area, openmeteo.MODEL)] + MARGIN


def freshest(
    runs: pd.DataFrame, times: pd.DatetimeIndex, now: pd.Timestamp, out_after: pd.Timedelta
) -> pd.DataFrame:
    """`runs`' columns on `times`: per step, the latest run out CONTEXT_LAG before it (from
    `now` on: the latest run out now), a run counting as out `out_after` its init; NaN where
    that run doesn't reach the step or no run is out. Shared with the backtest via `overlay`."""
    if runs.empty:
        return pd.DataFrame(index=times, columns=runs.columns, dtype="float32")
    inits = runs.index.get_level_values("run").unique().sort_values()
    out_at = inits + out_after
    pos = out_at.searchsorted(times - CONTEXT_LAG, side="right") - 1
    pos[times >= now] = out_at.searchsorted(now, side="right") - 1
    run_of = inits[pos.clip(0)].where(pos >= 0)  # NaT: no run out yet
    idx = pd.MultiIndex.from_arrays([run_of, times])
    return pd.DataFrame(runs.reindex(idx).to_numpy(), index=times, columns=runs.columns)


def sources(columns) -> dict[str, dict[str, str]]:
    """Area -> {column: variable} for the `columns` read from a weather run (groups.toml)."""
    out: dict[str, dict[str, str]] = {}
    for group in load_groups().values():
        for c, d in group.items():
            kind, _, rest = d["source"].partition(":")
            if c in columns and kind in ("openmeteo", "weathernext"):
                area, variable = rest.split(".")
                out.setdefault(area, {})[c] = variable
    return out


def d1(runs: pd.DataFrame, area: str, times: pd.DatetimeIndex, now, tz: str) -> pd.DataFrame:
    """`runs`' columns on `times` from the run each local day reads (the D-1 groups' run), a
    day older where that one isn't out at `now` (live: archive.older_run)."""
    mod = weathernext if area in weathernext.AREAS else openmeteo
    days = times.tz_convert(tz).normalize()
    run = pd.DatetimeIndex(days.map({d: mod.run_time(d, area) for d in days.unique()}))
    run = run.where(run + latency(area) <= now, run - pd.Timedelta(days=1))
    idx = pd.MultiIndex.from_arrays([run, times])
    return pd.DataFrame(runs.reindex(idx).to_numpy(), index=times, columns=runs.columns)


def overlay(df: pd.DataFrame, runs: dict[str, pd.DataFrame], now, tz: str = "") -> pd.DataFrame:
    """`df` with its columns of the archived areas in `runs` replaced: AREAS by `freshest`, the
    others not. Where that leaves a gap: live (no `tz`), `df`'s own D-1 values; backtest
    (`tz`), the D-1 run from the archive (`d1`), since the benchmark's may not be out at `now`."""
    df = df.copy()
    for area, cols in sources(df.columns).items():
        if area not in runs:
            continue
        r = runs[area]
        if area in AREAS:
            new = freshest(r, df.index, now, latency(area))
        else:
            new = pd.DataFrame(index=df.index, columns=r.columns, dtype="float32")
        if tz:
            new = new.combine_first(d1(r, area, df.index, now, tz))
        new = new[list(cols.values())].set_axis(list(cols), axis=1)
        df[list(cols)] = new if tz else new.combine_first(df[list(cols)])
        if not tz:  # live: share of steps freshened, no values
            print(f"fresh weather {area}: {new.notna().all(axis=1).mean():.0%} of steps")
    return df
