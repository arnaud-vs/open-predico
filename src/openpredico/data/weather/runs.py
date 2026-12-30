"""Weather run archive and which run a forecast may read at a given moment.

Every archived run (15-min, capacity-weighted mean per area) sits at `weather-
private/archive/runs/<area>.parquet`, index (run, time): the Open-Meteo areas kept up to date by
live (live/submission/fresh_weather.py), WN3 `be_wn3` and AROME `be_arome` seeded from the
OneDrive backfill (2026-12-25) and kept up to date by live since 2026-12-27. `freshest`: at each
step t of the context, the latest run out an hour before t; from `now` on, the latest run out
now; a run counts as out `latency` (usual landing time + MARGIN) after its init. `overlay`
applies it to a feature frame, the same way live and in the intraday backtest
(evaluation/experiment.py `intraday_run`).

D+N (`LONG`, openmeteo.DN_AREAS): the 00 and 12 UTC runs of IFS, AIFS, GFS and GEM, read to
DN_DAYS days, backfilled with `python -m openpredico.data.weather.runs <area> <start> <end>`.
They are freshened the same way but never fall back to the D-1 run, which would look ahead
beyond D+1.
"""

import argparse
import time

import pandas as pd
import requests

from openpredico.data.groups import load_groups
from openpredico.data.weather import openmeteo, weathernext

AREAS = ["be", "be_aifs", "be_d2", "be_knmi", "be_arome", "be_wn3"]  # freshened, live and backtest
LONG = openmeteo.DN_AREAS  # freshened in the D+N backtest, no D-1 fallback
LONG_CYCLE = pd.Timedelta(hours=12)  # 00 and 12 UTC runs
DN_DAYS = 15  # forecast_days of a long run: its 12 UTC run of D-2 still reaches D+11
HOURLY_CALLS = 4500  # backfill pace, under the free tier's 5000 calls/h (and 10k a day)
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
        if area in AREAS or area in LONG:
            new = freshest(r, df.index, now, latency(area))
        else:
            new = pd.DataFrame(index=df.index, columns=r.columns, dtype="float32")
        if tz and area not in LONG:
            new = new.combine_first(d1(r, area, df.index, now, tz))
        new = new[list(cols.values())].set_axis(list(cols), axis=1)
        df[list(cols)] = new if tz else new.combine_first(df[list(cols)])
        if not tz:  # live: share of steps freshened, no values
            print(f"fresh weather {area}: {new.notna().all(axis=1).mean():.0%} of steps")
    return df


def backfill(area: str, start: str, end: str, every: str = "12h") -> pd.DataFrame:
    """The LONG area's archive with its runs every `every` (00/12 UTC; "24h": 00 UTC only, enough
    for a context) in [start, end] added (missing runs skipped, reported), uploaded to
    `hf.PRIVATE` ARCHIVE. Paced under the free tier's 5000 calls/h (HOURLY_CALLS)."""
    from huggingface_hub.errors import RemoteEntryNotFoundError

    from openpredico.data import hf

    try:
        old = hf.download(hf.PRIVATE, ARCHIVE.format(area))
    except RemoteEntryNotFoundError:
        old = pd.DataFrame()
    have = set(old.index.get_level_values("run")) if not old.empty else set()
    todo = [r for r in pd.date_range(start, end, freq=every, tz="UTC") if r not in have]
    new, missing = [], []
    for i, run in enumerate(todo):
        try:
            df = openmeteo.fetch_run(run, area, DN_DAYS, minutely=True)[VARS]
        except requests.HTTPError as e:
            if e.response is None or e.response.status_code != 400:
                raise
            missing.append(run)
            continue
        df.index = pd.MultiIndex.from_product([[run], df.index], names=["run", "time"])
        new.append(df.astype("float32"))
        # Open-Meteo weighs a call by locations x days/14 (7 variables count once)
        weight = len(openmeteo.POINTS[area]) * max(1, DN_DAYS / 14)
        time.sleep(weight * 3600 / HOURLY_CALLS)  # ~8.5 s a run for 11 points
        if i % 50 == 49:
            print(f"{area}: {i + 1}/{len(todo)} runs")
    print(
        f"{area}: {len(new)} runs added, {len(missing)} not archived"
        + (
            f" (first {missing[0]:%Y-%m-%d %H}Z, last {missing[-1]:%Y-%m-%d %H}Z)"
            if missing
            else ""
        )
    )
    if not new:
        return old
    runs = pd.concat([old, *new]).sort_index()
    hf.upload(runs, hf.PRIVATE, ARCHIVE.format(area), f"D+N runs {area} {start}..{end}")
    return runs


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Backfill a D+N (LONG) area's run archive")
    p.add_argument("area", choices=LONG)
    p.add_argument("start")
    p.add_argument("end")
    p.add_argument("--every", default="12h", help='"24h": 00 UTC runs only')
    a = p.parse_args()
    backfill(a.area, a.start, a.end, a.every)
