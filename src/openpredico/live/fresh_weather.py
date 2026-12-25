"""Fresh weather for intraday targets: every Open-Meteo run archived, the freshest one used.

The D-1 groups (weather_be, ...) hold one run per target day. Intraday targets
(`fresh_weather = true` in targets.toml) overwrite those columns with `freshest`: at each time
step t of the context, the latest run out an hour before t; from `now` on, the latest run out
now. A run counts as out LATENCY + MARGIN after its init. Where no run covers a step, the D-1
value stays. Same rule as config `fresh_live` of analysis/be_intraday_backtest.py (2026-12-21:
Chronos-3 mean daily RMSE 302 vs 332 MW for the D-1 runs, 238 days; AROME and a fresh WN3
as well: 283).

Every run (15-min, capacity-weighted mean, Open-Meteo `minutely_15`) is archived per area at
`weather-private/archive/runs/<area>.parquet`, index (run, time). Seeded from the shared
OneDrive run archive (`seed`), extended live by `update`: the runs out since the last archived
one, at most CATCH_UP back. WeatherNext 3 stays on its D-1 run: each BigQuery query costs.
ponytail: the OneDrive seed used its own province coordinates (unknown), so its values differ
a few % from live fetches at openmeteo.POINTS; the context turns all-live after ~90 days.
"""

import pandas as pd
import requests
from huggingface_hub.errors import RemoteEntryNotFoundError

from openpredico.data import hf, openmeteo
from openpredico.data.groups import load_groups

AREAS = ["be", "be_aifs", "be_d2", "be_knmi"]  # openmeteo areas freshened
MARGIN = pd.Timedelta("30min")  # safety margin after a run's usual landing time
CONTEXT_LAG = pd.Timedelta("1h")  # a context step t reads the latest run out at t - 1 h
CATCH_UP = pd.Timedelta(days=7)  # oldest run `update` still fetches
ARCHIVE = "archive/runs/{}.parquet"
VARS = ["shortwave_radiation", "direct_radiation", "diffuse_radiation", "cloud_cover"]
VARS += ["temperature_2m"]
# OneDrive run archive folder (`historical_db/V2/openmeteo_runs`) -> area
SEED = {
    "ecmwf_ifs": "be",
    "ecmwf_aifs025_single": "be_aifs",
    "icon_d2": "be_d2",
    "knmi_harmonie_arome_netherlands": "be_knmi",
}


def latency(area: str) -> pd.Timedelta:
    return openmeteo.LATENCY[openmeteo.AREA_MODEL.get(area, openmeteo.MODEL)] + MARGIN


def update(area: str, now: pd.Timestamp) -> tuple[pd.DataFrame, bool]:
    """(the area's run archive with every run out by `now` added, whether any was added)."""
    try:
        runs = hf.download(hf.PRIVATE, ARCHIVE.format(area))
    except RemoteEntryNotFoundError:
        runs = pd.DataFrame()
    cycle = pd.Timedelta(hours=openmeteo.CYCLE[openmeteo.AREA_MODEL.get(area, openmeteo.MODEL)])
    latest = (now - latency(area)).floor(cycle)
    first = latest - CATCH_UP
    if not runs.empty:
        first = max(first, runs.index.get_level_values("run").max() + cycle)
    new = []
    for run in pd.date_range(first.ceil(cycle), latest, freq=cycle):
        try:
            df = openmeteo.fetch_run(run, area, minutely=True)[VARS]
        except requests.HTTPError as e:
            if e.response is None or e.response.status_code != 400:
                raise
            print(f"fresh weather {area}: run {run:%Y-%m-%d %H}Z not archived yet")  # no values
            continue
        df.index = pd.MultiIndex.from_product([[run], df.index], names=["run", "time"])
        new.append(df.astype("float32"))
    if not new:
        return runs, False
    return pd.concat([runs, *new]).sort_index(), True


def freshest(
    runs: pd.DataFrame, times: pd.DatetimeIndex, now: pd.Timestamp, out_after: pd.Timedelta
) -> pd.DataFrame:
    """`runs`' columns on `times`: per step, the latest run out CONTEXT_LAG before it (from
    `now` on: the latest run out now), a run counting as out `out_after` its init; NaN where
    that run doesn't reach the step or no run is out. Shared with the backtest
    (analysis/be_intraday_backtest.py)."""
    if runs.empty:
        return pd.DataFrame(index=times, columns=runs.columns, dtype="float32")
    inits = runs.index.get_level_values("run").unique().sort_values()
    out_at = inits + out_after
    pos = out_at.searchsorted(times - CONTEXT_LAG, side="right") - 1
    pos[times >= now] = out_at.searchsorted(now, side="right") - 1
    run_of = inits[pos.clip(0)].where(pos >= 0)  # NaT: no run out yet
    idx = pd.MultiIndex.from_arrays([run_of, times])
    return pd.DataFrame(runs.reindex(idx).to_numpy(), index=times, columns=runs.columns)


def apply(frames: dict[str, pd.DataFrame], now: pd.Timestamp, save: bool) -> None:
    """Overwrite the Open-Meteo columns of `frames` (D-1 groups of AREAS) with `freshest`, in
    place; `save` writes the extended run archives (one commit)."""
    groups, changed = load_groups(), {}
    for g, df in frames.items():
        sources = {c: d["source"] for c, d in groups[g].items()}
        areas = {s.removeprefix("openmeteo:").split(".")[0] for s in sources.values()}
        if not all(s.startswith("openmeteo:") for s in sources.values()) or areas - set(AREAS):
            continue
        (area,) = areas
        runs, added = update(area, now)
        if added:
            changed[ARCHIVE.format(area)] = runs
        fresh = freshest(runs, df.index, now, latency(area))
        cols = {c: s.split(".")[1] for c, s in sources.items() if c in df}
        frames[g] = fresh[list(cols.values())].set_axis(list(cols), axis=1).combine_first(df)
        print(f"fresh weather {g}: {fresh.notna().all(axis=1).mean():.0%} of steps")  # no values
    if save and changed:
        hf.upload_many(changed, hf.PRIVATE, f"Weather runs through {now:%Y-%m-%d %H:%M}Z")


def seed(folder: str) -> None:
    """Upload the run archives from the backtest inputs (analysis/be_intraday_backtest.py prep:
    the OneDrive runs, capacity-weighted), one file per area. Maintainer only."""
    from pathlib import Path

    files = {}
    for name, area in SEED.items():
        df = pd.read_parquet(Path(folder) / f"{name}.parquet")[VARS]
        files[ARCHIVE.format(area)] = df.rename_axis(["run", "time"]).astype("float32")
        print(area, len(df), df.index.get_level_values(0).min(), df.index.get_level_values(0).max())
    hf.upload_many(files, hf.PRIVATE, "Seed weather run archives from the OneDrive backfill")


if __name__ == "__main__":  # python -m openpredico.live.fresh_weather seed <inputs folder>
    import sys

    seed(sys.argv[2])
