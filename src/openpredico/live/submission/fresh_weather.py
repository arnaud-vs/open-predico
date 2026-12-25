"""Fresh weather for intraday targets (`fresh_weather = true` in targets.toml): keep the run
archive up to date (`update`) and overwrite the D-1 Open-Meteo columns with the freshest run
(`apply`; rule in data/weather/runs.py). 2026-12-21 study, Chronos-3, 238 days: mean daily RMSE
302 vs 332 MW for the D-1 runs; AROME and a fresh WN3 as well: 283. WeatherNext 3 stays on its
D-1 run: each BigQuery query costs.
ponytail: the OneDrive seed used its own province coordinates (unknown), so its values differ
a few % from live fetches at openmeteo.POINTS; the context turns all-live after ~90 days.
"""

import pandas as pd
import requests
from huggingface_hub.errors import RemoteEntryNotFoundError

from openpredico.data import hf
from openpredico.data.weather import openmeteo
from openpredico.data.weather.runs import ARCHIVE, AREAS, VARS, latency, overlay, sources

CATCH_UP = pd.Timedelta(days=7)  # oldest run `update` still fetches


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


def apply(frames: dict[str, pd.DataFrame], now: pd.Timestamp, save: bool) -> None:
    """Overwrite the Open-Meteo columns of `frames` (D-1 groups of AREAS) with `freshest`, in
    place; `save` writes the extended run archives (one commit)."""
    runs, changed = {}, {}
    for g, df in frames.items():
        for area in sorted(sources(df.columns).keys() & set(AREAS) - runs.keys()):
            runs[area], added = update(area, now)
            if added:
                changed[ARCHIVE.format(area)] = runs[area]
        frames[g] = overlay(df, runs, now)
    if save and changed:
        hf.upload_many(changed, hf.PRIVATE, f"Weather runs through {now:%Y-%m-%d %H:%M}Z")
