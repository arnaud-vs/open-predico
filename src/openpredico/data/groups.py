"""Build feature groups (configs/groups.toml) on the 15-min UTC grid.

Benchmark build: python -m openpredico.data.groups --start 2024-12-10 --end 2026-11-01 --version v1
    [--groups target_50hertz,calendar_de]
Groups with a `weathernext:` column (licensed data) go to the private dataset `hf.PRIVATE`.
"""

import argparse
import functools
import tomllib
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
from dateutil.easter import easter

from openpredico.config import CONFIGS, load_targets
from openpredico.data import hf
from openpredico.data.tso import elia, entsoe, entsoe_bids, esios
from openpredico.data.weather import openmeteo, weathernext

TZ = "Europe/Madrid"  # ESIOS local time; calendar default (Spain's targets)
COLUMN_KEYS = {"source", "geo", "fill", "availability", "lag"}
AVAILABILITY = {"future", "past"}
PREFIXES = {"esios", "calendar", "entsoe_bids", "entsoe", "openmeteo", "elia", "weathernext"}
PRIVATE_PREFIXES = {"weathernext"}  # licence: never in the public benchmark
# ponytail: bid ladder built locally by `entsoe_bids ladder` (File Library login needed), not
# fetched here. Put it at this path before building the `mfrr_bids` group.
BIDS_LADDER = CONFIGS.parent / "data" / "bids_ladder.parquet"


@functools.cache  # parsed once; callers must not mutate the result
def load_groups(path: Path = CONFIGS / "groups.toml") -> dict[str, dict]:
    """Return {group: {column: definition}}, raising ValueError on any invalid entry."""
    groups = tomllib.loads(path.read_text())
    seen_columns, seen_sources = set(), set()
    for group, columns in groups.items():
        for name, c in columns.items():
            where = f"{group}.{name}"
            if c.keys() - COLUMN_KEYS or not {"source", "availability"} <= c.keys():
                raise ValueError(f"{where}: keys must be source, availability, [geo/fill/lag]")
            pd.Timedelta(c.get("lag", "0min"))  # raises on an invalid lag
            if c["availability"] not in AVAILABILITY:
                raise ValueError(f"{where}: availability must be one of {sorted(AVAILABILITY)}")
            if c["source"].split(":")[0] not in PREFIXES:
                raise ValueError(f"{where}: source prefix must be one of {sorted(PREFIXES)}")
            if c["source"].startswith("entsoe:") and "geo" not in c:
                raise ValueError(f"{where}: entsoe sources need geo (area EIC code)")
            if name in seen_columns:
                raise ValueError(f"{where}: duplicate column name")
            source = (c["source"], c.get("geo"))
            if source in seen_sources:
                raise ValueError(f"{where}: duplicate source {source}")
            seen_columns.add(name)
            seen_sources.add(source)
    return groups


ARCHIVE = "archive/{}.parquet"  # live feature archive per non-calendar group, in `repo(group)`


def repo(group: str) -> str:
    """HF dataset holding `group`: `hf.PRIVATE` if a column is licensed (PRIVATE_PREFIXES)."""
    private = (c["source"].split(":")[0] in PRIVATE_PREFIXES for c in load_groups()[group].values())
    return hf.PRIVATE if any(private) else "benchmark"


def build(
    group: str, start: str, end: str, tz: str = TZ, lenient: bool = False, raw: dict | None = None
) -> pd.DataFrame:
    """One group's columns on the 15-min UTC grid [start, end), as published (`fill`: features).

    `tz`: the target's time zone, for `calendar:` columns. `lenient` (live runs): a column whose
    source fails is left out instead of failing the build; TSFMs take any covariate set. `raw`:
    fetches to share with other groups built over the same span.
    """
    start, end = (pd.to_datetime(t, utc=True) for t in (start, end))  # naive = UTC
    grid = pd.date_range(start, end, freq="15min", inclusive="left", name="time")
    columns = load_groups()[group]
    raw = {} if raw is None else raw  # one fetch per ESIOS id, Open-Meteo run, ...; failures too
    df = pd.DataFrame(index=grid)
    for name, c in columns.items():
        try:
            df[name] = _column(c, raw, grid, start, end, tz)
        except Exception as e:
            if not lenient:
                raise
            print(f"{group}.{name}: left out, source failed ({type(e).__name__})")  # no URL
    return df


def _column(c: dict, raw: dict, grid: pd.DatetimeIndex, start, end, tz: str) -> pd.Series:
    prefix, key = c["source"].split(":")
    if prefix == "calendar":
        return CALENDAR[key](grid, tz)
    if prefix == "entsoe_bids":
        return entsoe_bids.to_series(key, BIDS_LADDER).reindex(grid)
    if prefix in ("entsoe", "elia"):
        return fetch_source(c, start, end, raw)  # already on the grid
    if prefix == "openmeteo":
        area, variable = key.split(".")
        # one request per day for every area and variable of the same run
        run = openmeteo.RUN_SHIFT.get(area), openmeteo.AREA_MODEL.get(area)
        areas = [
            a
            for a in openmeteo.POINTS
            if (openmeteo.RUN_SHIFT.get(a), openmeteo.AREA_MODEL.get(a)) == run
            and (a == area or a not in openmeteo.DN_AREAS)  # D+N areas: their own request
        ]
        return _once(raw, f"{prefix}{run}{areas}", lambda: openmeteo.fetch(start, end, areas))[
            area
        ][variable]
    if prefix == "weathernext":  # every area at once: one query per run
        area, variable = key.split(".")
        return _once(raw, prefix, lambda: weathernext.fetch(start, end))[area][variable]
    values = _once(raw, key, lambda: esios.fetch_values(int(key), start, end))
    return to_grid(esios.to_series(values, int(key), c.get("geo"), start, end), grid)


def _once(raw: dict, key: str, fetch):
    """`fetch()` once per key; a failure is remembered so other columns don't refetch it."""
    if key not in raw:
        try:
            raw[key] = fetch()
        except Exception as e:
            raw[key] = e
    if isinstance(raw[key], Exception):
        raise raw[key]
    return raw[key]


def fetch_source(c: dict, start: str, end: str, cache: dict | None = None) -> pd.Series:
    """One `esios:`, `entsoe:` or `elia:` column (its groups.toml definition, `column(name)`) over
    UTC [start, end), native resolution. `cache`: requests already made in this build (`entsoe:`
    and `elia:` only)."""
    prefix, key = c["source"].split(":")
    if prefix == "esios":
        return esios.fetch(int(key), start, end, c.get("geo"))
    if prefix == "entsoe":
        return entsoe.fetch(key, start, end, cache, area=c["geo"])
    if prefix == "elia":
        return elia.fetch(key, start, end, cache)
    raise ValueError(f"no fetcher for source {c['source']!r}")


def column(name: str) -> dict:
    """A column's groups.toml definition, whatever its group."""
    return next(g[name] for g in load_groups().values() if name in g)


def to_grid(s: pd.Series, grid: pd.DatetimeIndex) -> pd.Series:
    """Put a native-resolution series on the 15-min grid, repeating hourly values per quarter.

    Points before the local day of the first non-:00 timestamp are hourly (ESIOS series only
    switch from hourly to 15-min, at local midnight); a repeat never overwrites a real value.
    """
    # ponytail: in a sparse 15-min series, :00 points on days before its first non-:00 point
    # are spread over their hour. Declare a switch date per column if that ever matters.
    quarter = s.index[s.index.minute != 0]
    hourly = s[s.index < quarter.min().tz_convert(TZ).normalize()] if len(quarter) else s
    shifted = [hourly.set_axis(hourly.index + pd.Timedelta(minutes=m)) for m in (15, 30, 45)]
    out = pd.concat([s, *shifted])
    return out[~out.index.duplicated()].reindex(grid)


def qh_of_day(grid: pd.DatetimeIndex, tz: str = TZ) -> pd.Index:
    local = grid.tz_convert(tz)
    return local.hour * 4 + local.minute // 15


def weekday(grid: pd.DatetimeIndex, tz: str = TZ) -> pd.Index:
    return grid.tz_convert(tz).day_of_week  # Monday = 0


def _holidays(local: pd.DatetimeIndex, fixed: list, easter_offsets: list) -> pd.Index:
    days = set()
    for y in range(local.year.min(), local.year.max() + 1):
        days |= {date(y, m, d) for m, d in fixed}
        days |= {easter(y) + timedelta(days=k) for k in easter_offsets}
    return pd.Index(local.date).isin(days).astype(int)


def holiday_es(grid: pd.DatetimeIndex, tz: str = TZ) -> pd.Index:
    """1 on Spanish national holidays (local date), else 0."""
    # ponytail: national holidays only; regional ones (and moved Sunday holidays) left out.
    fixed = [(1, 1), (1, 6), (5, 1), (8, 15), (10, 12), (11, 1), (12, 6), (12, 8), (12, 25)]
    return _holidays(grid.tz_convert(tz), fixed, [-2])  # Good Friday


def holiday_de(grid: pd.DatetimeIndex, tz: str = "Europe/Berlin") -> pd.Index:
    """1 on German national holidays (local date), else 0."""
    # ponytail: national only. Reformation Day (31 Oct) is a holiday in most of the 50Hertz
    # area but not in Berlin; add regional days if they ever matter for wind.
    fixed = [(1, 1), (5, 1), (10, 3), (12, 25), (12, 26)]
    return _holidays(grid.tz_convert(tz), fixed, [-2, 1, 39, 50])  # Good Fri ... Whit Monday


def dst_switch_day(grid: pd.DatetimeIndex, tz: str = TZ) -> pd.Index:
    """1 on local days that are 23 h or 25 h long, else 0."""
    day = grid.tz_convert(tz).normalize()
    next_day = (day + pd.Timedelta(hours=26)).normalize()
    return ((next_day - day) != pd.Timedelta(days=1)).astype(int)


CALENDAR = {f.__name__: f for f in (qh_of_day, weekday, holiday_es, holiday_de, dst_switch_day)}


def main() -> None:
    p = argparse.ArgumentParser(description="Build every group and upload it to HF.")
    p.add_argument("--start", required=True)
    p.add_argument("--end", required=True)
    p.add_argument("--version", required=True)
    p.add_argument("--groups", help="comma-separated; default: every group")
    args = p.parse_args()
    groups, targets, raw = load_groups(), load_targets().values(), {}
    for group in args.groups.split(",") if args.groups else groups:
        name = repo(group)
        private = name == hf.PRIVATE
        hf.HfApi().create_repo(
            f"{hf.ORG}/{name}", repo_type="dataset", private=private, exist_ok=True
        )
        # calendar columns in the time zone of the (first) target using the group
        tz = next((t["timezone"] for t in targets if group in t["groups"]), TZ)
        df = build(group, args.start, args.end, tz, raw=raw)
        print(group, df.shape, df.isna().mean().round(3).to_dict(), flush=True)
        hf.upload(
            df,
            name,
            f"{args.version}/{group}.parquet",
            f"{args.version}: {group} {args.start} to {args.end}",
        )


if __name__ == "__main__":
    main()
