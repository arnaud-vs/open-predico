"""Feature archive on Hugging Face: every non-calendar group at `<repo>/archive/<group>.parquet`,
extended each live run (`archived`), read back as the model's history (`build_frames`).
"""

import time

import pandas as pd
import requests
from huggingface_hub.errors import RemoteEntryNotFoundError

from openpredico.data import hf, openmeteo
from openpredico.data.groups import build, load_groups, repo
from openpredico.evaluation.experiment import load_benchmark
from openpredico.live.forecast import CONTEXT_DAYS

ARCHIVE = "archive/{}.parquet"  # per non-calendar group, in its dataset (`groups.repo`)

# Days refetched before an archive's frontier each run, per source; refetched values win.
# ESIOS overwrites some forecasts after publication (PLAN: Benchmark), later revisions unchecked;
# ENTSO-E revises A75 over 35 days (PLAN: 50Hertz); Elia's daily ods209 replaces the
# near-real-time ods210 a day later; an Open-Meteo or WeatherNext run never changes. The window
# costs one request per series whatever its length (ESIOS chunks a month, ENTSO-E a year, Elia
# one export).
REVISE = {"openmeteo": 0, "weathernext": 0, "esios": 7, "elia": 7, "entsoe": 35}
STEP = pd.Timedelta("15min")


def build_frames(
    now: pd.Timestamp,
    groups: list[str],
    tz: str,
    first: pd.Timestamp | None = None,
    save: bool = False,
) -> dict[str, pd.DataFrame]:
    """`groups` from CONTEXT_DAYS before `first` (default now) through the end of now's D+1.

    Every group but calendar ones (computed) comes from its archive (`archived`); `save` writes
    the extended archives.
    """
    local = now.tz_convert(tz)
    since = (first if first is not None else now).tz_convert(tz)
    start = (since - pd.Timedelta(days=CONTEXT_DAYS + 1)).normalize().tz_convert("UTC")
    end = (local.normalize() + pd.DateOffset(days=2)).tz_convert("UTC")
    out, groups_toml = {}, load_groups()
    for g in groups:
        t0_ = time.time()
        if all(c["source"].startswith("calendar:") for c in groups_toml[g].values()):
            out[g] = build(g, *(t.tz_localize(None).isoformat() for t in (start, end)), tz, True)
        else:
            out[g] = archived(g, start, end, tz, save)
        print(f"built {g} in {time.time() - t0_:.0f} s")  # timing only, no values
    return out


def archived(g: str, start: pd.Timestamp, end: pd.Timestamp, tz: str, save: bool) -> pd.DataFrame:
    """Group `g` on [start, end) from its archive on HF (`<repo>/archive/<g>.parquet`; licensed
    groups in the private `hf.PRIVATE`, never `benchmark`: `groups.repo`),
    extended each run: only the days from its `frontier` on, minus its sources' REVISE window,
    are fetched, and fetched values win. Old days are kept (the growing backtest set). Seeded
    from the backtest backfill (`load_benchmark`) if there is no archive yet. `save` writes the
    archive back only when its frontier reached a later day: about one commit a day per group,
    even for hourly runs."""
    columns, where = load_groups()[g], repo(g)
    try:
        old = hf.download(where, ARCHIVE.format(g))
    except RemoteEntryNotFoundError:  # no archive yet: seed from the backfill, else fetch it all
        # Only a missing file: any other error (HF down) raises, so a reseed never overwrites
        # the archive. Not LocalEntryNotFoundError either: that one means HF was unreachable.
        old = load_benchmark({g}).get(g, pd.DataFrame())
    old = old[[c for c in columns if c in old]]  # columns dropped from groups.toml stay out
    was = frontier(old, columns, tz)
    revise = pd.Timedelta(days=max(REVISE[c["source"].split(":")[0]] for c in columns.values()))
    since = start if was is None or old.index.min() > start else max(start, was - revise)
    new = pd.DataFrame()
    if since < end:
        new = build(g, *(t.tz_localize(None).isoformat() for t in (since, end)), tz, lenient=True)
    merged = new if old.empty else old if new.empty else new.combine_first(old).sort_index()
    merged = merged[[c for c in columns if c in merged]]
    reached = frontier(merged, columns, tz)
    if save and reached is not None and (was is None or reached > was):
        msg = f"Archive {g}: through {reached:%Y-%m-%d}"
        hf.upload(merged, where, ARCHIVE.format(g), msg)
    grid = pd.date_range(start, end, freq="15min", inclusive="left", name="time")
    out = merged.reindex(grid)
    sources = {c: d["source"] for c, d in columns.items()}
    if all(s.startswith("openmeteo:") for s in sources.values()) and out.iloc[-1].isna().all():
        out = out.fillna(older_run(sources, out.index, tz))  # never saved to the archive
    return out


def older_run(sources: dict[str, str], grid: pd.DatetimeIndex, tz: str) -> pd.DataFrame:
    """Night runs, before the D-1 run of D+1 lands: D+1 from the run a day older, where it
    reaches (IFS/AIFS do; ICON-D2's 48 h and KNMI's 60 h don't cover all of D+1).
    ponytail: older vintage than the backtest saw; live only, never archived."""
    day = grid[-1].tz_convert(tz).normalize()
    out, runs = pd.DataFrame(index=grid), {}
    for c, s in sources.items():
        area, variable = s.removeprefix("openmeteo:").split(".")
        if area not in runs:
            run = openmeteo.run_time(day, area) - pd.Timedelta(days=1)
            try:
                runs[area] = openmeteo.fetch_run(run, area).reindex(grid, method="ffill", limit=3)
            except requests.HTTPError:
                runs[area] = pd.DataFrame(index=grid)
        out[c] = runs[area].get(variable)
    return out


def frontier(df: pd.DataFrame, columns: dict, tz: str) -> pd.Timestamp | None:
    """Start (UTC) of the first local day `df` doesn't fully hold; None if it holds nothing.

    The earlier of its last row with any past value and its last row with any future value, so
    sparse columns (mFRR direct activations) don't hold it back. Columns with a `fill` are left
    out: the fill runs past the published data.
    """
    ends = []
    for availability in ("past", "future"):
        cols = [c for c, d in columns.items() if d["availability"] == availability]
        if cols := [c for c in cols if c in df and "fill" not in columns[c]]:
            ends.append(df[cols].dropna(how="all").index.max())
    if not ends or any(pd.isna(e) for e in ends):
        return None
    return (min(ends) + STEP).tz_convert(tz).normalize().tz_convert("UTC")
