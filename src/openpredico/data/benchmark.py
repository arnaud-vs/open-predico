"""The published benchmark (`open-predico/benchmark`) as model inputs, for backtests and live.

`load` takes each group from its latest version folder, then its live archive; `features` turns
the groups of a target into one history frame; `tso_forecast` reads the TSO's own forecast.
"""

import pandas as pd
from huggingface_hub import HfApi
from huggingface_hub.errors import HfHubHTTPError, RemoteEntryNotFoundError

from openpredico.config import load_targets
from openpredico.data.groups import ARCHIVE, build, load_groups
from openpredico.data.groups import repo as group_repo
from openpredico.data.hf import ORG, PRIVATE, download

TARGET_COLUMNS = {name: t["column"] for name, t in load_targets().items()}
CATEGORICAL = ["qh_of_day", "weekday"]
MAX_NAN = 0.9  # columns missing more than this share of the history are dropped


def load(groups: set[str] | None = None, live_tail: bool = True) -> dict[str, pd.DataFrame]:
    """`groups` (default all) from the latest version folder (`v1/`, `v2/`, ...) holding each.

    Versions only add groups (v2: the 50Hertz ones); unpublished groups (`mfrr_bids`) are absent.
    Licensed groups (WeatherNext) come from the private dataset if this login can read it.
    `live_tail`: after a group's benchmark span, its live feature archive (`groups.ARCHIVE`, what
    live runs fetched: exact vintages) up to yesterday; calendar groups are computed, Elia and
    ENTSO-E groups that aren't live inputs (the TSO forecasts) fetched from the source.
    """
    groups, latest = groups or load_groups().keys(), {}
    for repo in ("benchmark", PRIVATE):
        try:
            files = HfApi().list_repo_files(f"{ORG}/{repo}", repo_type="dataset")
        except HfHubHTTPError:  # private: maintainer only
            print(f"{repo}: not readable, its groups left out")
            continue
        for f in files:
            version, _, name = f.partition("/")
            group = name.removesuffix(".parquet")
            if version[:1] == "v" and version[1:].isdigit() and group in groups:
                if int(version[1:]) >= int(latest.get(group, (repo, "v0"))[1][1:]):
                    latest[group] = repo, version
    frames = {g: download(repo, f"{v}/{g}.parquet") for g, (repo, v) in latest.items()}
    return extend(frames) if live_tail else frames


def extend(frames: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """Each group followed by its live archive after the benchmark span (see `load`)."""
    out, columns = {}, load_groups()
    for g, df in frames.items():
        if all(c["source"].startswith("calendar:") for c in columns[g].values()):
            continue
        try:
            tail = download(group_repo(g), ARCHIVE.format(g))
        except (HfHubHTTPError, RemoteEntryNotFoundError):  # not a live input: no archive
            tail = df.iloc[:0]
            kinds = {c["source"].split(":")[0] for c in columns[g].values()}
            if kinds <= {"elia", "entsoe"}:  # fast public APIs (not ESIOS: it blocks bursts)
                start = df.index.max() + pd.Timedelta("15min")
                tail = build(g, start, pd.Timestamp.now(tz="UTC").floor("D"))
        out[g] = pd.concat([df, tail[tail.index > df.index.max()]])
    end = max(df.index.max() for df in out.values()) + pd.Timedelta("15min")
    for g in frames.keys() - out.keys():  # calendar: computed, no API
        df = frames[g]
        out[g] = pd.concat([df, build(g, df.index.max() + pd.Timedelta("15min"), end)])
    return out


def features(
    frames: dict[str, pd.DataFrame],
    target: str,
    drop: str = "",
    derive: dict | None = None,
    groups_used: list[str] | None = None,
) -> tuple[pd.DataFrame, list[str]]:
    """History frame (target first, then past columns, then future ones) and the future columns.

    `groups_used`: these groups instead of the target's (targets.toml `groups`).
    `drop`: comma-separated columns to leave out, or "all" for the target alone.
    `derive`: {new column: "<op>:<col>,<col>,..."}, op `mean` or `std` across the columns per
    quarter-hour (NaN skipped; std needs two). Future if all its columns are.
    """
    groups = load_groups()
    t = load_targets()[target]
    y = t["column"]
    df = pd.concat([frames[g] for g in groups_used or t["groups"] if g in frames], axis=1)
    if drop == "all":
        return df[[y]].astype(float), []
    df = df.drop(columns=[c for c in drop.split(",") if c])
    nan = df.isna().mean()
    drop = [c for c in nan.index[nan > MAX_NAN] if c not in TARGET_COLUMNS.values()]
    if drop:
        print(f"dropped (>{MAX_NAN:.0%} missing): {drop}")
    df = df.drop(columns=drop)
    # groups.toml `fill` (ESIOS omits zero mFRR quarter-hours): the data keeps NaN, models see
    # the fill. A target fills only if declared (mFRR energy: Predico scores missing as 0).
    fills = {c: d["fill"] for g in groups.values() for c, d in g.items() if "fill" in d}
    df = df.fillna({c: v for c, v in fills.items() if c in df})
    future = [c for g in groups.values() for c, d in g.items() if d["availability"] == "future"]
    for name, spec in (derive or {}).items():
        op, cols = spec.split(":")
        cols = [c for c in cols.split(",") if c in df]
        if op not in ("mean", "std"):
            raise ValueError(f"derive {name}: unknown op {op}")
        df[name] = getattr(df[cols], op)(axis=1)  # NaN skipped; std of one value is NaN
        if all(c in future for c in cols):
            future.append(name)
    future = [c for c in future if c in df]
    past = [c for c in df if c not in future and c != y]
    return df[[y, *past, *future]].astype(float), future


def tso_forecast(t: dict, frames: dict[str, pd.DataFrame], key: str = "tso") -> pd.DataFrame:
    """The TSO's forecast of target `t` as q10/q50/q90, from the columns its `key` table names
    (`tso`, or `tso_dn` for D+N; `a+b` sums columns; a point forecast without q10/q90 repeats
    q50 there)."""
    cols = {c for v in t[key].values() for c in v.split("+")}
    df = pd.concat([f[[c for c in f if c in cols]] for f in frames.values()], axis=1)
    q = {k: df[v.split("+")].sum(axis=1, min_count=len(v.split("+"))) for k, v in t[key].items()}
    return pd.DataFrame({k: q.get(k, q["q50"]) for k in ("q10", "q50", "q90")})
