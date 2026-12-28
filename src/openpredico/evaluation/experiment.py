"""Backtest the experiments of configs/experiments.toml: a model (or the TSO, or a baseline)
on the published features.

One table = one experiment; a list on `model`, `context`, `product`, `origin` or `every`, or a
table of labelled values on `drop`/`members`/`derive`/`groups`, runs every combination
(`expand`), each a config named by the `name` template. Every column of the target's `groups`
(targets.toml; an experiment's `groups` replaces the list) is used minus `drop`, plus `derive`
(`benchmark.features`). Products: `dayahead` (D+1), `intraday`, `dn` (D+2..D+11 from one origin
a day, weather from the long-run archive as out at the origin). `availability` in groups.toml splits
known-future from past columns, the target is the first column, the other columns past
covariates. Predictions (with the truth as `obs`) go to
`<out>/<product>/<config>/<target>.parquet` with the resolved settings in `config.toml`
(`evaluation.results` puts it next to the scores as `<config>.toml`). `members` makes an
ensemble of saved configs instead (`evaluation.ensemble`).

    python -m openpredico.evaluation.experiment <experiment> [<experiment> ...] [--only <config>] \
        [--list] [--device cpu] [--out predictions]
"""

import argparse
import importlib
import itertools
import json
import time
import tomllib
from pathlib import Path

import pandas as pd

from openpredico.config import CONFIGS, load_targets
from openpredico.data.benchmark import CATEGORICAL, features, load, tso_forecast
from openpredico.data.groups import load_groups
from openpredico.data.hf import PRIVATE, download
from openpredico.data.weather import runs as weather_runs
from openpredico.evaluation.backtest import clip, dayahead, dn, intraday
from openpredico.models.baselines import slot_climatology

# Hugging Face org of the weights -> adapter module in models/tsfm/.
ADAPTERS = {
    "mistralai": "timestral",
    "amazon": "chronos",
    "google": "timesfm",
    "theforecastingcompany": "t0",
    "ContinuousIntelligence": "ciproto",
    "h2oai": "timeh2o",
}
# Short model names (experiments.toml, config names) -> HF repo; a full repo also works.
MODELS = {
    "t0gamma": "theforecastingcompany/t0-gamma",
    "chronos2": "amazon/chronos-2",
    "chronos3": "amazon/chronos-3",
    "timesfm3": "google/timesfm-3.0-pytorch",
    "timestral5m": "mistralai/Timestral-5M",
    "timeh2o": "h2oai/timeh2o-v1",
    "ciproto": "ContinuousIntelligence/ci-proto",
}
EXPERIMENTS = CONFIGS / "experiments.toml"
KEYS = {"name", "model", "members", "context", "product", "origin", "every", "drop", "derive"}
KEYS |= {"targets", "groups", "period"}
SWEEP = {"model", "context", "product", "origin", "every"}  # a list runs each value
LABELLED = {"drop", "members", "derive", "groups"}  # a table {label: value} runs each
INTRADAY_LEAD = pd.Timedelta("45min")


def intraday_run(predict, history, future, days, every, context_days, tz) -> pd.DataFrame:
    """Intraday backtest on local `days`: gates every `every` (UTC-aligned), each origin
    INTRADAY_LEAD before its gate (live ticks at :15), weather from the run archive as live
    (weather_runs.overlay), only over the context window, where the model looks."""
    lo = (days[0] - pd.Timedelta(days=1)).tz_convert("UTC").floor(every)
    hi = (days[-1] + pd.DateOffset(days=1)).tz_convert("UTC")
    origins = pd.date_range(lo, hi, freq=every, inclusive="left") - INTRADAY_LEAD
    runs = {
        a: download(PRIVATE, weather_runs.ARCHIVE.format(a)) for a in weather_runs.sources(future)
    }
    window = pd.Timedelta(days=context_days + 1)

    def weather(f: pd.DataFrame, o: pd.Timestamp) -> pd.DataFrame:
        tail = f.index >= o - window
        return pd.concat([f[~tail], weather_runs.overlay(f[tail], runs, o, tz)])

    preds = intraday(predict, history, origins, tz, future, weather)
    return preds[preds.index.tz_convert(tz).normalize().isin(days)]


def dn_run(predict, history, future, sessions, origin, context_days, tz) -> pd.DataFrame:
    """D+N backtest from each session day's origin: the weather columns from their run archive,
    the run out at the origin for D+2..D+11 and the freshest run over the context, as
    `intraday_run`; the long areas (weather_runs.LONG) never read the D-1 run."""
    runs = {
        a: download(PRIVATE, weather_runs.ARCHIVE.format(a)) for a in weather_runs.sources(future)
    }
    window = pd.Timedelta(days=context_days + 1)

    def weather(f: pd.DataFrame, o: pd.Timestamp) -> pd.DataFrame:
        tail = f.index >= o - window
        return pd.concat([f[~tail], weather_runs.overlay(f[tail], runs, o, tz)])

    return dn(predict, history, sessions, origin, future, weather)


PRODUCTS = ("dayahead", "intraday", "dn")


def long_group(group: str, tz: str) -> pd.DataFrame | None:
    """A D+N weather group (its area in weather_runs.LONG) from the run archive, each day its
    D-1 run like the benchmark groups (the dn backtest overlays the run out at the origin)."""
    src = weather_runs.sources(load_groups()[group])
    if len(src) != 1 or (area := next(iter(src))) not in weather_runs.LONG:
        return None
    runs = download(PRIVATE, weather_runs.ARCHIVE.format(area))
    times = runs.index.get_level_values("time").unique().sort_values()
    df = weather_runs.d1(runs, area, times, pd.Timestamp("2100-01-01", tz="UTC"), tz)
    cols = src[area]
    return df[list(cols.values())].set_axis(list(cols), axis=1).dropna(how="all")


def run(
    config: str,
    model: str,
    context_days: int,
    out: Path,
    product: str = "dayahead",
    origin: str = "",
    every: str = "3h",
    drop: str = "",
    targets: str = "",
    device: str = "cpu",
    derive: dict | None = None,
    groups: list[str] | None = None,
    period: list[str] | None = None,
) -> None:
    if product not in PRODUCTS:
        raise ValueError(f"product must be one of {PRODUCTS}")
    frames = load()
    if model not in ("slot_climatology", "tso"):
        module = ADAPTERS[model.split("/")[0]]
        adapter = importlib.import_module(f"openpredico.models.tsfm.{module}")
        weights = adapter.load(model, device)
    for target, t in load_targets().items():
        if targets and target not in targets.split(","):
            continue
        for g in set(groups or []) - frames.keys():
            if long := long_group(g, t["timezone"]):
                frames[g] = long
        if missing := set(groups or t["groups"]) - frames.keys():
            print(f"{target}: skipped, groups not on HF: {sorted(missing)}")
            continue
        history, future = features(frames, target, drop, derive, groups)
        tz = t["timezone"]
        if model == "tso":  # the TSO's own forecast as published (targets.toml `tso`), not a model
            key = "tso_dn" if product == "dn" else "tso"
            if key not in t:
                continue
            tso = tso_forecast(t, frames, key)

            def predict(past, future, days, tso=tso, tz=tz):
                day = tso.index.tz_convert(tz).normalize()
                return tso[(day >= days.min()) & (day <= days.max())]

        elif model == "slot_climatology":

            def predict(past, future, days, tz=tz):
                return slot_climatology(past.iloc[:, 0], days, context_days, tz=tz)
        else:
            predict = adapter.make_predict(weights, context_days, CATEGORICAL)
        start = time.time()
        if product == "intraday":
            if "intraday_test_period" not in t:
                continue
            days = pd.date_range(*t["intraday_test_period"], tz=tz)
            preds = intraday_run(predict, history, future, days, every, context_days, tz)
        elif product == "dn":  # `period`: session days (default: the target's test period)
            days = pd.date_range(*(period or t["test_period"]), tz=tz)
            preds = dn_run(predict, history, future, days, origin or t["origin"], context_days, tz)
        else:
            days = pd.date_range(*t["test_period"], tz=tz)
            preds = dayahead(predict, history, days, origin or t["origin"], future)
        preds = clip(preds, t)
        print(
            f"{target}: {len(future)} future, {history.shape[1] - 1 - len(future)} past "
            f"columns, {len(days)} days in {time.time() - start:.0f} s"
        )
        preds["obs"] = history[t["column"]]  # raw truth, NaN kept
        preds.index.name = "time"
        where = out / product / config
        where.mkdir(parents=True, exist_ok=True)
        preds.to_parquet(where / f"{target}.parquet")


def expand(experiment: str, path=EXPERIMENTS) -> list[dict]:
    """The configs of one experiments.toml table: every combination of its sweeps, named."""
    e = tomllib.loads(path.read_text())[experiment]
    if bad := e.keys() - KEYS:
        raise ValueError(f"{experiment}: unknown keys {sorted(bad)}")
    if ("model" in e) == ("members" in e):
        raise ValueError(f"{experiment}: give either model or members")
    axes = {k: v for k, v in e.items() if k in SWEEP and isinstance(v, list)}
    axes |= {k: list(v.items()) for k, v in e.items() if k in LABELLED and isinstance(v, dict)}
    out = []
    for combo in itertools.product(*axes.values()):
        c = {"product": "dayahead", "drop": [], "targets": []} | e
        c |= dict(zip(axes, combo, strict=True))
        labels = {k: c[k][0] if k in LABELLED and isinstance(c[k], tuple) else c[k] for k in c}
        c = {k: c[k][1] if isinstance(c[k], tuple) else c[k] for k in c}
        c["name"] = e["name"].format(**labels)
        out.append(c)
    return out


def launch(c: dict, out: Path, device: str = "cpu") -> None:
    """Run one expanded config, then write its resolved settings next to its predictions."""
    if "members" in c:
        from openpredico.evaluation.ensemble import build

        build(c["name"], c["members"], c["product"], out, out)
    else:
        run(c["name"], MODELS.get(c["model"], c["model"]), c["context"], out, c["product"],
            c.get("origin", ""), c.get("every", "3h"), ",".join(c["drop"]),
            ",".join(c["targets"]), device, c.get("derive"), c.get("groups"),
            c.get("period"))  # fmt: skip
    where = out / c["product"] / c["name"]
    where.mkdir(parents=True, exist_ok=True)
    (where / "config.toml").write_text(as_toml(c))


def as_toml(c: dict) -> str:
    """Flat TOML of str/int/list values (JSON strings and lists are valid TOML) and one level of
    tables (`derive`)."""

    def value(v):
        if isinstance(v, dict):  # inline table
            return "{ " + ", ".join(f"{k} = {json.dumps(x)}" for k, x in v.items()) + " }"
        return json.dumps(v)

    return "".join(f"{k} = {value(v)}\n" for k, v in c.items())


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("experiments", nargs="+", help="tables of configs/experiments.toml")
    p.add_argument("--only", default="", help="comma-separated config names")
    p.add_argument("--list", action="store_true", help="print the configs, run nothing")
    p.add_argument("--device", default="cpu")
    p.add_argument("--out", type=Path, default=Path("predictions"))
    a = p.parse_args()
    configs = [c for e in a.experiments for c in expand(e)]
    configs = [c for c in configs if not a.only or c["name"] in a.only.split(",")]
    for c in configs:
        print(c["name"], {k: v for k, v in c.items() if k != "name"})
        if not a.list:
            launch(c, a.out, a.device)


if __name__ == "__main__":
    main()
