"""Backtest one config: a model (or the TSO, or a baseline) on the published features.

A config is a label for one run; its settings are the options below. Every column of the
target's `groups` (targets.toml) is used: `availability` in groups.toml splits known-future from
past columns, the target is the first column, the other columns past covariates. Predictions
(with the truth as `obs`) go to `<out>/<product>/<config>/<target>.parquet`, ready for
`evaluation.results`. Name configs `<model>_<cov|uni>[_<variant>]_ctx<days>[_intraday<N>h]`.

--model     HF repo of a TSFM (org mapped in ADAPTERS), `tso` (the TSO's published forecast,
            targets.toml `tso`) or `slot_climatology`
--product   dayahead (D+1, origin `--origin` local, default targets.toml `origin`) or intraday
            (a challenge every `--every`, on targets.toml `intraday_test_period`)
--drop      comma-separated columns to leave out (ablation), `all` for the target alone
--targets   comma-separated targets (default all)

    python -m openpredico.evaluation.experiment <config> --model <repo|tso|slot_climatology> \
        --context 90 [--product dayahead|intraday] [--origin HH:MM] [--every 3h] [--drop ...] \
        [--targets ...] [--device cpu] [--out predictions]
"""

import argparse
import importlib
import time
from pathlib import Path

import pandas as pd

from openpredico.config import load_targets
from openpredico.data.benchmark import CATEGORICAL, features, load, tso_forecast
from openpredico.data.hf import PRIVATE, download
from openpredico.data.weather import runs as weather_runs
from openpredico.evaluation.backtest import clip, dayahead, intraday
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


PRODUCTS = ("dayahead", "intraday")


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
        if missing := set(t["groups"]) - frames.keys():
            print(f"{target}: skipped, groups not on HF: {sorted(missing)}")
            continue
        history, future = features(frames, target, drop)
        tz = t["timezone"]
        if model == "tso":  # the TSO's own forecast as published (targets.toml `tso`), not a model
            if "tso" not in t:
                continue
            tso = tso_forecast(t, frames)

            def predict(past, future, days, tso=tso, tz=tz):
                return tso[tso.index.tz_convert(tz).normalize().isin(days)]

        elif model == "slot_climatology":

            def predict(past, future, days, tz=tz):
                return slot_climatology(past.iloc[:, 0], days, context_days, tz)
        else:
            predict = adapter.make_predict(weights, context_days, CATEGORICAL)
        start = time.time()
        if product == "intraday":
            if "intraday_test_period" not in t:
                continue
            days = pd.date_range(*t["intraday_test_period"], tz=tz)
            preds = intraday_run(predict, history, future, days, every, context_days, tz)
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


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("config")
    p.add_argument("--model", required=True)
    p.add_argument("--context", type=int, required=True, help="context days")
    p.add_argument("--product", choices=PRODUCTS, default="dayahead")
    p.add_argument("--origin", default="", help="dayahead: HH:MM local")
    p.add_argument("--every", default="3h", help="intraday: gate spacing")
    p.add_argument("--drop", default="")
    p.add_argument("--targets", default="")
    p.add_argument("--device", default="cpu")
    p.add_argument("--out", type=Path, default=Path("predictions"))
    a = p.parse_args()
    run(a.config, a.model, a.context, a.out, a.product, a.origin, a.every, a.drop, a.targets,
        a.device)  # fmt: skip


if __name__ == "__main__":
    main()
