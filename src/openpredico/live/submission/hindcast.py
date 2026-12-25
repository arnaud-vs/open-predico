"""Rerun the live model for past target days we never submitted (saved to HF, never to Predico).

python -m openpredico.live.submission.hindcast FIRST LAST --target a,b   # local target days
"""

import sys

import pandas as pd

from openpredico.config import live_targets
from openpredico.data import hf
from openpredico.live.archive.features import build_frames
from openpredico.live.submission.forecast import forecast, predictor, validate


def hindcast(first: str, last: str, only: list[str]) -> None:
    """Rerun the live model for past target days [first, last] we never submitted.

    Each run is cut exactly as a live run 45 min before that day's gate (`forecast`), from one
    data build for the whole span. Saved to `live-private` with env "hindcast", so the dashboard
    shows it as a model forecast without a submission. Never sent to Predico.
    ponytail: ESIOS values revised after the original run time leak in, as in the backtest.
    """
    loaded = {}
    built = {}  # (groups, tz) -> frames: the Spain targets share one build
    for name in only:
        t = live_targets()[name]
        predict = predictor(t.get("members", ["t0"]), loaded)
        tz = t["timezone"]
        days = pd.date_range(first, last, tz=tz)
        nows = [
            (pd.Timestamp(f"{d - pd.Timedelta(days=1):%Y-%m-%d} {t['gate']}", tz=tz))
            - pd.Timedelta("45min")
            for d in days
        ]
        key = (tuple(t["groups"]), tz)
        if key not in built:
            built[key] = build_frames(nows[-1].tz_convert("UTC"), *key, first=nows[0])
        for now in nows:
            now = now.tz_convert("UTC")
            fc, inputs = forecast(name, built[key], predict, now)
            validate(fc, now)
            run = f"{name}/{now:%Y-%m-%dT%H%MZ}"
            files = {f"forecasts/{run}.parquet": fc.assign(env="hindcast")}
            files[f"inputs/{run}.parquet"] = inputs
            hf.upload_many(files, "live-private", f"Hindcast {run}")
            print(f"{run}: hindcast saved")  # no values


if __name__ == "__main__":
    hindcast(*sys.argv[1:3], sys.argv[sys.argv.index("--target") + 1].split(","))
