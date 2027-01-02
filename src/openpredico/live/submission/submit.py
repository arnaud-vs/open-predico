"""Live run: forecast every target (live/submission/forecast.py) -> Predico -> HF live-private.

Usage: python -m openpredico.live.submission.submit [--dry-run] [--target a,b]
       --dry-run skips HF and Predico; --target limits the run to these targets.
       The scheduler tick is schedule.py, reruns of past days hindcast.py (same folder).
Needs the t0 and chronos extras: `uv sync --extra t0 --extra chronos`.
"""

import argparse
import sys

import pandas as pd

from openpredico.config import live_targets
from openpredico.data import hf
from openpredico.data.weather import openmeteo
from openpredico.live.archive.features import build_frames
from openpredico.live.predico import Predico
from openpredico.live.submission import fresh_weather
from openpredico.live.submission.forecast import forecast, predictor, validate
from openpredico.live.submission.schedule import d1_session, dn_session
from openpredico.wind_pair.consumer import ready as ready_wind_pair


def main(dry_run: bool, only: list[str] | None = None, dn: bool = False) -> None:
    """Submit every target, or only the targets named in `only`; `dn` takes the D+N path
    outside its session (dry runs)."""
    print(f"openmeteo: {'commercial plan' if openmeteo.API_KEY else 'free tier'}")  # never the key
    now = pd.Timestamp.now(tz="UTC")
    targets = {n: t for n, t in live_targets().items() if not only or n in only}
    if unknown := set(only or ()) - targets.keys():
        sys.exit(f"unknown targets: {sorted(unknown)}")
    client = None if dry_run else Predico()  # log in first: fail fast on bad credentials
    loaded = {}  # models load lazily: a ready wind pair does not need incumbent D+1 inference
    built = {}  # (groups, tz) -> frames: the Spain targets share one build
    for name, target in targets.items():
        candidate = ready_wind_pair(name, now)
        if candidate is not None:
            fc, inputs = candidate
        else:
            predict = predictor(target.get("members", ["t0"]), loaded)
            key = (tuple(target["groups"]), target["timezone"])
            if key not in built:
                built[key] = build_frames(now, *key, save=not dry_run)
                if target.get("fresh_weather"):  # latest runs, not the D-1 ones
                    fresh_weather.apply(built[key], now, save=not dry_run)
            dn_runs = None
            # a failure here must not cost the D+N submission
            if dn_session(target, now) or (dn and "dn_config" in target):
                try:
                    dn_runs = fresh_weather.update_long(now, save=not dry_run)
                except Exception as e:  # noqa: BLE001
                    print(f"{name}: D+N weather failed ({type(e).__name__}): climatology")
            fc, inputs = forecast(name, built[key], predict, now, dn_runs)
        validate(fc, now)
        models = fc.model.value_counts().to_dict() if "model" in fc else {}
        print(f"{name}: {len(fc)} steps {fc.index.min()} .. {fc.index.max()} {models}")  # no values
        if dry_run:
            continue
        # Predico first: an HF outage (429 on 2026-11-08) must not block the submission.
        client.submit_continuous(client.resource_id(target["predico_resource"]), fc)
        print(f"{name}: submitted")
        env = "playground" if "playground" in client.api else "production"
        run = f"{name}/{now:%Y-%m-%dT%H%MZ}"
        # intraday runs outside the D+1 session under intraday/: publish reads forecasts/ only
        where = "intraday/" if target.get("intraday") and not d1_session(target, now) else ""
        files = {f"{where}forecasts/{run}.parquet": fc.assign(env=env)}
        files[f"{where}inputs/{run}.parquet"] = inputs
        hf.upload_many(files, "live-private", f"Run {run}")  # one commit
    if client:
        print("coverage:", client.coverage())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--target", help="comma-separated targets")
    p.add_argument("--dn", action="store_true", help="D+N path outside its session")
    a = p.parse_args()
    main(dry_run=a.dry_run, only=a.target.split(",") if a.target else None, dn=a.dn)
