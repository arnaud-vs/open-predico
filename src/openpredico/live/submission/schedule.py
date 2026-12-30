"""When to forecast: Predico sessions and the 15-min scheduler tick (modal_app.py `tick`).

python -m openpredico.live.submission.schedule   # one tick: submit what `missing` lists
"""

import sys

import pandas as pd
from huggingface_hub import HfApi

from openpredico.config import live_targets
from openpredico.data import hf
from openpredico.live.predico import Predico
from openpredico.wind_pair.consumer import needs_retry as pair_needs_retry


def d1_session(t: dict, now: pd.Timestamp) -> bool:
    """Whether target `t`'s D+1 session is open now: the hour before its gate, local time."""
    local = now.tz_convert(t["timezone"])
    gate = pd.Timestamp(f"{local:%Y-%m-%d} {t['gate']}").tz_localize(t["timezone"])
    return gate - pd.Timedelta("1h") <= local < gate


def dn_session(t: dict, now: pd.Timestamp) -> bool:
    """Whether Predico's nightly D+N session (23:00-00:00 local, gate at midnight; asks for the
    days G+2..G+10 of the gate's day G) is open now, for targets with a `dn_config`."""
    return "dn_config" in t and now.tz_convert(t["timezone"]).hour == 23


def in_session(now: pd.Timestamp) -> list[str]:
    """Targets to forecast now: those in their D+1 session, and `intraday` ones always (Predico
    opens one of their challenges every hour, gate at the next full hour)."""
    return [n for n, t in live_targets().items() if t.get("intraday") or d1_session(t, now)]


def not_ready(client: Predico, now: pd.Timestamp) -> list[str]:
    """Our targets with an open challenge that our forecasts don't fully cover yet."""
    cov = {c["challenge_id"]: c for c in client.coverage()["data"]["coverage"]}
    out = []
    for t in live_targets().values():
        for c in client.open_challenges(t["predico_resource"]):
            if not cov.get(c["id"], {}).get("ready"):
                out.append(c["resource_name"])
    return out


def not_run(now: pd.Timestamp, files: list[str]) -> list[str]:
    """Targets in session without a live run archived (`files`: live-private paths) today, or
    this hour for `intraday` targets.

    Predico's coverage can't tell: yesterday's climatology D+2 already covers today's challenge.
    """
    targets, out = live_targets(), []
    for n in in_session(now):
        stamp = f"{now:%Y-%m-%dT%H}" if targets[n].get("intraday") else f"{now:%Y-%m-%d}T"
        runs = (f"forecasts/{n}/{stamp}", f"intraday/forecasts/{n}/{stamp}")
        if not any(f.startswith(runs) for f in files):
            out.append(n)
    return out


def missing(client: Predico, now: pd.Timestamp) -> list[str]:
    """Targets in session to (re)submit: not covered on Predico, or without a run (`not_run`).

    Only targets in session: a challenge open hours before its gate is never forecast early.
    """
    by_resource = {t["predico_resource"]: n for n, t in live_targets().items()}
    files = HfApi().list_repo_files(f"{hf.ORG}/live-private", repo_type="dataset")
    uncovered = {by_resource[r] for r in not_ready(client, now)} & set(in_session(now))
    pending = uncovered | set(not_run(now, files))
    if pair_needs_retry(now, files):
        pending.add("germany_wind_50hertz_ca")
    return sorted(pending)


def check_and_retry() -> None:
    """One scheduler tick (modal_app.py, every 15 min): submit the targets that `missing` lists,
    so a session's first tick submits and later ones retry what failed."""
    now = pd.Timestamp.now(tz="UTC")
    if not in_session(now):
        print("no session of ours open")  # the cheap path: no Predico login, no HF call
        return
    todo = missing(Predico(), now)
    print(f"missing: {todo}")
    if not todo:
        return  # every target in session has its run and is covered
    from openpredico.live.submission.submit import (
        main,  # here: submit imports d1_session from this module
    )

    main(dry_run=False, only=todo)
    if todo := missing(Predico(), pd.Timestamp.now(tz="UTC")):
        sys.exit(f"still missing after resubmit: {todo}")


if __name__ == "__main__":
    check_and_retry()
