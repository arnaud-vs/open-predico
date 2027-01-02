"""The lab's hidden holdout: with OPENPREDICO_LAB=1 (set by lab/launch.sh), nothing scores or
backtests a time from 2026-11-01 00:00 (Madrid/Brussels) on. The maintainer scores it at the end.

ponytail: a guard against accidents, not a lock; the truth is public (live dataset, ESIOS), so
lab/README.md forbids reading it as well.
"""

import os

import pandas as pd

START = pd.Timestamp("2026-10-31 23:00", tz="UTC")  # 2026-11-01 00:00 Madrid/Brussels (CET)


def active() -> bool:
    return os.environ.get("OPENPREDICO_LAB") == "1"


def check(times, what: str) -> None:
    """Raise if the lab is on and any of `times` (tz-aware) falls in the holdout."""
    if not active() or len(times) == 0:
        return
    last = pd.DatetimeIndex(times).max()
    if last >= START:
        raise PermissionError(
            f"holdout: {what} reaches {last:%Y-%m-%d %H:%M} UTC; the lab stops before "
            f"{START:%Y-%m-%d %H:%M} UTC (evaluation/holdout.py)"
        )
