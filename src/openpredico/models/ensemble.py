"""Ensemble of forecasts: the mean of the members' q10/q50/q90 (each sorted, so the mean is).

One rule for live (live/submission/forecast.py `predictor`) and backtests
(evaluation/ensemble.py, on saved predictions).
"""

import pandas as pd

Q = ["q10", "q50", "q90"]


def mean(preds: list[pd.DataFrame]) -> pd.DataFrame:
    """Quantile mean over the rows every member has; other columns (`obs`) from the first.
    Rows are matched on time, and on `origin` (intraday) or `horizon` (D+N) where there is one."""
    key = [c for c in ("origin", "horizon") if c in preds[0]]
    frames = [p.set_index(key, append=True) if key else p for p in preds]
    common = frames[0].index
    for f in frames[1:]:
        common = common.intersection(f.index, sort=False)
    out = sum(f.loc[common, Q] for f in frames) / len(frames)
    for c in frames[0].columns.difference(Q):
        out[c] = frames[0].loc[common, c]
    return out.reset_index(key) if key else out
