"""Spain mFRR: do quantile-averaged ensembles of the backtested TSFMs beat the live t0-gamma?

Reads the published backtest predictions (benchmark/predictions/dayahead/<config>/<target>.parquet),
averages q10/q50/q90 over every combination of 2-3 members (the live Belgian recipe), and scores
them with Predico's daily metrics on the days every candidate covers. Ratios are to the live
config (LIVE). TimesFM 3 and TimeH2O weights are non-commercial: benchmark only.
A combination worth keeping becomes a backtest config: `evaluation.ensemble` (e.g.
`t0chronos2_cov_ctx90`), scored into `results/` like any other.

    uv run python analysis/ensemble/combinations.py
"""

from itertools import combinations

import pandas as pd

from openpredico.data.hf import download
from openpredico.evaluation.results import score
from openpredico.models.ensemble import mean

TARGETS = ["spain_mfrr_energy", "spain_mfrr_price"]
LIVE = "t0gamma_cov_ctx90"
CANDIDATES = [
    LIVE,
    "chronos2_cov_ctx90",
    "timestral5m_cov_ctx90",
    "timesfm3_cov_ctx90",
    "timeh2o_cov_ctx90",
    "ciproto_cov_ctx90",
]
NON_COMMERCIAL = {"timesfm3_cov_ctx90", "timeh2o_cov_ctx90"}


def main() -> None:
    for target in TARGETS:
        preds = {}
        for c in CANDIDATES:
            try:
                preds[c] = download("benchmark", f"predictions/dayahead/{c}/{target}.parquet")
            except Exception:  # not backtested on this target
                print(f"{target}: no {c}")
        common = sorted(set.intersection(*(set(p.index) for p in preds.values())))
        rows = {}
        for k in (1, 2, 3):
            for members in combinations(preds, k):
                s = score(mean([preds[m].reindex(common) for m in members]), "Europe/Madrid").mean()
                name = " + ".join(m.split("_")[0] for m in members)
                nc = "yes" if NON_COMMERCIAL & set(members) else ""
                rows[name] = {"rmse": s.rmse, "winkler": s.winkler, "non_commercial": nc}
        df = pd.DataFrame(rows).T
        base = df.loc[LIVE.split("_")[0]]
        df["rmse_vs_live"] = (df.rmse / base.rmse).astype(float).round(3)
        df["winkler_vs_live"] = (df.winkler / base.winkler).astype(float).round(3)
        days = pd.DatetimeIndex(common).tz_convert("Europe/Madrid").normalize().nunique()
        print(f"\n{target}: {days} common days, best 12 by RMSE (live = {LIVE})")
        cols = ["rmse_vs_live", "winkler_vs_live", "non_commercial"]
        print(df.sort_values("rmse_vs_live")[cols].head(12).to_string())
        print("commercially usable:")
        print(df[df.non_commercial == ""].sort_values("rmse_vs_live")[cols[:2]].head(6).to_string())


if __name__ == "__main__":
    main()
