"""Score backtest prediction files into `results/<target>/<product>/<config>.csv`, a row a day.

Products: `dayahead` (D+1) and `intraday` (a time appears once per challenge covering it, so a
day's score pools every lead, Predico's way). Prediction files hold q10/q50/q90 and the truth
`obs` on a UTC index, one per config and target, at
`predictions/<product>/<config>/<target>.parquet` locally (`--from`) or in the
`open-predico/benchmark` dataset (same layout).

    uv run python -m openpredico.evaluation.results <config> [--product intraday] \
        [--from predictions]
"""

import argparse
from pathlib import Path

import pandas as pd
from huggingface_hub import HfApi

from openpredico.config import load_targets
from openpredico.data.hf import ORG, download
from openpredico.evaluation.metrics import daily_scores

RESULTS = Path(__file__).resolve().parents[3] / "results"


def score(preds: pd.DataFrame, tz: str = "Europe/Madrid") -> pd.DataFrame:
    """Daily scores of one prediction file (days in `tz`); the `obs` column is the truth."""
    obs = preds.obs[~preds.index.duplicated()]  # intraday: one row per (origin, time)
    return daily_scores(preds[["q10", "q50", "q90"]], obs, tz)


def results(config: str, product: str, local_dir: Path | None = None) -> pd.DataFrame:
    """Daily scores for every target of `config`, from `local_dir` if given, else from HF."""
    out = []
    files = [] if local_dir else HfApi().list_repo_files(f"{ORG}/benchmark", repo_type="dataset")
    for target, t in load_targets().items():
        path = f"predictions/{product}/{config}/{target}.parquet"
        local = local_dir / product / config / f"{target}.parquet" if local_dir else None
        if local and local.exists():
            preds = pd.read_parquet(local)
        elif path in files:
            preds = download("benchmark", path)
        else:
            continue  # no backtest of this target
        s = score(preds, t["timezone"]).reset_index()
        s.insert(0, "target", target)
        s["day"] = s.day.dt.strftime("%Y-%m-%d")
        out.append(s)
    return pd.concat(out, ignore_index=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("config")
    p.add_argument("--product", choices=("dayahead", "intraday"), default="dayahead")
    p.add_argument("--from", dest="local", type=Path, help="local prediction dir (else HF)")
    a = p.parse_args()
    for target, df in results(a.config, a.product, a.local).groupby("target"):
        where = RESULTS / target / a.product
        where.mkdir(parents=True, exist_ok=True)
        csv = where / f"{a.config}.csv"
        df.drop(columns="target").to_csv(csv, index=False, float_format="%.4f")
        print("wrote", csv)
