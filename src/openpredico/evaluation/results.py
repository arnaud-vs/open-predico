"""Score backtest prediction files into `results/<target>/<product>/<config>.csv`, a row a day.

Products: `dayahead` (D+1) and `intraday` (configs named `..._intraday<N>h`: a time appears once
per challenge covering it, so a day's score pools every lead, Predico's way). Prediction files
hold q10/q50/q90 and the truth `obs` on a UTC index, one per config and target, at
`predictions/<HF folder>/<config>/<target>.parquet` in the `open-predico/benchmark` dataset.
ponytail: D+1 predictions keep the HF folder name `backtest/` (the dashboard reads it).

    uv run python -m openpredico.evaluation.results <config> [<prediction dir>]
"""

import sys
from pathlib import Path

import pandas as pd
from huggingface_hub import HfApi

from openpredico.config import load_targets
from openpredico.data.hf import ORG, download
from openpredico.evaluation.metrics import daily_scores

RESULTS = Path(__file__).resolve().parents[3] / "results"


HF_FOLDER = {"dayahead": "backtest", "intraday": "intraday"}


def product(config: str) -> str:
    return "intraday" if "_intraday" in config else "dayahead"


def folder(config: str) -> str:
    """The config's prediction folder on HF."""
    return HF_FOLDER[product(config)]


def score(preds: pd.DataFrame, tz: str = "Europe/Madrid") -> pd.DataFrame:
    """Daily scores of one prediction file (days in `tz`); the `obs` column is the truth."""
    obs = preds.obs[~preds.index.duplicated()]  # intraday: one row per (origin, time)
    return daily_scores(preds[["q10", "q50", "q90"]], obs, tz)


def results(config: str, local_dir: Path | None = None) -> pd.DataFrame:
    """Daily scores for every target of `config`, from `local_dir` if given, else from HF."""
    out = []
    files = [] if local_dir else HfApi().list_repo_files(f"{ORG}/benchmark", repo_type="dataset")
    for target, t in load_targets().items():
        path = f"predictions/{folder(config)}/{config}/{target}.parquet"
        local = local_dir / config / f"{target}.parquet" if local_dir else None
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
    config = sys.argv[1]
    local = Path(sys.argv[2]) if len(sys.argv) > 2 else None
    for target, df in results(config, local).groupby("target"):
        where = RESULTS / target / product(config)
        where.mkdir(parents=True, exist_ok=True)
        df.drop(columns="target").to_csv(where / f"{config}.csv", index=False, float_format="%.4f")
        print("wrote", where / f"{config}.csv")
