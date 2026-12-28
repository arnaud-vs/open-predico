"""Score backtest prediction files into `results/<target>/<product>/<config>.csv`, a row a day.

Products: `dayahead` (D+1), `intraday` (a time appears once per challenge covering it, so a
day's score pools every lead, Predico's way) and `dn` (a row per target day and `horizon`
2..11; Predico's D+N league ranks D+2..D+10, so compare configs on the mean over those).
Prediction files hold q10/q50/q90 and the truth `obs` on a UTC index, one per config and target,
at
`predictions/<product>/<config>/<target>.parquet` locally (`--from`) or in the
`open-predico/benchmark` dataset (same layout). The config's resolved settings (`config.toml`,
written by `evaluation.experiment`) are copied next to each CSV as `<config>.toml`.

    uv run python -m openpredico.evaluation.results <config> [--product intraday|dn] \
        [--from predictions]
"""

import argparse
from pathlib import Path

import pandas as pd
from huggingface_hub import HfApi, hf_hub_download
from huggingface_hub.errors import EntryNotFoundError

from openpredico.config import load_targets
from openpredico.data.hf import ORG, download
from openpredico.evaluation.metrics import daily_scores

RESULTS = Path(__file__).resolve().parents[3] / "results"


def score(preds: pd.DataFrame, tz: str) -> pd.DataFrame:
    """Daily scores of one prediction file (days in `tz`); the `obs` column is the truth. D+N
    files (a `horizon` column): one score per day and horizon."""
    if "horizon" in preds:
        parts = [score(g.drop(columns="horizon"), tz) for _, g in preds.groupby("horizon")]
        keys = sorted(preds.horizon.unique())
        return pd.concat(parts, keys=keys, names=["horizon"]).swaplevel().sort_index()
    obs = preds.obs[~preds.index.duplicated()]  # intraday: one row per (origin, time)
    return daily_scores(preds[["q10", "q50", "q90"]], obs, tz)


def hf_files(local_dir: Path | None) -> list[str]:
    """The benchmark's file list, unless predictions come from `local_dir`."""
    return [] if local_dir else HfApi().list_repo_files(f"{ORG}/benchmark", repo_type="dataset")


def prediction(
    product: str, config: str, target: str, local_dir: Path | None, files: list[str]
) -> pd.DataFrame | None:
    """One prediction file from `local_dir` if there, else from HF (`files`); None if neither."""
    path = f"predictions/{product}/{config}/{target}.parquet"
    if local_dir and (local := local_dir / path.removeprefix("predictions/")).exists():
        return pd.read_parquet(local)
    return download("benchmark", path) if path in files else None


def results(config: str, product: str, local_dir: Path | None = None) -> pd.DataFrame:
    """Daily scores for every target of `config`, from `local_dir` if given, else from HF."""
    out, files = [], hf_files(local_dir)
    for target, t in load_targets().items():
        if (preds := prediction(product, config, target, local_dir, files)) is None:
            continue  # no backtest of this target
        s = score(preds, t["timezone"]).reset_index()
        s.insert(0, "target", target)
        s["day"] = s.day.dt.strftime("%Y-%m-%d")
        out.append(s)
    return pd.concat(out, ignore_index=True)


def settings(config: str, product: str, local_dir: Path | None = None) -> str | None:
    """The config's `config.toml` from `local_dir` if there, else from HF; None if neither."""
    local = local_dir / product / config / "config.toml" if local_dir else None
    if local and local.exists():
        return local.read_text()
    try:
        path = f"predictions/{product}/{config}/config.toml"
        return Path(hf_hub_download(f"{ORG}/benchmark", path, repo_type="dataset")).read_text()
    except EntryNotFoundError:
        return None  # run before experiments.toml (2026-12-25)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("config")
    p.add_argument("--product", choices=("dayahead", "intraday", "dn"), default="dayahead")
    p.add_argument("--from", dest="local", type=Path, help="local prediction dir (else HF)")
    a = p.parse_args()
    toml = settings(a.config, a.product, a.local)
    for target, df in results(a.config, a.product, a.local).groupby("target"):
        where = RESULTS / target / a.product
        where.mkdir(parents=True, exist_ok=True)
        csv = where / f"{a.config}.csv"
        df.drop(columns="target").to_csv(csv, index=False, float_format="%.4f")
        if toml:
            csv.with_suffix(".toml").write_text(toml)
        print("wrote", csv)
