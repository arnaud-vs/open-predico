"""Ensemble config from saved predictions: models/ensemble.py `mean` of its members (the live rule).

Reads each member's predictions (`<prediction dir>/<product>/<member>/<target>.parquet` with
`--from`, else from HF, same layout), keeps the times every member covers and writes
`<out>/<product>/<config>/<target>.parquet`, ready for `evaluation.results` like any backtest
config. Intraday rows are matched on (origin, time).

    uv run python -m openpredico.evaluation.ensemble <config> <member> <member> [...] \
        [--product intraday] [--out predictions] [--from <prediction dir>]
"""

import argparse
from pathlib import Path

import pandas as pd
from huggingface_hub import HfApi

from openpredico.config import load_targets
from openpredico.data.hf import ORG, download
from openpredico.models.ensemble import mean


def build(
    config: str, members: list[str], product: str, out: Path, local: Path | None = None
) -> None:
    files = [] if local else HfApi().list_repo_files(f"{ORG}/benchmark", repo_type="dataset")
    for target in load_targets():
        preds = []
        for m in members:
            path = f"predictions/{product}/{m}/{target}.parquet"
            if local and (local / path.removeprefix("predictions/")).exists():
                preds.append(pd.read_parquet(local / path.removeprefix("predictions/")))
            elif path in files:
                preds.append(download("benchmark", path))
        if len(preds) < len(members):
            continue  # a member wasn't backtested on this target
        where = out / product / config
        where.mkdir(parents=True, exist_ok=True)
        mean(preds).sort_index().to_parquet(where / f"{target}.parquet")
        print(f"{target}: {config} from {len(members)} members")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("config")
    p.add_argument("members", nargs="+")
    p.add_argument("--product", choices=("dayahead", "intraday"), default="dayahead")
    p.add_argument("--out", type=Path, default=Path("predictions"))
    p.add_argument("--from", dest="local", type=Path)
    a = p.parse_args()
    build(a.config, a.members, a.product, a.out, a.local)
