"""Ensemble config from saved predictions: models/ensemble.py `mean` of its members (the live rule).

Reads each member's predictions (`<prediction dir>/<member>/<target>.parquet` if given, else
from HF), keeps the times every member covers and writes `<out>/<config>/<target>.parquet`,
ready for `evaluation.results` like any backtest config. Members must be the same kind (all
D+1 or all `_intraday`); intraday rows are matched on (origin, time).

    uv run python -m openpredico.evaluation.ensemble <config> <out> <member> <member> [...] \
        [--from <prediction dir>]
"""

import sys
from pathlib import Path

import pandas as pd
from huggingface_hub import HfApi

from openpredico.config import load_targets
from openpredico.data.hf import ORG, download
from openpredico.evaluation.results import folder
from openpredico.models.ensemble import mean


def build(config: str, members: list[str], out: Path, local: Path | None = None) -> None:
    files = [] if local else HfApi().list_repo_files(f"{ORG}/benchmark", repo_type="dataset")
    for target in load_targets():
        preds = []
        for m in members:
            path = f"predictions/{folder(m)}/{m}/{target}.parquet"
            if local and (local / m / f"{target}.parquet").exists():
                preds.append(pd.read_parquet(local / m / f"{target}.parquet"))
            elif path in files:
                preds.append(download("benchmark", path))
        if len(preds) < len(members):
            continue  # a member wasn't backtested on this target
        (out / config).mkdir(parents=True, exist_ok=True)
        mean(preds).sort_index().to_parquet(out / config / f"{target}.parquet")
        print(f"{target}: {config} from {len(members)} members")


if __name__ == "__main__":
    args = sys.argv[1:]
    local = None
    if "--from" in args:
        i = args.index("--from")
        local = Path(args.pop(i + 1))
        args.pop(i)
    build(args[0], args[2:], Path(args[1]), local)
