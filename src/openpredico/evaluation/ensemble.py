"""Ensemble config from saved predictions: models/ensemble.py `mean` of its members (the live rule).

Reads each member's predictions (`<prediction dir>/<product>/<member>/<target>.parquet` with
`--from`, else from HF, same layout), keeps the times every member covers and writes
`<out>/<product>/<config>/<target>.parquet`, ready for `evaluation.results` like any backtest
config. Intraday rows are matched on (origin, time).

    uv run python -m openpredico.evaluation.ensemble <config> <member> <member> [...] \
        [--product intraday|dn] [--out predictions] [--from <prediction dir>]
"""

import argparse
from pathlib import Path

from openpredico.config import load_targets
from openpredico.evaluation.results import hf_files, prediction
from openpredico.models.ensemble import mean


def build(
    config: str, members: list[str], product: str, out: Path, local: Path | None = None
) -> None:
    files = hf_files(local)
    for target in load_targets():
        preds = [prediction(product, m, target, local, files) for m in members]
        if any(p is None for p in preds):
            continue  # a member wasn't backtested on this target
        where = out / product / config
        where.mkdir(parents=True, exist_ok=True)
        mean(preds).sort_index().to_parquet(where / f"{target}.parquet")
        print(f"{target}: {config} from {len(members)} members")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("config")
    p.add_argument("members", nargs="+")
    p.add_argument("--product", choices=("dayahead", "intraday", "dn"), default="dayahead")
    p.add_argument("--out", type=Path, default=Path("predictions"))
    p.add_argument("--from", dest="local", type=Path)
    a = p.parse_args()
    build(a.config, a.members, a.product, a.out, a.local)
