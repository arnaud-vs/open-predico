"""Log one attempt: every attempt, kept or not, failed too. Never edit the CSVs by hand.

    python lab/log_attempt.py --config lgbm_cov_wn3lags --predictions $LAB_HOME/data/be-d1/\
predictions/lgbm_cov_wn3lags.parquet --cost 0.12 --kept yes --note "LightGBM, WN3 + lags"
    python lab/log_attempt.py --config x --daily scores.csv ...   # day,rmse,winkler instead
    python lab/log_attempt.py --config broken --kept no --note "crashed: OOM"   # no scores

From the attempt's daily scores on the test year (2025-11-01..2026-10-31; `--predictions`:
q10/q50/q90 + `obs` on a UTC index, scored with evaluation.metrics.daily_scores) it writes:
- `lab/<agent>/monthly.csv`: a row per month (config, month, rmse, mwi, n_days);
- `lab/<agent>/leaderboard.csv`: one row, with the months covered and the scores **relative to
  the live model on the same days** (`rmse_rel`, `mwi_rel`; below 1 = better) besides the
  absolute ones, so attempts covering different months stay comparable.
`corr_live`: correlation of the q50 errors with the live config's over the common quarter-hours
(needs `--predictions`; low = diverse). Baselines per month: lab/<agent>/baselines_monthly.csv.
"""

import argparse
import csv
import os
import time
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

AGENTS = {  # agent: target, live config, timezone, extra baselines (results configs)
    "be-d1": ("belgium_solar_opendata_elia", "chronos3_cov_wn3_ctx90", "Europe/Brussels",
              ["slot_climatology_28d", "elia_dayahead11h"]),
    "es-energy": ("spain_mfrr_energy", "t0chronos2_cov_ctx90", "Europe/Madrid",
                  ["slot_climatology_28d"]),
    "es-price": ("spain_mfrr_price", "t0chronos2_cov_ctx90", "Europe/Madrid",
                 ["slot_climatology_28d"]),
}  # fmt: skip
TEST = ("2025-11-01", "2026-10-31")
REPO = Path(__file__).resolve().parents[1]
COLUMNS = ["timestamp", "elapsed_h", "config", "months", "n_days", "rmse", "mwi", "rmse_live",
           "mwi_live", "rmse_rel", "mwi_rel", "corr_live", "cost_usd", "kept", "note"]  # fmt: skip
MONTHLY = ["config", "month", "rmse", "mwi", "n_days"]


def results_daily(target: str, config: str) -> pd.DataFrame:
    """Daily scores of a results/ config on the test year (index: day)."""
    d = pd.read_csv(REPO / "results" / target / "dayahead" / f"{config}.csv", parse_dates=["day"])
    d = d[(d.day >= TEST[0]) & (d.day <= TEST[1])]
    return d.set_index("day")[["rmse", "winkler"]]


def test_days(daily: pd.DataFrame) -> pd.DataFrame:
    d = daily.copy()
    d.index = pd.to_datetime(d.index).tz_localize(None).normalize()
    return d[(d.index >= TEST[0]) & (d.index <= TEST[1])][["rmse", "winkler"]]


def monthly(config: str, daily: pd.DataFrame) -> pd.DataFrame:
    g = daily.groupby(daily.index.to_period("M"))
    return pd.DataFrame({"config": config, "month": g.size().index.astype(str),
                         "rmse": g.rmse.mean().round(3).to_numpy(),
                         "mwi": g.winkler.mean().round(3).to_numpy(),
                         "n_days": g.size().to_numpy()})  # fmt: skip


def relative(daily: pd.DataFrame, live: pd.DataFrame) -> dict:
    """Absolute and live-relative means over the days both have."""
    common = daily.index.intersection(live.index)
    a, b = daily.loc[common], live.loc[common]
    months = daily.index.to_period("M").unique().sort_values()
    return {
        "months": f"{months[0]}..{months[-1]} ({len(months)})" if len(months) else "",
        "n_days": len(common),
        "rmse": a.rmse.mean(), "mwi": a.winkler.mean(),
        "rmse_live": b.rmse.mean(), "mwi_live": b.winkler.mean(),
        "rmse_rel": a.rmse.mean() / b.rmse.mean(), "mwi_rel": a.winkler.mean() / b.winkler.mean(),
    }  # fmt: skip


def corr_live(preds: pd.DataFrame, target: str, config: str) -> float | None:
    """Correlation of q50 errors with the live config's (HF benchmark predictions)."""
    from openpredico.data.hf import download

    try:
        live = download("benchmark", f"predictions/dayahead/{config}/{target}.parquet")
    except Exception:  # noqa: BLE001  not on HF: leave it empty
        return None
    j = (preds.q50 - preds.obs).rename("a").to_frame().join(
        (live.q50 - live.obs).rename("b"), how="inner").dropna()  # fmt: skip
    return float(j.a.corr(j.b)) if len(j) > 96 else None


def append(path: Path, columns: list[str], rows: list[dict]) -> None:
    new = not path.exists() or path.stat().st_size == 0
    with path.open("a", newline="") as f:
        w = csv.DictWriter(f, columns)
        if new:
            w.writeheader()
        w.writerows(rows)


def log(
    agent: str,
    config: str,
    daily: pd.DataFrame | None,
    corr: float | None,
    cost: float,
    kept: str,
    note: str,
    root: Path = Path("."),
    start: float | None = None,
) -> dict:
    target, live_cfg, _, _ = AGENTS[agent]
    start = start if start is not None else float(os.environ.get("LAB_START", time.time()))
    row = {"timestamp": datetime.now(UTC).isoformat(timespec="seconds"),
           "elapsed_h": f"{(time.time() - start) / 3600:.2f}", "config": config,
           "corr_live": "" if corr is None else f"{corr:.3f}", "cost_usd": f"{cost:.3f}",
           "kept": kept, "note": " ".join(note.split())[:300]}  # fmt: skip
    if daily is not None and len(daily):
        rel = relative(daily, results_daily(target, live_cfg))
        row |= {k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in rel.items()}
        append(root / "lab" / agent / "monthly.csv", MONTHLY,
               monthly(config, daily).to_dict("records"))  # fmt: skip
    append(root / "lab" / agent / "leaderboard.csv", COLUMNS, [row])
    return row


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--agent", default=os.environ.get("LAB_AGENT"), choices=list(AGENTS))
    p.add_argument("--config", required=True)
    src = p.add_mutually_exclusive_group()
    src.add_argument("--predictions", help="parquet: q10, q50, q90, obs on a UTC index")
    src.add_argument("--daily", help="csv: day, rmse, winkler")
    p.add_argument("--corr-live", type=float, help="only without --predictions")
    p.add_argument("--cost", type=float, default=0.0, help="Modal USD of this attempt")
    p.add_argument("--kept", choices=["yes", "no"], required=True)
    p.add_argument("--note", required=True)
    a = p.parse_args()
    target, live_cfg, tz, _ = AGENTS[a.agent]
    daily, corr = None, a.corr_live
    if a.predictions:
        from openpredico.evaluation.metrics import daily_scores

        preds = pd.read_parquet(a.predictions)
        preds = preds[preds.index < pd.Timestamp(TEST[1], tz=tz) + pd.Timedelta(days=1)]
        obs = preds.obs[~preds.index.duplicated()]
        daily = test_days(daily_scores(preds[["q10", "q50", "q90"]], obs, tz))
        corr = corr_live(preds, target, live_cfg)
    elif a.daily:
        daily = test_days(pd.read_csv(a.daily, index_col="day", parse_dates=["day"]))
    row = log(a.agent, a.config, daily, corr, a.cost, a.kept, a.note)
    print(f"logged {a.config}: " + ", ".join(f"{k} {row.get(k, '')}" for k in
          ("months", "rmse_rel", "mwi_rel", "corr_live")))  # fmt: skip


if __name__ == "__main__":
    main()
