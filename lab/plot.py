"""Progress plots of a lab session, per agent (PNG in lab/out/, gitignored).

    uv run --extra ml python lab/plot.py [--home ~/dev/open-predico-lab] [--out lab/out]

- `<agent>.png`: RMSE and MWI **relative to the live model on the same days** (1 = live) over
  hours since the start: every attempt (colour = months covered, outline = kept), the running
  best (step line) and the baselines (climatology, Elia for be-d1) on the same scale.
- `<agent>_monthly.png`: per test month, the top 3 kept configs (by rmse_rel) against the
  baselines (live, climatology, Elia and Predico's Median/Best forecaster for be-d1).
Reads <home>/<agent>/lab/<agent>/{leaderboard,monthly}.csv and lab/<agent>/baselines_monthly.csv.
"""

import argparse
import os
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from log_attempt import AGENTS, results_daily  # noqa: E402

REPO = Path(__file__).resolve().parents[1]


def n_months(s: str) -> int:
    m = re.search(r"\((\d+)\)", str(s))
    return int(m.group(1)) if m else 0


def progress(agent: str, lb: pd.DataFrame, out: Path) -> Path:
    target, live, _, extra = AGENTS[agent]
    live_d = results_daily(target, live)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    d = lb.dropna(subset=["rmse_rel"]).sort_values("elapsed_h")
    nm = d.months.map(n_months)
    for ax, col, metric in zip(axes, ("rmse_rel", "mwi_rel"), ("rmse", "winkler"), strict=True):
        kept = d.kept.eq("yes")
        sc = ax.scatter(
            d.elapsed_h,
            d[col],
            c=nm,
            cmap="viridis",
            vmin=1,
            vmax=12,
            s=28,
            edgecolors=["#d7263d" if k else "none" for k in kept],
            linewidths=1.2,
        )
        if len(d):
            ax.step(d.elapsed_h, d[col].cummin(), where="post", color="#2a6fdb", lw=1.6,
                    label="running best")  # fmt: skip
        ax.axhline(1, color="#222", lw=1.2, label=f"live ({live})")
        for cfg, style in zip(extra, (":", "--"), strict=False):
            b = results_daily(target, cfg)
            common = b.index.intersection(live_d.index)
            ratio = b.loc[common, metric].mean() / live_d.loc[common, metric].mean()
            if ratio < 1.6:  # climatology would squash the chart
                ax.axhline(ratio, color="#666", ls=style, lw=1, label=f"{cfg} {ratio:.2f}")
        ax.set(
            title=f"{agent}: {col}",
            xlabel="hours since start",
            ylabel="ratio to live, same days (<1 better)",
        )
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8, frameon=False)
    fig.colorbar(sc, ax=axes, label="months covered", shrink=0.85)
    path = out / f"{agent}.png"
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    return path


def per_month(agent: str, lb: pd.DataFrame, mon: pd.DataFrame, out: Path) -> Path | None:
    base = pd.read_csv(REPO / "lab" / agent / "baselines_monthly.csv")
    top = (lb[lb.kept.eq("yes")].dropna(subset=["rmse_rel"]).sort_values("rmse_rel")
           .drop_duplicates("config").config.head(3).tolist())  # fmt: skip
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    for ax, metric in zip(axes, ("rmse", "mwi"), strict=True):
        for cfg, g in base.groupby("config", sort=False):
            if cfg.startswith("slot_climatology") and agent == "be-d1":
                continue  # far above the rest
            ax.plot(g.month, g[metric], ls="--", lw=1, marker=".", label=cfg)
        for cfg in top:
            g = mon[mon.config == cfg].drop_duplicates("month", keep="last").sort_values("month")
            ax.plot(g.month, g[metric], lw=2, marker="o", label=cfg)
        ax.set(title=f"{agent}: {metric.upper()} per test month", ylabel=metric)
        ax.tick_params(axis="x", rotation=45)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7, frameon=False)
    fig.tight_layout()
    path = out / f"{agent}_monthly.png"
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--home", default=os.environ.get("LAB_HOME", "~/dev/open-predico-lab"))
    p.add_argument("--out", default=str(REPO / "lab" / "out"))
    a = p.parse_args()
    home, out = Path(a.home).expanduser(), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for agent in AGENTS:
        d = home / agent / "lab" / agent
        if not (d / "leaderboard.csv").exists():
            continue
        lb = pd.read_csv(d / "leaderboard.csv")
        mon = pd.read_csv(d / "monthly.csv") if (d / "monthly.csv").exists() else pd.DataFrame(
            columns=["config", "month", "rmse", "mwi", "n_days"])  # fmt: skip
        print(progress(agent, lb, out), per_month(agent, lb, mon, out), f"{len(lb)} attempts")


if __name__ == "__main__":
    main()
