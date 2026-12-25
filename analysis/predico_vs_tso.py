"""Belgian PV D+1 on Predico vs Elia's day-ahead (11:00 D-1): daily RMSE over the same days.

Predico side from the forecaster leaderboard (deterministic track, q50 RMSE per target day):
best forecaster of the whole period, median forecaster of each day, us. (The best of each
day is left out: picked after the fact, often a forecaster with a handful of days.)
The Predico ensemble itself is hidden from forecasters. Elia: daily RMSE of
`dayahead11hforecast` against Predico's truth (elia.fetch), all 96 quarter-hours.

Other forecasters' scores are platform information (PLAN.md): the HTML stays local, never
commit or publish it. Needs Predico credentials (maintainer only).

    uv run --with plotly python analysis/predico_vs_tso.py   # writes analysis/predico_vs_tso.html
"""

from pathlib import Path

import pandas as pd

from openpredico.data import elia
from openpredico.live.predico import Predico

RESOURCE = "belgium_solar_opendata_elia"
TZ = "Europe/Brussels"


def elia_daily_rmse(first: str, last: str) -> pd.Series:
    lo = pd.Timestamp(first, tz=TZ).tz_convert("UTC")
    hi = (pd.Timestamp(last, tz=TZ) + pd.Timedelta(days=1)).tz_convert("UTC")
    cache: dict = {}
    f = elia.fetch("solar.dayahead11hforecast", lo, hi, cache)
    m = elia.fetch("solar.measured", lo, hi, cache)
    se = ((f - m) ** 2).dropna()
    day = se.index.tz_convert(TZ).strftime("%Y-%m-%d")
    return se.groupby(day).mean() ** 0.5


def main() -> None:
    p = Predico()
    rid = p.resource_id(RESOURCE)
    me = p._get("user/list/")["data"]["id"]
    challenges = p._get("market/challenge", resource=rid)["data"]
    days = sorted(str(c["target_day"])[:10] for c in challenges)
    first, last = days[0], (pd.Timestamp.now(tz=TZ) - pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    print(f"first Belgian PV challenge: target day {first} ({len(days)} challenges)")
    lb = p._get(
        "market/forecaster-leaderboard/series/",
        resource=rid,
        start_date=first,
        end_date=last,
        grain="day",
        horizon_offset=1,
        track="deterministic",
    )["data"]
    period_best = lb["summary"]["best_forecaster"]["user_id"]
    rows = []
    for b in lb["buckets"]:
        s = {r["user_id"]: r["avg_score"] for r in b["rows"]}
        if s:
            rows.append(
                {
                    "day": b["start"],
                    "Best forecaster of the period": s.get(period_best),
                    "Median forecaster": pd.Series(list(s.values())).median(),
                    "open-predico": s.get(me),
                    "n": len(s),
                }
            )
    df = pd.DataFrame(rows).set_index("day")
    df.insert(0, "Elia day-ahead (11:00)", elia_daily_rmse(df.index[0], df.index[-1]))
    df = df[df["Elia day-ahead (11:00)"].notna()]
    print(f"{len(df)} scored days {df.index[0]} to {df.index[-1]}, mean daily RMSE (MW):")
    print(df.drop(columns="n").mean().round(0).to_string())
    print("open-predico days only:")
    print(df[df["open-predico"].notna()].drop(columns="n").mean().round(0).to_string())
    plot(df)


def plot(df: pd.DataFrame) -> None:
    import plotly.graph_objects as go  # ponytail: not a project dependency, --with plotly

    colors = ["#222222", "#1F77B4", "#9E9E9E", "#E89B0C"]
    fig = go.Figure()
    for col, c in zip(df.columns.drop("n"), colors, strict=True):
        dash = "dot" if col.startswith("Elia") else None
        avg = df[col].mean()
        fig.add_scatter(
            x=pd.to_datetime(df.index),
            y=df[col],
            name=f"{col} (mean {avg:.0f})",
            line=dict(color=c, width=2.5 if col == "open-predico" else 1.5, dash=dash),
            mode="lines+markers",
            marker_size=4,
            connectgaps=False,
        )
    fig.update_layout(
        title=f"Belgian PV D+1: daily RMSE, Predico forecasters vs Elia day-ahead "
        f"({df.index[0]} to {df.index[-1]}). Click legend items to toggle.",
        yaxis_title="Daily RMSE (MW)",
        template="plotly_white",
        hovermode="x unified",
        legend=dict(orientation="h", y=-0.15),
    )
    fig.update_yaxes(rangemode="tozero")
    fig.update_traces(hovertemplate="%{y:.0f}")
    fig.write_html(Path(__file__).with_suffix(".html"), include_plotlyjs="cdn")


if __name__ == "__main__":
    main()
