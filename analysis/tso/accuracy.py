"""A target's TSO day-ahead forecast: nMAE per month and per year, any target with a `tso`.

The TSO forecast (targets.toml `tso` q50; columns summed with `+`) and the truth (`truth`) are
fetched from their sources (groups.toml) over the whole span, not the benchmark, so the history
goes back as far as the source does. nMAE = mean |forecast - truth| / mean capacity, over all
quarter-hours with both values (night included) and over daylight only (truth or forecast > 0).
Capacity: the target's `capacity_*` column if it has one (Elia's monitored capacity), else
targets.toml `capacity`. Scores of the backtest window are in `results/` (configs
`elia_dayahead11h`, `entsoe_a69`); this is the long view.

    uv run --with plotly python analysis/tso/accuracy.py <target> [--since 2020-10-01]
    # writes analysis/out/tso_accuracy_<target>.csv and .html
"""

import sys
import time
from itertools import pairwise
from pathlib import Path

import pandas as pd

from openpredico.config import load_targets
from openpredico.data.groups import fetch_source, load_groups

OUT = Path(__file__).parents[1] / "out"
# First Predico challenge per target (target day), marked on the plot.
PREDICO_START = {"belgium_solar_opendata_elia": "2025-04-08"}


def series(target: str, lo: pd.Timestamp, hi: pd.Timestamp) -> pd.DataFrame:
    """Columns f (TSO q50), m (truth), cap on the 15-min UTC grid [lo, hi), in 6-month parts
    (Elia's export breaks on long spans)."""
    t, columns = load_targets()[target], {}
    for g in load_groups().values():
        columns.update(g)
    tso = [columns[c]["source"] for c in t["tso"]["q50"].split("+")]
    cap = [
        columns[c]["source"]
        for g in t["groups"]
        if g.startswith("capacity_")
        for c in load_groups()[g]
    ]
    edges = [lo, *pd.date_range(lo, hi, freq="6MS", tz="UTC")[1:], hi]
    parts = []
    for a, b in pairwise(edges):
        cache: dict = {}
        f = sum(fetch_source(s, a, b, cache) for s in tso)  # NaN if any part is missing
        df = pd.DataFrame({"f": f, "m": fetch_source(t["truth"], a, b, cache)})
        df["cap"] = fetch_source(cap[0], a, b, cache).ffill() if cap else float(t["capacity"])
        parts.append(df)
        time.sleep(2)  # ENTSO-E: at most one request every two seconds
    return pd.concat(parts)


def nmae(df: pd.DataFrame) -> pd.Series:
    err = (df.f - df.m).abs()
    day = (df.m > 0) | (df.f > 0)
    return pd.Series(
        {
            "nmae_pct": 100 * err.mean() / df.cap.mean(),
            "nmae_daylight_pct": 100 * err[day].mean() / df.cap[day].mean(),
            "bias_pct": 100 * (df.f - df.m).mean() / df.cap.mean(),
            "capacity_mw": df.cap.mean(),
            "n": len(df),
        }
    )


def plot(df: pd.DataFrame, local: pd.DatetimeIndex, target: str) -> None:
    """Capacity on top; nMAE below as 30-day and 365-day running averages (sum |err| / sum cap)."""
    from plotly.subplots import make_subplots  # ponytail: not a project dependency, --with plotly

    d = pd.DataFrame({"err": (df.f - df.m).abs().values, "cap": df.cap.values}, index=local)
    d = d.resample("D").sum()
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.35, 0.65])
    cap = df.cap.groupby(local.normalize()).mean() / 1000
    fig.add_scatter(x=cap.index, y=cap, name="Capacity", line_color="#E89B0C", row=1, col=1)
    for days, width, opacity in [(30, 1, 0.55), (365, 3, 1)]:
        r = d.rolling(f"{days}D").sum()
        r = r[r.index >= r.index[0] + pd.Timedelta(days=days - 1)]  # full windows only
        fig.add_scatter(
            x=r.index,
            y=100 * r.err / r.cap,
            name=f"nMAE, {days}-day running average",
            line=dict(color="#1F4E79", width=width),
            opacity=opacity,
            row=2,
            col=1,
        )
    if start := PREDICO_START.get(target):
        for row in (1, 2):
            fig.add_vline(x=start, line_dash="dash", line_color="#888", row=row, col=1)
        fig.add_annotation(
            x=start, y=1, yref="paper", text="Predico starts", showarrow=False,
            xanchor="left", yanchor="bottom",
        )  # fmt: skip
    fig.update_yaxes(title_text="Capacity (GW)", rangemode="tozero", row=1, col=1)
    fig.update_yaxes(title_text="nMAE (% of capacity)", rangemode="tozero", row=2, col=1)
    fig.update_layout(
        title=f"{target}: TSO day-ahead forecast error relative to capacity",
        template="plotly_white",
        hovermode="x unified",
        legend=dict(orientation="h", y=-0.1),
    )
    fig.update_traces(hovertemplate="%{y:.2f}")
    fig.write_html(OUT / f"tso_accuracy_{target}.html", include_plotlyjs="cdn")


def main(target: str, since: str = "2020-10-01") -> None:
    tz = load_targets()[target]["timezone"]
    lo = pd.Timestamp(since, tz=tz).tz_convert("UTC")
    df = series(target, lo, pd.Timestamp.now(tz="UTC").floor("D")).dropna()
    local = df.index.tz_convert(tz).tz_localize(None)
    monthly = df.groupby(local.to_period("M")).apply(nmae)
    yearly = df.groupby(local.year).apply(nmae)
    out = pd.concat([monthly.assign(period="month"), yearly.assign(period="year")])
    out.index = out.index.astype(str)
    out.loc["all"] = [*nmae(df), "all"]
    OUT.mkdir(exist_ok=True)
    out.round(2).to_csv(OUT / f"tso_accuracy_{target}.csv", index_label="when")
    plot(df, local, target)
    print(yearly.round(2).to_string())
    print("all:", nmae(df).round(2).to_dict())


if __name__ == "__main__":
    args, since = sys.argv[1:], "2020-10-01"
    if "--since" in args:
        i = args.index("--since")
        since = args[i + 1]
        del args[i : i + 2]
    main(args[0], since)
