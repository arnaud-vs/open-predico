"""Elia's day-ahead (11:00 D-1) Belgian PV forecast: nMAE per month and per year since Oct 2020.

nMAE = mean |forecast - measured| / mean monitored capacity, over all quarter-hours with both
values (night included) and over daylight only (measured or forecast > 0). Truth and capacity
come from the same Elia datasets as Predico's truth (ods032, then ods209/ods210).

    uv run --with plotly python analysis/elia_pv_nmae.py   # writes .csv and .html beside it
"""

import time
from itertools import pairwise
from pathlib import Path

import pandas as pd

from openpredico.data import elia

START = pd.Timestamp("2020-10-01", tz="Europe/Brussels").tz_convert("UTC")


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


def plot(df: pd.DataFrame, local: pd.DatetimeIndex) -> None:
    """Capacity on top; nMAE below as 30-day and 365-day running averages (sum |err| / sum cap)."""
    from plotly.subplots import make_subplots  # ponytail: not a project dependency, --with plotly

    d = pd.DataFrame({"err": (df.f - df.m).abs().values, "cap": df.cap.values}, index=local)
    d = d.resample("D").sum()
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.35, 0.65])
    cap = df.cap.groupby(local.normalize()).mean() / 1000
    fig.add_scatter(
        x=cap.index, y=cap, name="Monitored capacity", line_color="#E89B0C", row=1, col=1
    )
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
    for row in (1, 2):  # first Belgian PV challenge on Predico (target day), API 2026-12-20
        fig.add_vline(x="2025-04-08", line_dash="dash", line_color="#888", row=row, col=1)
    fig.add_annotation(
        x="2025-04-08",
        y=1,
        yref="paper",
        text="Predico BE PV starts",
        showarrow=False,
        xanchor="left",
        yanchor="bottom",
    )
    fig.update_yaxes(title_text="Capacity (GW)", rangemode="tozero", row=1, col=1)
    fig.update_yaxes(title_text="nMAE (% of capacity)", rangemode="tozero", row=2, col=1)
    fig.update_layout(
        title="Elia day-ahead (11:00) Belgian PV forecast: error relative to capacity",
        template="plotly_white",
        hovermode="x unified",
        legend=dict(orientation="h", y=-0.1),
    )
    fig.update_traces(hovertemplate="%{y:.2f}")
    fig.write_html(Path(__file__).with_suffix(".html"), include_plotlyjs="cdn")


def main() -> None:
    end = pd.Timestamp.now(tz="UTC").floor("D")
    keys = {"f": "dayahead11hforecast", "m": "measured", "cap": "monitoredcapacity"}
    edges = [START, *pd.date_range(START, end, freq="6MS", tz="UTC"), end]  # 6-year export breaks
    parts = []
    for lo, hi in pairwise(edges):
        cache: dict = {}
        parts.append(
            pd.DataFrame({k: elia.fetch(f"solar.{v}", lo, hi, cache) for k, v in keys.items()})
        )
        time.sleep(1)
    df = pd.concat(parts).dropna()
    local = df.index.tz_convert("Europe/Brussels").tz_localize(None)
    monthly = df.groupby(local.to_period("M")).apply(nmae)
    yearly = df.groupby(local.year).apply(nmae)
    out = pd.concat([monthly.assign(period="month"), yearly.assign(period="year")])
    out.index = out.index.astype(str)
    out.loc["all"] = [*nmae(df), "all"]
    out.round(2).to_csv(Path(__file__).with_suffix(".csv"), index_label="when")
    plot(df, local)
    print(yearly.round(2).to_string())
    print("all:", nmae(df).round(2).to_dict())


if __name__ == "__main__":
    main()
