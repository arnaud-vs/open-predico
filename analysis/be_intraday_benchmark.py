"""Belgian PV intraday on Predico: our hourly runs vs simple benchmarks, scored the Predico way.

Predico (slot matrix, 2026-12-18): a challenge every hour, gate g covering [g, g + 24 h); each
quarter-hour t is scored by the 24 challenges that cover it (lead = whole hours from g to t),
uniform weights, one RMSE per local target day over 96 x 24 residuals. A challenge takes the
latest submission before its gate.

Methods, per (gate, t):
- open-predico: our latest run before g (live-private, `forecasts/` and `intraday/forecasts/`)
- D-1 run held: our latest D+1 session run before g (`forecasts/` only): do the reruns help?
- Elia day-ahead 11h: static (ponytail: counted as known at every gate; it is not before
  11:00 D-1, which only touches the morning slots of the longest leads)
- Smart persistence: clear-sky index of the last quarter-hour published before g (30 min
  lag), times the clear-sky profile at t. Clear sky: 98th percentile of measured / capacity per
  quarter-hour of day over the previous 30 days, times capacity.
- Persistence 24 h: measured at t - 24 h (t - 48 h if not yet published at g)
- Elia most recent (final vintage only, Elia overwrites it): lead-0 comparison only, where it
  is still flattered (probably fresher than our 45-60 min old lead-0 run).

    zsh -ic 'uv run --with plotly python analysis/be_intraday_benchmark.py'
Reads private runs (HF_TOKEN). Our forecasts are past their gates; still, the HTML stays local.
"""

import time
from pathlib import Path

import pandas as pd
from huggingface_hub import HfApi

from openpredico.data import hf
from openpredico.data.tso import elia

OUT = Path(__file__).parent / "out"
TARGET = "belgium_solar_opendata_elia"
TZ = "Europe/Brussels"
FIRST_DAY = "2026-11-23"  # first full day of hourly intraday runs
LAG = pd.Timedelta(minutes=30)
OURS, HELD = "open-predico", "D-1 run held"


def runs() -> tuple[dict[pd.Timestamp, pd.Series], set[pd.Timestamp]]:
    """All our runs (q50 by run time) and the run times of the D+1 session runs."""
    files = HfApi().list_repo_files(f"{hf.ORG}/live-private", repo_type="dataset")
    files = [
        f for f in files if f.startswith(("forecasts/", "intraday/forecasts/")) and TARGET in f
    ]
    out, session = {}, set()
    for f in sorted(files):
        stamp = pd.Timestamp(
            f.rsplit("/", 1)[1].removesuffix(".parquet").replace("Z", ""), tz="UTC"
        )
        out[stamp] = hf.download("live-private", f)["q50"]
        if f.startswith("forecasts/"):
            session.add(stamp)
        time.sleep(0.1)  # HF rate limit
    return out, session


def clear_sky(measured: pd.Series, cap: pd.Series) -> pd.Series:
    cf = (measured / cap).to_frame("cf")
    local = cf.index.tz_convert(TZ)
    cf["slot"] = local.hour * 4 + local.minute // 15
    daily = cf.pivot_table(index=local.date, columns="slot", values="cf")
    env = daily.rolling(30, min_periods=10).quantile(0.98).shift(1)  # previous 30 days
    s = env.stack().rename("cs")
    idx = pd.MultiIndex.from_arrays([local.date, cf.slot])
    return pd.Series(s.reindex(idx).to_numpy(), index=cf.index) * cap


def latest_before(times: list[pd.Timestamp], g: pd.Timestamp) -> pd.Timestamp | None:
    before = [r for r in times if r < g]
    return before[-1] if before else None


def main() -> None:
    first = pd.Timestamp(FIRST_DAY, tz=TZ)
    last = pd.Timestamp.now(tz=TZ).normalize()  # up to yesterday
    lo, hi = first.tz_convert("UTC"), last.tz_convert("UTC")
    cache: dict = {}
    hist = lo - pd.Timedelta(days=40)
    obs = elia.fetch("solar.measured", hist, hi, cache)
    cap = elia.fetch("solar.monitoredcapacity", hist, hi, cache).ffill()
    da11 = elia.fetch("solar.dayahead11hforecast", lo, hi, cache)
    mr = elia.fetch("solar.mostrecentforecast", lo, hi, cache)
    cs = clear_sky(obs, cap)
    k = (obs / cs).where(cs > 0.05 * cap).clip(0, 1.2).ffill()  # nights keep the last daylight k
    fc, session = runs()
    times, stimes = sorted(fc), sorted(session)

    rows = []
    for g in pd.date_range(lo - pd.Timedelta(hours=23), hi - pd.Timedelta(hours=1), freq="h"):
        ts = pd.date_range(g, g + pd.Timedelta(hours=24), freq="15min", inclusive="left")
        ts = ts[(ts >= lo) & (ts < hi)]
        r, h = latest_before(times, g), latest_before(stimes, g)
        if r is None or h is None or len(ts) == 0:
            continue
        seen = g - LAG - pd.Timedelta(minutes=15)  # start of the last published quarter-hour
        p24 = obs.reindex(ts - pd.Timedelta(hours=24))
        p48 = obs.reindex(ts - pd.Timedelta(hours=48))
        p24 = p24.where((ts - pd.Timedelta(hours=24)) <= seen, p48.to_numpy())
        rows.append(
            pd.DataFrame(
                {
                    "t": ts,
                    "lead": ((ts - g) // pd.Timedelta(hours=1)).astype(int),
                    "obs": obs.reindex(ts).to_numpy(),
                    OURS: fc[r].reindex(ts).to_numpy(),
                    HELD: fc[h].reindex(ts).to_numpy(),
                    "Elia day-ahead 11h": da11.reindex(ts).to_numpy(),
                    "Smart persistence": (k.asof(seen) * cs.reindex(ts)).to_numpy(),
                    "Persistence 24 h": p24.to_numpy(),
                    "Elia most recent (final)": mr.reindex(ts).to_numpy(),
                }
            )
        )
    df = pd.concat(rows).dropna(subset=["obs", OURS])
    df["day"] = df.t.dt.tz_convert(TZ).dt.strftime("%Y-%m-%d")
    methods = [OURS, HELD, "Elia day-ahead 11h", "Smart persistence", "Persistence 24 h"]

    def rmse(x: pd.DataFrame, cols: list[str]) -> pd.Series:
        return ((x[cols].sub(x.obs, axis=0)) ** 2).mean() ** 0.5

    daily = df.groupby("day").apply(lambda x: rmse(x, methods))
    by_lead = df.groupby("lead").apply(lambda x: rmse(x, methods))
    lead0 = df[df.lead == 0]
    lead0_cols = [OURS, "Elia most recent (final)", "Smart persistence"]
    lead0_daily = lead0.groupby("day").apply(lambda x: rmse(x, lead0_cols))
    print(
        f"{len(daily)} days {daily.index[0]} to {daily.index[-1]}, mean daily RMSE (MW), 24 slots:"
    )
    print(daily.mean().round(0).to_string())
    print("last 10 days:\n" + daily.tail(10).round(0).to_string())
    print("lead 0 only, mean daily RMSE (MW):")
    print(lead0_daily.mean().round(0).to_string())
    plot(daily, by_lead, lead0_daily)


def plot(daily: pd.DataFrame, by_lead: pd.DataFrame, lead0: pd.DataFrame) -> None:
    from plotly.subplots import make_subplots  # ponytail: not a project dependency, --with plotly

    colors = {
        OURS: "#E89B0C",
        HELD: "#F2C46D",
        "Elia day-ahead 11h": "#222222",
        "Smart persistence": "#1F77B4",
        "Persistence 24 h": "#9E9E9E",
        "Elia most recent (final)": "#2E8B57",
    }
    fig = make_subplots(
        rows=3,
        cols=1,
        vertical_spacing=0.08,
        subplot_titles=[
            "Daily RMSE, Predico intraday scoring (96 quarter-hours x 24 leads)",
            "RMSE by lead (hours from gate), whole period",
            "Lead 0 only, daily RMSE (the only lead with Elia's most recent forecast)",
        ],
    )
    seen = set()
    for row, frame in ((1, daily), (2, by_lead), (3, lead0)):
        x = pd.to_datetime(frame.index) if row != 2 else frame.index
        for col in frame.columns:
            dash = "dot" if col.startswith("Elia") else None
            fig.add_scatter(
                x=x,
                y=frame[col],
                name=col,
                legendgroup=col,
                showlegend=col not in seen,
                line=dict(color=colors[col], width=2.5 if col == OURS else 1.5, dash=dash),
                mode="lines+markers",
                marker_size=4,
                row=row,
                col=1,
            )
            seen.add(col)
    fig.update_yaxes(title_text="RMSE (MW)", rangemode="tozero")
    fig.update_xaxes(title_text="Lead (h)", row=2, col=1)
    fig.update_layout(
        title="Belgian PV intraday: open-predico vs benchmarks. Click legend items to toggle.",
        template="plotly_white",
        height=1100,
        hovermode="x unified",
        legend=dict(groupclick="togglegroup"),
    )
    fig.update_traces(hovertemplate="%{y:.0f}")
    OUT.mkdir(exist_ok=True)
    fig.write_html(OUT / "be_intraday_benchmark.html", include_plotlyjs="cdn")


if __name__ == "__main__":
    main()
