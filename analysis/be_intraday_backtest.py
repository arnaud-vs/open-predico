"""Belgian PV intraday backtest: weather run freshness and Elia's most recent forecast.

Origins every 3 h at hh:15 UTC (hh = 2, 5, ..., 23), each for Predico's next hourly gate
g = hh+1:00, scored on [g, g + 24 h) the Predico way (lead = whole hours from g, one pooled RMSE
per local day; 8 of the 24 daily gates). Walk-forward from 2026-04-09: context grows from 7 to
60 days (the run archive starts 2026-04-02). t0-gamma and Chronos-2 (live: their quantile
mean), target + capacity + calendar + weather (+ Elia MR).

Configs:
- `live`: what runs now: IFS, AIFS, ICON-D2, KNMI, WN3, each the run of the day before t's local
  day (IFS/AIFS 00Z, ICON-D2/KNMI 03Z, WN3 23Z of D-2), a day older if not out at the origin.
- `fresh`: IFS, AIFS, ICON-D2, KNMI, WN3, AROME; horizon from the latest run out at the origin
  (init + latency), `live` where it stops; context from the latest run out an hour before t.
- `*_mr`: plus Elia's most recent forecast as a past covariate, known for t < origin.
  ponytail: only Elia's final vintage exists (it overwrites); assuming it final before t is no
  lookahead but gives it nothing ahead of the origin. Swap in real vintages from
  benchmark/archive/elia_mr once enough have piled up.

Weather: exact Open-Meteo runs at the 11 province points from the shared archive (OneDrive
`historical_db/V2/openmeteo_runs`, 15-min), weighted by Elia's PV capacity per province.
Truth: elia.fetch measured, 30 min publication lag. WN3 is licensed: inputs, predictions and
outputs stay in analysis/be_intraday_backtest/ (gitignored) and a private Modal image.

    uv run python analysis/be_intraday_backtest.py prep          # inputs from OneDrive + Elia
    uv run --with modal modal run analysis/be_intraday_backtest.py   # GPU runs on Modal
    uv run --with plotly python analysis/be_intraday_backtest.py score [pred|pilot]
    uv run --with modal modal run analysis/be_intraday_backtest.py::pilot   # TSFM pilot
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

RUNS = Path.home() / "Data/historical_db/V2/openmeteo_runs"
OUT = Path(__file__).with_suffix("")  # analysis/be_intraday_backtest/ (gitignored)
INPUTS = Path("/inputs") if Path("/inputs").exists() else OUT / "inputs"  # Modal: /inputs
TZ = "Europe/Brussels"
FIRST, LAST = "2026-04-09", "2026-12-14"  # local target days scored
ARCHIVE_START = pd.Timestamp("2026-04-02", tz="UTC")
MAX_CONTEXT_DAYS = 60
LAG = pd.Timedelta(minutes=30)
PROVINCES = [  # openmeteo.POINTS["be"] order, names in the archive
    "Antwerpen", "Limburg", "OostVlaanderen", "WestVlaanderen", "VlaamsBrabant", "Brussel",
    "BrabantWallon", "Hainaut", "Namur", "Liege", "Luxembourg",
]  # fmt: skip
VARS = [
    "shortwave_radiation",
    "direct_radiation",
    "diffuse_radiation",
    "cloud_cover",
    "temperature_2m",
]
# folder -> (column suffix, latency after init, live D-1 run: hours after 00 UTC of D-1)
MODELS = {
    "ecmwf_ifs": ("ifs", pd.Timedelta("6h40min"), 0),
    "ecmwf_aifs025_single": ("aifs", pd.Timedelta("5h38min"), 0),
    "icon_d2": ("d2", pd.Timedelta("1h55min"), 3),
    "knmi_harmonie_arome_netherlands": ("knmi", pd.Timedelta("2h36min"), 3),
    "weathernext3": ("wn3", pd.Timedelta("7h45min"), -1),
    # ponytail: latency not measured, assumed 3 h (runs every 3 h, 51 h ahead)
    "meteofrance_arome_france": ("arome", pd.Timedelta("3h"), 3),
}
LIVE_MODELS = [m for m in MODELS if m != "meteofrance_arome_france"]
CONFIGS = {  # name -> (weather models, weather rule, Elia MR)
    "live": (LIVE_MODELS, "d1", False),
    "live_mr": (LIVE_MODELS, "d1", True),
    "fresh": (list(MODELS), "fresh", False),
    "fresh_mr": (list(MODELS), "fresh", True),
    # what live can do (2026-12-21): Open-Meteo models fresh, WN3 on its D-1 run (BigQuery cost
    # per query), no AROME (not a live group yet); a run counts 30 min after it lands
    "fresh_live": (LIVE_MODELS, "fresh_om", False),
}
CATEGORICAL = ["qh_of_day", "weekday"]
TSFMS = {  # name -> (adapter module in openpredico.models.tsfm, weights; None: its default)
    "t0": ("t0", None),
    "chronos2": ("chronos2", None),
    "chronos3": ("chronos2", "amazon/chronos-3"),  # same adapter
    "timestral": ("timestral", None),  # Timestral-5M
    "timestral209m": ("timestral", "mistralai/Timestral-209M"),
    "timesfm": ("timesfm", None),
    "timeh2o": ("timeh2o", None),
}
# Pilot (2026-12-20): one week, `live` and `fresh` only, a run usable 30 min after it lands
PILOT_TSFMS = ["chronos2", "chronos3", "timestral", "timestral209m", "timesfm", "timeh2o"]
PILOT_WEEK = "2026-08-11"


def prep() -> None:
    """Capacity-weighted Belgian mean per (run, time) per model, and the Elia series."""
    from openpredico.data import elia
    from openpredico.data.openmeteo import WEIGHTS

    INPUTS.mkdir(parents=True, exist_ok=True)
    w = pd.Series(WEIGHTS["be"], index=PROVINCES, dtype=float)
    for folder in MODELS:
        parts = []
        for f in sorted((RUNS / folder).glob("*.parquet")):
            if f.stem < "2026-03-30":
                continue
            d = pd.read_parquet(f, columns=["run", "datetime", "location", *VARS])
            d = d[d.location.isin(PROVINCES)]
            wt = d.location.astype(str).map(w).to_numpy()
            key = [d.run, d.datetime]
            num = d[VARS].mul(wt, axis=0).groupby(key).sum(min_count=1)
            den = d[VARS].notna().mul(wt, axis=0).groupby(key).sum()
            parts.append(num / den.replace(0, np.nan))
        df = pd.concat(parts)
        df.index = pd.MultiIndex.from_arrays(
            [df.index.get_level_values(i).tz_localize("UTC") for i in (0, 1)], names=["run", "time"]
        )
        df = df[~df.index.duplicated()].sort_index().astype("float32")
        df.to_parquet(INPUTS / f"{folder}.parquet")
        print(
            folder, len(df), df.index.get_level_values(0).min(), df.index.get_level_values(0).max()
        )
    lo, hi = pd.Timestamp("2026-03-25", tz="UTC"), pd.Timestamp("2026-12-17", tz="UTC")
    cache: dict = {}
    keys = {"obs": "measured", "cap": "monitoredcapacity", "mr": "mostrecentforecast"}
    pd.DataFrame({k: elia.fetch(f"solar.{v}", lo, hi, cache) for k, v in keys.items()}).to_parquet(
        INPUTS / "elia.parquet"
    )


def select(runs: pd.DataFrame, times: pd.DatetimeIndex, run_of) -> pd.DataFrame:
    """Rows (run_of[i], times[i]); NaN where that run has no such step."""
    idx = pd.MultiIndex.from_arrays([pd.to_datetime(run_of, utc=True), times])
    return pd.DataFrame(runs.reindex(idx).to_numpy(), index=times, columns=runs.columns)


def d1_runs(times: pd.DatetimeIndex, shift_h: int, latency, origin) -> pd.DatetimeIndex:
    day = times.tz_convert(TZ).normalize().tz_localize(None) - pd.Timedelta(days=1)
    run = pd.DatetimeIndex(day).tz_localize("UTC") + pd.Timedelta(hours=shift_h)
    return run.where(run + latency <= origin, run - pd.Timedelta(days=1))  # live: older_run


def weather(models: list[str], rule: str, runs: dict, times, origin, margin) -> pd.DataFrame:
    """`margin`: a run counts as out only this long after it lands (safety margin)."""
    cols = []
    for folder in models:
        suffix, latency, shift_h = MODELS[folder]
        latency = latency + margin
        r = runs[folder]
        out = select(r, times, d1_runs(times, shift_h, latency, origin))
        if rule == "fresh" or (rule == "fresh_om" and folder != "weathernext3"):
            inits = r.index.get_level_values(0).unique().sort_values()
            avail = inits + latency
            # horizon: latest run out at the origin; context: latest run out an hour before t
            h = times >= origin
            pos = avail.searchsorted(times - pd.Timedelta(hours=1), side="right") - 1
            pos[h] = avail.searchsorted(origin, side="right") - 1
            ok = pos >= 0
            fr = select(r, times[ok], inits[pos[ok]])
            out.loc[ok] = fr.combine_first(out.loc[ok]).to_numpy()
        cols.append(out.add_suffix(f"_{suffix}"))
    return pd.concat(cols, axis=1)


def origins() -> pd.DatetimeIndex:
    lo = (pd.Timestamp(FIRST, tz=TZ) - pd.Timedelta(days=1)).tz_convert("UTC").floor("D")
    hi = (pd.Timestamp(LAST, tz=TZ) + pd.Timedelta(days=1)).tz_convert("UTC")
    return pd.date_range(lo, hi, freq="3h", inclusive="left") + pd.Timedelta(hours=2, minutes=15)


def run_origins(
    chunk: list[pd.Timestamp],
    device: str = "cuda",
    tsfms: list[str] = ("t0", "chronos2"),
    configs: list[str] = tuple(CONFIGS),
    margin: pd.Timedelta | None = None,
) -> pd.DataFrame:
    """Forecasts of `configs` x `tsfms` for these origins (q10/q50/q90 per model)."""
    import importlib

    from openpredico.data.groups import qh_of_day, weekday

    margin = pd.Timedelta(0) if margin is None else margin

    runs = {f: pd.read_parquet(INPUTS / f"{f}.parquet") for f in MODELS}
    el = pd.read_parquet(INPUTS / "elia.parquet")
    obs, cap, mr = el.obs, el.cap.ffill().bfill(), el.mr
    models = {}
    for name in tsfms:
        mod, repo = TSFMS[name]
        module = importlib.import_module(f"openpredico.models.tsfm.{mod}")
        models[name] = module, (module.load(repo, device) if repo else module.load(device=device))
    rows = []
    for o in chunk:
        ctx_days = min(MAX_CONTEXT_DAYS, (o - ARCHIVE_START).days)
        days = pd.DatetimeIndex([o.tz_convert(TZ).normalize() + pd.Timedelta(days=1)])
        stop = (days[0] + pd.DateOffset(days=1)).tz_convert("UTC")
        times = pd.date_range(
            o - pd.Timedelta(days=ctx_days + 1), stop, freq="15min", inclusive="left"
        )
        y = obs[(obs.index < o - LAG) & (obs.index >= times[0])].rename("solar_be")
        base = pd.DataFrame(
            {
                "capacity_be": cap.reindex(times).to_numpy(),
                "qh_of_day": np.asarray(qh_of_day(times, TZ), dtype=float),
                "weekday": np.asarray(weekday(times, TZ), dtype=float),
            },
            index=times,
        )
        g = o.ceil("h")
        for cfg in configs:
            wmodels, rule, use_mr = CONFIGS[cfg]
            future = pd.concat([base, weather(wmodels, rule, runs, times, o, margin)], axis=1)
            past = y.to_frame()
            if use_mr:  # past covariate: final vintage, known before t only
                past["mr_be"] = mr.reindex(past.index)
            out = {}
            for name, (module, m) in models.items():
                predict = module.make_predict(m, ctx_days, CATEGORICAL)
                # today and D+1, trimmed to the gate's 24 h: no adapter needs a `start`
                fc = predict(past, future, days.append(days - pd.DateOffset(days=1)).sort_values())
                fc = fc[(fc.index >= g) & (fc.index < g + pd.Timedelta(hours=24))]
                out.update({f"{name}_{q}": fc[q] for q in ("q10", "q50", "q90")})
            rows.append(pd.DataFrame(out).assign(config=cfg, origin=o, gate=g))
        print(f"{o:%Y-%m-%d %H:%M}Z done", flush=True)
    return pd.concat(rows).rename_axis("time").reset_index()


def score(folder: str = "pred") -> None:
    el = pd.read_parquet(INPUTS / "elia.parquet")
    pred = pd.concat(pd.read_parquet(f) for f in sorted((OUT / folder).glob("*.parquet")))
    tsfms = [c.removesuffix("_q50") for c in pred if c.endswith("_q50")]
    if {"t0", "chronos2"} <= set(tsfms):  # the live ensemble
        for q in ("q10", "q50", "q90"):
            pred[f"avg_{q}"] = (pred[f"t0_{q}"] + pred[f"chronos2_{q}"]) / 2
        tsfms = ["avg", *tsfms]
    configs = [c for c in CONFIGS if c in set(pred.config)]
    pred = pred.assign(
        obs=el.obs.reindex(pd.DatetimeIndex(pred.time)).to_numpy(),
        lead=((pred.time - pred.gate) // pd.Timedelta(hours=1)).astype(int),
        day=pd.DatetimeIndex(pred.time).tz_convert(TZ).strftime("%Y-%m-%d"),
    ).dropna(subset=["obs"])
    pred = pred[(pred.day >= FIRST) & (pred.day <= LAST)]
    names = [f"{m}/{c}" for m in tsfms for c in configs]
    se = pd.DataFrame(index=pred.index)
    for m in tsfms:
        for c in configs:
            se[f"{m}/{c}"] = ((pred[f"{m}_q50"] - pred.obs) ** 2).where(pred.config == c)
    daily = se.groupby(pred.day).mean().pow(0.5)[names]
    by_lead = se.groupby(pred.lead).mean().pow(0.5)[names]
    month = daily.groupby(daily.index.str[:7]).mean()
    pd.set_option("display.width", 200)
    print(f"{len(daily)} days {daily.index[0]}..{daily.index[-1]}, mean daily RMSE (MW):")
    print(daily.mean().round(1).to_string())
    print("by month:\n" + month.filter(like=f"{tsfms[0]}/").round(0).to_string())
    plot(daily, by_lead, month, tsfms[0], folder)


def plot(daily, by_lead, month, shown: str, folder: str) -> None:
    from plotly.subplots import make_subplots  # ponytail: not a project dependency

    titles = ["Daily RMSE", "Monthly mean of daily RMSE", "RMSE by lead (h)"]
    fig = make_subplots(rows=3, cols=1, vertical_spacing=0.07, subplot_titles=titles)
    colors = {
        "live": "#9E9E9E",
        "live_mr": "#555555",
        "fresh": "#E89B0C",
        "fresh_mr": "#1F77B4",
        "fresh_live": "#2CA02C",
    }
    dashes = ["solid", "dot", "dash", "dashdot", "longdash", "longdashdot", "5px,2px"]
    dash = {m: dashes[i % 7] for i, m in enumerate(dict.fromkeys(c.split("/")[0] for c in daily))}
    for col in daily.columns:
        m, c = col.split("/")
        for row, f in ((1, daily), (2, month), (3, by_lead)):
            fig.add_scatter(
                x=f.index if row == 3 else pd.to_datetime(f.index),
                y=f[col],
                name=f"{col} ({daily[col].mean():.0f})",
                legendgroup=col,
                showlegend=row == 1,
                visible=True if m == shown else "legendonly",
                line=dict(color=colors[c], dash=dash[m]),
                row=row,
                col=1,
            )
    fig.update_yaxes(title_text="RMSE (MW)", rangemode="tozero")
    fig.update_layout(
        title="Belgian PV intraday backtest (Predico pooling, 8 gates/day). "
        "avg = t0 + Chronos-2 quantile mean, as live. Click legend to toggle.",
        template="plotly_white",
        height=1200,
        hovermode="x unified",
    )
    fig.write_html(OUT / f"backtest_{folder}.html", include_plotlyjs="cdn")


# Modal: one GPU container per weekly chunk of origins
try:
    import modal

    image = (
        modal.Image.debian_slim(python_version="3.12")
        .uv_sync(extras=["t0", "chronos2"])
        .add_local_python_source("openpredico")
        .add_local_dir("configs", "/configs")
        .add_local_dir(OUT / "inputs", "/inputs")
    )
    app = modal.App("open-predico-intraday-backtest", image=image)

    @app.function(gpu="L4", timeout=3 * 3600)
    def run_chunk(chunk: list[pd.Timestamp]) -> pd.DataFrame:
        return run_origins(chunk, "cuda")

    # Pilot image: every candidate TSFM in one env (Chronos-3 needs chronos-forecasting 3)
    pilot_image = (
        modal.Image.debian_slim(python_version="3.12")
        .apt_install("git")
        .uv_sync()
        .uv_pip_install(
            "chronos-forecasting==3.0.0",
            "timesfm[torch]==3.0.2",
            "h2ofm==0.43.1",
            "timestral @ git+https://github.com/mistralai/timestral.git",
        )
        .add_local_python_source("openpredico")
        .add_local_dir("configs", "/configs")
        .add_local_dir(OUT / "inputs", "/inputs")
    )

    @app.function(
        gpu="L4",
        timeout=3 * 3600,
        image=pilot_image,
        secrets=[modal.Secret.from_name("open-predico")],  # HF_TOKEN: gated TimeH2O weights
    )
    def run_pilot(args: tuple[list[pd.Timestamp], str]) -> pd.DataFrame:
        chunk, tsfm = args
        return run_origins(chunk, "cuda", [tsfm], ["live", "fresh"], pd.Timedelta(minutes=30))

    @app.function(gpu="L4", timeout=3 * 3600, image=pilot_image)
    def run_extend(args: tuple[list[pd.Timestamp], str, str]) -> pd.DataFrame:
        chunk, tsfm, configs = args  # `fresh_live` alone counts a run 30 min after it lands
        margin = pd.Timedelta(minutes=30 if configs == "fresh_live" else 0)
        return run_origins(chunk, "cuda", [tsfm], configs.split(","), margin)

    @app.local_entrypoint()
    def extend(tsfm: str, configs: str = "live,fresh", folder: str = "") -> None:
        """Full period for one more TSFM and `configs`, into pred_<tsfm>/ (or `folder`)."""
        out = OUT / (folder or f"pred_{tsfm}")
        out.mkdir(exist_ok=True)
        all_ = list(origins())
        weeks = [all_[i : i + 56] for i in range(0, len(all_), 56)]
        done = {f.stem for f in out.glob("*.parquet")}
        todo = [(w, tsfm, configs) for w in weeks if f"{w[0]:%Y%m%dT%H%M}" not in done]
        print(f"{len(todo)} of {len(weeks)} weekly chunks to run", flush=True)
        for df in run_extend.map(todo, order_outputs=False, return_exceptions=True):
            if isinstance(df, Exception):
                print(f"chunk failed: {df}", flush=True)
                continue
            df.to_parquet(out / f"{df.origin.min():%Y%m%dT%H%M}.parquet")
            print(f"saved chunk {df.origin.min():%Y-%m-%d}", flush=True)

    @app.local_entrypoint()
    def pilot() -> None:
        """One week, one container per TSFM: real cost per model before a full run."""
        (OUT / "pilot").mkdir(exist_ok=True)
        start = pd.Timestamp(PILOT_WEEK, tz="UTC") + pd.Timedelta(hours=2, minutes=15)
        week = [o for o in origins() if start <= o < start + pd.Timedelta(days=7)]
        todo = [(week, m) for m in PILOT_TSFMS if not (OUT / "pilot" / f"{m}.parquet").exists()]
        for (_, m), df in zip(todo, run_pilot.map(todo, return_exceptions=True), strict=True):
            if isinstance(df, Exception):
                print(f"{m} failed: {df}", flush=True)
                continue
            df.to_parquet(OUT / "pilot" / f"{m}.parquet")
            print(f"saved {m}", flush=True)

    @app.local_entrypoint()
    def main() -> None:
        (OUT / "pred").mkdir(exist_ok=True)
        all_ = list(origins())
        weeks = [all_[i : i + 56] for i in range(0, len(all_), 56)]  # 7 days x 8 origins
        todo = [w for w in weeks if not (OUT / "pred" / f"{w[0]:%Y%m%dT%H%M}.parquet").exists()]
        print(f"{len(todo)} of {len(weeks)} weekly chunks to run")
        for df in run_chunk.map(todo, order_outputs=False):
            first = df.origin.min()
            df.to_parquet(OUT / "pred" / f"{first:%Y%m%dT%H%M}.parquet")
            print(f"saved chunk {first:%Y-%m-%d}", flush=True)
except ImportError:  # local prep / score without modal installed
    pass


if __name__ == "__main__":
    {"prep": prep, "score": score}[sys.argv[1]](*sys.argv[2:])
