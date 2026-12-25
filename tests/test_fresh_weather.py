import pandas as pd

from openpredico.live.fresh_weather import freshest, latency


def test_freshest_context_lags_an_hour_and_horizon_takes_the_latest_run():
    t = pd.date_range("2026-12-21 00:00", periods=96, freq="15min", tz="UTC")
    inits = pd.DatetimeIndex(["2026-12-20 21:00", "2026-12-21 00:00", "2026-12-21 03:00"], tz="UTC")
    runs = pd.concat(
        pd.DataFrame({"temperature_2m": float(i)}, index=pd.MultiIndex.from_product([[r], t]))
        for i, r in enumerate(inits)
    ).rename_axis(["run", "time"])
    now = pd.Timestamp("2026-12-21 06:00", tz="UTC")
    assert latency("be_d2") == pd.Timedelta("2h25min")  # ICON-D2 lands 1h55 after init, +30 min
    f = freshest(runs, t, now, latency("be_d2")).temperature_2m
    at = lambda hm: f[pd.Timestamp(f"2026-12-21 {hm}", tz="UTC")]  # noqa: E731
    assert at("03:15") == 0  # context: run out by t - 1 h = 02:15 is 21Z (00Z out 02:25)
    assert at("03:30") == 1  # 02:30: 00Z
    assert at("05:45") == 1  # 04:45: still 00Z (03Z out 05:25)
    assert (f[t >= now] == 2).all()  # horizon: the latest run out at now (03Z)
    assert pd.isna(at("00:00"))  # t - 1 h = 23:00, before 21Z lands (23:25)
