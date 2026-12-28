import pandas as pd

from openpredico.data.weather.runs import freshest, latency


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


def test_overlay_backtest_falls_back_to_the_older_d1_run_before_it_is_out():
    from openpredico.data.weather.runs import overlay

    t = pd.date_range("2026-07-03 22:00", periods=4, freq="15min", tz="UTC")  # Brussels: Jul 4
    inits = pd.DatetimeIndex(["2026-07-01 23:00", "2026-07-02 23:00"], tz="UTC")  # D-1: 2nd
    idx = pd.MultiIndex.from_product([inits, t], names=["run", "time"])
    runs = {"be_wn3": pd.DataFrame({"shortwave_radiation": [1.0] * 4 + [2.0] * 4}, index=idx)}
    df = pd.DataFrame({"ghi_be_wn3": float("nan")}, index=t)
    for now, want in (("2026-07-03 06:00", 1.0), ("2026-07-03 08:00", 2.0)):  # out ~07:15
        got = overlay(df, runs, pd.Timestamp(now, tz="UTC"), "Europe/Brussels").ghi_be_wn3
        assert (got == want).all()


def test_overlay_dn_long_runs_never_fall_back_to_the_d1_run():
    from openpredico.data.weather.runs import overlay

    t = pd.date_range("2026-07-10 00:00", periods=4, freq="15min", tz="UTC")  # D+N steps
    inits = pd.DatetimeIndex(["2026-07-02 00:00", "2026-07-09 00:00"], tz="UTC")
    idx = pd.MultiIndex.from_product([inits, t], names=["run", "time"])
    runs = {"be_dn_gem": pd.DataFrame({"shortwave_radiation": [1.0] * 4 + [2.0] * 4}, index=idx)}
    runs["be_dn_gem"] = runs["be_dn_gem"].drop(index=inits[0], level="run")  # only the D-1 run
    df = pd.DataFrame({"ghi_be_dn_gem": float("nan")}, index=t)
    now = pd.Timestamp("2026-07-01 08:00", tz="UTC")  # origin: no run out reaches these steps
    got = overlay(df, runs, now, "Europe/Brussels").ghi_be_dn_gem
    assert got.isna().all()  # the D-1 run (Jul 9) would be a lookahead
