from types import SimpleNamespace

import pandas as pd

from openpredico.live.submission import forecast as live_forecast
from openpredico.live.submission.forecast import forecast, validate


def test_forecast_t0_d1_then_climatology_no_lookahead():
    now = pd.Timestamp("2026-10-24 13:00", tz="UTC")  # D+1 = 25 Oct, 100 quarter-hours
    idx = pd.date_range("2026-09-01", "2026-10-26", freq="15min", tz="UTC", inclusive="left")
    target = pd.DataFrame({"mfrr_energy": 1.0, "mfrr_price": 2.0}, index=idx)
    calendar = pd.DataFrame({"qh_of_day": idx.hour * 4.0}, index=idx)
    seen = {}

    def predict(past, future, days):
        seen.update(past_end=past.index.max(), cols=list(future.columns))
        grid = pd.date_range(days[0], periods=100, freq="15min").tz_convert("UTC")
        return pd.DataFrame({"q10": 7.0, "q50": 8.0, "q90": 9.0}, index=grid)

    frames = {"target": target, "calendar": calendar}
    fc, inputs = forecast("spain_mfrr_energy", frames, predict, now)
    validate(fc, now)
    assert seen["past_end"] < now - pd.Timedelta(hours=2)  # publication lag respected
    assert seen["cols"] == ["qh_of_day"]
    assert (fc.q50.iloc[:100] == 8).all() and (fc.q50.iloc[100:] == 1).all()
    assert inputs.loc[inputs.index >= now, "mfrr_energy"].isna().all()  # no future truth stored


def test_forecast_generation_sees_own_groups_and_is_clipped(monkeypatch):
    from openpredico.config import load_targets
    from openpredico.live.submission import forecast as live_forecast

    monkeypatch.setattr(live_forecast, "live_targets", load_targets)  # Germany: live = false
    now = pd.Timestamp("2026-11-07 12:30", tz="UTC")
    idx = pd.date_range("2026-09-01", "2026-11-09", freq="15min", tz="UTC", inclusive="left")
    frames = {
        "target_50hertz": pd.DataFrame({"wind_50hertz": 5.0, "solar_50hertz": 4.0}, index=idx),
        "calendar_de": pd.DataFrame({"holiday_de": 0.0}, index=idx),
        "target": pd.DataFrame({"mfrr_energy": 1.0}, index=idx),  # Spain's: must be ignored
    }
    seen = {}

    def predict(past, future, days):
        seen.update(past=list(past.columns), future=list(future.columns))
        grid = pd.date_range(days[0], periods=96, freq="15min").tz_convert("UTC")
        return pd.DataFrame({"q10": -3.0, "q50": 8.0, "q90": 1e6}, index=grid)

    fc, _ = forecast("germany_wind_50hertz_ca", frames, predict, now)
    validate(fc, now)
    assert seen == {"past": ["wind_50hertz", "solar_50hertz"], "future": ["holiday_de"]}
    assert fc.q10.min() == 0 and fc.q90.max() == 24500  # clipped to [0, capacity]


def test_forecast_drops_a_weather_model_missing_on_d1_or_absent():
    now = pd.Timestamp("2026-11-15 08:15", tz="UTC")  # Belgium, D+1 = 16 Nov
    idx = pd.date_range("2026-08-01", "2026-11-18", freq="15min", tz="UTC", inclusive="left")
    knmi = pd.DataFrame({"ghi_be_knmi": 1.0}, index=idx)
    knmi.loc[knmi.index >= "2026-11-15 23:00", "ghi_be_knmi"] = None  # KNMI run missing for D+1
    frames = {  # weather_be_aifs absent: its source failed (lenient build)
        "target_elia": pd.DataFrame({"solar_be": 5.0}, index=idx),
        "weather_be": pd.DataFrame({"ghi_be": 1.0}, index=idx),
        "weather_be_knmi": knmi,
    }
    seen = {}
    fc, _ = forecast("belgium_solar_opendata_elia", frames, _intraday_predict(seen), now)
    validate(fc, now)
    assert seen["past"] == ["solar_be"] and seen["future"] == ["ghi_be"]  # D+1 session hour


def _intraday_predict(seen):
    def predict(past, future, days, start):  # t0: from the end of past through the end of D+1
        seen.update(past=list(past.columns), future=list(future.columns), past_end=past.index[-1])
        stop = (days[0] + pd.Timedelta("1D")).tz_convert("UTC")
        grid = pd.date_range(past.index[-1], stop, freq="15min")[1:-1]
        out = pd.DataFrame({"q10": 1.0, "q50": 2.0, "q90": 3.0}, index=grid)
        return out[out.index >= start]

    return predict


def test_intraday_forecast_starts_now_and_drops_weather_missing_on_d1():
    now = pd.Timestamp("2026-11-15 00:20", tz="UTC")  # Belgium 01:20: D+1 runs not out yet
    idx = pd.date_range("2026-08-01", "2026-11-18", freq="15min", tz="UTC", inclusive="left")
    weather = pd.DataFrame({"ghi_be": 1.0, "ghi_be_knmi": 1.0}, index=idx)
    weather.loc[weather.index >= "2026-11-15 23:00", "ghi_be_knmi"] = None  # KNMI misses D+1
    weather.loc["2026-11-15 12:00", "ghi_be"] = None  # IFS misses a step today
    frames = {
        "target_elia": pd.DataFrame({"solar_be": 5.0}, index=idx),
        "weather_be": weather[["ghi_be"]],
        "weather_be_knmi": weather[["ghi_be_knmi"]],
    }
    seen = {}
    fc, _ = forecast("belgium_solar_opendata_elia", frames, _intraday_predict(seen), now)
    validate(fc, now)
    assert seen["future"] == []  # both left out: no NaN known-future inputs reach t0
    assert seen["past_end"] == pd.Timestamp("2026-11-14 23:45", tz="UTC")  # 30 min Elia lag
    assert fc.index[0] == pd.Timestamp("2026-11-15 00:30", tz="UTC")  # from now on
    live = "chronos3_cov_wn3_ctx90"  # targets.toml live_config
    assert (fc.loc[:"2026-11-16 22:45", "model"] == live).all()


def test_predictor_averages_members_and_loads_each_once(monkeypatch):
    idx = pd.date_range("2026-12-01", periods=2, freq="15min", tz="UTC")
    calls = []

    def fake(level):
        def make_predict(model, *a):
            calls.append(model)
            return lambda *a, **kw: pd.DataFrame(level, index=idx, columns=["q10", "q50", "q90"])

        return SimpleNamespace(load=lambda repo: repo, make_predict=make_predict)

    monkeypatch.setattr(
        live_forecast,
        "MEMBERS",
        {"a": (fake([[0, 1, 2]] * 2), "ra"), "b": (fake([[2, 3, 6]] * 2), "rb")},
    )
    loaded = {}
    out = live_forecast.predictor(["a", "b"], loaded)(None, None, None)
    assert out.q10.eq(1).all() and out.q50.eq(2).all() and out.q90.eq(4).all()
    live_forecast.predictor(["a"], loaded)
    assert calls == ["ra", "rb"]


def test_wn3_archive_is_private_and_a_bigquery_failure_drops_it(monkeypatch):
    from openpredico.data import benchmark, groups
    from openpredico.data.weather import weathernext
    from openpredico.live.archive import features as archive

    tz, name = "Europe/Brussels", "belgium_solar_opendata_elia"
    targets = benchmark.load_targets()
    assert "weather_be_wn3" in targets[name]["groups"]  # live since 2026-11-22 (PLAN.md)
    monkeypatch.setattr(benchmark, "load_targets", lambda: targets)
    monkeypatch.setattr(live_forecast, "live_targets", lambda: targets)
    idx = pd.date_range("2026-08-01", "2026-11-15 23:00", freq="15min", tz="UTC", inclusive="left")
    repos = []

    def down(repo, path):
        repos.append(repo)
        return pd.DataFrame({c: 1.0 for c in groups.load_groups()["weather_be_wn3"]}, index=idx)

    def fail(*a):
        raise RuntimeError("BigQuery down")

    monkeypatch.setattr(archive.hf, "download", down)
    monkeypatch.setattr(archive.hf, "upload", lambda df, repo, *a: repos.append(repo))
    monkeypatch.setattr(weathernext, "fetch", fail)
    assert groups.repo("weather_be_wn3") == "weather-private"
    assert groups.repo("weather_be") == "benchmark"
    start, end = pd.Timestamp("2026-08-01", tz="UTC"), pd.Timestamp("2026-11-16 23:00", tz="UTC")
    wn3 = archive.archived("weather_be_wn3", start, end, tz, save=True)
    assert repos == ["weather-private"]  # read there; nothing new, so nothing saved
    now = pd.Timestamp("2026-11-15 08:15", tz="UTC")  # D+1 session hour
    frames = {"target_elia": pd.DataFrame({"solar_be": 5.0}, index=wn3.index)}
    frames["weather_be_wn3"] = wn3
    seen = {}
    fc, _ = forecast(name, frames, _intraday_predict(seen), now)
    validate(fc, now)
    assert seen["future"] == []  # WN3 missing on D+1: left out, the run still submits


def test_dn_session_splices_the_long_run_model_after_d1():
    from openpredico.config import live_targets
    from openpredico.live.submission.schedule import dn_session

    name = "belgium_solar_opendata_elia"
    t = live_targets()[name]
    now = pd.Timestamp("2026-11-14 22:15", tz="UTC")  # 23:15 Brussels: nightly D+N session
    assert dn_session(t, now) and not dn_session(t, now - pd.Timedelta("1h"))
    idx = pd.date_range("2026-08-01", "2026-11-26", freq="15min", tz="UTC", inclusive="left")
    frames = {"target_elia": pd.DataFrame({"solar_be": 5.0}, index=idx)}
    run = pd.Timestamp("2026-11-14 12:00", tz="UTC")  # IFS 12 UTC: out 19:10 UTC
    times = pd.date_range("2026-08-01", "2026-11-29", freq="15min", tz="UTC")
    ifs = pd.DataFrame(
        1.0,
        columns=[
            "shortwave_radiation",
            "direct_radiation",
            "diffuse_radiation",
            "cloud_cover",
            "temperature_2m",
        ],
        index=pd.MultiIndex.from_product([[run], times], names=["run", "time"]),
    )
    late = ifs + 1.0  # 18 UTC run: not out at now, must not be read (lookahead)
    late.index = pd.MultiIndex.from_product(
        [[run + pd.Timedelta("6h")], times], names=["run", "time"]
    )
    seen = []

    def predict(past, future, days, start=None):
        seen.append(list(future.columns))
        lo = days[0].tz_convert("UTC") if start is None else start
        stop = (days[-1] + pd.Timedelta("1D")).tz_convert("UTC")
        if start is None:
            assert (future.loc[future.index >= lo] == 1.0).all().all()  # the 12 UTC run
        grid = pd.date_range(lo, stop, freq="15min", inclusive="left")
        return pd.DataFrame({"q10": 1.0, "q50": 2.0, "q90": 3.0}, index=grid[grid > now])

    fc, _ = forecast(name, frames, predict, now, {"be_dn_ifs": pd.concat([ifs, late])})
    validate(fc, now)
    assert seen[1] == [c for c in seen[1] if c.endswith("_be_dn_ifs")] and len(seen[1]) == 5
    assert (fc.loc[:"2026-11-15 22:45", "model"] == t["live_config"]).all()  # rest of today, D+1
    assert (fc.loc["2026-11-15 23:00":, "model"] == t["dn_config"]).all()  # D+2..D+11
    assert fc.index[-1] == pd.Timestamp("2026-11-25 22:45", tz="UTC")  # end of D+11 local
