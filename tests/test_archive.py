import pandas as pd
import requests

from openpredico.live.archive import features as archive


def test_archived_fetches_only_new_days_and_keeps_old_ones(monkeypatch):

    tz = "Europe/Brussels"
    idx = pd.date_range("2026-01-01", "2026-11-20", freq="15min", tz=tz, inclusive="left")
    old = pd.DataFrame({"ghi_be": 1.0}, index=idx.tz_convert("UTC"))
    calls, saved = [], {}

    def build(g, start, end, tz, lenient):
        calls.append(start)
        grid = pd.date_range(start, end, freq="15min", tz="UTC", inclusive="left")
        return pd.DataFrame({"ghi_be": 2.0}, index=grid)

    monkeypatch.setattr(archive.hf, "download", lambda repo, path: old)
    monkeypatch.setattr(archive.hf, "upload", lambda df, *a: saved.update(df=df))
    monkeypatch.setattr(archive, "build", build)
    start, end = pd.Timestamp("2026-08-20", tz="UTC"), pd.Timestamp("2026-11-22", tz="UTC")
    out = archive.archived("weather_be", start, end, tz, save=True)
    assert calls == [
        pd.Timestamp("2026-11-19 23:00", tz="UTC")
    ]  # first local day not archived; a run never changes
    assert out.index[0] == start and out.index[-1] < end and out.notna().all().all()
    assert (out.loc[:"2026-11-19 22:45", "ghi_be"] == 1).all()
    assert (out.loc["2026-11-19 23:00":, "ghi_be"] == 2).all()
    assert saved["df"].index[0] == idx[0]  # old days kept


def test_archived_refetches_the_revision_window_and_saves_once_a_day(monkeypatch):

    tz = "Europe/Brussels"
    idx = pd.date_range("2026-08-01", "2026-11-21 10:00", freq="15min", tz="UTC", inclusive="left")
    store = {"df": pd.DataFrame({"solar_be": 1.0}, index=idx)}
    calls, saves = [], []

    def build(g, start, end, tz, lenient):
        calls.append(start)
        grid = pd.date_range(start, end, freq="15min", tz="UTC", inclusive="left")
        new = pd.DataFrame({"solar_be": 2.0}, index=grid)  # revised and new values
        new.loc[new.index >= pd.Timestamp("2026-11-22 10:00", tz="UTC")] = None
        return new

    def upload(df, *a):
        saves.append(df.index.max())
        store["df"] = df

    monkeypatch.setattr(archive.hf, "download", lambda repo, path: store["df"])
    monkeypatch.setattr(archive.hf, "upload", upload)
    monkeypatch.setattr(archive, "build", build)
    start, end = pd.Timestamp("2026-08-20", tz="UTC"), pd.Timestamp("2026-11-23 23:00", tz="UTC")
    out = archive.archived("target_elia", start, end, tz, save=True)
    assert calls == [
        pd.Timestamp("2026-11-13 23:00", tz="UTC")
    ]  # REVISE["elia"] = 7 days before 21 Nov, local
    assert (out.loc[:"2026-11-13 22:45", "solar_be"] == 1).all()
    assert (out.loc["2026-11-13 23:00":"2026-11-22 09:45", "solar_be"] == 2).all()  # new wins
    assert out.loc["2026-11-22 10:00":, "solar_be"].isna().all()  # unpublished: no fill
    assert len(saves) == 1  # the frontier moved from 21 to 22 Nov
    archive.archived("target_elia", start, end, tz, save=True)  # an hour later, same day
    assert len(saves) == 1 and calls[-1] == pd.Timestamp("2026-11-14 23:00", tz="UTC")


def test_archived_raises_on_hf_errors_other_than_a_missing_file(monkeypatch):
    import pytest
    from huggingface_hub.errors import LocalEntryNotFoundError

    def down(repo, path):
        raise LocalEntryNotFoundError("HF unreachable")  # outage, not a missing archive

    monkeypatch.setattr(archive.hf, "download", down)
    monkeypatch.setattr(archive.hf, "upload", lambda *a: pytest.fail("archive overwritten"))
    start, end = pd.Timestamp("2026-08-20", tz="UTC"), pd.Timestamp("2026-11-22", tz="UTC")
    with pytest.raises(LocalEntryNotFoundError):
        archive.archived("weather_be", start, end, "Europe/Brussels", save=True)


def test_older_run_fills_d1_where_the_day_older_run_reaches(monkeypatch):
    grid = pd.date_range(
        "2026-11-22 23:00", "2026-11-24 23:00", freq="15min", tz="UTC", inclusive="left"
    )
    asked = []

    def fetch_run(run, area):
        asked.append((run, area))
        if area == "be_d2":
            raise requests.HTTPError("no run")
        hours = pd.date_range(run, run + pd.Timedelta(hours=60), freq="h")
        return pd.DataFrame({"shortwave_radiation": 1.0}, index=hours)

    monkeypatch.setattr(archive.openmeteo, "fetch_run", fetch_run)
    sources = {
        "ghi_be": "openmeteo:be.shortwave_radiation",
        "ghi_be_d2": "openmeteo:be_d2.shortwave_radiation",
    }
    out = archive.older_run(sources, grid, "Europe/Brussels")
    # D+1 = 24 Nov: IFS run of 23 Nov 00 UTC minus a day = 22 Nov 00 UTC, reaching 24 Nov 12 UTC
    assert asked[0] == (pd.Timestamp("2026-11-22", tz="UTC"), "be")
    assert out.loc["2026-11-24 12:00", "ghi_be"] == 1.0
    assert out.loc["2026-11-24 13:15":, "ghi_be"].isna().all()
    assert out["ghi_be_d2"].isna().all()
