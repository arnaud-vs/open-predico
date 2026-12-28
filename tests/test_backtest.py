import pandas as pd

from openpredico.evaluation.backtest import PUBLICATION_LAG, dn, intraday
from openpredico.models.ensemble import mean


def test_intraday_scores_the_next_gates_24_hours_from_what_was_out_at_the_origin():
    idx = pd.date_range("2026-07-01", "2026-07-05", freq="15min", tz="UTC", inclusive="left")
    hist = pd.DataFrame({"y": 1.0, "known": 2.0}, index=idx)
    seen = {}

    def predict(past, future, days):
        seen[past.index.max()] = future.known.iloc[-1]
        stop = (days.max() + pd.DateOffset(days=1)).tz_convert("UTC")
        grid = pd.date_range(past.index[-1], stop, freq="15min", inclusive="neither")
        return pd.DataFrame({"q10": 0.0, "q50": 1.0, "q90": 2.0}, index=grid)

    origins = pd.DatetimeIndex(["2026-07-02 02:15", "2026-07-02 22:15"], tz="UTC")
    out = intraday(predict, hist, origins, "Europe/Brussels", ["known"], lambda f, o: f + 1)
    for o in origins:
        rows = out[out.origin == o]
        assert rows.index.min() == o.ceil("h") and len(rows) == 96  # [gate, gate + 24 h)
    assert max(seen) < origins[-1] - PUBLICATION_LAG  # no lookahead in `past`
    assert set(seen.values()) == {3.0}  # `weather` applied to `future`


def test_dn_scores_days_2_to_11_after_the_session_from_what_was_out_at_the_origin():
    idx = pd.date_range("2026-03-01", "2026-04-20", freq="15min", tz="UTC", inclusive="left")
    hist = pd.DataFrame({"y": 1.0, "known": 2.0}, index=idx)
    cut = {}

    def predict(past, future, days):
        cut[past.index.max()] = future.index.max()
        stop = (days.max() + pd.DateOffset(days=1)).tz_convert("UTC")
        grid = pd.date_range(past.index[-1], stop, freq="15min", inclusive="neither")
        return pd.DataFrame({"q10": 0.0, "q50": 1.0, "q90": 2.0}, index=grid)

    tz = "Europe/Brussels"
    sessions = pd.DatetimeIndex(["2026-03-20", "2026-03-21"], tz=tz)  # DST on 2026-03-29
    out = dn(predict, hist, sessions, "09:00", ["known"])
    assert sorted(out.horizon.unique()) == list(range(2, 12))
    first = out[out.horizon == 2]
    assert first.index.tz_convert(tz).normalize().unique().tolist() == [
        pd.Timestamp("2026-03-22", tz=tz),
        pd.Timestamp("2026-03-23", tz=tz),
    ]
    assert len(out) == 2 * (10 * 96 - 4)  # each session: 10 local days, one 92-slot DST day
    origin = pd.Timestamp("2026-03-21 09:00", tz=tz)
    assert max(cut) < origin - PUBLICATION_LAG  # no lookahead in `past`
    assert max(cut.values()) < pd.Timestamp("2026-04-02", tz=tz)  # future only to S+11


def test_ensemble_averages_quantiles_per_origin_and_time():
    t = pd.DatetimeIndex(["2026-07-02 03:00"] * 2, tz="UTC")
    a = pd.DataFrame({"q10": [0, 2], "q50": [1, 3], "q90": [2, 4], "obs": 5.0, "origin": [1, 2]}, t)
    b = a.assign(q50=[3, 5], origin=[1, 3])
    m = mean([a, b])
    assert len(m) == 1 and m.q50.iloc[0] == 2 and m.origin.iloc[0] == 1


def test_experiments_toml_expands_every_combination(tmp_path):
    from openpredico.evaluation.experiment import expand

    path = tmp_path / "e.toml"
    path.write_text(
        '[x]\nname = "{model}_{drop}_ctx{context}"\nmodel = ["a", "b"]\ncontext = [28, 90]\n'
        'drop = { all = [], nowind = ["wind"] }\n'
    )
    configs = expand("x", path)
    assert len(configs) == 8  # 2 models x 2 contexts x 2 drops
    c = next(c for c in configs if c["name"] == "b_nowind_ctx28")
    assert c["model"] == "b" and c["context"] == 28 and c["drop"] == ["wind"]
    assert c["product"] == "dayahead"
