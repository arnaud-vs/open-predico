from openpredico.live.predico import OFFICIAL, aggregate


def _row(rank, user, score):
    return {"rank": rank, "user_id": user, "username": f"alias-{user}", "avg_score": score}


def test_aggregate_keeps_only_anonymous_aggregates():
    days = {
        "track": "deterministic",
        "summary": {"best_forecaster": {"user_id": "b", "username": "alias-b"}},
        "buckets": [
            {"start": "2026-12-01", "n_participants": 4,
             "rows": [_row(2, "b", 20.0), _row(1, "x", 10.0), _row(3, "me", 30.0),
                      _row(4, "y", 40.0)]},
            {"start": "2026-12-02", "n_participants": 2,
             "rows": [_row(1, "x", 5.0), _row(2, "b", 6.0)]},
        ],
    }  # fmt: skip
    month = {"buckets": [{"rows": [_row(1, "b", 1), _row(2, "x", 2), _row(3, "me", 3)]}]}
    df = aggregate(days, month, "me")
    assert len(df) == 1  # day 2: not scored for "me"
    r = df.iloc[0]
    assert (r.day, r.metric, r.value, r["rank"], r.participants) == ("2026-12-01", "rmse", 30, 3, 4)
    assert (r["median"], r.best, r.standing, r.standing_of) == (20.0, 20.0, 3, 3)
    assert set(df.columns) <= set(OFFICIAL)
    assert not df.astype(str).apply(lambda c: c.str.contains("alias|^b$|^x$")).any().any()
