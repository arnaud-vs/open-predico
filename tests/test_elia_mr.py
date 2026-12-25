from unittest.mock import patch

import pandas as pd

from openpredico.live.archive import elia_mr


def test_snapshot_is_utc_deduplicated_and_stamped():
    rows = [
        {"datetime": "2026-12-20T10:15:00+00:00", "mostrecentforecast": 2.0,
         "mostrecentconfidence10": 1.0, "mostrecentconfidence90": 3.0},
        {"datetime": "2026-12-20T10:00:00+00:00", "mostrecentforecast": 1.0,
         "mostrecentconfidence10": None, "mostrecentconfidence90": None},
        {"datetime": "2026-12-20T10:00:00+00:00", "mostrecentforecast": 1.0,
         "mostrecentconfidence10": None, "mostrecentconfidence90": None},
    ]  # fmt: skip
    now = pd.Timestamp("2026-12-20 10:07", tz="UTC")
    with patch.object(elia_mr.requests, "get") as get:
        get.return_value.json.return_value = rows
        df = elia_mr.snapshot(now)
    expected = pd.date_range("2026-12-20 10:00", periods=2, freq="15min", tz="UTC")
    assert list(df.index) == list(expected)
    assert list(df.columns) == [*elia_mr.FIELDS, "fetched"] and (df.fetched == now).all()
