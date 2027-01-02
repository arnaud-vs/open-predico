import pandas as pd
import pytest

from openpredico.evaluation import holdout
from openpredico.evaluation.backtest import dayahead
from openpredico.evaluation.metrics import daily_scores


def _fc(start, days=1):
    idx = pd.date_range(start, periods=96 * days, freq="15min", tz="Europe/Madrid")
    return pd.DataFrame({"q10": 0.0, "q50": 1.0, "q90": 2.0}, index=idx.tz_convert("UTC"))


def test_lab_refuses_holdout_scores_and_backtests(monkeypatch):
    monkeypatch.setenv("OPENPREDICO_LAB", "1")
    before = _fc("2026-10-31")
    assert len(daily_scores(before, before.q50.rename("obs"), "Europe/Madrid")) == 1
    inside = _fc("2026-11-01")
    with pytest.raises(PermissionError):
        daily_scores(inside, inside.q50, "Europe/Madrid")
    y = _fc("2026-10-01", 40).q50.rename("y")
    with pytest.raises(PermissionError):
        dayahead(
            lambda past, days: _fc(days[0].strftime("%Y-%m-%d")),
            y,
            pd.date_range("2026-10-30", "2026-11-01", tz="Europe/Madrid"),
        )


def test_off_outside_the_lab(monkeypatch):
    monkeypatch.delenv("OPENPREDICO_LAB", raising=False)
    inside = _fc("2026-11-01")
    assert not holdout.active()
    assert len(daily_scores(inside, inside.q50, "Europe/Madrid")) == 1
