import numpy as np
import pandas as pd

from openpredico.evaluation.results import score


def test_score_uses_obs_column_as_truth():
    idx = pd.date_range("2026-10-30 23:00", periods=96, freq="15min", tz="UTC")  # one local day
    preds = pd.DataFrame({"q10": 0.0, "q50": 1.0, "q90": 2.0, "obs": 3.0}, index=idx)
    s = score(preds, "Europe/Madrid")
    assert len(s) == 1
    assert np.isclose(s.iloc[0].rmse, 2.0)
    assert np.isclose(s.iloc[0].winkler, 2 + 10)


def test_score_dn_gives_a_row_per_day_and_horizon():
    idx = pd.date_range("2026-10-30 23:00", periods=96, freq="15min", tz="UTC")  # one local day
    a = pd.DataFrame({"q10": 0.0, "q50": 1.0, "q90": 2.0, "obs": 3.0, "horizon": 2}, index=idx)
    b = a.assign(q50=3.0, horizon=5)  # the same day from an earlier session
    s = score(pd.concat([a, b]), "Europe/Madrid")
    assert len(s) == 2 and list(s.index.get_level_values("horizon")) == [2, 5]
    assert np.allclose(s.rmse, [2.0, 0.0])
