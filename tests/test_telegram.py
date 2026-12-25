import numpy as np
import pandas as pd

from openpredico.live.feedback import telegram


def test_webhook_secret_is_fixed_per_token_and_checked():
    s = telegram.webhook_secret("123:abc")
    assert s == telegram.webhook_secret("123:abc") != telegram.webhook_secret("123:abd")
    assert telegram.valid_secret(s, "123:abc")
    assert not telegram.valid_secret(None, "123:abc")
    assert not telegram.valid_secret("x" * len(s), "123:abc")


def test_messages_keeps_only_the_maintainer():
    msg = lambda chat, text: {"message": {"chat": {"id": chat}, "text": text}}  # noqa: E731
    assert telegram.messages(msg(42, " go "), "42") == [("text", "go")]
    assert telegram.messages(msg(7, "hack"), "42") == []
    assert telegram.messages({"edited_message": {}}, "42") == []


def test_day_scores_skips_incomplete_days_and_uses_registered_values():
    idx = pd.date_range("2026-12-01 23:00", periods=96 + 40, freq="15min", tz="UTC")
    df = pd.DataFrame({"obs": 10.0, "q50": 0.0, "s50": 13.0, "t50": 6.0}, index=idx)
    s = telegram.day_scores(df, "Europe/Brussels")
    assert list(s.index.astype(str)) == ["2026-12-02"]  # 3 Dec has 40 of 96 quarter-hours
    assert np.isclose(s.ours.iloc[0], 3) and np.isclose(s.tso.iloc[0], 4)
