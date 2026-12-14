"""Daily Telegram digest and replies: the human in the loop.

Reads only the public `live` dataset (days whose gate has closed), so no forecast value leaves
before its gate and no WeatherNext value at all. Replies are stored, never executed.

Env (Modal secret `open-predico`): TELEGRAM_TOKEN (from @BotFather), TELEGRAM_CHAT_ID (the
maintainer's chat, printed by `modal_telegram.py::setup`). Setup: docs/telegram.md.
"""

import hashlib
import hmac
import os

import numpy as np
import pandas as pd
import requests

from openpredico.config import load_targets
from openpredico.data import hf

API = "https://api.telegram.org/bot{}/{}"
INBOX = ("live-private", "inbox/telegram.parquet")
SHORT = {
    "spain_mfrr_energy": "ES mFRR energy",
    "spain_mfrr_price": "ES mFRR price",
    "germany_wind_50hertz_ca": "DE wind",
    "germany_solar_50hertz_ca": "DE solar",
    "belgium_solar_opendata_elia": "BE solar",
}


# --- Digest -----------------------------------------------------------------------------------
def day_scores(df: pd.DataFrame, tz: str) -> pd.DataFrame:
    """Per local day with complete truth: our RMSE (registered s50, else q50) and the TSO's."""
    ours = df["s50"].fillna(df["q50"]) if "s50" in df else df["q50"]
    tso = df["t50"] if "t50" in df else pd.Series(np.nan, index=df.index)
    day = df.index.tz_convert(tz).date
    ok = df["obs"].notna() & ours.notna()
    g = pd.DataFrame(
        {"e": (ours - df["obs"]) ** 2, "t": (tso - df["obs"]) ** 2, "ok": ok}, index=df.index
    )
    g = g[ok].groupby(day[ok.to_numpy()])
    out = pd.DataFrame({"n": g.size(), "ours": np.sqrt(g.e.mean()), "tso": np.sqrt(g.t.mean())})
    return out[out.n >= 0.9 * out.n.max()]  # complete days only (92-100 quarter-hours)


def digest(now: pd.Timestamp) -> str:
    """The digest text. Closed days only."""
    runs = hf.download("live", "runs.parquet")
    lines, flags = [], []
    for name, t in load_targets().items():
        label = SHORT.get(name, name)
        try:
            df = hf.download("live", f"forecasts/{name}.parquet")
        except Exception:
            continue
        s = day_scores(df, t["timezone"])
        r = runs[runs.target == name].sort_values("run")
        if s.empty or r.empty:
            continue
        day, row = s.index[-1], s.iloc[-1]
        txt = f"{label} {day:%d %b}: RMSE {row.ours:.0f}"
        if pd.notna(row.tso):
            txt += f" vs TSO {row.tso:.0f} ({row.ours / row.tso:.2f}x)"
        lines.append(txt + f" · {r.model.iloc[-1]}")
        last = r.run.iloc[-1]
        if now - last > pd.Timedelta(hours=36):
            flags.append(f"{label}: no published run since {last:%d %b %H:%M} UTC")
        if len(r) >= 2:  # an input group that silently dropped out (the 22 Nov WN3 lesson)
            gone = set(r.features.iloc[-2].split(",")) - set(r.features.iloc[-1].split(","))
            if gone and r.model.iloc[-1] == r.model.iloc[-2]:
                flags.append(
                    f"{label}: inputs missing in last run: {', '.join(sorted(gone))[:200]}"
                )
    return "\n".join(
        [
            f"open-predico · {now:%a %d %b}",
            *lines,
            "",
            *(["⚠️ " + f for f in flags] or ["✅ no warnings"]),
        ]
    )


# --- Sending ----------------------------------------------------------------------------------
def call(method: str, **params) -> dict:
    """One Bot API call; errors carry Telegram's description, never the URL (it holds the token)."""
    resp = requests.post(API.format(os.environ["TELEGRAM_TOKEN"], method), json=params, timeout=30)
    body = resp.json()
    if not body.get("ok"):
        raise RuntimeError(f"Telegram {method} failed: {body.get('description')}")
    return body["result"]


def send_text(text: str) -> None:
    call("sendMessage", chat_id=os.environ["TELEGRAM_CHAT_ID"], text=text[:4096])


def send_digest(now: pd.Timestamp | None = None) -> None:
    send_text(digest(now or pd.Timestamp.now(tz="UTC")))
    print("digest sent")


# --- Webhook ----------------------------------------------------------------------------------
def webhook_secret(token: str) -> str:
    """Telegram echoes this in X-Telegram-Bot-Api-Secret-Token on every webhook call. Derived
    from the bot token, so it needs no secret of its own."""
    return hmac.new(token.encode(), b"open-predico webhook", hashlib.sha256).hexdigest()[:64]


def valid_secret(header: str | None, token: str) -> bool:
    return header is not None and hmac.compare_digest(header, webhook_secret(token))


def messages(update: dict, chat_id: str) -> list[tuple[str, str]]:
    """(type, text) of the update's message if it comes from `chat_id`; anything else ignored."""
    m = update.get("message") or {}
    if str(m.get("chat", {}).get("id")) != str(chat_id) or not m.get("text"):
        return []
    return [("text", m["text"].strip())]


def handle(update: dict) -> None:
    """'details': send the full digest. Anything else: store it in the
    private inbox for the factory to pick up later and acknowledge. Nothing is executed."""
    now = pd.Timestamp.now(tz="UTC")
    got = messages(update, os.environ.get("TELEGRAM_CHAT_ID", ""))  # unset: setup not done
    if not got:
        return
    notes = [(k, t) for k, t in got if t.lower() not in ("details", "d", "/details")]
    if len(notes) < len(got):
        send_text(digest(now))
    if notes:
        try:
            inbox = hf.download(*INBOX)
        except Exception:  # first message
            inbox = pd.DataFrame(columns=["time", "type", "text"])
        new = pd.DataFrame([{"time": now, "type": k, "text": t} for k, t in notes])
        hf.upload(pd.concat([inbox, new], ignore_index=True), INBOX[0], INBOX[1], "Telegram inbox")
        send_text(f"Noted ({len(notes)}). Stored for the next review, nothing was run.")
