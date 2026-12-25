# Telegram human in the loop

`live/feedback/telegram.py` sends a daily digest at 08:00 Brussels: the last closed day's RMSE per target
vs the TSO, the live model, and warnings (no recent run, an input group that dropped out). Reply
`details` to get it again; any other message is stored in `live-private/inbox/telegram.parquet`
and acknowledged. Messages are never executed. Modal app `open-predico-telegram`
(`live/feedback/modal_app.py`), separate from submissions. (WhatsApp was tried first, 2026-12-14:
Meta's test numbers stayed `PENDING` and Twilio needs a KYC review before it sends.)

## Setup (~10 min)

1. Telegram → **@BotFather** → `/newbot` → pick a name and a username ending in `bot`. Copy the
   token. Add it to the Modal secret `open-predico` as `TELEGRAM_TOKEN`.
2. Open your new bot in Telegram and send it `/start`.
3. Deploy, then run setup: it prints your chat id and connects the webhook.
   ```bash
   uv run --with modal modal deploy src/openpredico/live/feedback/modal_app.py
   uv run --with modal modal run src/openpredico/live/feedback/modal_app.py::setup
   ```
4. Add the printed chat id to the secret as `TELEGRAM_CHAT_ID`. Test:
   ```bash
   uv run --with modal modal run src/openpredico/live/feedback/modal_app.py::digest
   ```

Security: Telegram sends a per-bot secret header with every webhook call (derived from the token,
`telegram.webhook_secret`); other requests are refused, and messages from any chat but
`TELEGRAM_CHAT_ID` are ignored. Revoke: `/revoke` at @BotFather, or stop the Modal app.
