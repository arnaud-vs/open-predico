"""Telegram human-in-the-loop on Modal: daily digest at 08:00 Brussels and the bot webhook.

Separate app with a light image (no torch): a Telegram outage never touches submissions.
Deploy:  uv run --with modal modal deploy src/openpredico/live/feedback/modal_app.py
Setup:   uv run --with modal modal run src/openpredico/live/feedback/modal_app.py::setup
Once:    uv run --with modal modal run src/openpredico/live/feedback/modal_app.py::digest
Secrets: `open-predico` (TELEGRAM_TOKEN, TELEGRAM_CHAT_ID; HF_TOKEN for the inbox).
Guide:   docs/telegram.md
"""

import modal

image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_sync()
    .uv_pip_install("fastapi[standard]")
    .add_local_python_source("openpredico")
    .add_local_dir("configs", "/configs")
)
app = modal.App(
    "open-predico-telegram", image=image, secrets=[modal.Secret.from_name("open-predico")]
)


@app.function(schedule=modal.Cron("0 8 * * *", timezone="Europe/Brussels"), timeout=600)
def digest() -> None:
    from openpredico.live.feedback import telegram

    telegram.send_digest()


@app.function(timeout=120)
def setup() -> None:
    """Print the chat ids that wrote to the bot (send it /start first), then point the bot at
    the deployed webhook. Run once after deploying."""
    import os

    from openpredico.live.feedback import telegram

    print(f"bot @{telegram.call('getMe')['username']}")
    telegram.call("deleteWebhook")  # getUpdates refuses while a webhook is set
    updates = telegram.call("getUpdates")
    print(f"{len(updates)} pending update(s)")
    chats = {u["message"]["chat"]["id"] for u in updates if "message" in u}
    for c in chats:
        print(f"chat id {c}")
    if not chats and not os.environ.get("TELEGRAM_CHAT_ID"):
        # a live webhook would swallow the next message before getUpdates sees it
        print("no message yet and no TELEGRAM_CHAT_ID: webhook left off; message the bot, rerun")
        return
    # the deployed app's URL (`modal run` would otherwise give this ephemeral run's -dev URL)
    url = modal.Function.from_name("open-predico-telegram", "webhook").get_web_url()
    telegram.call(
        "setWebhook",
        url=url,
        secret_token=telegram.webhook_secret(os.environ["TELEGRAM_TOKEN"]),
        allowed_updates=["message"],
    )
    print(f"webhook set: {url}")


@app.function(timeout=120)
@modal.asgi_app()
def webhook():
    import os

    from fastapi import BackgroundTasks, FastAPI, Request, Response

    from openpredico.live.feedback import telegram

    web = FastAPI()

    @web.post("/")
    async def receive(request: Request, tasks: BackgroundTasks) -> Response:
        sig = request.headers.get("x-telegram-bot-api-secret-token")
        if not telegram.valid_secret(sig, os.environ["TELEGRAM_TOKEN"]):
            return Response(status_code=403)
        tasks.add_task(telegram.handle, await request.json())  # answer fast, then act
        return Response(status_code=200)

    return web
