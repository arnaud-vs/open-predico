"""The lab's line to the maintainer (Telegram, through the Modal app's `notify`; no token here).

    python lab/notify.py send "text" [--urgent] [--dry-run]  # agent: urgent = emergency / big idea
    python lab/notify.py inbox                             # agent: the maintainer's replies to you
    python lab/notify.py checkin --hour 3 [--dry-run]      # launcher: scheduled update, all agents
    python lab/notify.py start --model M --hours 24 [--dry-run]   # launcher: preflight + setup

Agents send only --urgent messages (at most one per URGENT_GAP each); the scheduled updates
(hours 1, 3, 6, 12, 18, 24) are the launcher's, built from each agent's lab/<agent>/STATUS.md,
its Modal spend and its tokens. Replies: the maintainer writes "<agent>: ..." or "all: ..." to
the bot, which stores them (live-private inbox); `inbox` shows the new ones since the last look.
Messages carry scores and descriptions only: never secrets, never forecast values.
"""

import argparse
import csv
import os
import subprocess
import sys
import time
from pathlib import Path

AGENTS = ("be-d1", "es-energy", "es-price")
URGENT_GAP = 2 * 3600  # seconds between an agent's urgent messages
REPO = Path(__file__).resolve().parents[1]
HOME = Path(os.environ.get("LAB_HOME", Path.home() / "dev" / "open-predico-lab"))
LEDGER = HOME / "ledger"


def deliver(text: str, dry_run: bool) -> None:
    if dry_run:
        print(f"--- would send ({len(text)} chars) ---\n{text}")
        return
    cmd = ["uv", "run", "--with", "modal", "modal", "run", f"{REPO}/lab/modal_lab.py::notify",
           "--text", text]  # fmt: skip
    subprocess.run(cmd, check=True, cwd=REPO, capture_output=True, text=True)
    print("sent")


def sums(agent: str) -> tuple[float, int, float]:
    """(Modal $ spent, Claude tokens, Claude API-equivalent $) from the ledger."""
    usd = tokens = api = 0.0
    if (p := LEDGER / f"{agent}-costs.csv").exists():
        usd = sum(float(r["cost"]) for r in csv.DictReader(p.open()))
    if (p := LEDGER / f"{agent}-tokens.csv").exists():
        for r in csv.DictReader(p.open()):
            tokens += sum(int(r[k]) for k in ("input", "output", "cache_read", "cache_creation"))
            api += float(r["cost_usd"] or 0)
    return usd, int(tokens), api


def checkin(hour: int, dry_run: bool) -> None:
    lines = [f"open-predico lab · hour {hour}"]
    for a in AGENTS:
        status = HOME / a / "lab" / a / ("REPORT.md" if hour >= 24 else "STATUS.md")
        body = status.read_text().strip() if status.exists() else "(no status yet)"
        usd, tokens, api = sums(a)
        lines += ["", f"[{a}] Modal ${usd:.2f} · {tokens / 1e6:.1f}M tokens (API-eq ${api:.0f})",
                  body[:900]]  # fmt: skip
    if hour == 1:
        lines += [
            "",
            "Reply with your /usage %, so the token cap can be calibrated (lab/README.md).",
        ]
    deliver("\n".join(lines), dry_run)


def preflight() -> list[tuple[str, bool, str]]:
    """(check, ok, detail) for the start message. Costs a few cents (one tiny Modal call)."""
    import json

    checks = []
    guard = REPO / "lab" / "guard.py"
    for cmd in (
        "modal deploy src/openpredico/live/submission/modal_app.py",
        "git push origin main",
    ):
        p = subprocess.run([sys.executable, str(guard)], input=json.dumps(
            {"tool_name": "Bash", "tool_input": {"command": cmd}}), capture_output=True, text=True,
            env={**os.environ, "LAB_HOME": str(HOME)})  # fmt: skip
        checks.append((f"hook blocks `{cmd.split()[0]} {cmd.split()[1]}`", p.returncode == 2, ""))
    try:
        import pandas as pd

        from openpredico.evaluation import holdout

        os.environ["OPENPREDICO_LAB"] = "1"
        try:
            holdout.check([pd.Timestamp("2026-11-15", tz="UTC")], "preflight")
            checks.append(("holdout guard active", False, "did not raise"))
        except PermissionError:
            checks.append(("holdout guard active", True, ""))
    except Exception as e:  # noqa: BLE001
        checks.append(("holdout guard active", False, type(e).__name__))
    try:
        from huggingface_hub import HfApi

        private = HfApi().repo_info("open-predico/lab", repo_type="dataset").private
        checks.append(("HF open-predico/lab reachable and private", bool(private),
                       "" if private else "NOT private"))  # fmt: skip
    except Exception as e:  # noqa: BLE001
        checks.append(("HF open-predico/lab reachable and private", False, type(e).__name__))
    run = subprocess.run(["uv", "run", "--with", "modal", "modal", "run",
                          f"{REPO}/lab/modal_lab.py::ping"], cwd=REPO, capture_output=True,
                         text=True, timeout=600)  # fmt: skip
    checks.append(
        (
            "Modal lab app reachable",
            run.returncode == 0,
            ""
            if run.returncode == 0
            else run.stderr.strip().splitlines()[-1][:120]
            if run.stderr
            else "failed",
        )
    )
    sec = subprocess.run(["uv", "run", "--with", "modal", "modal", "secret", "list"], cwd=REPO,
                         capture_output=True, text=True, timeout=120)  # fmt: skip
    checks.append(("Modal secret open-predico-lab exists", "open-predico-lab" in sec.stdout, ""))
    return checks


def start(model: str, hours: int, dry_run: bool) -> None:
    """One message before the agents start: the setup and the preflight. Exit 1 on a failure
    (the launcher then doesn't start the agents)."""
    import pandas as pd

    t0 = pd.Timestamp(float(os.environ.get("LAB_START", time.time())), unit="s", tz="UTC")
    t1 = t0 + pd.Timedelta(hours=hours)
    bxl = lambda t: t.tz_convert("Europe/Brussels").strftime("%a %d %b %H:%M")  # noqa: E731
    checks = preflight()
    ok = all(c[1] for c in checks)
    cap = (LEDGER / "token_cap").read_text().strip() if (LEDGER / "token_cap").exists() else "?"
    lines = [f"open-predico lab · {'ready, starting' if ok else 'PREFLIGHT FAILED, not started'}",
             f"start {t0:%Y-%m-%d %H:%M} UTC ({bxl(t0)} Brussels)",
             f"end   {t1:%Y-%m-%d %H:%M} UTC ({bxl(t1)} Brussels)",
             f"model {model}", ""]  # fmt: skip
    lines += [f"{a}: branch lab/{a}, worktree {HOME / a}" for a in AGENTS]
    lines += ["", f"Modal budget $3.33 per agent; token cap {int(cap) / 1e6:.0f}M per agent"
              if cap.isdigit() else f"token cap {cap}",
              "updates at hours 1, 3, 6, 12, 18, 24 (hour 1: reply with your /usage %)", "",
              "preflight:"]  # fmt: skip
    lines += [f"{'✅' if c[1] else '❌'} {c[0]}{' (' + c[2] + ')' if c[2] else ''}" for c in checks]
    lines.append("✅ Telegram works (this message)" if ok else "")
    deliver("\n".join(lines), dry_run)
    if not ok:
        sys.exit("preflight failed: agents not started")


def send(text: str, urgent: bool, dry_run: bool) -> None:
    agent = os.environ.get("LAB_AGENT")
    if agent not in AGENTS:
        sys.exit("LAB_AGENT not set: agents only (the launcher sends the scheduled updates)")
    if not urgent:
        sys.exit("scheduled updates come from lab/<agent>/STATUS.md; send only --urgent ones")
    stamp = LEDGER / f"{agent}-urgent"
    if stamp.exists() and time.time() - stamp.stat().st_mtime < URGENT_GAP and not dry_run:
        sys.exit("an urgent message went out less than 2 h ago; note it in STATUS.md instead")
    deliver(f"[lab {agent}] {text}", dry_run)
    if not dry_run:
        LEDGER.mkdir(parents=True, exist_ok=True)
        stamp.touch()


def inbox() -> None:
    import pandas as pd

    from openpredico.data import hf

    agent = os.environ.get("LAB_AGENT", "")
    start = pd.Timestamp(float(os.environ.get("LAB_START", "0")), unit="s", tz="UTC")
    seen_file = LEDGER / f"{agent or 'all'}-inbox-seen"
    seen = pd.Timestamp(seen_file.read_text().strip()) if seen_file.exists() else start
    try:
        df = hf.download("live-private", "inbox/telegram.parquet")
    except Exception:  # noqa: BLE001  nothing stored yet
        print("no replies")
        return
    df["time"] = pd.to_datetime(df.time, utc=True)
    df = df[df.time > max(seen, start)]
    low = df.text.str.lower().str.strip()
    mine = df[low.str.startswith((f"{agent}:", "all:")) if agent else low.notna()]
    for _, r in mine.iterrows():
        print(f"{r.time:%Y-%m-%d %H:%M} UTC: {r.text}")
    print(f"{len(mine)} new replies")
    if len(df):
        LEDGER.mkdir(parents=True, exist_ok=True)
        seen_file.write_text(str(df.time.max()))


def main() -> None:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="what", required=True)
    s = sub.add_parser("send")
    s.add_argument("text")
    s.add_argument("--urgent", action="store_true")
    s.add_argument("--dry-run", action="store_true")
    c = sub.add_parser("checkin")
    c.add_argument("--hour", type=int, required=True)
    c.add_argument("--dry-run", action="store_true")
    sub.add_parser("inbox")
    st = sub.add_parser("start")
    st.add_argument("--model", required=True)
    st.add_argument("--hours", type=int, default=24)
    st.add_argument("--dry-run", action="store_true")
    a = p.parse_args()
    if a.what == "send":
        send(a.text, a.urgent, a.dry_run)
    elif a.what == "checkin":
        checkin(a.hour, a.dry_run)
    elif a.what == "start":
        start(a.model, a.hours, a.dry_run)
    else:
        inbox()


if __name__ == "__main__":
    main()
