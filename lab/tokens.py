"""Claude token ledger of the lab: one row per headless session (`claude -p --output-format json`).

    python lab/tokens.py record <agent> <result.json> <iteration> <start_epoch>   # launcher
    python lab/tokens.py totals                                                  # lab/tokens.sh

`total_cost_usd` is Claude Code's API-equivalent cost, not what a subscription is charged; it
and the token counts are what the cap (TOKEN_CAP, $LAB_HOME/ledger/token_cap) is calibrated on.
"""

import csv
import json
import os
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

HOME = Path(os.environ.get("LAB_HOME", Path.home() / "dev" / "open-predico-lab"))
LEDGER = HOME / "ledger"
COLS = ["time", "elapsed_h", "agent", "iteration", "session", "turns", "input", "output",
        "cache_read", "cache_creation", "cost_usd", "error"]  # fmt: skip
KINDS = ("input", "output", "cache_read", "cache_creation")


def row(agent: str, result: dict, iteration: int, start: float) -> dict:
    u = result.get("usage") or {}
    return {
        "time": datetime.now(UTC).isoformat(timespec="seconds"),
        "elapsed_h": f"{(time.time() - start) / 3600:.2f}",
        "agent": agent,
        "iteration": iteration,
        "session": result.get("session_id", ""),
        "turns": result.get("num_turns", ""),
        "input": int(u.get("input_tokens", 0)),
        "output": int(u.get("output_tokens", 0)),
        "cache_read": int(u.get("cache_read_input_tokens", 0)),
        "cache_creation": int(u.get("cache_creation_input_tokens", 0)),
        "cost_usd": f"{float(result.get('total_cost_usd') or 0):.4f}",
        "error": "yes" if result.get("is_error") else "",
    }


def record(agent: str, path: str, iteration: int, start: float) -> None:
    try:
        result = json.loads(Path(path).read_text())
    except (OSError, json.JSONDecodeError):
        result = {"is_error": True}  # crashed session: no usage known
    r = row(agent, result, iteration, start)
    p = LEDGER / f"{agent}-tokens.csv"
    p.parent.mkdir(parents=True, exist_ok=True)
    new = not p.exists()
    with p.open("a", newline="") as f:
        w = csv.DictWriter(f, COLS)
        if new:
            w.writeheader()
        w.writerow(r)
    print(f"{agent} session {iteration}: {sum(r[k] for k in KINDS) / 1e6:.2f}M tokens, "
          f"API-eq ${r['cost_usd']}")  # fmt: skip


def totals() -> None:
    cap = (LEDGER / "token_cap").read_text().strip() if (LEDGER / "token_cap").exists() else "?"
    print(f"{'agent':10} {'sessions':>8} {'input':>9} {'output':>9} {'cache_rd':>10} "
          f"{'cache_wr':>9} {'total':>10} {'API-eq$':>8}   cap {cap}/agent")  # fmt: skip
    grand, grand_usd = [0] * 6, 0.0
    for p in sorted(LEDGER.glob("*-tokens.csv")):
        rows = list(csv.DictReader(p.open()))
        s = [sum(int(r[k]) for r in rows) for k in KINDS]
        usd = sum(float(r["cost_usd"]) for r in rows)
        vals = [len(rows), *s, sum(s)]
        grand = [g + v for g, v in zip(grand, vals, strict=True)]
        grand_usd += usd
        print(f"{p.name[:-11]:10} {vals[0]:>8} " + " ".join(f"{v / 1e6:>8.2f}M" for v in vals[1:])
              + f" {usd:>8.2f}")  # fmt: skip
    print(f"{'all':10} {grand[0]:>8} " + " ".join(f"{v / 1e6:>8.2f}M" for v in grand[1:])
          + f" {grand_usd:>8.2f}")  # fmt: skip


if __name__ == "__main__":
    if sys.argv[1] == "record":
        record(sys.argv[2], sys.argv[3], int(sys.argv[4]), float(sys.argv[5]))
    else:
        totals()
