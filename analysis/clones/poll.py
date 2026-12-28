"""Append GitHub's daily clone counts for this repo to clones.csv (gitignored).

GitHub keeps only the last 14 days, so run this at least weekly. Needs a fine-grained token for
this repo with "Administration: read-only", from $GITHUB_TOKEN or the macOS keychain:

    security add-generic-password -a "$USER" -s open-predico-clones -w   # prompts for it

Daily at 09:00, via `crontab -e`:

    0 9 * * * cd <repo> && python3 analysis/clones/poll.py >> analysis/clones/poll.log 2>&1
"""

import csv
import json
import os
import subprocess
import urllib.request
from pathlib import Path

REPO = "arnaud-vs/open-predico"
CSV = Path(__file__).with_name("clones.csv")
KEYCHAIN = ["security", "find-generic-password", "-s", "open-predico-clones", "-w"]


def main():
    token = (
        os.environ.get("GITHUB_TOKEN")
        or subprocess.run(KEYCHAIN, capture_output=True, text=True, check=True).stdout.strip()
    )
    req = urllib.request.Request(
        f"https://api.github.com/repos/{REPO}/traffic/clones",
        headers={"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json"},
    )
    with urllib.request.urlopen(req, timeout=30) as r:
        clones = json.load(r)["clones"]
    rows = {}
    if CSV.exists():
        with CSV.open() as f:
            rows = {r["date"]: r for r in csv.DictReader(f)}
    for c in clones:  # newer polls overwrite: today's count is partial
        day = c["timestamp"][:10]
        rows[day] = {"date": day, "count": c["count"], "uniques": c["uniques"]}
    with CSV.open("w", newline="") as f:
        w = csv.DictWriter(f, ["date", "count", "uniques"])
        w.writeheader()
        w.writerows(rows[d] for d in sorted(rows))
    print(f"{len(rows)} days in {CSV.name}, latest {max(rows, default='-')}")


if __name__ == "__main__":
    main()
