"""Append GitHub's daily clone counts for this repo to clones.csv (gitignored).

GitHub keeps only the last 14 days, so run this at least weekly. Needs the GitHub CLI logged in
with push access (`brew install gh && gh auth login`). Daily at 09:00, via `crontab -e`:

    0 9 * * * cd <repo> && python3 analysis/clones/poll.py >> analysis/clones/poll.log 2>&1
"""

import csv
import json
import shutil
import subprocess
from pathlib import Path

REPO = "arnaud-vs/open-predico"
CSV = Path(__file__).with_name("clones.csv")


def main():
    gh = shutil.which("gh") or "/opt/homebrew/bin/gh"
    api = [gh, "api", f"repos/{REPO}/traffic/clones"]
    out = subprocess.run(api, capture_output=True, text=True, check=True)
    rows = {}
    if CSV.exists():
        with CSV.open() as f:
            rows = {r["date"]: r for r in csv.DictReader(f)}
    for c in json.loads(out.stdout)["clones"]:  # newer polls overwrite: today's count is partial
        day = c["timestamp"][:10]
        rows[day] = {"date": day, "count": c["count"], "uniques": c["uniques"]}
    with CSV.open("w", newline="") as f:
        w = csv.DictWriter(f, ["date", "count", "uniques"])
        w.writeheader()
        w.writerows(rows[d] for d in sorted(rows))
    print(f"{len(rows)} days in {CSV.name}, latest {max(rows, default='-')}")


if __name__ == "__main__":
    main()
