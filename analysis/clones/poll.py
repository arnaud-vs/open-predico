"""Append GitHub's daily clone counts for this repo to clones.csv (gitignored).

GitHub keeps only the last 14 days, so run this at least weekly. Needs a fine-grained token for
this repo with "Administration: read-only", from $CLONE_TOKEN or the macOS keychain:

    security add-generic-password -a "$USER" -s open-predico-clones -w   # prompts for it

Runs daily in .github/workflows/clones.yml with --hf: the CSV lives in the private HF dataset
open-predico/repo-stats (created on first run), downloaded before and uploaded after.
"""

import csv
import json
import os
import subprocess
import sys
import urllib.request
from pathlib import Path

REPO = "arnaud-vs/open-predico"
CSV = Path(__file__).with_name("clones.csv")
HF_REPO, HF_PATH = "open-predico/repo-stats", "clones.csv"
KEYCHAIN = ["security", "find-generic-password", "-s", "open-predico-clones", "-w"]


def main(hf=False):
    if hf:
        from huggingface_hub import HfApi, hf_hub_download

        api = HfApi()
        api.create_repo(HF_REPO, repo_type="dataset", private=True, exist_ok=True)
        if api.file_exists(HF_REPO, HF_PATH, repo_type="dataset"):
            CSV.write_bytes(
                Path(hf_hub_download(HF_REPO, HF_PATH, repo_type="dataset")).read_bytes()
            )
    token = (
        os.environ.get("CLONE_TOKEN")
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
    if hf:
        api.upload_file(
            path_or_fileobj=CSV,
            path_in_repo=HF_PATH,
            repo_id=HF_REPO,
            repo_type="dataset",
            commit_message=f"clones up to {max(rows)}",
        )


if __name__ == "__main__":
    main(hf="--hf" in sys.argv)
