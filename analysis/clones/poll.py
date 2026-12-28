"""Append GitHub's daily clone and page-view counts for this repo to clones.csv and views.csv
(gitignored).

GitHub keeps only the last 14 days, so run this at least weekly. Needs a fine-grained token for
this repo with "Administration: read-only", from $CLONE_TOKEN or the macOS keychain:

    security add-generic-password -a "$USER" -s open-predico-clones -w   # prompts for it

Runs daily in .github/workflows/clones.yml with --hf: the CSVs live in the public HF dataset
open-predico/repo-stats, downloaded before and uploaded after; the dashboard's Stats tab reads it.
"""

import csv
import json
import os
import subprocess
import sys
import urllib.request
from pathlib import Path

REPO = "arnaud-vs/open-predico"
KINDS = ("clones", "views")  # GitHub traffic endpoints, one CSV each
HERE = Path(__file__).parent
HF_REPO = "open-predico/repo-stats"
KEYCHAIN = ["security", "find-generic-password", "-s", "open-predico-clones", "-w"]


def merge(path, counts):  # newer polls overwrite: today's count is partial
    rows = {}
    if path.exists():
        with path.open() as f:
            rows = {r["date"]: r for r in csv.DictReader(f)}
    for c in counts:
        day = c["timestamp"][:10]
        rows[day] = {"date": day, "count": c["count"], "uniques": c["uniques"]}
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, ["date", "count", "uniques"])
        w.writeheader()
        w.writerows(rows[d] for d in sorted(rows))
    print(f"{len(rows)} days in {path.name}, latest {max(rows, default='-')}")


def main(hf=False):
    token = (
        os.environ.get("CLONE_TOKEN")
        or subprocess.run(KEYCHAIN, capture_output=True, text=True, check=True).stdout.strip()
    )
    if hf:
        from huggingface_hub import HfApi, hf_hub_download

        api = HfApi()
        api.create_repo(HF_REPO, repo_type="dataset", exist_ok=True)
        api.update_repo_settings(HF_REPO, private=False, repo_type="dataset")
    for kind in KINDS:
        path = HERE / f"{kind}.csv"
        if hf and api.file_exists(HF_REPO, path.name, repo_type="dataset"):
            src = hf_hub_download(HF_REPO, path.name, repo_type="dataset")
            path.write_bytes(Path(src).read_bytes())
        req = urllib.request.Request(
            f"https://api.github.com/repos/{REPO}/traffic/{kind}",
            headers={"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json"},
        )
        with urllib.request.urlopen(req, timeout=30) as r:
            merge(path, json.load(r)[kind])
        if hf:
            api.upload_file(
                path_or_fileobj=path,
                path_in_repo=path.name,
                repo_id=HF_REPO,
                repo_type="dataset",
                commit_message=f"{kind} update",
            )


if __name__ == "__main__":
    main(hf="--hf" in sys.argv)
