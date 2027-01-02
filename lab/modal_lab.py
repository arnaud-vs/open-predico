"""The lab's compute on Modal: run one command from the agent's worktree on CPU or an L4 GPU.

    uv run --with modal modal run lab/modal_lab.py --agent be-d1 --cmd "python lab/be-d1/x.py" \
        [--kind cpu|gpu] [--minutes 30]

Run from the agent's worktree root: its code (src/, configs/, lab/, anything not ignored) is
mounted at /work, the image has its pyproject's deps (extras ml, chronos, t0). The command gets
OPENPREDICO_LAB=1 and LAB_OUT=/tmp/out: files written there come back to
$LAB_HOME/data/<agent>/jobs/<job>/ and go to the private HF dataset open-predico/lab under
<agent>/jobs/<job>/.

Budget: $10 over 3 agents (CAP each), from the ledger $LAB_HOME/ledger/<agent>-costs.csv.
A job is refused if its worst case (`minutes` at the rate) would pass the cap; it is killed at
`minutes`. Cost = wall time of the call (startup included, so slightly high) x the rate below.
Secrets: Modal secret `open-predico-lab` (HF_TOKEN; ESIOS_TOKEN, ENTSOE_API_KEY if wanted).
"""

import csv
import io
import os
import subprocess
import tarfile
import time
from datetime import UTC, datetime
from pathlib import Path

import modal

AGENTS = ("be-d1", "es-energy", "es-price")
CAP = 10.0 / len(AGENTS)  # USD per agent
CORES, MEM_GIB = 4, 16
# Modal list prices (2026-12): CPU core $0.0000131/s, memory $0.00000222/GiB/s, L4 $0.000222/s
RATE = {
    "cpu": CORES * 0.0000131 + MEM_GIB * 0.00000222,  # ~$0.32/h
    "gpu": 0.000222 + CORES * 0.0000131 + MEM_GIB * 0.00000222,  # ~$1.12/h
}
MAX_MINUTES = 180
# LAB_MODAL_SECRET: tests only (a dummy secret); agents can't set it (lab/guard.py)
LAB_SECRET = modal.Secret.from_name(os.environ.get("LAB_MODAL_SECRET", "open-predico-lab"))
# dot dirs (.git, .venv, caches) and data never ship with a job
IGNORE = [".*", "**/.*", "**/__pycache__", "**/*.parquet", "**/*.pt", "**/*.log", "predictions",
          "lab/out", "lab/**/data", "analysis/out", "**/node_modules"]  # fmt: skip

image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_sync(extras=["ml", "chronos", "t0"])
    .env({"PYTHONPATH": "/work/src", "OPENPREDICO_LAB": "1"})
    .add_local_dir(".", "/work", ignore=IGNORE)
)
light = modal.Image.debian_slim(python_version="3.12").uv_pip_install("requests")
app = modal.App("open-predico-lab")


def _run(agent: str, cmd: str, job: str, threads: int) -> dict:
    out = Path("/tmp/out")
    out.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "LAB_OUT": str(out), "LAB_AGENT": agent, "OMP_NUM_THREADS": str(threads)}
    env["MKL_NUM_THREADS"] = env["OMP_NUM_THREADS"]
    p = subprocess.run(cmd, shell=True, cwd="/work", env=env, capture_output=True, text=True)
    log = (p.stdout + p.stderr)[-6000:]
    files = [f for f in out.rglob("*") if f.is_file()]
    uploaded = bool(files and os.environ.get("HF_TOKEN"))
    if uploaded:
        from huggingface_hub import HfApi

        HfApi().upload_folder(
            folder_path=str(out), path_in_repo=f"{agent}/jobs/{job}", repo_id="open-predico/lab",
            repo_type="dataset", commit_message=f"lab {agent} job {job}",
        )  # fmt: skip
    buf = io.BytesIO()
    if sum(f.stat().st_size for f in files) < 200 * 2**20:  # bigger: from HF only
        with tarfile.open(fileobj=buf, mode="w:gz") as tar:
            tar.add(out, arcname=".")
    return {
        "returncode": p.returncode,
        "log": log,
        "files": len(files),
        "tar": buf.getvalue(),
        "uploaded": uploaded,
    }


@app.function(image=image, cpu=CORES, memory=MEM_GIB * 1024, timeout=MAX_MINUTES * 60,
              secrets=[LAB_SECRET])  # fmt: skip
def cpu_job(agent: str, cmd: str, job: str) -> dict:
    return _run(agent, cmd, job, CORES)


@app.function(image=image, gpu="L4", cpu=CORES, memory=MEM_GIB * 1024,
              timeout=MAX_MINUTES * 60, secrets=[LAB_SECRET])  # fmt: skip
def gpu_job(agent: str, cmd: str, job: str) -> dict:
    return _run(agent, cmd, job, CORES)


@app.function(image=light, secrets=[modal.Secret.from_name("open-predico")], timeout=60)
def notify(text: str) -> None:
    """One Telegram message to the maintainer (lab/notify.py only; the URL holds the token)."""
    import requests

    url = f"https://api.telegram.org/bot{os.environ['TELEGRAM_TOKEN']}/sendMessage"
    r = requests.post(url, json={"chat_id": os.environ["TELEGRAM_CHAT_ID"], "text": text[:4096]},
                      timeout=30)  # fmt: skip
    if not r.json().get("ok"):
        raise RuntimeError(f"Telegram failed: {r.json().get('description')}")


@app.function(image=light, timeout=60)
def ping() -> str:
    """Preflight (lab/notify.py start): the lab app runs."""
    return "ok"


def ledger(agent: str) -> Path:
    home = Path(os.environ.get("LAB_HOME", Path.home() / "dev" / "open-predico-lab"))
    return home / "ledger" / f"{agent}-costs.csv"


def spent(agent: str) -> float:
    p = ledger(agent)
    if not p.exists():
        return 0.0
    with p.open() as f:
        return sum(float(r["cost"]) for r in csv.DictReader(f))


@app.local_entrypoint()
def main(agent: str, cmd: str, kind: str = "cpu", minutes: int = 30):
    if agent not in AGENTS or kind not in RATE:
        raise SystemExit(f"agent in {AGENTS}, kind in {list(RATE)}")
    if os.environ.get("LAB_AGENT", agent) != agent:
        raise SystemExit("an agent runs jobs on its own budget only")
    minutes = max(1, min(minutes, MAX_MINUTES))
    used, worst = spent(agent), minutes * 60 * RATE[kind]
    if used + worst > CAP:
        raise SystemExit(
            f"budget: ${used:.2f} of ${CAP:.2f} spent; a {minutes}-min {kind} job could cost "
            f"${worst:.2f}. Use fewer minutes, CPU, or stop using Modal."
        )
    job = datetime.now(UTC).strftime("%Y%m%dT%H%M%S")
    fn = (cpu_job if kind == "cpu" else gpu_job).with_options(timeout=minutes * 60)
    t0, res, err = time.time(), None, ""
    try:
        res = fn.remote(agent, cmd, job)
    except Exception as e:  # noqa: BLE001  timeout or crash: still billed
        err = f"{type(e).__name__}: {e}"[:300]
    secs = time.time() - t0
    cost = secs * RATE[kind]
    p = ledger(agent)
    p.parent.mkdir(parents=True, exist_ok=True)
    new = not p.exists()
    with p.open("a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["time", "agent", "job", "kind", "minutes", "seconds", "cost", "rc", "cmd"])
        rc = res["returncode"] if res else "error"
        w.writerow([job, agent, job, kind, minutes, round(secs), round(cost, 4), rc, cmd[:200]])
    if res and res["tar"]:
        dest = p.parent.parent / "data" / agent / "jobs" / job
        dest.mkdir(parents=True, exist_ok=True)
        with tarfile.open(fileobj=io.BytesIO(res["tar"]), mode="r:gz") as tar:
            tar.extractall(dest, filter="data")
        hf = f"; HF open-predico/lab {agent}/jobs/{job}" if res.get("uploaded") else ""
        print(f"outputs: {dest} ({res['files']} files{hf})")
    if res:
        print(res["log"])
    print(f"job {job}: {kind} {secs:.0f} s, ${cost:.3f}; spent ${used + cost:.2f} of ${CAP:.2f}"
          + (f"; failed: {err}" if err else f"; exit {res['returncode']}"))  # fmt: skip
