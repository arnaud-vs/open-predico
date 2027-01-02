"""Predico submission on Modal: logic in `schedule.py` / `submit.py`, this file says where/when.

Deploy:  uv run --with modal modal deploy src/openpredico/live/submission/modal_app.py
Once:    uv run --with modal modal run src/openpredico/live/submission/modal_app.py::tick
         (or ::publish); tick acts only on targets whose session is open
Secrets: Modal secret `open-predico` with ESIOS_TOKEN, ENTSOE_API_KEY, HF_TOKEN, PREDICO_EMAIL,
         PREDICO_PASSWORD, PREDICO_PLAYGROUND_URL and PREDICO_URL (live/predico.py URL_VAR picks
         one). See PLAN.md.
"""

import modal

from openpredico.live.submission.forecast import MEMBERS

image = (
    modal.Image.debian_slim(python_version="3.12")
    # weathernext: BigQuery client (~60 MB next to torch's ~600 MB), imported only when a group
    # reads WeatherNext; auth is keyless (weathernext.credentials, PLAN.md)
    .uv_sync(extras=["t0", "chronos", "weathernext"])
    .run_commands(
        'python -c "import huggingface_hub as h; '
        + "; ".join(f"h.snapshot_download('{repo}')" for _, repo in MEMBERS.values())
        + '"'
    )
    .add_local_python_source("openpredico")
    .add_local_dir("configs", "/configs")  # config.CONFIGS resolves to /configs in the container
    .add_local_dir("dashboard", "/dashboard", ignore=["data", "__pycache__"])
)
app = modal.App("open-predico", image=image, secrets=[modal.Secret.from_name("open-predico")])
# Each target's D+1 session opens the hour before its gate (Belgium 10:00, Germany 15:00, Spain
# 17:00, Predico: "CET"); Belgium also has hourly intraday challenges. One `tick` cron acts on
# whatever is open (Starter plan: 5 crons; this app uses 2, the wind-pair app 1). Madrid, Berlin
# and Brussels share UTC offsets.
# ponytail: assumes the gates follow local time in summer; check `gate_closure` in CEST.
TZ = "Europe/Madrid"


@app.function(
    schedule=modal.Cron("15,30,45 * * * *", timezone=TZ),
    cpu=1.0,
    memory=12288,  # the D+N tick peaks ~9 GB (two Chronos-3 runs, 12 days); 4 GB was OOM-killed
    timeout=1800,
    max_containers=1,  # one tick at a time: an overlapping tick queues, never submits twice
)
def tick() -> None:
    """Submit the targets in session without a run yet (:15), retry what failed (:30, :45).

    Same image as the forecast: a tick with nothing to do imports no torch and loads no model
    (seconds), so a separate light image would save little.
    """
    from openpredico.live.submission import schedule

    schedule.check_and_retry()


@app.function(
    # 15:30 and 17:30 follow the gates; 09:30 and 21:30 pick up Predico scores that land later
    schedule=modal.Cron("30 9,15,17,21 * * *", timezone=TZ),
    cpu=1.0,
    memory=2048,
    timeout=1800,
)
def publish(full: bool = False) -> None:
    """Half an hour after each gate: publish what Predico scored, then rebuild the dashboard.
    `modal run src/openpredico/live/submission/modal_app.py::publish --full` rebuilds every day."""
    import subprocess
    import sys

    from openpredico.live.publish import publish

    try:
        publish.main(full=full)
    finally:  # the dashboard refreshes even if publishing failed (it shows what is there)
        # data only: the page (app.js, index.html) is this deploy's copy, often older than main;
        # the GitHub dashboard workflow pushes the page from main
        build = [sys.executable, "/dashboard/build.py", "--upload", "--data-only"]
        subprocess.run(build, check=True)


@app.function(cpu=1.0, memory=12288, timeout=1800)  # as tick
def dry_run(only: str, dn: bool = False) -> None:
    """Forecast `only` (comma-separated targets) without submitting or uploading (no Predico
    login): `modal run src/openpredico/live/submission/modal_app.py::dry_run --only a,b [--dn]`
    (`--dn`: the D+N path outside its nightly session)."""
    from openpredico.live.submission import submit

    submit.main(dry_run=True, only=only.split(","), dn=dn)


@app.function(cpu=0.5, memory=1024, timeout=24 * 3600)
def wn3_runs(start: str = "2026-04-03", end: str = "") -> None:
    """Archive every WeatherNext 3 run for Belgium (weathernext.backfill_runs); here because only
    this app may log in to Google (WIF condition). Resumable:
    `modal run --detach src/openpredico/live/submission/modal_app.py::wn3_runs`."""
    import pandas as pd

    from openpredico.data.weather import weathernext

    weathernext.backfill_runs(start, end or pd.Timestamp.now(tz="UTC").floor("h"))
