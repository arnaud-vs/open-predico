"""Elia most-recent PV forecast archive on Modal (live/archive/elia_mr.py).

Every 15 min a snapshot goes to the Modal Volume `elia-mr` (no Hugging Face commit per
snapshot: HF rate-limits commits). Each run also uploads every complete UTC day not uploaded
yet, one commit per day, to `benchmark/archive/elia_mr/`.
Deploy:  uv run --with modal modal deploy src/openpredico/live/archive/modal_app.py
Secrets: `open-predico` (HF_TOKEN).
"""

import modal

image = (
    modal.Image.debian_slim(python_version="3.12").uv_sync().add_local_python_source("openpredico")
)
app = modal.App(
    "open-predico-elia-mr", image=image, secrets=[modal.Secret.from_name("open-predico")]
)
vol = modal.Volume.from_name("elia-mr", create_if_missing=True)
ROOT = "/vol"


# Elia refreshes ods210 about every 15 min; a few minutes past each quarter
@app.function(schedule=modal.Cron("7,22,37,52 * * * *"), volumes={ROOT: vol}, timeout=300)
def archive() -> None:
    from pathlib import Path

    import pandas as pd

    from openpredico.data import hf
    from openpredico.live.archive import elia_mr

    now = pd.Timestamp.now(tz="UTC").floor("min")
    day_dir = Path(ROOT, f"{now:%Y-%m-%d}")
    day_dir.mkdir(exist_ok=True)
    elia_mr.snapshot(now).to_parquet(day_dir / f"{now:%H%M}.parquet")
    print(f"snapshot {now:%Y-%m-%d %H:%M}Z")
    for d in sorted(Path(ROOT).iterdir()):
        done = Path(ROOT, "uploaded", d.name)
        if d.name in ("uploaded", f"{now:%Y-%m-%d}") or done.exists():
            continue
        df = pd.concat(pd.read_parquet(f) for f in sorted(d.glob("*.parquet")))
        hf.upload(df, "benchmark", f"archive/elia_mr/{d.name}.parquet", f"Elia MR {d.name}")
        done.parent.mkdir(exist_ok=True)
        done.touch()
        print(f"uploaded {d.name}: {df.fetched.nunique()} snapshots")
    vol.commit()
