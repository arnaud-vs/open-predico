"""Run experiments of configs/experiments.toml on a Modal L4 GPU instead of the laptop.

Configs run one after another on the GPU (ensembles locally, from what came back); predictions
and `config.toml` land in `<out>/<product>/<config>/` as with `evaluation.experiment`. Needs the
`open-predico` Modal secret (HF_TOKEN) for the private WeatherNext group.

    uv run --with modal modal run src/openpredico/evaluation/modal_app.py --experiment X \
        [--only config1,config2] [--out predictions]
"""

from pathlib import Path

import modal

image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_sync(extras=["t0", "chronos", "timesfm"])
    .uv_pip_install("h2ofm==0.43.1")  # TimeH2O: not an extra (models/tsfm/timeh2o.py)
    .add_local_python_source("openpredico")
    .add_local_dir("configs", "/configs")
)
app = modal.App("open-predico-experiment", image=image)


@app.function(gpu="L4", timeout=4 * 3600, secrets=[modal.Secret.from_name("open-predico")])
def run(c: dict) -> dict[str, bytes]:
    from openpredico.evaluation.experiment import launch

    out = Path("/tmp/out")
    launch(c, out, device="cuda")
    return {p.name: p.read_bytes() for p in (out / c["product"] / c["name"]).iterdir()}


@app.local_entrypoint()
def main(experiment: str, only: str = "", out: str = "predictions"):
    from openpredico.evaluation.experiment import expand, launch

    configs = [c for c in expand(experiment) if not only or c["name"] in only.split(",")]
    for c in sorted(configs, key=lambda c: "members" in c):  # ensembles after their members
        if "members" in c:
            launch(c, Path(out))
            continue
        where = Path(out) / c["product"] / c["name"]
        where.mkdir(parents=True, exist_ok=True)
        for name, data in run.remote(c).items():
            (where / name).write_bytes(data)
        print("saved", where)
