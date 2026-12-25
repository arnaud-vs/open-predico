"""Run `openpredico.evaluation.experiment` on a Modal L4 GPU instead of the laptop.

Same arguments as the experiment (device is forced to cuda); predictions come back to
`<out>/<config>/<target>.parquet` locally. Needs the `open-predico` Modal secret (HF_TOKEN) for
the private WeatherNext group.

    uv run --with modal modal run src/openpredico/evaluation/modal_app.py \
        --config X --repo Y --context-days 90 --out predictions [--targets T] [--origin 3h]
"""

from pathlib import Path

import modal

image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_sync(extras=["t0", "chronos"])
    .add_local_python_source("openpredico")
    .add_local_dir("configs", "/configs")
)
app = modal.App("open-predico-experiment", image=image)


@app.function(gpu="L4", timeout=4 * 3600, secrets=[modal.Secret.from_name("open-predico")])
def run(config: str, repo: str, context_days: int, targets: str, origin: str) -> dict[str, bytes]:

    from openpredico.evaluation.experiment import run as experiment

    out = Path("/tmp/out")
    experiment(config, repo, context_days, out, "cuda", "", origin, targets)
    return {p.name: p.read_bytes() for p in (out / config).glob("*.parquet")}


@app.local_entrypoint()
def main(
    config: str,
    repo: str,
    context_days: int = 90,
    out: str = "predictions",
    targets: str = "",
    origin: str = "",
):
    files = run.remote(config, repo, context_days, targets, origin)
    (Path(out) / config).mkdir(parents=True, exist_ok=True)
    for name, data in files.items():
        (Path(out) / config / name).write_bytes(data)
        print("saved", Path(out) / config / name)
