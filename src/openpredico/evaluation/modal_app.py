"""Run `openpredico.evaluation.experiment` on a Modal L4 GPU instead of the laptop.

Same options as the experiment (device is forced to cuda); predictions come back to
`<out>/<product>/<config>/<target>.parquet` locally. Needs the `open-predico` Modal secret
(HF_TOKEN) for the private WeatherNext group.

    uv run --with modal modal run src/openpredico/evaluation/modal_app.py --config X --model Y \
        --context 90 [--product intraday --every 3h] [--origin HH:MM] [--drop C] [--targets T]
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
def run(config: str, model: str, context: int, options: dict) -> dict[str, bytes]:
    from openpredico.evaluation.experiment import run as experiment

    out = Path("/tmp/out")
    experiment(config, model, context, out, device="cuda", **options)
    return {p.name: p.read_bytes() for p in (out / options["product"] / config).glob("*.parquet")}


@app.local_entrypoint()
def main(
    config: str,
    model: str,
    context: int = 90,
    product: str = "dayahead",
    origin: str = "",
    every: str = "3h",
    drop: str = "",
    targets: str = "",
    out: str = "predictions",
):
    options = dict(product=product, origin=origin, every=every, drop=drop, targets=targets)
    files = run.remote(config, model, context, options)
    where = Path(out) / product / config
    where.mkdir(parents=True, exist_ok=True)
    for name, data in files.items():
        (where / name).write_bytes(data)
        print("saved", where / name)
