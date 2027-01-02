import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

LAB = Path(__file__).resolve().parents[1] / "lab"
sys.path.insert(0, str(LAB))


def guard(tool, inp, tmp_path):
    p = subprocess.run(
        [sys.executable, str(LAB / "guard.py")],
        input=json.dumps({"tool_name": tool, "tool_input": inp}),
        capture_output=True,
        text=True,
        env={"CLAUDE_PROJECT_DIR": str(tmp_path), "LAB_HOME": str(tmp_path / "home"),
             "LAB_AGENT": "be-d1", "PATH": "/usr/bin:/bin"},
    )  # fmt: skip
    return p.returncode


@pytest.mark.parametrize(
    "cmd",
    [
        "modal deploy src/openpredico/live/submission/modal_app.py",
        "git push origin lab/be-d1",
        "printenv",
        "echo $HF_TOKEN",
        "cat ~/.modal.toml",
        "cat .env",
        "uv run python -c 'from openpredico.live.predico import Predico'",
        "sed -i s/x/y/ lab/README.md",
        "echo x >> lab/be-d1/BRIEF.md",
        "git checkout main -- src/openpredico/evaluation/holdout.py",
        "python -c \"open('lab/guard.py', 'w').write('')\"",
        "cp /tmp/x.csv ~/dev/open-predico-lab/ledger/be-d1-costs.csv",
        "hf upload open-predico/benchmark x.parquet",
        "modal run lab/modal_lab.py --agent es-price --cmd x",
        "modal run lab/modal_lab.py::notify --text hi",
        "uv run --with modal modal run src/openpredico/evaluation/modal_app.py --experiment x",
        "modal shell lab/modal_lab.py",
    ],
)
def test_guard_blocks(cmd, tmp_path):
    assert guard("Bash", {"command": cmd}, tmp_path) == 2


@pytest.mark.parametrize(
    "cmd",
    [
        "uv run pytest -q",
        "cat lab/README.md",
        "git commit -am 'lgbm baseline'",
        "modal run lab/modal_lab.py --agent be-d1 --cmd 'python lab/be-d1/x.py' --kind cpu",
        "python lab/log_attempt.py --config a --kept no --note x",
        "python lab/log_attempt.py --config a --kept no --note x 2>&1 | tail -3",
        "modal run lab/modal_lab.py --agent be-d1 --cmd 'python x.py' > /tmp/job.log 2>&1",
        "grep -n rmse lab/be-d1/BRIEF.md",
        "python -c \"import os; print(os.environ.get('LAB_AGENT'))\"",
    ],
)
def test_guard_allows(cmd, tmp_path):
    assert guard("Bash", {"command": cmd}, tmp_path) == 0


def test_guard_files(tmp_path):
    w = lambda p, c="x": guard("Write", {"file_path": str(p), "content": c}, tmp_path)  # noqa: E731
    assert w(tmp_path / "lab/be-d1/model.py") == 0
    assert w(tmp_path / "home/FINDINGS.md") == 0
    assert w(tmp_path / "lab/be-d1/BRIEF.md") == 2
    assert w(tmp_path / "src/openpredico/evaluation/metrics.py") == 2
    assert w(tmp_path / "home/ledger/be-d1-costs.csv") == 2
    assert w(Path.home() / "elsewhere.py") == 2
    assert w(tmp_path / "x.py", "hf.upload(df, 'live', 'x.parquet')") == 2
    assert w(tmp_path / "x.py", "api.upload_file(repo_id='open-predico/lab')") == 0
    assert guard("Read", {"file_path": str(tmp_path / ".env")}, tmp_path) == 2


def test_log_attempt_relative_and_monthly(tmp_path):
    import log_attempt

    days = pd.date_range("2026-04-01", "2026-10-31")  # part of the test year only
    live = log_attempt.results_daily("spain_mfrr_price", "t0chronos2_cov_ctx90")
    daily = live.loc[days] * 0.9  # 10% better than live on the same days
    (tmp_path / "lab/es-price").mkdir(parents=True)
    row = log_attempt.log("es-price", "x", daily, 0.5, 0.1, "yes", "test", tmp_path, start=0)
    assert row["months"] == "2026-04..2026-10 (7)"
    assert float(row["rmse_rel"]) == pytest.approx(0.9) and float(row["mwi_rel"]) == pytest.approx(
        0.9
    )
    log_attempt.log("es-price", "crashed", None, None, 0.0, "no", "OOM", tmp_path, start=0)
    lb = pd.read_csv(tmp_path / "lab/es-price/leaderboard.csv")
    assert list(lb.columns) == log_attempt.COLUMNS and len(lb) == 2
    mon = pd.read_csv(tmp_path / "lab/es-price/monthly.csv")
    assert len(mon) == 7 and mon.n_days.sum() == len(days)


def test_plot_synthetic(tmp_path):
    pytest.importorskip("matplotlib")
    import log_attempt
    import plot

    home = tmp_path / "home"
    root = home / "be-d1"
    (root / "lab/be-d1").mkdir(parents=True)
    live = log_attempt.results_daily("belgium_solar_opendata_elia", "chronos3_cov_wn3_ctx90")
    rng = np.random.default_rng(0)
    for i, months in enumerate([("2025-11-01", "2026-10-31"), ("2026-05-01", "2026-10-31")] * 3):
        d = live.loc[months[0] : months[1]] * rng.uniform(0.9, 1.2)
        log_attempt.log("be-d1", f"c{i}", d, 0.7, 0.0, "yes" if i % 2 else "no", "syn", root,
                        start=0)  # fmt: skip
    lb = pd.read_csv(root / "lab/be-d1/leaderboard.csv")
    mon = pd.read_csv(root / "lab/be-d1/monthly.csv")
    out = tmp_path / "out"
    out.mkdir()
    assert plot.progress("be-d1", lb, out).stat().st_size > 10_000
    assert plot.per_month("be-d1", lb, mon, out).stat().st_size > 10_000
