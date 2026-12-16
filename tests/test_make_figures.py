import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("matplotlib")

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_make_figures_writes_table_and_both_figures(tmp_path, write_run):
    results = tmp_path / "results"
    for model in ("dino_wm_wall", "jepa_wm_wall"):
        for delay, n_ok in ((0, 8), (1, 8), (2, 6), (4, 3)):
            write_run(results, model, delay, 0.0, [True] * n_ok + [False] * (10 - n_ok))
        for noise, n_ok in ((25.0, 7), (75.0, 2)):
            write_run(results, model, 0, noise, [True] * n_ok + [False] * (10 - n_ok))
    out = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts/make_figures.py"),
            "--results",
            str(results),
            "--figures",
            str(tmp_path / "fig"),
            "--n-resamples",
            "200",
        ],
        capture_output=True,
        encoding="utf-8",
        check=True,
    ).stdout
    assert (results / "week3_summary.csv").exists()
    assert (tmp_path / "fig" / "success_vs_delay.png").stat().st_size > 0
    assert (tmp_path / "fig" / "success_vs_noise.png").stat().st_size > 0
    assert "| JEPA-WM | 0 | 75 | 2/10" in out
