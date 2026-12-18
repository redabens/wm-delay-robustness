import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("matplotlib")

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_make_figures_writes_table_and_all_figures(tmp_path, write_run):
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
    assert (tmp_path / "fig" / "success_overview.png").stat().st_size > 0
    assert "| JEPA-WM | 0 | 75 | 2/10" in out


def test_model_with_only_a_delay_sweep_is_in_the_table_and_delay_figures(tmp_path, write_run):
    results = tmp_path / "results"
    for delay, n_ok in ((0, 8), (2, 6), (4, 3)):
        write_run(results, "dino_wm_wall", delay, 0.0, [True] * n_ok + [False] * (10 - n_ok))
    write_run(results, "dino_wm_wall", 0, 25.0, [True] * 7 + [False] * 3)
    for delay, n_ok in ((0, 1), (2, 2), (4, 0)):
        write_run(results, "dreamerv3_wall", delay, 0.0, [True] * n_ok + [False] * (10 - n_ok))
    cmd = [sys.executable, str(REPO_ROOT / "scripts/make_figures.py"), "--results", str(results)]
    cmd += ["--figures", str(tmp_path / "fig"), "--n-resamples", "200"]
    out = subprocess.run(cmd, capture_output=True, encoding="utf-8", check=True).stdout
    assert "| DreamerV3 | 0 | 0 | 1/10" in out
    assert "| DreamerV3 | 4 | 0 | 0/10" in out
    assert (tmp_path / "fig" / "success_vs_noise.png").stat().st_size > 0
    assert (tmp_path / "fig" / "success_overview.png").stat().st_size > 0


def test_overview_needs_a_noise_run(tmp_path, write_run):
    results = tmp_path / "results"
    for delay, n_ok in ((0, 8), (4, 3)):
        write_run(results, "dino_wm_wall", delay, 0.0, [True] * n_ok + [False] * (10 - n_ok))
    cmd = [sys.executable, str(REPO_ROOT / "scripts/make_figures.py"), "--results", str(results)]
    subprocess.run([*cmd, "--figures", str(tmp_path / "fig"), "--n-resamples", "50"], check=True, capture_output=True)
    assert (tmp_path / "fig" / "success_vs_delay.png").exists()
    assert not (tmp_path / "fig" / "success_overview.png").exists()


def test_make_figures_adds_the_compensation_table_and_figure(tmp_path, write_run):
    results = tmp_path / "results"
    for model in ("dino_wm_wall", "jepa_wm_wall"):
        for delay, n_ok, n_comp in ((0, 8, None), (1, 8, 8), (2, 6, 7), (4, 3, 7)):
            write_run(results, model, delay, 0.0, [True] * n_ok + [False] * (10 - n_ok))
            if n_comp is not None:
                write_run(results, model, delay, 0.0, [True] * n_comp + [False] * (10 - n_comp), compensation="spread")
    cmd = [sys.executable, str(REPO_ROOT / "scripts/make_figures.py"), "--results", str(results)]
    cmd += ["--figures", str(tmp_path / "fig"), "--n-resamples", "200"]
    out = subprocess.run(cmd, capture_output=True, encoding="utf-8", check=True).stdout
    assert (results / "week5_compensation.csv").exists()
    assert (tmp_path / "fig" / "compensation_vs_delay.png").stat().st_size > 0
    assert "| DINO-WM | 4 | spread | 7/10" in out
    assert "| DINO-WM | 4 | none | 3/10" in out
    # The week-3 table is unchanged: compensated runs are not mixed into it.
    assert "| DINO-WM | 4 | 0 | 3/10" in out


def test_make_figures_skips_compensation_without_compensated_runs(tmp_path, write_run):
    results = tmp_path / "results"
    write_run(results, "dino_wm_wall", 0, 0.0, [True] * 8 + [False] * 2)
    write_run(results, "dino_wm_wall", 4, 0.0, [True] * 3 + [False] * 7)
    cmd = [sys.executable, str(REPO_ROOT / "scripts/make_figures.py"), "--results", str(results)]
    cmd += ["--figures", str(tmp_path / "fig"), "--n-resamples", "200"]
    subprocess.run(cmd, capture_output=True, encoding="utf-8", check=True)
    assert not (results / "week5_compensation.csv").exists()
    assert not (tmp_path / "fig" / "compensation_vs_delay.png").exists()


def _make_figures(tmp_path, results, *extra):
    return subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts/make_figures.py"),
            "--results",
            str(results),
            "--figures",
            str(tmp_path / "fig"),
            "--n-resamples",
            "200",
            *extra,
        ],
        capture_output=True,
        encoding="utf-8",
        check=True,
    ).stdout


def test_pointmaze_runs_get_their_own_table_and_figure(tmp_path, write_run):
    results = tmp_path / "results"
    write_run(results, "dino_wm_wall", 0, 0.0, [True] * 8 + [False] * 2)
    write_run(results, "dino_wm_wall", 4, 0.0, [True] * 3 + [False] * 7)
    for delay, n_ok in ((0, 6), (1, 5), (2, 4), (4, 2)):
        write_run(results, "dino_wm_pointmaze", delay, 0.0, [True] * n_ok + [False] * (10 - n_ok), env="pointmaze")
    out = _make_figures(tmp_path, results, "--env", "pointmaze")
    assert (results / "pointmaze_summary.csv").exists()
    assert not (results / "week3_summary.csv").exists()
    assert (tmp_path / "fig" / "pointmaze_success_vs_delay.png").stat().st_size > 0
    assert not (tmp_path / "fig" / "success_vs_delay.png").exists()
    assert "| DINO-WM | 4 | 0 | 2/10" in out
    assert "3/10" not in out  # the Wall run is left out

    # The default (Wall) run leaves the PointMaze runs out of the week-3 table.
    out = _make_figures(tmp_path, results)
    assert "| DINO-WM | 4 | 0 | 3/10" in out
    assert "2/10" not in out


def test_pointmaze_compensated_runs_get_their_own_table_and_figure(tmp_path, write_run):
    results = tmp_path / "results"
    for delay, n_ok in ((0, 3), (4, 3)):
        write_run(results, "dino_wm_wall", delay, 0.0, [True] * n_ok + [False] * (10 - n_ok))
    write_run(results, "dino_wm_wall", 4, 0.0, [True] * 7 + [False] * 3, compensation="spread")
    for delay, n_ok, n_comp in ((0, 10, None), (2, 9, 10), (4, 5, 9)):
        write_run(results, "dino_wm_pointmaze", delay, 0.0, [True] * n_ok + [False] * (10 - n_ok), env="pointmaze")
        if n_comp is not None:
            write_run(
                results,
                "dino_wm_pointmaze",
                delay,
                0.0,
                [True] * n_comp + [False] * (10 - n_comp),
                compensation="spread",
                env="pointmaze",
            )
    out = _make_figures(tmp_path, results, "--env", "pointmaze")
    assert (results / "pointmaze_compensation.csv").exists()
    assert (tmp_path / "fig" / "pointmaze_compensation_vs_delay.png").stat().st_size > 0
    # The Wall week-5 files are left alone, and the Wall runs stay out of the PointMaze table.
    assert not (results / "week5_compensation.csv").exists()
    assert not (tmp_path / "fig" / "compensation_vs_delay.png").exists()
    assert "| DINO-WM | 4 | spread | 9/10" in out
    assert "| DINO-WM | 4 | none | 5/10" in out
    assert "7/10" not in out


def test_every_environment_has_a_distance_label_and_state_kind():
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    try:
        import make_figures
    finally:
        sys.path.pop(0)
    envs = set(make_figures.SUCCESS_RADII)
    assert set(make_figures.END_DISTANCE_LABELS) == envs
    assert set(make_figures.STATE_IS_POSITION) == envs
    assert set(make_figures.DISTANCE_NOTES) == envs
    # PointMaze's state holds the velocity: its final distance is not compared with the success radius.
    assert make_figures.STATE_IS_POSITION == {"wall": True, "pointmaze": False}


def test_other_seeds_get_their_own_files_and_several_seeds_are_pooled(tmp_path, write_run):
    results = tmp_path / "results"
    for seed, plain, comp in ((1, (8, 8, 6, 3), (8, 7, 7)), (5, (9, 7, 5, 2), (8, 8, 6))):
        for model in ("dino_wm_wall", "jepa_wm_wall"):
            for delay, n_ok in zip((0, 1, 2, 4), plain, strict=True):
                write_run(results, model, delay, 0.0, [True] * n_ok + [False] * (10 - n_ok), seed=seed)
            for delay, n_ok in zip((1, 2, 4), comp, strict=True):
                ok = [True] * n_ok + [False] * (10 - n_ok)
                write_run(results, model, delay, 0.0, ok, compensation="spread", seed=seed)
    write_run(results, "dino_wm_wall", 0, 75.0, [True] * 6 + [False] * 4)  # seed 1 only

    out = _make_figures(tmp_path, results)
    assert "| DINO-WM | 4 | spread | 7/10" in out  # seed 1 alone, default file names
    assert (results / "week5_compensation.csv").exists()

    out = _make_figures(tmp_path, results, "--seed", "5")
    assert (results / "week3_summary_seed5.csv").exists()
    assert (results / "week5_compensation_seed5.csv").exists()
    assert (tmp_path / "fig" / "compensation_vs_delay_seed5.png").stat().st_size > 0
    assert "| DINO-WM | 4 | spread | 6/10" in out and "| DINO-WM | 4 | none | 2/10" in out

    out = _make_figures(tmp_path, results, "--seed", "1", "5")
    assert (results / "week5_compensation_seed1_5.csv").exists()
    assert (tmp_path / "fig" / "compensation_vs_delay_seed1_5.png").stat().st_size > 0
    assert (tmp_path / "fig" / "success_vs_delay_seed1_5.png").stat().st_size > 0
    assert not (tmp_path / "fig" / "success_vs_noise_seed1_5.png").exists()  # no noise run with seed 5
    assert "| DINO-WM | 4 | spread | 13/20" in out
    assert "| DINO-WM | 4 | none | 5/20" in out
    assert "| DINO-WM | 0 | 0 | 17/20" in out


def test_seed_label_and_suffix():
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    from make_figures import seed_label, seed_suffix

    assert seed_suffix([1]) == "" and seed_suffix([5]) == "_seed5" and seed_suffix([1, 5]) == "_seed1_5"
    assert seed_label([1], 10) == "seed 1, the same 10 episodes per point"
    assert seed_label([1, 5], 20) == "seeds 1 and 5, the same 20 episodes per point (10 per seed)"
