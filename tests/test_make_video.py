import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from wmdelay.trajectory import TrajectoryRecorder

pytest.importorskip("matplotlib")
pytest.importorskip("PIL")

REPO_ROOT = Path(__file__).resolve().parents[1]
LAYOUT = {
    "wall_x": 32.0,
    "hole_y": 30.0,
    "wall_width": 6.0,
    "door_space": 4.0,
    "border_wall_loc": 5.0,
    "img_size": 65.0,
}
GOAL = np.array([50.0, 42.0])


def _write_run(run_dir: Path, end: np.ndarray, delay: int, episode: int = 4, steps: int = 30) -> None:
    """A straight path from (14, 18) to ``end`` (the drawing does not check walls)."""
    start = np.array([14.0, 18.0])
    path = [start + (end - start) * t / steps for t in range(steps + 1)]
    rec = TrajectoryRecorder()
    rec.begin(episode)
    rec.start(start, GOAL, LAYOUT)
    for t in range(1, steps + 1):
        rec.step(path[t], max(t - delay, 0), path[t] - path[t - 1])
    run_dir.mkdir(parents=True)
    rec.write(run_dir)


def test_make_video_writes_the_gif_and_reports_each_episode(tmp_path):
    _write_run(tmp_path / "clean", GOAL, delay=0)
    _write_run(tmp_path / "delay", np.array([40.0, 35.0]), delay=4)
    _write_run(tmp_path / "comp", GOAL + 1.0, delay=4)
    out = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts/make_video.py"),
            "--clean", str(tmp_path / "clean"),
            "--delayed", str(tmp_path / "delay"),
            "--compensated", str(tmp_path / "comp"),
            "--episode", "4",
            "--delay", "4",
            "--out", str(tmp_path / "media"),
            "--gif-only",
        ],
        capture_output=True,
        text=True,
    )  # fmt: skip
    assert out.returncode == 0, out.stderr
    assert (tmp_path / "media" / "demo.gif").stat().st_size > 10_000
    assert "No delay: Reaches the goal (final distance 0.00)" in out.stdout
    assert "Delay of 4 steps: Misses the goal" in out.stdout
    assert "Delay of 4 steps + compensation: Reaches the goal (final distance 1.41)" in out.stdout


def test_chart_reads_the_pooled_seeds_first(tmp_path):
    import importlib.util

    spec = importlib.util.spec_from_file_location("make_video", REPO_ROOT / "scripts/make_video.py")
    mv = importlib.util.module_from_spec(spec)
    sys.modules["make_video"] = mv  # dataclasses look the module up while the file runs
    spec.loader.exec_module(mv)
    header = "model,delay_steps,compensated,compensation,episodes,successes\n"
    (tmp_path / "week5_compensation.csv").write_text(header + "jepa_wm_wall,4,False,none,10,1\n")
    assert mv.compensation_rows(tmp_path, "JEPA-WM")[False] == [(4, 1, 10)]
    (tmp_path / "week5_compensation_seed1_5.csv").write_text(header + "jepa_wm_wall,4,False,none,20,2\n")
    assert mv.compensation_rows(tmp_path, "JEPA-WM")[False] == [(4, 2, 20)]
    assert mv.compensation_rows(tmp_path / "missing", "JEPA-WM") == {False: [], True: []}
