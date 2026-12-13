import math

import pytest

from wmdelay.results import CSV_FIELDS, EpisodeResult, read_csv, summarize, write_csv


def _ep(i: int, success: bool, t: float, d: float = 1.0) -> EpisodeResult:
    return EpisodeResult(
        run_id="r",
        model="dino_wm_wall",
        env="wall",
        seed=1,
        episode=i,
        episode_seed=1 + i,
        success=success,
        end_distance=d,
        reward=0.0,
        episode_time_s=t,
        planner="cem",
        horizon=6,
        num_samples=300,
        iterations=30,
    )


def test_csv_roundtrip_keeps_seed_and_columns(tmp_path):
    path = write_csv([_ep(0, True, 10.0), _ep(1, False, 12.0)], tmp_path / "sub" / "episodes.csv")
    rows = read_csv(path)
    assert list(rows[0].keys()) == CSV_FIELDS
    assert [r["seed"] for r in rows] == ["1", "1"]
    assert [r["success"] for r in rows] == ["True", "False"]
    assert rows[0]["obs_delay_steps"] == "0"


def test_summarize_success_rate_and_time():
    s = summarize([_ep(0, True, 10.0), _ep(1, False, 12.0), _ep(2, True, 14.0, d=float("nan"))])
    assert s["episodes"] == 3
    assert s["successes"] == 2
    assert s["success_rate"] == pytest.approx(2 / 3)
    assert s["episode_time_s_mean"] == pytest.approx(12.0)
    assert s["episode_time_s_std"] == pytest.approx(2.0)
    assert s["end_distance_mean"] == pytest.approx(1.0)  # NaN ignored


def test_summarize_single_episode_has_zero_std():
    s = summarize([_ep(0, True, 5.0)])
    assert s["episode_time_s_std"] == 0.0
    assert not math.isnan(s["end_distance_mean"])


def test_summarize_rejects_empty():
    with pytest.raises(ValueError):
        summarize([])
