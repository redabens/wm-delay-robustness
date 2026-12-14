import math
from dataclasses import asdict
from pathlib import Path

import pytest

from wmdelay.results import CSV_FIELDS, EpisodeResult, read_csv, read_results, summarize, write_csv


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


def test_read_results_restores_types(tmp_path):
    path = write_csv([_ep(0, True, 10.0, d=float("nan")), _ep(1, False, 12.5)], tmp_path / "episodes.csv")
    rows = read_results(path)
    assert rows[1] == _ep(1, False, 12.5)
    assert rows[0].success is True and rows[1].success is False
    assert isinstance(rows[0].episode_seed, int)
    assert math.isnan(rows[0].end_distance)


def test_read_results_fills_columns_missing_from_older_csvs(tmp_path):
    path = tmp_path / "old.csv"
    old_fields = [f for f in CSV_FIELDS if f not in ("obs_delay_steps", "obs_noise_std")]
    row = asdict(_ep(0, True, 1.0))
    path.write_text(",".join(old_fields) + "\n" + ",".join(str(row[f]) for f in old_fields) + "\n")
    (r,) = read_results(path)
    assert r.obs_delay_steps == 0 and r.obs_noise_std == 0.0


def test_write_csv_replaces_file_and_leaves_no_temp(tmp_path):
    path = tmp_path / "episodes.csv"
    write_csv([_ep(0, True, 1.0)], path)
    write_csv([_ep(0, True, 1.0), _ep(1, True, 2.0)], path)
    assert len(read_csv(path)) == 2
    assert [p.name for p in tmp_path.iterdir()] == ["episodes.csv"]


def test_committed_week1_baseline_csv_still_reads():
    path = Path(__file__).resolve().parents[1] / "results/dino_wm_wall_baseline_seed1_ep10/episodes.csv"
    rows = read_results(path)
    assert len(rows) == 10 and sum(r.success for r in rows) == 8
    assert all(r.obs_delay_steps == 0 and r.obs_drop_prob == 0.0 and r.num_act_stepped == 0 for r in rows)
    assert all(r.observed_end_distance == -1.0 for r in rows)  # column added later: "not recorded"
