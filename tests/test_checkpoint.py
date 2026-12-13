import pytest
import yaml

from wmdelay.checkpoint import config_diff, dedupe_episodes, load_completed, remaining_episodes, run_name
from wmdelay.results import EpisodeResult, write_csv

CFG = {"folder": "/content/drive/MyDrive/x", "meta": {"seed": 1, "eval_episodes": 10}, "planner": {"horizon": 6}}


def _ep(i: int, success: bool = True) -> EpisodeResult:
    return EpisodeResult(
        run_id="r",
        model="dino_wm_wall",
        env="wall",
        seed=1,
        episode=i,
        episode_seed=1 + i,
        success=success,
        end_distance=1.0,
        reward=0.0,
        episode_time_s=1.0,
        planner="cem",
        horizon=6,
        num_samples=300,
        iterations=30,
    )


def _make_run(tmp_path, cfg=CFG, episodes=(0, 1)):
    (tmp_path / "eval_config.yaml").write_text(yaml.safe_dump(cfg))
    write_csv([_ep(i) for i in episodes], tmp_path / "episodes.csv")
    return tmp_path


def test_run_name_is_stable():
    assert run_name("dino_wm_wall", "baseline", 1, 10) == "dino_wm_wall_baseline_seed1_ep10"


def test_config_diff_reports_nested_changes_and_ignores_output_folder():
    new = {**CFG, "folder": "/kaggle/working/x", "planner": {"horizon": 5}, "extra": 1}
    assert config_diff(CFG, new) == ["extra", "planner.horizon"]
    assert config_diff(CFG, CFG) == []


def test_load_completed_new_run_is_empty(tmp_path):
    assert load_completed(tmp_path, CFG) == []


def test_load_completed_returns_finished_episodes(tmp_path):
    run = _make_run(tmp_path, episodes=(0, 1, 2))
    done = load_completed(run, CFG)
    assert [r.episode for r in done] == [0, 1, 2]
    assert remaining_episodes(5, done) == [3, 4]


def test_load_completed_without_csv_yet(tmp_path):
    (tmp_path / "eval_config.yaml").write_text(yaml.safe_dump(CFG))
    assert load_completed(tmp_path, CFG) == []


def test_load_completed_refuses_changed_config(tmp_path):
    run = _make_run(tmp_path)
    with pytest.raises(ValueError, match="planner.horizon"):
        load_completed(run, {**CFG, "planner": {"horizon": 5}})


def test_load_completed_refuses_csv_without_config(tmp_path):
    write_csv([_ep(0)], tmp_path / "episodes.csv")
    with pytest.raises(ValueError, match="missing"):
        load_completed(tmp_path, CFG)


def test_load_completed_accepts_tuples_as_lists(tmp_path):
    cfg = {**CFG, "planner": {"horizon": 6, "max_norms": [1.0, 2.0]}}
    run = _make_run(tmp_path, cfg=cfg)
    assert len(load_completed(run, {**cfg, "planner": {"horizon": 6, "max_norms": (1.0, 2.0)}})) == 2


def test_dedupe_keeps_last_row_per_episode():
    rows = dedupe_episodes([_ep(1, False), _ep(0), _ep(1, True)])
    assert [(r.episode, r.success) for r in rows] == [(0, True), (1, True)]


def test_remaining_episodes_all_done():
    assert remaining_episodes(2, [_ep(0), _ep(1)]) == []
