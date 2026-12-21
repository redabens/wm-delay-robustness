from pathlib import Path

import pytest
import yaml

from wmdelay.config import (
    apply_overrides,
    baseline_overrides,
    build_run_config,
    episode_seed,
    get_by_path,
    perturbation_overrides,
    set_by_path,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_set_and_get_by_path_creates_nested_dicts():
    cfg: dict = {}
    set_by_path(cfg, "a.b.c", 3)
    assert cfg == {"a": {"b": {"c": 3}}}
    assert get_by_path(cfg, "a.b.c") == 3
    assert get_by_path(cfg, "a.x", default=None) is None
    with pytest.raises(KeyError):
        get_by_path(cfg, "a.x")


def test_apply_overrides_does_not_mutate_input():
    cfg = {"planner": {"horizon": 6, "num_samples": 300}}
    out = apply_overrides(cfg, {"planner.num_samples": 10})
    assert out["planner"] == {"horizon": 6, "num_samples": 10}
    assert cfg["planner"]["num_samples"] == 300


def test_baseline_overrides_disable_unreleased_heads_and_decoding(tmp_path):
    ov = baseline_overrides(seed=7, episodes=10, out_dir=tmp_path)
    assert ov["meta.seed"] == 7
    assert ov["meta.eval_episodes"] == 10
    assert ov["planner.decode_each_iteration"] is False
    assert ov["model_kwargs.pretrain_kwargs.heads_cfg.pretrain_dec_path"] is None
    assert ov["folder"] == str(tmp_path)


def test_episode_seed_matches_upstream_formula():
    # PlanEvaluator.eval: (local_seed * local_seed + ep * local_seed) % (2**32 - 2)
    assert episode_seed(1, 0) == 1
    assert episode_seed(1, 3) == 4
    assert episode_seed(5, 2) == 35
    assert 0 <= episode_seed(2**31, 10) < 2**32 - 2


def test_build_run_config_merges_into_upstream(tmp_path):
    upstream_rel = "configs/evals/wall.yaml"
    upstream = {
        "meta": {"seed": 1, "eval_episodes": 96},
        "planner": {"decode_each_iteration": True, "num_samples": 300},
        "model_kwargs": {"pretrain_kwargs": {"heads_cfg": {"pretrain_dec_path": {"state_head": "/x"}}}},
    }
    (tmp_path / "configs/evals").mkdir(parents=True)
    (tmp_path / upstream_rel).write_text(yaml.safe_dump(upstream))
    run_cfg = {"upstream_config": upstream_rel, "seed": 3, "episodes": 10, "overrides": {"planner.num_samples": 50}}

    cfg = build_run_config(run_cfg, jepa_wms_dir=tmp_path, out_dir=tmp_path / "out")

    assert cfg["meta"] == {"seed": 3, "eval_episodes": 10, "quick_debug": False}
    assert cfg["planner"]["num_samples"] == 50
    assert cfg["planner"]["decode_each_iteration"] is False
    assert cfg["model_kwargs"]["pretrain_kwargs"]["heads_cfg"]["pretrain_dec_path"] is None


def test_shipped_baseline_config_is_well_formed():
    run_cfg = yaml.safe_load((REPO_ROOT / "configs/wall_dino_wm_baseline.yaml").read_text())
    assert run_cfg["model_name"] == "dino_wm_wall"
    assert run_cfg["episodes"] == 10
    assert isinstance(run_cfg["seed"], int)
    assert run_cfg["upstream_config"].endswith(".yaml")


def test_perturbation_overrides_are_empty_for_a_clean_run():
    assert perturbation_overrides({}, horizon=6) == {}
    assert perturbation_overrides({"obs_perturbation": {"delay_steps": 0}}, horizon=6) == {}


def test_perturbation_overrides_set_replanning_and_perturbation():
    ov = perturbation_overrides({"replan_every": 2, "obs_perturbation": {"delay_steps": 4}}, horizon=6)
    assert ov["planner.num_act_stepped"] == 2
    assert ov["obs_perturbation"]["delay_steps"] == 4
    assert ov["obs_perturbation"]["pixel_noise_std"] == 0.0


@pytest.mark.parametrize("replan_every", [0, 7])
def test_perturbation_overrides_reject_replanning_outside_the_horizon(replan_every):
    with pytest.raises(ValueError):
        perturbation_overrides({"replan_every": replan_every}, horizon=6)


def test_build_run_config_adds_perturbation(tmp_path):
    upstream_rel = "wall.yaml"
    (tmp_path / upstream_rel).write_text(yaml.safe_dump({"planner": {"horizon": 6, "num_act_stepped": 6}}))
    run_cfg = {
        "upstream_config": upstream_rel,
        "seed": 1,
        "episodes": 2,
        "replan_every": 2,
        "obs_perturbation": {"delay_steps": 1, "drop_prob": 0.25},
    }
    cfg = build_run_config(run_cfg, jepa_wms_dir=tmp_path, out_dir=tmp_path / "out")
    assert cfg["planner"]["num_act_stepped"] == 2
    assert cfg["obs_perturbation"] == {
        "delay_steps": 1,
        "pixel_noise_std": 0.0,
        "proprio_noise_std": 0.0,
        "drop_prob": 0.25,
    }
    clean = build_run_config({**run_cfg, "obs_perturbation": {}}, jepa_wms_dir=tmp_path, out_dir=tmp_path / "out")
    assert "obs_perturbation" not in clean  # clean runs keep the week-1 config, so old runs still resume


def test_shipped_jepa_wm_config_matches_the_dino_wm_one_except_the_model():
    dino = yaml.safe_load((REPO_ROOT / "configs/wall_dino_wm_baseline.yaml").read_text())
    jepa = yaml.safe_load((REPO_ROOT / "configs/wall_jepa_wm.yaml").read_text())
    assert jepa["model_name"] == "jepa_wm_wall"
    assert "/wall/jepa-wm/" in jepa["upstream_config"]
    # Same task, seed, episodes and planner config file name: only the model directory differs.
    assert jepa["upstream_config"].replace("/jepa-wm/", "/dino-wm/") == dino["upstream_config"]
    assert {k: v for k, v in jepa.items() if k not in ("model_name", "upstream_config")} == {
        k: v for k, v in dino.items() if k not in ("model_name", "upstream_config")
    }


def test_perturbation_overrides_record_delay_compensation():
    assert perturbation_overrides({"delay_compensation": "none"}, horizon=6) == {}
    ov = perturbation_overrides({"obs_perturbation": {"delay_steps": 4}, "delay_compensation": "spread"}, horizon=6)
    assert ov["delay_compensation"] == "spread"
    with pytest.raises(ValueError, match="delay_compensation"):
        perturbation_overrides({"delay_compensation": "oracle"}, horizon=6)


def test_shipped_pusht_configs_differ_only_by_the_model():
    jepa = yaml.safe_load((REPO_ROOT / "configs/pusht_jepa_wm.yaml").read_text())
    dino = yaml.safe_load((REPO_ROOT / "configs/pusht_dino_wm.yaml").read_text())
    assert (jepa["model_name"], dino["model_name"]) == ("jepa_wm_pusht", "dino_wm_pusht")
    assert jepa["env"] == "pusht"
    assert "/pt/jepa-wm/" in jepa["upstream_config"]
    assert jepa["upstream_config"].replace("/jepa-wm/", "/dino-wm/") == dino["upstream_config"]
    assert {k: v for k, v in jepa.items() if k not in ("model_name", "upstream_config")} == {
        k: v for k, v in dino.items() if k not in ("model_name", "upstream_config")
    }
    # Same seed and episode count as the Wall runs, so the episode seeds follow the same rule.
    wall = yaml.safe_load((REPO_ROOT / "configs/wall_jepa_wm.yaml").read_text())
    assert (jepa["seed"], jepa["episodes"]) == (wall["seed"], wall["episodes"])
