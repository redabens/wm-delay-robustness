import json

import numpy as np
import pytest

from wmdelay.compensation import DelayCompensator, patch_agent_plan
from wmdelay.config import perturbation_overrides
from wmdelay.perturb import ObservationChannel, ObsPerturbation, PerturbedObservationEnv, run_tag
from wmdelay.surprise import (
    SurpriseCheck,
    SurpriseReplanner,
    latent_distance,
    parse_trigger,
    patch_agent_surprise,
    quantile_threshold,
    read_checks,
    write_checks,
)

torch = pytest.importorskip("torch")

from test_compensation import FRAMESKIP, SIM_DIM, _ToyWall, _ToyWorldModel  # noqa: E402

# --- options -----------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "value, expected",
    [
        (None, ("none", None)),
        ("none", ("none", None)),
        ("log", ("log", None)),
        ("0.25", ("on", 0.25)),
        (2, ("on", 2.0)),
    ],
)
def test_parse_trigger(value, expected):
    assert parse_trigger(value) == expected


@pytest.mark.parametrize("value", ["0", "-1", "nan", "inf", "often"])
def test_parse_trigger_rejects_bad_values(value):
    with pytest.raises(ValueError):
        parse_trigger(value)


def test_run_tag_names_the_trigger():
    p = ObsPerturbation(delay_steps=4)
    assert run_tag(p, 2, "none", "on") == "replan2_delay4_surprise"
    assert run_tag(ObsPerturbation(), 2, "none", "log") == "replan2_surpriselog"
    assert run_tag(p, 2, "spread", "on") == "replan2_delay4_comp_surprise"
    assert run_tag(p, 2) == "replan2_delay4"  # unchanged for the earlier runs


def test_config_copies_the_trigger_and_checks_it():
    out = perturbation_overrides({"replan_every": 2, "replan_trigger": {"mode": "on", "threshold": 0.5}}, horizon=6)
    assert out["replan_trigger"] == {"mode": "on", "threshold": 0.5}
    out = perturbation_overrides({"replan_every": 2, "replan_trigger": {"mode": "log", "threshold": None}}, horizon=6)
    assert out["replan_trigger"] == {"mode": "log", "threshold": None}
    assert "replan_trigger" not in perturbation_overrides({"replan_every": 2, "replan_trigger": {"mode": "none"}})
    with pytest.raises(ValueError, match="replan_every"):
        perturbation_overrides({"replan_every": 1, "replan_trigger": {"mode": "log"}}, horizon=6)
    with pytest.raises(ValueError, match="threshold"):
        perturbation_overrides({"replan_every": 2, "replan_trigger": {"mode": "on"}}, horizon=6)
    with pytest.raises(ValueError, match="mode"):
        perturbation_overrides({"replan_every": 2, "replan_trigger": {"mode": "always"}}, horizon=6)


# --- distance ----------------------------------------------------------------------------------------------------


def test_latent_distance_is_the_planner_l2():
    a, b = torch.zeros(1, 1, 4), torch.tensor([[[1.0, 1.0, 0.0, 0.0]]])
    assert latent_distance(a, b) == pytest.approx(0.5)
    da = {"visual": torch.zeros(1, 1, 2), "proprio": torch.zeros(1, 1, 2)}
    db = {"visual": torch.ones(1, 1, 2), "proprio": 2 * torch.ones(1, 1, 2)}
    assert latent_distance(da, db, alpha=0.1) == pytest.approx(1.0 + 0.1 * 4.0)


# --- a toy agent loop on the toy Wall of test_compensation ---------------------------------------------------------


class _ScaledModel(_ToyWorldModel):
    """A world model whose step is ``scale`` times the true one (the true dot moves by 2 x action)."""

    def __init__(self, scale: float = 1.0):
        super().__init__()
        self.scale = scale

    def unroll(self, z_ctxt, act_suffix):
        exact = super().unroll(z_ctxt, act_suffix)
        return exact[:1] + self.scale * (exact - exact[:1])


class _Planner:
    """Returns ``k`` random normalised world-model actions and records the state each plan started from."""

    def __init__(self, k: int, seed: int = 0):
        self.k = k
        self.rng = np.random.default_rng(seed)
        self.starts = []

    def plan(self, z, steps_left=None):
        self.starts.append(z.reshape(-1).numpy().copy())
        return torch.as_tensor(self.rng.uniform(-1, 1, size=(self.k, FRAMESKIP * SIM_DIM)), dtype=torch.float32)


def _run(
    delay: int = 0,
    mode: str = "on",
    threshold: float | None = 1e-3,
    scale: float = 1.0,
    k: int = 2,
    steps: int = 12,
    drop_prob: float = 0.0,
    compensation: bool = False,
):
    """``steps`` world-model actions, one per call of ``agent.plan``, as in jepa-wms' ``unroll_agent``."""
    wall = _ToyWall()
    env = PerturbedObservationEnv(wall, ObservationChannel(ObsPerturbation(delay_steps=delay, drop_prob=drop_prob)))
    model = _ScaledModel(scale)
    agent = _Planner(k)
    if compensation:
        patch_agent_plan(agent, DelayCompensator(model, model.pre, env.actions_since_observation, FRAMESKIP))
    replanner = SurpriseReplanner(model, model.pre, env, FRAMESKIP, k, mode=mode, threshold=threshold)
    patch_agent_surprise(agent, replanner)
    replanner.reset(episode=3)
    _, proprio = env.start_episode(np.zeros((1, 3, 4, 4), np.uint8), wall.pos.copy(), episode_seed=1)
    truths = []
    for _ in range(steps):
        truths.append(wall.pos.copy())
        action = agent.plan(model.encode(proprio), steps_left=10)
        assert action.shape == (1, FRAMESKIP * SIM_DIM)
        sim = model.pre.denormalize_actions(action.reshape(FRAMESKIP, SIM_DIM))
        _, _, _, infos = env.step_multiple(sim)
        proprio = infos[-1]["proprio"]
    return replanner, agent, np.array(truths)


@pytest.mark.parametrize("delay", [0, 1, 2, 4, 7])
def test_an_exact_model_is_never_surprised(delay):
    replanner, _, _ = _run(delay=delay)
    assert replanner.checks, "a check before every second action"
    # The prediction and the delayed observation refer to the same step, whatever the delay.
    assert max(c.distance for c in replanner.checks) < 1e-8
    assert replanner.surprise_replans == 0
    assert replanner.plan_calls == 6  # 12 actions, 2 per plan, as with --replan-every 2
    assert all(c.episode == 3 and c.observed_step - c.plan_step == FRAMESKIP for c in replanner.checks[1:])


def test_a_wrong_model_replans_after_every_action():
    replanner, _, _ = _run(scale=0.34)  # 0.68 x action in the data vs 2 x action in the simulator
    assert replanner.plan_calls == 12
    assert replanner.surprise_replans == 11  # every check but the last action's (it has no next action)
    assert all(c.replanned and c.distance > 1e-3 for c in replanner.checks)


def test_log_mode_records_but_plans_as_replan_every():
    replanner, agent, _ = _run(mode="log", threshold=None, scale=0.34)
    assert replanner.plan_calls == 6 and replanner.surprise_replans == 0
    assert len(replanner.checks) == 6 and not any(c.replanned for c in replanner.checks)
    assert len(agent.starts) == 6


def test_a_plan_is_never_followed_longer_than_k_actions():
    replanner, _, _ = _run(k=3, steps=12)
    assert replanner.plan_calls == 4
    assert [c.actions_in_plan for c in replanner.checks] == [1, 2] * 4


def test_dropped_frames_skip_the_check():
    replanner, _, _ = _run(delay=2, drop_prob=0.6, steps=20, scale=0.34)
    # Without a newer observation there is nothing to compare: the agent goes on with its plan.
    assert len(replanner.checks) < replanner.plan_calls
    assert replanner.plan_calls < 20


def test_new_plans_still_start_from_the_compensated_state():
    replanner, agent, truths = _run(delay=4, compensation=True, scale=1.0)
    plan_times = [0, 2, 4, 6, 8, 10]  # no surprise with an exact model: a plan every 2 actions
    np.testing.assert_allclose(np.array(agent.starts), truths[plan_times], atol=1e-4)
    assert max(c.distance for c in replanner.checks) < 1e-8  # checks use the received (delayed) observation


def test_replanner_arguments_are_checked():
    env = PerturbedObservationEnv(_ToyWall(), ObservationChannel(ObsPerturbation()))
    model = _ToyWorldModel()
    with pytest.raises(ValueError, match="max_actions"):
        SurpriseReplanner(model, model.pre, env, FRAMESKIP, 1, mode="log")
    with pytest.raises(ValueError, match="threshold"):
        SurpriseReplanner(model, model.pre, env, FRAMESKIP, 2, mode="on")
    with pytest.raises(ValueError, match="mode"):
        SurpriseReplanner(model, model.pre, env, FRAMESKIP, 2, mode="always", threshold=1.0)


# --- threshold and files -------------------------------------------------------------------------------------------


def test_quantile_threshold():
    assert quantile_threshold([1.0, 2.0, 3.0, 4.0, 5.0], 0.75) == pytest.approx(4.0)
    assert quantile_threshold([1.0, float("nan"), 3.0], 0.5) == pytest.approx(2.0)
    with pytest.raises(ValueError):
        quantile_threshold([], 0.5)
    with pytest.raises(ValueError):
        quantile_threshold([1.0], 1.0)


def test_checks_round_trip(tmp_path):
    checks = [SurpriseCheck(0, 10, 0, 5, 1, 0.125, False), SurpriseCheck(1, 5, 0, 1, 1, 2.5, True)]
    path = write_checks(checks, tmp_path / "run" / "surprise_checks.csv")
    assert read_checks(path) == checks


def _calibration_run(root, trigger="log", complete=True, distances=(0.1, 0.2, 0.3, 0.4, 0.5)):
    run_dir = root / "dino_wm_wall_replan2_surpriselog_seed101_ep5"
    write_checks([SurpriseCheck(i, 10 * i, 0, 5, 1, d, False) for i, d in enumerate(distances)], run_dir / "x.csv")
    (run_dir / "x.csv").rename(run_dir / "surprise_checks.csv")
    (run_dir / "summary.json").write_text(json.dumps({"replan_trigger": trigger, "complete": complete}))
    return run_dir


def test_threshold_script(tmp_path):
    import importlib.util
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "scripts" / "surprise_threshold.py"
    spec = importlib.util.spec_from_file_location("surprise_threshold", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    out = module.threshold_from_run(_calibration_run(tmp_path), 0.75)
    assert out["threshold"] == pytest.approx(0.4) and out["checks"] == 5 and out["median"] == pytest.approx(0.3)
    with pytest.raises(ValueError, match="log"):
        module.threshold_from_run(_calibration_run(tmp_path / "a", trigger="on"), 0.75)
    with pytest.raises(ValueError, match="finished"):
        module.threshold_from_run(_calibration_run(tmp_path / "b", complete=False), 0.75)


def test_sweep_keeps_trigger_runs_apart(tmp_path, write_run):
    from wmdelay.sweep import load_run, select_runs

    plain = write_run(tmp_path, "dino_wm_wall", 4, 0.0, [True, False])
    trig = write_run(tmp_path / "t", "dino_wm_wall", 4, 0.0, [True, True])
    summary = json.loads((trig / "summary.json").read_text())
    (trig / "summary.json").write_text(json.dumps(summary | {"replan_trigger": "on"}))
    runs = [load_run(plain), load_run(trig)]
    assert runs[1].replan_trigger == "on" and runs[0].replan_trigger == "none"
    assert select_runs(runs)[("dino_wm_wall", 4, 0.0)].run_id == runs[0].run_id
    assert select_runs(runs, replan_trigger="on")[("dino_wm_wall", 4, 0.0)].run_id == runs[1].run_id
