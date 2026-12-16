from collections import defaultdict

import numpy as np
import pytest

from wmdelay.perturb import (
    ObservationChannel,
    ObsPerturbation,
    PerturbedObservationEnv,
    channel_seed,
    patch_set_episode,
    run_tag,
)


def _frame(t: int) -> np.ndarray:
    """A 1x3x4x4 uint8 image whose pixels all equal the step index, so a delay is easy to read."""
    return np.full((1, 3, 4, 4), t, dtype=np.uint8)


def _proprio(t: int) -> np.ndarray:
    return np.array([[float(t), -float(t)]], dtype=np.float32)


def _run(perturbation: ObsPerturbation, steps: int = 10, seed: int = 1) -> list[tuple[np.ndarray, np.ndarray]]:
    ch = ObservationChannel(perturbation)
    out = [ch.reset(_frame(0), _proprio(0), seed=channel_seed(seed))]
    out += [ch.step(_frame(t), _proprio(t)) for t in range(1, steps + 1)]
    return out


# --- ObsPerturbation -------------------------------------------------------------------------------------------


def test_default_perturbation_is_identity():
    assert ObsPerturbation().is_identity
    assert not ObsPerturbation(delay_steps=1).is_identity


@pytest.mark.parametrize(
    "kwargs",
    [{"delay_steps": -1}, {"delay_steps": 1.5}, {"pixel_noise_std": -1.0}, {"drop_prob": 1.0}, {"drop_prob": -0.1}],
)
def test_invalid_perturbations_are_rejected(kwargs):
    with pytest.raises(ValueError):
        ObsPerturbation(**kwargs)


def test_from_mapping_rejects_unknown_keys():
    assert ObsPerturbation.from_mapping(None) == ObsPerturbation()
    assert ObsPerturbation.from_mapping({"delay_steps": 2}).delay_steps == 2
    with pytest.raises(ValueError, match="unknown"):
        ObsPerturbation.from_mapping({"delay": 2})


def test_run_tag_names_each_setting():
    assert run_tag(ObsPerturbation()) == "baseline"
    assert run_tag(ObsPerturbation(), replan_every=2) == "replan2"
    assert run_tag(ObsPerturbation(delay_steps=4), replan_every=2) == "replan2_delay4"
    assert run_tag(ObsPerturbation(pixel_noise_std=25.0, drop_prob=0.25)) == "noise25_drop0.25"
    assert run_tag(ObsPerturbation(proprio_noise_std=0.5)) == "pnoise0.5"


# --- ObservationChannel ----------------------------------------------------------------------------------------


def test_identity_channel_returns_the_same_objects():
    ch = ObservationChannel(ObsPerturbation())
    v0, p0 = _frame(0), _proprio(0)
    assert ch.reset(v0, p0, seed=0) == (v0, p0)
    for t in range(1, 5):
        v, p = _frame(t), _proprio(t)
        out_v, out_p = ch.step(v, p)
        assert out_v is v and out_p is p


@pytest.mark.parametrize("delay", [0, 1, 2, 4])
def test_delay_shows_the_observation_from_k_steps_ago(delay):
    out = _run(ObsPerturbation(delay_steps=delay), steps=10)
    for t, (visual, proprio) in enumerate(out):
        seen = max(t - delay, 0)  # before `delay` steps have passed, the first observation is shown
        assert visual.dtype == np.uint8
        np.testing.assert_array_equal(visual, _frame(seen))
        np.testing.assert_array_equal(proprio, _proprio(seen))


def test_channel_reset_clears_the_previous_episode():
    ch = ObservationChannel(ObsPerturbation(delay_steps=3))
    ch.reset(_frame(0), _proprio(0), seed=0)
    for t in range(1, 6):
        ch.step(_frame(t), _proprio(t))
    ch.reset(_frame(100), _proprio(100), seed=0)
    visual, _ = ch.step(_frame(101), _proprio(101))
    np.testing.assert_array_equal(visual, _frame(100))


def test_step_before_reset_raises():
    with pytest.raises(RuntimeError):
        ObservationChannel(ObsPerturbation(delay_steps=1)).step(_frame(1), _proprio(1))


def test_pixel_noise_stays_in_range_keeps_dtype_and_has_the_right_std():
    ch = ObservationChannel(ObsPerturbation(pixel_noise_std=10.0))
    clean = np.full((1, 3, 64, 64), 128, dtype=np.uint8)
    noisy, proprio = ch.reset(clean, _proprio(0), seed=channel_seed(3))
    assert noisy.dtype == np.uint8 and noisy.shape == clean.shape
    assert (noisy != clean).any()
    assert np.std(noisy.astype(float) - 128) == pytest.approx(10.0, rel=0.05)
    np.testing.assert_array_equal(proprio, _proprio(0))  # proprio noise is separate and off here
    # Clipping: a white image cannot go above 255, a black one below 0.
    white, _ = ch.step(np.full_like(clean, 255), _proprio(1))
    black, _ = ch.step(np.zeros_like(clean), _proprio(2))
    assert white.max() == 255 and black.min() == 0


def test_proprio_noise_only_touches_proprio():
    ch = ObservationChannel(ObsPerturbation(proprio_noise_std=0.5))
    visual, proprio = ch.reset(_frame(7), _proprio(7), seed=0)
    np.testing.assert_array_equal(visual, _frame(7))
    assert proprio.dtype == np.float32 and not np.allclose(proprio, _proprio(7))


def test_noise_is_reproducible_per_episode_seed_and_differs_across_episodes():
    pert = ObsPerturbation(pixel_noise_std=20.0, drop_prob=0.3)
    a, b, c = _run(pert, seed=1), _run(pert, seed=1), _run(pert, seed=2)
    for (va, pa), (vb, pb) in zip(a, b, strict=True):
        np.testing.assert_array_equal(va, vb)
        np.testing.assert_array_equal(pa, pb)
    assert any(not np.array_equal(va, vc) for (va, _), (vc, _) in zip(a, c, strict=True))


def test_dropped_frames_repeat_the_last_delivered_observation():
    ch = ObservationChannel(ObsPerturbation(drop_prob=0.5))
    last = ch.reset(_frame(0), _proprio(0), seed=channel_seed(0))
    shown = []
    for t in range(1, 201):
        out = ch.step(_frame(t), _proprio(t))
        seen_t = int(out[0].flat[0])
        assert seen_t == t or out is last  # either the new frame, or exactly the previous one
        shown.append(seen_t)
        last = out
    assert ch.dropped == sum(1 for t, s in enumerate(shown, start=1) if s != t)
    assert 60 < ch.dropped < 140  # about half of 200
    assert shown == sorted(shown)  # time never goes backwards


def test_noisy_dropped_frame_is_the_same_noisy_image():
    ch = ObservationChannel(ObsPerturbation(pixel_noise_std=30.0, drop_prob=0.5))
    prev = ch.reset(_frame(50), _proprio(0), seed=channel_seed(5))
    for t in range(1, 50):
        out = ch.step(_frame(50), _proprio(t))
        if int(out[1][0, 0]) != t:  # dropped: proprio is still the old one
            assert out[0] is prev[0]
        prev = out


class _FakeTensor:
    """Just enough of torch.Tensor for the channel: detach/cpu/numpy and new_tensor."""

    def __init__(self, arr):
        self.arr = np.asarray(arr)

    def detach(self):
        return self

    def cpu(self):
        return self

    def numpy(self):
        return self.arr

    def new_tensor(self, data):
        return _FakeTensor(np.asarray(data, dtype=self.arr.dtype))


def test_noise_keeps_tensor_type():
    ch = ObservationChannel(ObsPerturbation(pixel_noise_std=5.0))
    visual, _ = ch.reset(_FakeTensor(_frame(100)), _proprio(0), seed=0)
    assert isinstance(visual, _FakeTensor) and visual.arr.dtype == np.uint8


def test_works_with_torch_tensors():
    torch = pytest.importorskip("torch")
    ch = ObservationChannel(ObsPerturbation(delay_steps=1, pixel_noise_std=5.0, proprio_noise_std=0.1))
    v, p = ch.reset(torch.full((1, 3, 8, 8), 100, dtype=torch.uint8), torch.zeros(1, 4), seed=0)
    v, p = ch.step(torch.zeros(1, 3, 8, 8, dtype=torch.uint8), torch.ones(1, 4))
    assert isinstance(v, torch.Tensor) and v.dtype == torch.uint8 and v.float().mean() > 50  # still step 0
    assert isinstance(p, torch.Tensor) and p.dtype == torch.float32


# --- env wrapper and evaluator patch ----------------------------------------------------------------------------


class _FakeEnv:
    """Mimics jepa-wms' PixelWrapper on Wall: info["proprio"] is a copy of the true state."""

    def __init__(self):
        self.t = 0
        self.max_episode_steps = 30

    def steps_left(self):
        return self.max_episode_steps - self.t

    def eval_state(self, goal_state, cur_state):
        return {"success": bool(np.allclose(goal_state, cur_state))}

    def step_multiple(self, actions):
        obses, rewards, dones, infos = [], [], [], []
        for _ in actions:
            self.t += 1
            info = defaultdict(float, {"state": _proprio(self.t)[0], "proprio": _proprio(self.t)})
            obses.append(_frame(self.t))
            rewards.append(0.0)
            dones.append(self.t >= self.max_episode_steps)
            infos.append(info)
        return obses, rewards, dones, infos


def test_wrapper_delays_the_planner_view_but_keeps_the_true_state():
    env = PerturbedObservationEnv(_FakeEnv(), ObservationChannel(ObsPerturbation(delay_steps=2)))
    env.start_episode(_frame(0), _proprio(0), episode_seed=1)
    obses, _, _, infos = env.step_multiple([None] * 5)
    assert [int(o.flat[0]) for o in obses] == [0, 0, 1, 2, 3]
    assert [float(i["proprio"][0, 0]) for i in infos] == [0, 0, 1, 2, 3]
    assert [float(i["state"][0]) for i in infos] == [1, 2, 3, 4, 5]  # success uses the true state
    assert isinstance(infos[0], defaultdict) and infos[0]["missing"] == 0.0


def test_wrapper_forwards_everything_else_to_the_env():
    inner = _FakeEnv()
    env = PerturbedObservationEnv(inner, ObservationChannel(ObsPerturbation()))
    assert env.steps_left() == 30 and env.max_episode_steps == 30
    env.max_episode_steps = 12  # attribute writes reach the wrapped env, as with gym wrappers
    assert inner.max_episode_steps == 12 and env.steps_left() == 12
    assert env.eval_state(np.ones(2), np.ones(2))["success"]


def test_identity_wrapper_matches_the_unwrapped_env():
    plain = _FakeEnv().step_multiple([None] * 6)
    env = PerturbedObservationEnv(_FakeEnv(), ObservationChannel(ObsPerturbation()))
    env.start_episode(_frame(0), _proprio(0), episode_seed=1)
    wrapped = env.step_multiple([None] * 6)
    for a, b in zip(plain[0], wrapped[0], strict=True):
        np.testing.assert_array_equal(a, b)
    assert plain[1:3] == wrapped[1:3]
    for a, b in zip(plain[3], wrapped[3], strict=True):
        np.testing.assert_array_equal(a["proprio"], b["proprio"])
        np.testing.assert_array_equal(a["state"], b["state"])


class _FakeEvaluator:
    def set_episode(self, cfg, agent, env, ep_seed, task_idx=-1):
        init = {"visual": _frame(128), "proprio": _proprio(0)}
        goal = {"visual": _frame(200), "proprio": _proprio(9)}
        return init, goal, [], False


def test_patch_set_episode_perturbs_the_start_but_not_the_goal():
    env = PerturbedObservationEnv(_FakeEnv(), ObservationChannel(ObsPerturbation(pixel_noise_std=10.0)))
    evaluator, other = _FakeEvaluator(), _FakeEvaluator()
    patch_set_episode(evaluator, env)
    init, goal, expert, success = evaluator.set_episode(None, None, env, ep_seed=4, task_idx=0)
    assert not np.array_equal(init["visual"], _frame(128))  # the planner's first view is noisy
    np.testing.assert_array_equal(goal["visual"], _frame(200))  # the goal is clean
    assert (expert, success) == ([], False)
    # Same episode seed -> same noise, so --resume reproduces an episode exactly.
    again, *_ = evaluator.set_episode(None, None, env, ep_seed=4)
    np.testing.assert_array_equal(init["visual"], again["visual"])
    # The channel was started: the next simulator step is delivered relative to this episode.
    assert env.channel.steps == 0
    # Other evaluator instances are not affected.
    np.testing.assert_array_equal(other.set_episode(None, None, env, 4)[0]["visual"], _frame(128))


def test_run_tag_marks_delay_compensation():
    assert run_tag(ObsPerturbation(delay_steps=4), replan_every=2, compensation="none") == "replan2_delay4"
    assert run_tag(ObsPerturbation(delay_steps=4), replan_every=2, compensation="spread") == "replan2_delay4_comp"
    assert run_tag(ObsPerturbation(delay_steps=4), replan_every=2, compensation="zero") == "replan2_delay4_compzero"


def test_channel_reports_the_step_of_the_delivered_observation():
    ch = ObservationChannel(ObsPerturbation(delay_steps=3))
    ch.reset(_frame(0), _proprio(0), seed=channel_seed(1))
    seen = []
    for t in range(1, 8):
        visual, _ = ch.step(_frame(t), _proprio(t))
        assert ch.delivered_step == int(visual.flat[0])
        seen.append(ch.delivered_step)
    assert seen == [0, 0, 0, 1, 2, 3, 4]


def test_channel_keeps_the_step_of_a_frozen_frame():
    ch = ObservationChannel(ObsPerturbation(drop_prob=0.5))
    ch.reset(_frame(0), _proprio(0), seed=channel_seed(3))
    for t in range(1, 30):
        visual, _ = ch.step(_frame(t), _proprio(t))
        assert ch.delivered_step == int(visual.flat[0])
    assert ch.dropped > 0
