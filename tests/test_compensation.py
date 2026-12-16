import numpy as np
import pytest

from wmdelay.compensation import DelayCompensator, action_blocks, patch_agent_plan
from wmdelay.perturb import ObservationChannel, ObsPerturbation, PerturbedObservationEnv

torch = pytest.importorskip("torch")

FRAMESKIP = 5
SIM_DIM = 2

# --- action_blocks ---------------------------------------------------------------------------------------------


def test_no_action_gives_no_block():
    assert action_blocks(np.zeros((0, 2)), FRAMESKIP).shape == (0, FRAMESKIP, 2)


@pytest.mark.parametrize("n", [1, 2, 4, 5, 7, 10, 13])
@pytest.mark.parametrize("padding", ["spread", "zero"])
def test_blocks_keep_the_total_displacement(n, padding):
    actions = np.random.default_rng(n).uniform(-1, 1, size=(n, 2)).astype(np.float32)
    blocks = action_blocks(actions, FRAMESKIP, padding)
    assert blocks.shape == (-(-n // FRAMESKIP), FRAMESKIP, 2)
    np.testing.assert_allclose(blocks.reshape(-1, 2).sum(0), actions.sum(0), rtol=1e-5, atol=1e-6)


def test_full_blocks_are_kept_as_executed():
    actions = np.arange(14, dtype=np.float32).reshape(7, 2)
    blocks = action_blocks(actions, FRAMESKIP, "zero")
    np.testing.assert_array_equal(blocks[0], actions[:5])
    np.testing.assert_array_equal(blocks[1], [[10, 11], [12, 13], [0, 0], [0, 0], [0, 0]])


def test_spread_padding_repeats_the_mean_displacement():
    actions = np.array([[1.0, 0.0], [0.5, 1.0]], dtype=np.float32)
    (block,) = action_blocks(actions, FRAMESKIP, "spread")
    np.testing.assert_allclose(block, np.tile([[0.3, 0.2]], (FRAMESKIP, 1)), rtol=1e-6)


def test_invalid_blocks_are_rejected():
    with pytest.raises(ValueError, match="padding"):
        action_blocks(np.zeros((1, 2)), FRAMESKIP, "repeat")
    with pytest.raises(ValueError, match="shape"):
        action_blocks(np.zeros(3), FRAMESKIP)


# --- a toy Wall: the dot moves by 2 x action, the world model knows it exactly ----------------------------------


class _Preprocessor:
    """Per-dimension action normalisation, like jepa-wms' preprocessor (statistics in simulator units)."""

    action_mean = torch.tensor([0.1, -0.2])
    action_std = torch.tensor([0.5, 0.8])

    def normalize_actions(self, a):
        return (a - self.action_mean) / self.action_std

    def denormalize_actions(self, a):
        return a * self.action_std + self.action_mean


class _ToyWorldModel:
    """Latent = dot position ``[B, T, 2]``; one step = one block of ``FRAMESKIP`` normalised simulator actions."""

    action_dim = FRAMESKIP * SIM_DIM
    device = "cpu"

    def __init__(self):
        self.pre = _Preprocessor()

    def encode(self, proprio):
        return torch.as_tensor(np.asarray(proprio), dtype=torch.float32).reshape(1, 1, SIM_DIM)

    def unroll(self, z_ctxt, act_suffix):
        steps, batch, _ = act_suffix.shape
        sim = self.pre.denormalize_actions(act_suffix.reshape(steps, batch, FRAMESKIP, SIM_DIM))
        z = z_ctxt[:, -1].expand(batch, SIM_DIM)
        out = [z]
        for t in range(steps):
            z = z + 2 * sim[t].sum(1)
            out.append(z)
        return torch.stack(out)  # [T + 1, B, 2], like jepa-wms' unroll with one context frame


class _ToyWall:
    action_dim = SIM_DIM

    def __init__(self):
        self.pos = np.array([10.0, 20.0], dtype=np.float32)

    def step_multiple(self, actions):
        obses, rewards, dones, infos = [], [], [], []
        for a in actions:
            self.pos = self.pos + 2 * np.asarray(a, dtype=np.float32)
            obses.append(np.zeros((1, 3, 4, 4), dtype=np.uint8))
            rewards.append(0.0)
            dones.append(False)
            infos.append({"state": self.pos.copy(), "proprio": self.pos.copy()})
        return obses, rewards, dones, infos


def _episode(delay: int, padding: str | None, drop_prob: float = 0.0, plans: int = 3, act_per_plan: int = 10):
    """Replan every ``act_per_plan`` simulator steps, as with ``--replan-every 2`` on Wall.

    Returns, for each plan, the state the planner starts from and the true state at that time.
    """
    wall = _ToyWall()
    env = PerturbedObservationEnv(wall, ObservationChannel(ObsPerturbation(delay_steps=delay, drop_prob=drop_prob)))
    model = _ToyWorldModel()
    _, proprio = env.start_episode(np.zeros((1, 3, 4, 4), np.uint8), wall.pos.copy(), episode_seed=1)
    comp = None
    if padding is not None:
        comp = DelayCompensator(model, model.pre, env.actions_since_observation, FRAMESKIP, padding)
    rng = np.random.default_rng(0)
    starts, truths = [], []
    for _ in range(plans):
        z = model.encode(proprio)
        z = comp(z) if comp is not None else z
        starts.append(z.reshape(-1).numpy().copy())
        truths.append(wall.pos.copy())
        actions = torch.as_tensor(rng.uniform(-1, 1, size=(act_per_plan, SIM_DIM)), dtype=torch.float32)
        _, _, _, infos = env.step_multiple(actions)
        proprio = infos[-1]["proprio"]
    return np.array(starts), np.array(truths), comp


@pytest.mark.parametrize("delay", [1, 2, 4, 7])
@pytest.mark.parametrize("padding", ["spread", "zero"])
def test_compensation_recovers_the_present_state(delay, padding):
    starts, truths, comp = _episode(delay, padding)
    np.testing.assert_allclose(starts, truths, atol=1e-4)
    assert comp.compensated_steps == 2 * delay  # nothing to catch up on at the first plan
    assert comp.calls == 3


@pytest.mark.parametrize("delay", [2, 4])
def test_without_compensation_the_planner_starts_from_the_past(delay):
    starts, truths, _ = _episode(delay, None)
    np.testing.assert_allclose(starts[0], truths[0])
    assert np.linalg.norm(starts[1:] - truths[1:], axis=1).min() > 1e-3


def test_compensation_also_covers_dropped_frames():
    starts, truths, comp = _episode(2, "spread", drop_prob=0.6, plans=6)
    np.testing.assert_allclose(starts, truths, atol=1e-4)
    assert comp.compensated_steps > 2 * 5  # some frames were older than the delay


def test_compensation_is_a_no_op_without_delay():
    starts, truths, comp = _episode(0, "spread")
    np.testing.assert_allclose(starts, truths)
    assert comp.compensated_steps == 0


def test_tensordict_like_latents_keep_their_type_and_shape():
    class _DictModel(_ToyWorldModel):
        def unroll(self, z_ctxt, act_suffix):
            vis = super().unroll(z_ctxt["visual"], act_suffix)
            return type(z_ctxt)({"visual": vis, "proprio": vis[..., :1] * 3})

    class _TD(dict):
        pass

    model = _DictModel()
    actions = np.array([[0.5, 0.5]] * 3, dtype=np.float32)
    comp = DelayCompensator(model, model.pre, lambda: actions, FRAMESKIP)
    out = comp(_TD({"visual": torch.zeros(1, 1, 2), "proprio": torch.zeros(1, 1, 1)}))
    assert isinstance(out, _TD)
    assert out["visual"].shape == (1, 1, 2) and out["proprio"].shape == (1, 1, 1)
    np.testing.assert_allclose(out["visual"].reshape(-1).numpy(), [3.0, 3.0], atol=1e-5)


def test_frameskip_must_match_the_model_action_size():
    model = _ToyWorldModel()
    comp = DelayCompensator(model, model.pre, lambda: np.ones((2, 2), np.float32), frameskip=4)
    with pytest.raises(ValueError, match="action_dim"):
        comp(torch.zeros(1, 1, 2))


def test_patch_agent_plan_plans_from_the_compensated_state():
    class _Agent:
        def plan(self, z, steps_left=None):
            return z, steps_left

    model = _ToyWorldModel()
    agent = _Agent()
    actions = np.array([[1.0, 0.0]] * 4, dtype=np.float32)
    patch_agent_plan(agent, DelayCompensator(model, model.pre, lambda: actions, FRAMESKIP))
    z, steps_left = agent.plan(torch.zeros(1, 1, 2), steps_left=3)
    np.testing.assert_allclose(z.reshape(-1).numpy(), [8.0, 0.0], atol=1e-5)
    assert steps_left == 3
    assert isinstance(_Agent().plan(torch.zeros(1), 1)[0], torch.Tensor)  # other instances unchanged


def test_actions_since_observation_checks_its_bookkeeping():
    env = PerturbedObservationEnv(_ToyWall(), ObservationChannel(ObsPerturbation(delay_steps=2)))
    env.channel.reset(np.zeros(1), np.zeros(2), seed=1)  # start_episode() not called: no action history reset
    env.executed_actions.append(np.zeros(2))
    with pytest.raises(RuntimeError, match="start_episode"):
        env.actions_since_observation()
