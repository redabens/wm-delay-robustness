"""DreamerV3 world model and planning adapter, on CPU with a tiny model.

Needs torch and a dreamerv3-torch checkout (``DREAMERV3_DIR``); skipped otherwise.
"""

import os
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
if not os.environ.get("DREAMERV3_DIR") or not (Path(os.environ["DREAMERV3_DIR"]) / "networks.py").exists():
    pytest.skip("DREAMERV3_DIR does not point to a dreamerv3-torch checkout", allow_module_level=True)

from wmdelay.dreamer_data import DreamerWallConfig, NormStats  # noqa: E402
from wmdelay.dreamer_wm import (  # noqa: E402
    DreamerPlanningModel,
    DreamerPreprocessor,
    WallWorldModel,
    load_planning_model,
    save_model,
    to_model_images,
)

TINY = DreamerWallConfig(
    seq_len=4, image_size=16, dyn_stoch=4, dyn_discrete=4, dyn_deter=32, dyn_hidden=32, cnn_depth=4,
    mlp_layers=1, mlp_units=16, batch_size=3,
)  # fmt: skip
STATS = NormStats((0.0, 0.0), (0.5, 0.5), (32.0, 32.0), (10.0, 10.0))


@pytest.fixture
def wm():
    torch.manual_seed(0)
    return WallWorldModel(TINY, "cpu")


def _batch(cfg, b=3):
    t = cfg.seq_len
    is_first = torch.zeros(b, t)
    is_first[:, 0] = 1
    return {
        "image": torch.rand(b, t, cfg.image_size, cfg.image_size, 3),
        "proprio": torch.randn(b, t, cfg.proprio_dim),
        "action": torch.randn(b, t, cfg.action_dim),
        "is_first": is_first,
    }


def _obs(b=1, size=224):
    gen = torch.Generator().manual_seed(b)
    return {
        "visual": torch.randint(0, 256, (b, 1, 3, size, size), generator=gen).float(),
        "proprio": 32 + 10 * torch.randn(b, 1, 2, generator=gen),
    }


def test_to_model_images_shape_range_and_8bit_steps():
    x = to_model_images(torch.randint(0, 256, (2, 3, 224, 224)).float(), 64)
    assert x.shape == (2, 64, 64, 3)
    assert 0.0 <= x.min() and x.max() <= 1.0
    torch.testing.assert_close(x * 255, (x * 255).round())


def test_loss_is_finite_and_trains(wm):
    batch = _batch(TINY)
    opt = wm.make_optimizer()
    loss, metrics = wm.loss(batch)
    assert torch.isfinite(loss) and set(metrics) >= {"image_loss", "proprio_loss", "kl"}
    for _ in range(5):
        loss, _ = wm.loss(batch)
        opt(loss, wm.parameters())
    assert wm.loss(batch)[0].item() < metrics["loss"]
    err = wm.open_loop_proprio_error(batch, torch.ones(2))
    assert err.shape == (TINY.seq_len - 1,)


def test_preprocessor_round_trip():
    pre = DreamerPreprocessor(NormStats((0.1, -0.2), (0.4, 0.5), (30.0, 20.0), (9.0, 7.0)))
    a = torch.randn(10, 2)
    torch.testing.assert_close(pre.denormalize_actions(pre.normalize_actions(a)), a)
    torch.testing.assert_close(pre.normalize_proprios(torch.tensor([[30.0, 20.0]])), torch.zeros(1, 2))


@pytest.mark.parametrize("objective", ["goal_posterior", "feat_l2", "proprio_l2"])
def test_planning_interface(wm, objective):
    model = DreamerPlanningModel(wm, DreamerPreprocessor(STATS), objective)
    feat = TINY.dyn_stoch * TINY.dyn_discrete + TINY.dyn_deter
    with pytest.raises(RuntimeError):
        model.planning_cost(torch.zeros(6, 2, 10), torch.zeros(1, 1, feat))
    goal = model.encode(_obs(), act=False)
    z = model.encode(_obs(), act=True)
    assert goal.shape == z.shape == (1, 1, feat)
    assert model.encode(_obs(b=3), act=True).shape == (3, 1, feat)
    actions = torch.randn(6, 5, TINY.action_dim, generator=torch.Generator().manual_seed(0))
    assert model.unroll(z, actions).shape == (7, 5, feat)
    cost = model.planning_cost(actions, z)
    assert cost.shape == (5,) and (cost >= 0).all()
    # Each candidate's cost depends only on its own actions (needed for chunked CEM scoring).
    torch.testing.assert_close(model.planning_cost(actions[:, 2:3], z), cost[2:3])
    assert model.planning_cost(actions[:1], z).shape == (5,)  # last planning step: horizon 1
    assert model.decode_proprio(model.unroll(z, actions)).shape == (7, 5, TINY.proprio_dim)


def test_unroll_starts_from_the_context_feature(wm):
    model = DreamerPlanningModel(wm, DreamerPreprocessor(STATS))
    z = model.encode(_obs(), act=True)
    torch.testing.assert_close(model.unroll(z, torch.zeros(3, 2, TINY.action_dim))[0], z[:, 0].expand(2, -1))


def test_delay_compensation_gives_a_planning_state(wm):
    """The compensated state has the shape of an encoding, is the model's own imagination, and can be planned from."""
    from wmdelay.compensation import DelayCompensator

    pre = DreamerPreprocessor(STATS)
    model = DreamerPlanningModel(wm, pre)
    model.encode(_obs(), act=False)
    z = model.encode(_obs(), act=True)
    sim_actions = np.full((4, TINY.sim_action_dim), 0.5, dtype=np.float32)
    comp = DelayCompensator(model, pre, lambda: sim_actions, frameskip=TINY.frameskip)
    z_now = comp(z)
    assert z_now.shape == z.shape
    block = pre.normalize_actions(torch.full((1, 1, TINY.frameskip, TINY.sim_action_dim), 0.4)).reshape(1, 1, -1)
    torch.testing.assert_close(z_now[:, 0], model.unroll(z, block)[-1])
    assert model.planning_cost(torch.zeros(6, 3, TINY.action_dim), z_now).shape == (3,)


def test_save_and_load_give_the_same_costs(wm, tmp_path):
    model = DreamerPlanningModel(wm, DreamerPreprocessor(STATS))
    path = save_model(tmp_path / "model.pt", wm, STATS, {"step": 7})
    loaded, pre, meta = load_planning_model(path, "cpu")
    assert meta["step"] == 7 and pre.stats == STATS
    actions = torch.randn(6, 4, TINY.action_dim)
    for m in (model, loaded):
        m.encode(_obs(), act=False)
    z = model.encode(_obs(b=2), act=True)[:1]
    expected = model.planning_cost(actions, z).numpy()
    np.testing.assert_allclose(loaded.planning_cost(actions, z).numpy(), expected, rtol=1e-5)


def test_unknown_objective_is_rejected(wm):
    with pytest.raises(ValueError):
        DreamerPlanningModel(wm, DreamerPreprocessor(STATS), "cosine")
