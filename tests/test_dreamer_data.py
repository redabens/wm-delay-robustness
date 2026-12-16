import numpy as np
import pytest

from wmdelay.dreamer_data import (
    DreamerWallConfig,
    NormStats,
    fold_actions,
    sequence_actions,
    sequence_indices,
    split_trajectories,
)


def test_config_defaults_and_derived_sizes():
    cfg = DreamerWallConfig()
    assert cfg.action_dim == 10  # 5 simulator actions of 2 numbers, like DINO-WM's planned actions on Wall
    assert cfg.span == 35
    assert DreamerWallConfig.from_mapping(cfg.to_dict()) == cfg


@pytest.mark.parametrize("bad", [{"frameskip": 0}, {"seq_len": 1}, {"val_fraction": 1.0}, {"precision": 8}])
def test_config_rejects_bad_values(bad):
    with pytest.raises(ValueError):
        DreamerWallConfig(**bad)


def test_config_rejects_unknown_keys():
    with pytest.raises(ValueError, match="unknown"):
        DreamerWallConfig.from_mapping({"stoch": 32})


def test_fold_actions_matches_jepa_wms_unfolding():
    # jepa-wms executes a planned action with rearrange("t (f d) -> (t f) d"); folding must be its inverse.
    sim = np.arange(2 * 10 * 2).reshape(2, 10, 2)
    folded = fold_actions(sim, 5)
    assert folded.shape == (2, 2, 10)
    np.testing.assert_array_equal(folded.reshape(2, 2, 5, 2).reshape(2, 10, 2), sim)
    np.testing.assert_array_equal(folded[0, 1], sim[0, 5:10].reshape(-1))
    with pytest.raises(ValueError):
        fold_actions(sim[:, :9], 5)


def test_split_is_disjoint_and_complete():
    train, val = split_trajectories(100, 0.1, seed=42)
    assert len(val) == 10 and len(train) == 90
    assert set(train).isdisjoint(val) and set(train) | set(val) == set(range(100))
    np.testing.assert_array_equal(val, split_trajectories(100, 0.1, seed=42)[1])
    train, val = split_trajectories(1, 0.5, seed=0)
    assert len(train) == 1 and len(val) == 0


def test_norm_stats_round_trip_and_normalisation():
    rng = np.random.default_rng(0)
    actions = rng.normal(0.3, 2.0, size=(50, 20, 2))
    proprios = rng.normal(30.0, 5.0, size=(50, 21, 2))
    stats = NormStats.from_data(actions, proprios)
    assert NormStats.from_mapping(stats.to_dict()) == stats
    norm = stats.normalize_actions(actions).reshape(-1, 2)
    np.testing.assert_allclose(norm.mean(0), 0.0, atol=1e-9)
    np.testing.assert_allclose(norm.std(0, ddof=1), 1.0, atol=1e-9)
    constant = NormStats.from_data(np.zeros((2, 3, 2)), np.ones((2, 4, 2)))
    assert np.isfinite(constant.normalize_proprios(np.ones(2))).all()


def test_sequence_indices_stay_inside_trajectories():
    cfg = DreamerWallConfig()
    rng = np.random.default_rng(0)
    traj, frames = sequence_indices(rng, np.array([3, 7]), num_frames=51, cfg=cfg, batch_size=500)
    assert set(traj) <= {3, 7}
    assert frames.shape == (500, cfg.seq_len)
    assert frames.min() >= 0 and frames.max() <= 50
    assert (np.diff(frames, axis=1) == cfg.frameskip).all()
    with pytest.raises(ValueError):
        sequence_indices(rng, np.array([0]), num_frames=30, cfg=cfg, batch_size=1)


def test_sequence_actions_are_the_actions_between_frames():
    cfg = DreamerWallConfig(seq_len=3)
    # Action i of trajectory n is (n, i), so the folded actions show exactly which ones were taken.
    actions = np.stack(np.meshgrid(np.arange(4), np.arange(50), indexing="ij"), -1).astype(np.float32)
    traj, frames = np.array([2]), np.array([[7, 12, 17]])
    out = sequence_actions(actions, traj, frames, cfg.frameskip)
    assert out.shape == (1, 3, 10)
    np.testing.assert_array_equal(out[0, 0], 0.0)  # nothing led to the first frame
    np.testing.assert_array_equal(out[0, 1].reshape(5, 2), [[2, i] for i in range(7, 12)])
    np.testing.assert_array_equal(out[0, 2].reshape(5, 2), [[2, i] for i in range(12, 17)])
