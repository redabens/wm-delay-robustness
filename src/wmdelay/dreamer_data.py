"""Offline Wall data for the DreamerV3 baseline: config, train/val split, normalisation and batch sampling.

DreamerV3 is trained here the way DINO-WM trains its own DreamerV3 baseline: offline, on the same random Wall
trajectories as DINO-WM (``wall_single``), without rewards. Only its world model is used, and plans are made by the
same CEM planner as DINO-WM and JEPA-WM (see ``wmdelay.dreamer_wm``).

One world-model step is ``frameskip`` simulator steps, as for DINO-WM on Wall: the model sees every 5th frame and
its action is the 5 simulator actions in between, concatenated (``2 x 5 = 10`` numbers). This keeps the planner
config (horizon 6, 6 planned actions per 30-step episode) unchanged.

Everything here is NumPy only, so it can be tested without a GPU.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass, fields
from typing import Any

import numpy as np


@dataclass(frozen=True)
class DreamerWallConfig:
    """Data, model and optimisation settings. Model sizes and loss scales are the dreamerv3-torch defaults."""

    # Data
    frameskip: int = 5  # simulator steps per world-model step (same as DINO-WM on Wall)
    seq_len: int = 8  # world-model steps per training sequence (8 frames span 35 of the 50 simulator steps)
    image_size: int = 64  # DreamerV3's usual resolution; Wall frames are rendered at 65 x 65
    proprio_dim: int = 2  # dot position, the proprio given to the planners on Wall
    sim_action_dim: int = 2
    val_fraction: float = 0.1  # trajectories held out for the validation curve
    split_seed: int = 42
    # Model (dreamerv3-torch "defaults")
    dyn_stoch: int = 32
    dyn_discrete: int = 32
    dyn_deter: int = 512
    dyn_hidden: int = 512
    cnn_depth: int = 32
    mlp_layers: int = 5
    mlp_units: int = 1024
    unimix_ratio: float = 0.01
    kl_free: float = 1.0
    dyn_scale: float = 0.5
    rep_scale: float = 0.1
    # Optimisation (dreamerv3-torch "defaults": Adam, lr 1e-4, eps 1e-8, grad clip 1000)
    batch_size: int = 64  # sequences per batch: 64 x 8 = 512 frames
    lr: float = 1e-4
    opt_eps: float = 1e-8
    grad_clip: float = 1000.0
    precision: int = 32  # 16 = mixed precision (faster on a T4, as supported by dreamerv3-torch)
    train_steps: int = 60_000
    seed: int = 1

    def __post_init__(self) -> None:
        if self.frameskip < 1 or self.seq_len < 2:
            raise ValueError("frameskip must be >= 1 and seq_len >= 2")
        if not 0.0 <= self.val_fraction < 1.0:
            raise ValueError(f"val_fraction must be in [0, 1), got {self.val_fraction}")
        if self.precision not in (16, 32):
            raise ValueError(f"precision must be 16 or 32, got {self.precision}")

    @property
    def action_dim(self) -> int:
        """World-model action size: the ``frameskip`` simulator actions of one step, concatenated."""
        return self.sim_action_dim * self.frameskip

    @property
    def span(self) -> int:
        """Simulator steps covered by one training sequence."""
        return self.frameskip * (self.seq_len - 1)

    @classmethod
    def from_mapping(cls, cfg: Mapping[str, Any] | None) -> DreamerWallConfig:
        cfg = dict(cfg or {})
        unknown = set(cfg) - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f"unknown DreamerV3 config keys: {sorted(unknown)}")
        return cls(**cfg)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def fold_actions(actions: np.ndarray, frameskip: int) -> np.ndarray:
    """``[..., T * frameskip, d]`` simulator actions -> ``[..., T, frameskip * d]`` world-model actions.

    The layout matches jepa-wms, which unfolds a planned action with ``"t (f d) -> (t f) d"`` before executing it.
    """
    *lead, steps, dim = actions.shape
    if steps % frameskip:
        raise ValueError(f"{steps} simulator actions is not a multiple of frameskip={frameskip}")
    return actions.reshape(*lead, steps // frameskip, frameskip * dim)


def split_trajectories(num: int, val_fraction: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Random train / validation split of trajectory indices (sorted, disjoint, train never empty)."""
    if num < 1:
        raise ValueError("no trajectories")
    perm = np.random.default_rng(seed).permutation(num)
    n_val = min(int(round(num * val_fraction)), num - 1)
    return np.sort(perm[n_val:]), np.sort(perm[:n_val])


@dataclass(frozen=True)
class NormStats:
    """Per-dimension mean and std of the simulator actions and proprio, used to normalise both."""

    action_mean: tuple[float, ...]
    action_std: tuple[float, ...]
    proprio_mean: tuple[float, ...]
    proprio_std: tuple[float, ...]

    @classmethod
    def from_data(cls, actions: np.ndarray, proprios: np.ndarray) -> NormStats:
        """Statistics over all trajectories and steps, as jepa-wms' ``WallDataset(normalize_action=True)``."""
        a = actions.reshape(-1, actions.shape[-1]).astype(np.float64)
        p = proprios.reshape(-1, proprios.shape[-1]).astype(np.float64)
        # ddof=1 like torch.std, floored to avoid dividing by zero on a constant dimension.
        return cls(
            action_mean=tuple(a.mean(0).tolist()),
            action_std=tuple(np.maximum(a.std(0, ddof=1), 1e-6).tolist()),
            proprio_mean=tuple(p.mean(0).tolist()),
            proprio_std=tuple(np.maximum(p.std(0, ddof=1), 1e-6).tolist()),
        )

    @classmethod
    def from_mapping(cls, d: Mapping[str, Any]) -> NormStats:
        return cls(**{f.name: tuple(float(x) for x in d[f.name]) for f in fields(cls)})

    def to_dict(self) -> dict[str, list[float]]:
        return {k: list(v) for k, v in asdict(self).items()}

    def normalize_actions(self, a: np.ndarray) -> np.ndarray:
        return (a - np.asarray(self.action_mean)) / np.asarray(self.action_std)

    def normalize_proprios(self, p: np.ndarray) -> np.ndarray:
        return (p - np.asarray(self.proprio_mean)) / np.asarray(self.proprio_std)


def sequence_indices(
    rng: np.random.Generator, traj_ids: np.ndarray, num_frames: int, cfg: DreamerWallConfig, batch_size: int
) -> tuple[np.ndarray, np.ndarray]:
    """Pick ``batch_size`` random training windows.

    Returns ``(traj, frames)``: the trajectory of each window ``[B]`` and the frame indices ``[B, seq_len]``
    (every ``frameskip``-th frame from a random start). A trajectory has ``num_frames`` frames, so
    ``num_frames - 1`` actions.
    """
    max_start = num_frames - 1 - cfg.span
    if max_start < 0:
        raise ValueError(f"trajectories of {num_frames} frames are shorter than a sequence ({cfg.span + 1} frames)")
    traj = rng.choice(traj_ids, size=batch_size)
    start = rng.integers(0, max_start + 1, size=batch_size)
    frames = start[:, None] + cfg.frameskip * np.arange(cfg.seq_len)[None, :]
    return traj, frames


def sequence_actions(norm_actions: np.ndarray, traj: np.ndarray, frames: np.ndarray, frameskip: int) -> np.ndarray:
    """World-model actions for the windows of :func:`sequence_indices`, ``[B, seq_len, frameskip * d]``.

    Following dreamerv3-torch, ``action[t]`` is the action that *led to* frame ``t``: the ``frameskip`` simulator
    actions between frame ``t - 1`` and frame ``t``. The first action of a window is zero (``is_first``).
    """
    batch, seq_len = frames.shape
    dim = norm_actions.shape[-1]
    out = np.zeros((batch, seq_len, frameskip * dim), dtype=np.float32)
    for t in range(1, seq_len):
        # Simulator actions frames[:, t-1] ... frames[:, t] - 1, i.e. frameskip consecutive actions.
        idx = frames[:, t - 1, None] + np.arange(frameskip)[None, :]  # [B, frameskip]
        out[:, t] = norm_actions[traj[:, None], idx].reshape(batch, frameskip * dim)
    return out
