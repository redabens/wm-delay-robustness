"""Delay compensation: catch up on the delay in imagination before planning.

With a delay of ``k`` simulator steps, the planner's observation shows the world as it was ``k`` steps ago. The
agent knows the ``k`` actions it has executed since then. Before each planning call, the compensator encodes the
delayed observation as usual, rolls the world model forward with those actions (``model.unroll``), and gives the
predicted present latent state to the planner instead. Nothing is retrained, and the planner, its objective and its
settings are unchanged.

One world-model step is ``frameskip`` simulator steps (5 on Wall), and its action is the ``frameskip`` simulator
actions of that step, concatenated and normalised. The executed actions are cut into such blocks, oldest first. A
last block with fewer than ``frameskip`` actions (always the case for the week-2/3 delays 1, 2 and 4) is completed
in one of two ways:

- ``"spread"`` (default): each of the ``frameskip`` sub-steps gets the mean displacement ``sum(actions) / frameskip``.
  On Wall the dot moves by the sum of its actions (unless it hits the wall), so the block ends at the true position,
  and its per-step size stays close to the training actions (0.2 to 1.8, never 0).
- ``"zero"``: the executed actions followed by zero actions. Also ends at the true position on Wall, but zero
  actions never occur in the training data.

The compensator works with any model that has the jepa-wms interface (``encode``, ``unroll``, ``action_dim``):
DINO-WM, JEPA-WM and the DreamerV3 adapter (``wmdelay.dreamer_wm``).
"""

from __future__ import annotations

import types
from collections.abc import Callable
from typing import Any

import numpy as np

PADDINGS = ("spread", "zero")
MODES = ("none", *PADDINGS)  # "none" = no compensation (the week-2/3 runs)


def action_blocks(actions: np.ndarray, frameskip: int, padding: str = "spread") -> np.ndarray:
    """Cut simulator actions ``[n, d]`` (oldest first) into world-model action blocks ``[m, frameskip, d]``.

    Full blocks keep their actions; a last, partial block is completed as described in the module docstring.
    ``n = 0`` gives ``m = 0``.
    """
    if padding not in PADDINGS:
        raise ValueError(f"padding must be one of {PADDINGS}, got {padding!r}")
    if frameskip < 1:
        raise ValueError(f"frameskip must be >= 1, got {frameskip}")
    actions = np.asarray(actions, dtype=np.float32)
    if actions.ndim != 2:
        raise ValueError(f"actions must have shape [n, action_dim], got {actions.shape}")
    n, d = actions.shape
    n_full, rest = divmod(n, frameskip)
    blocks = [actions[i * frameskip : (i + 1) * frameskip] for i in range(n_full)]
    if rest:
        tail = actions[n_full * frameskip :]
        if padding == "spread":
            last = np.repeat(tail.sum(0, keepdims=True) / frameskip, frameskip, axis=0)
        else:
            last = np.concatenate([tail, np.zeros((frameskip - rest, d), dtype=np.float32)])
        blocks.append(last)
    if not blocks:
        return np.zeros((0, frameskip, d), dtype=np.float32)
    return np.stack(blocks).astype(np.float32)


def model_actions(model: Any, preprocessor: Any, sim_actions: np.ndarray, frameskip: int, padding: str) -> Any:
    """Simulator actions ``[n, d]`` -> normalised world-model actions ``[m, 1, frameskip * d]`` (torch).

    The blocks come from :func:`action_blocks`, normalised with ``preprocessor.normalize_actions``, on the CPU.
    """
    import torch

    blocks = torch.as_tensor(action_blocks(sim_actions, frameskip, padding))  # [m, f, d]
    blocks = preprocessor.normalize_actions(blocks)
    m, f, d = blocks.shape
    out = blocks.reshape(m, 1, f * d).float()  # same layout as the planner's "(f d)" actions
    action_dim = getattr(model, "action_dim", None)
    if action_dim is not None and out.shape[-1] != int(action_dim):
        raise ValueError(
            f"{f} x {d} simulator actions per block do not match the model's action_dim {action_dim}; check frameskip"
        )
    return out


def _map_latent(z: Any, fn: Callable[[Any], Any]) -> Any:
    """Apply ``fn`` to a latent tensor, or to each entry of a latent TensorDict / dict (same type returned)."""
    if hasattr(z, "keys"):
        return type(z)({k: fn(z[k]) for k in z.keys()})
    return fn(z)


class DelayCompensator:
    """Predicts the present latent state from the delayed observation's encoding and the actions sent since.

    Args:
        model: world model with ``unroll(z_ctxt, act_suffix)`` (jepa-wms interface) and ``action_dim``.
        preprocessor: has ``normalize_actions`` (simulator units -> the model's normalised actions).
        actions_since_observation: returns the simulator actions ``[n, d]`` executed after the observation the
            planner sees (``PerturbedObservationEnv.actions_since_observation``).
        frameskip: simulator steps per world-model step.
        padding: how a partial last block is completed (``"spread"`` or ``"zero"``).
    """

    def __init__(
        self,
        model: Any,
        preprocessor: Any,
        actions_since_observation: Callable[[], np.ndarray],
        frameskip: int,
        padding: str = "spread",
    ):
        if padding not in PADDINGS:
            raise ValueError(f"padding must be one of {PADDINGS}, got {padding!r}")
        self.model = model
        self.preprocessor = preprocessor
        self.actions_since_observation = actions_since_observation
        self.frameskip = int(frameskip)
        self.padding = padding
        self.compensated_steps = 0  # simulator steps imagined in the current episode (reset by the caller)
        self.calls = 0

    def reset(self) -> None:
        self.compensated_steps = 0
        self.calls = 0

    def model_actions(self, sim_actions: np.ndarray) -> Any:
        """Simulator actions ``[n, d]`` -> normalised world-model actions ``[m, 1, frameskip * d]`` (torch)."""
        return model_actions(self.model, self.preprocessor, sim_actions, self.frameskip, self.padding)

    def __call__(self, z: Any) -> Any:
        """Encoding of the delayed observation ``[1, tau, ...]`` -> predicted present state ``[1, 1, ...]``.

        Returns ``z`` unchanged when no action was executed since the observation (no delay, start of episode).
        """
        self.calls += 1
        sim_actions = self.actions_since_observation()
        if len(sim_actions) == 0:
            return z
        self.compensated_steps += len(sim_actions)
        act = self.model_actions(sim_actions)
        device = getattr(self.model, "device", None)
        if device is not None:
            act = act.to(device)
        pred = self.model.unroll(z, act_suffix=act)  # [tau + m, 1, ...]
        # Last predicted frame only, as [batch 1, time 1, ...]: the planner then starts from a single frame, as it
        # does from an encoded observation.
        return _map_latent(pred, lambda x: x[-1:].transpose(0, 1).contiguous())


def patch_agent_plan(agent: Any, compensator: DelayCompensator) -> None:
    """Make ``agent.plan(z, steps_left)`` (jepa-wms ``GC_Agent``) plan from ``compensator(z)``. This instance only.

    ``GC_Agent.act`` encodes the observation, then calls ``self.plan``; the planner and the goal are untouched.
    """
    original: Callable[..., Any] = agent.plan

    def plan(self: Any, z: Any, steps_left: int | None = None) -> Any:
        return original(compensator(z), steps_left=steps_left)

    agent.plan = types.MethodType(plan, agent)
