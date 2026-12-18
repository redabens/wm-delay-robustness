"""Delayed and noisy observations for the planning agent.

The planner only sees the world through the observations ``PlanEvaluator.unroll_agent`` builds from
``env.step_multiple`` (and the initial observation returned by ``PlanEvaluator.set_episode``). This module puts
an :class:`ObservationChannel` between the simulator and the planner:

- **delay**: at simulator step ``t`` the planner receives the observation of step ``max(t - k, 0)``;
- **frame drops**: with probability ``p`` the planner receives the previously delivered observation again
  (a frozen camera frame), instead of the new one;
- **noise**: Gaussian noise on the pixels (``0..255`` scale, rounded and clipped back to the image dtype) and,
  optionally, on the proprioceptive vector.

Only what the planner sees changes. The goal observation and the true simulator state used to decide success
(``info["state"]``) are never touched. The channel draws its randomness from its own NumPy generator, seeded
per episode, so the planner's random numbers and ``--resume`` stay exact.

Everything here runs on CPU without jepa-wms; the jepa-wms objects are only duck-typed.
"""

from __future__ import annotations

import copy
import types
from collections import deque
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

# Mixed into the episode seed so the channel's noise is not correlated with the simulator's own generator.
_CHANNEL_SEED_SALT = 0x0B5DE1A


@dataclass(frozen=True)
class ObsPerturbation:
    """How the observations given to the planner are degraded. The default is clean observations."""

    delay_steps: int = 0  # in simulator steps (Wall: 5 simulator steps per planner action)
    pixel_noise_std: float = 0.0  # Gaussian std on the 0..255 pixel scale
    proprio_noise_std: float = 0.0  # Gaussian std in proprio units (for Wall, proprio is the true state)
    drop_prob: float = 0.0  # probability that a new frame is lost and the previous one is shown again

    def __post_init__(self) -> None:
        if int(self.delay_steps) != self.delay_steps or self.delay_steps < 0:
            raise ValueError(f"delay_steps must be a non-negative integer, got {self.delay_steps}")
        if self.pixel_noise_std < 0 or self.proprio_noise_std < 0:
            raise ValueError("noise standard deviations must be >= 0")
        if not 0.0 <= self.drop_prob < 1.0:
            raise ValueError(f"drop_prob must be in [0, 1), got {self.drop_prob}")

    @property
    def is_identity(self) -> bool:
        return self == ObsPerturbation()

    @classmethod
    def from_mapping(cls, cfg: Mapping[str, Any] | None) -> ObsPerturbation:
        cfg = dict(cfg or {})
        unknown = set(cfg) - set(cls.__dataclass_fields__)
        if unknown:
            raise ValueError(f"unknown obs_perturbation keys: {sorted(unknown)}")
        return cls(**cfg)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def run_tag(
    perturbation: ObsPerturbation,
    replan_every: int | None = None,
    compensation: str = "none",
    replan_trigger: str = "none",
) -> str:
    """Short, stable name for a run's setting: ``baseline``, ``replan2``, ``replan2_delay4``, ``noise25`` ...

    A run with delay compensation (``wmdelay.compensation``) ends in ``_comp`` (``"spread"``) or ``_compzero``; one
    that replans on surprise (``wmdelay.surprise``) in ``_surprise``, or ``_surpriselog`` when it only records.
    """
    parts = []
    if replan_every is not None:
        parts.append(f"replan{replan_every}")
    if perturbation.delay_steps:
        parts.append(f"delay{perturbation.delay_steps}")
    if perturbation.pixel_noise_std:
        parts.append(f"noise{perturbation.pixel_noise_std:g}")
    if perturbation.proprio_noise_std:
        parts.append(f"pnoise{perturbation.proprio_noise_std:g}")
    if perturbation.drop_prob:
        parts.append(f"drop{perturbation.drop_prob:g}")
    if compensation == "spread":
        parts.append("comp")
    elif compensation != "none":
        parts.append(f"comp{compensation}")
    if replan_trigger == "on":
        parts.append("surprise")
    elif replan_trigger != "none":
        parts.append(f"surprise{replan_trigger}")
    return "_".join(parts) or "baseline"


def channel_seed(episode_seed: int) -> list[int]:
    """Seed of the channel's generator for one episode (independent of every other generator in the run)."""
    return [int(episode_seed), _CHANNEL_SEED_SALT]


def _add_noise(x: Any, std: float, rng: np.random.Generator, pixels: bool) -> Any:
    """``x + N(0, std)``, same type (NumPy array or torch tensor), dtype and device as ``x``.

    Pixels are rounded and clipped to ``0..255``; integer images keep their integer dtype.
    """
    if std == 0:
        return x
    is_tensor = hasattr(x, "detach")
    arr = x.detach().cpu().numpy() if is_tensor else np.asarray(x)
    noisy = arr.astype(np.float64) + rng.normal(0.0, std, size=arr.shape)
    if pixels:
        noisy = np.clip(np.rint(noisy), 0, 255)
    noisy = noisy.astype(arr.dtype)
    return x.new_tensor(noisy) if is_tensor else noisy


class ObservationChannel:
    """Turns the stream of true observations into what the planner receives, one simulator step at a time.

    Observations are ``(visual, proprio)`` pairs. Call :meth:`reset` with the episode's first observation, then
    :meth:`step` once per simulator step, in order.
    """

    def __init__(self, perturbation: ObsPerturbation):
        self.perturbation = perturbation
        self._history: deque[tuple[Any, Any]] = deque(maxlen=perturbation.delay_steps + 1)
        self._last: tuple[Any, Any] | None = None
        self._rng = np.random.default_rng(0)
        self.steps = 0
        self.dropped = 0
        self.delivered_step = 0  # simulator step of the observation the planner saw last

    def _deliver(self, visual: Any, proprio: Any) -> tuple[Any, Any]:
        p = self.perturbation
        out = (
            _add_noise(visual, p.pixel_noise_std, self._rng, pixels=True),
            _add_noise(proprio, p.proprio_noise_std, self._rng, pixels=False),
        )
        self._last = out
        return out

    def reset(self, visual: Any, proprio: Any, seed: int | list[int]) -> tuple[Any, Any]:
        """Start an episode. Before ``delay_steps`` steps have passed, the delayed observation is this one."""
        self._rng = np.random.default_rng(seed)
        self._history.clear()
        self._history.extend([(visual, proprio)] * self._history.maxlen)
        self.steps = 0
        self.dropped = 0
        self.delivered_step = 0
        return self._deliver(visual, proprio)

    def step(self, visual: Any, proprio: Any) -> tuple[Any, Any]:
        """Record the true observation of the new simulator step and return what the planner sees."""
        if self._last is None:
            raise RuntimeError("ObservationChannel.step() called before reset()")
        self.steps += 1
        self._history.append((visual, proprio))  # the oldest entry falls out: history[0] is step t - delay
        p = self.perturbation
        if p.drop_prob and self._rng.random() < p.drop_prob:
            self.dropped += 1
            return self._last
        self.delivered_step = max(self.steps - p.delay_steps, 0)
        return self._deliver(*self._history[0])


class PerturbedObservationEnv:
    """Wraps a jepa-wms planning env so ``step_multiple`` returns the planner's view of each step.

    Everything else (``prepare``, ``reset``, ``eval_state``, ``steps_left`` ...) is forwarded unchanged to the
    wrapped env, so goal images and success checks use the true simulator. In the returned ``info`` dicts only
    ``"proprio"`` is replaced; ``info["state"]`` is the true state.

    The wrapper also keeps the simulator actions executed in the episode, so the agent can tell which actions it
    sent after the observation it sees (:meth:`actions_since_observation`, used by ``wmdelay.compensation``).
    With a ``recorder`` (``wmdelay.trajectory.TrajectoryRecorder``, ``--save-trajectory``) it also records the true
    position, the step the planner saw and the action of every simulator step.
    """

    _OWN_ATTRS = frozenset({"env", "channel", "executed_actions", "recorder"})

    def __init__(self, env: Any, channel: ObservationChannel, recorder: Any = None):
        object.__setattr__(self, "env", env)
        object.__setattr__(self, "channel", channel)
        object.__setattr__(self, "executed_actions", [])
        object.__setattr__(self, "recorder", recorder)

    def __getattr__(self, name: str) -> Any:  # only called for attributes not found on the wrapper
        return getattr(self.env, name)

    def __setattr__(self, name: str, value: Any) -> None:
        if name in self._OWN_ATTRS:
            object.__setattr__(self, name, value)
        else:
            setattr(self.env, name, value)

    def start_episode(self, visual: Any, proprio: Any, episode_seed: int) -> tuple[Any, Any]:
        self.executed_actions = []
        return self.channel.reset(visual, proprio, channel_seed(episode_seed))

    def actions_since_observation(self) -> np.ndarray:
        """Simulator actions executed after the step of the observation the planner saw last, oldest first.

        Shape ``[n, action_dim]``; ``n = 0`` with clean observations, ``n = min(delay, steps)`` with a delay, and
        more after a dropped frame (the frozen frame is older).
        """
        if self.channel.steps != len(self.executed_actions):
            raise RuntimeError(
                f"{len(self.executed_actions)} actions recorded for {self.channel.steps} observed steps; "
                "was start_episode() called at the start of the episode?"
            )
        recent = self.executed_actions[self.channel.delivered_step :]
        if not recent:
            width = len(self.executed_actions[0]) if self.executed_actions else int(self.env.action_dim)
            return np.zeros((0, width), dtype=np.float32)
        return np.stack(recent).astype(np.float32)

    def step_multiple(self, actions: Any) -> tuple[list, list, list, list]:
        obses, rewards, dones, infos = self.env.step_multiple(actions)
        executed = []
        for action in actions[: len(obses)]:  # step_multiple stops early when the episode ends
            row = action.detach().cpu().numpy() if hasattr(action, "detach") else np.asarray(action)
            executed.append(row.reshape(-1))
        self.executed_actions.extend(executed)
        seen_obses, seen_infos = [], []
        for obs, info, action in zip(obses, infos, executed, strict=True):
            visual, proprio = self.channel.step(obs, info["proprio"])
            if self.recorder is not None:
                self.recorder.step(info["state"], self.channel.delivered_step, action)
            seen_info = copy.copy(info)  # shallow: keeps the type (jepa-wms uses a defaultdict)
            seen_info["proprio"] = proprio
            seen_obses.append(visual)
            seen_infos.append(seen_info)
        return seen_obses, rewards, dones, seen_infos


def _with_visual_proprio(td: Any, visual: Any, proprio: Any) -> Any:
    """Copy of an observation TensorDict / dict with new ``visual`` and ``proprio`` entries."""
    out = td.clone() if hasattr(td, "clone") else dict(td)
    out["visual"] = visual
    out["proprio"] = proprio
    return out


def patch_set_episode(evaluator: Any, env: PerturbedObservationEnv) -> None:
    """Make ``evaluator.set_episode`` (jepa-wms ``PlanEvaluator``) start the channel on the true first observation.

    The goal observation is returned untouched; the initial observation is replaced by the planner's view of it.
    Applies to this instance only.
    """
    original: Callable[..., Any] = evaluator.set_episode

    def set_episode(self: Any, cfg: Any, agent: Any, env_arg: Any, ep_seed: int, task_idx: int = -1) -> Any:
        init_obs, goal_obs, expert_obses, expert_success = original(cfg, agent, env_arg, ep_seed, task_idx=task_idx)
        visual, proprio = env.start_episode(init_obs["visual"], init_obs["proprio"], ep_seed)
        if env.recorder is not None:
            from wmdelay.trajectory import find_wall_layout

            goal = getattr(self, "state_g", None)  # true goal state (random_state goals), else the goal's proprio
            goal = goal_obs["proprio"] if goal is None else goal
            env.recorder.start(init_obs["proprio"], goal, find_wall_layout(env.env))
        return _with_visual_proprio(init_obs, visual, proprio), goal_obs, expert_obses, expert_success

    evaluator.set_episode = types.MethodType(set_episode, evaluator)
