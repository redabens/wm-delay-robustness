"""Replan when the world model's prediction and the received observation disagree (week 5, second correction).

With ``--replan-every K`` the agent executes ``K`` planned world-model actions, then replans. With
``--replan-on-surprise`` it executes the same plan one world-model action at a time and, before each further
action, compares two latent states of the same past simulator step, the step of the observation it has just
received:

- the **prediction**: the encoding of the observation the current plan started from, rolled forward with the world
  model (``model.unroll``) over the simulator actions executed between the two observations;
- the **observation**: the encoding of the observation just received.

With an observation delay both still refer to the same step, because the agent knows which step it sees (the delay
is known, as for ``wmdelay.compensation``). If the distance is above a threshold, the agent drops the rest of the
plan and replans at once; otherwise it executes the next planned action. After ``K`` actions it replans anyway, so
it never replans less often than with ``--replan-every K``; only extra, earlier plans are added.

The distance is the planner's L2 objective (jepa-wms ``ReprTargetDistMPCObjective``): mean squared difference of the
visual latents plus ``alpha`` times that of the proprioceptive latents.

Modes (``TRIGGER_MODES``):

- ``"none"``: no check, the agent executes ``K`` actions per plan (weeks 2 to 5);
- ``"log"``: every check is computed and recorded, but never triggers a replan. The agent then plans exactly as
  with ``--replan-every K``. Used on validation episodes to set the threshold (:func:`quantile_threshold`);
- ``"on"``: a check above the threshold makes the agent replan.

Everything here is duck-typed on the jepa-wms interface (``encode``, ``unroll``) and runs on CPU in the tests.
"""

from __future__ import annotations

import csv
import math
import os
import types
from collections.abc import Callable, Iterable, Sequence
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any

import numpy as np

from wmdelay.compensation import _map_latent, model_actions

TRIGGER_MODES = ("none", "log", "on")


def parse_trigger(value: str | float | None) -> tuple[str, float | None]:
    """``None`` -> ``("none", None)``, ``"log"`` -> ``("log", None)``, ``"0.8"`` -> ``("on", 0.8)``.

    Raises ``ValueError`` for anything else, including a threshold that is not a positive finite number.
    """
    if value is None or value == "none":
        return "none", None
    if value == "log":
        return "log", None
    try:
        threshold = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"expected 'log' or a positive threshold, got {value!r}") from None
    if not math.isfinite(threshold) or threshold <= 0:
        raise ValueError(f"the surprise threshold must be a positive number, got {value!r}")
    return "on", threshold


def latent_distance(a: Any, b: Any, alpha: float = 1.0) -> float:
    """Planner L2 distance between two latents of the same shape (tensors, or TensorDicts / dicts).

    For dicts: mean squared difference of ``"visual"`` plus ``alpha`` times that of ``"proprio"`` (other keys count
    with weight 1). For tensors: their mean squared difference.
    """
    if hasattr(a, "keys"):
        total = 0.0
        for key in a.keys():
            weight = alpha if key == "proprio" else 1.0
            total += weight * float((a[key].float() - b[key].float()).pow(2).mean())
        return total
    return float((a.float() - b.float()).pow(2).mean())


@dataclass
class SurpriseCheck:
    """One comparison of the prediction with a received observation."""

    episode: int
    sim_step: int  # simulator steps executed so far in the episode
    plan_step: int  # simulator step of the observation the current plan started from
    observed_step: int  # simulator step of the observation just received
    actions_in_plan: int  # world-model actions of the current plan already executed
    distance: float
    replanned: bool


CHECK_FIELDS = [f.name for f in fields(SurpriseCheck)]


class SurpriseReplanner:
    """Cuts a plan of up to ``max_actions`` world-model actions short when the observation contradicts the model.

    Args:
        model: world model with ``unroll(z_ctxt, act_suffix)`` (jepa-wms interface) and ``action_dim``.
        preprocessor: has ``normalize_actions`` (simulator units -> the model's normalised actions).
        env: ``wmdelay.perturb.PerturbedObservationEnv`` (its ``executed_actions`` and ``channel``).
        frameskip: simulator steps per world-model action.
        max_actions: world-model actions executed per plan without surprise (``--replan-every``).
        mode: ``"log"`` or ``"on"`` (see the module docstring).
        threshold: distance above which the agent replans (mode ``"on"`` only).
        alpha: weight of the proprioceptive part of the distance (the planner's ``planning_objective.alpha``).
    """

    def __init__(
        self,
        model: Any,
        preprocessor: Any,
        env: Any,
        frameskip: int,
        max_actions: int,
        mode: str = "on",
        threshold: float | None = None,
        alpha: float = 1.0,
        padding: str = "spread",
    ):
        if mode not in ("log", "on"):
            raise ValueError(f"mode must be 'log' or 'on', got {mode!r}")
        if mode == "on" and (threshold is None or not threshold > 0):
            raise ValueError("mode 'on' needs a positive threshold")
        if int(max_actions) < 2:
            raise ValueError(f"max_actions must be >= 2 (one check between two actions), got {max_actions}")
        self.model = model
        self.preprocessor = preprocessor
        self.env = env
        self.frameskip = int(frameskip)
        self.max_actions = int(max_actions)
        self.mode = mode
        self.threshold = threshold
        self.alpha = float(alpha)
        self.padding = padding
        self.checks: list[SurpriseCheck] = []
        self.reset(episode=-1)

    def reset(self, episode: int) -> None:
        """Start an episode: forget the current plan and zero the per-episode counters (``checks`` is kept)."""
        self.episode = int(episode)
        self.plan_calls = 0
        self.surprise_replans = 0
        self._queue: Any = None  # planned actions not executed yet, [n, action_dim]
        self._executed_in_plan = 0
        self._z_plan: Any = None
        self._plan_step = 0

    def _predict(self, observed_step: int) -> Any:
        """The model's latent for ``observed_step``, from the plan's start observation and the actions since."""
        sim_actions = np.stack(self.env.executed_actions[self._plan_step : observed_step]).astype(np.float32)
        act = model_actions(self.model, self.preprocessor, sim_actions, self.frameskip, self.padding)
        device = getattr(self.model, "device", None)
        if device is not None:
            act = act.to(device)
        pred = self.model.unroll(self._z_plan, act_suffix=act)  # [tau + m, 1, ...], time first
        return _map_latent(pred, lambda x: x[-1:].transpose(0, 1))  # [1, 1, ...]

    def _check(self, z: Any) -> SurpriseCheck | None:
        """Compare the prediction with the received observation; ``None`` if no newer observation arrived."""
        observed_step = int(self.env.channel.delivered_step)
        if observed_step <= self._plan_step:  # dropped frames: still the observation the plan started from
            return None
        predicted = self._predict(observed_step)
        observed = _map_latent(z, lambda x: x[:, -1:])  # encodings are batch first: [1, tau, ...] -> [1, 1, ...]
        check = SurpriseCheck(
            episode=self.episode,
            sim_step=len(self.env.executed_actions),
            plan_step=self._plan_step,
            observed_step=observed_step,
            actions_in_plan=self._executed_in_plan,
            distance=latent_distance(predicted, observed, self.alpha),
            replanned=False,
        )
        check.replanned = self.mode == "on" and check.distance > self.threshold
        self.checks.append(check)
        return check

    def plan(self, plan_fn: Callable[..., Any], z: Any, steps_left: int | None = None) -> Any:
        """Next world-model action ``[1, action_dim]``: from the current plan, or from a new plan of ``plan_fn``.

        ``z`` is the encoding of the observation the agent has just received (``GC_Agent.act``).
        """
        if self._queue is not None and len(self._queue) > 0 and self._executed_in_plan < self.max_actions:
            check = self._check(z)
            if check is None or not check.replanned:
                action, self._queue = self._queue[:1], self._queue[1:]
                self._executed_in_plan += 1
                return action
            self.surprise_replans += 1
        actions = plan_fn(z, steps_left=steps_left)  # [n <= max_actions, action_dim]
        self.plan_calls += 1
        self._z_plan = z
        self._plan_step = int(self.env.channel.delivered_step)
        self._queue = actions[1 : self.max_actions]
        self._executed_in_plan = 1
        return actions[:1]


def patch_agent_surprise(agent: Any, replanner: SurpriseReplanner) -> None:
    """Make ``agent.plan(z, steps_left)`` (jepa-wms ``GC_Agent``) go through ``replanner``. This instance only.

    Apply it after ``wmdelay.compensation.patch_agent_plan``, if any: the check then sees the raw encoding of the
    received observation, and new plans still start from the compensated state.
    """
    original: Callable[..., Any] = agent.plan

    def plan(self: Any, z: Any, steps_left: int | None = None) -> Any:
        return replanner.plan(original, z, steps_left=steps_left)

    agent.plan = types.MethodType(plan, agent)


def quantile_threshold(distances: Sequence[float], quantile: float) -> float:
    """Threshold for mode ``"on"``: the ``quantile`` of the distances recorded in mode ``"log"``."""
    if not 0 < quantile < 1:
        raise ValueError(f"quantile must be in (0, 1), got {quantile}")
    values = np.asarray([d for d in distances if math.isfinite(d)], dtype=np.float64)
    if values.size == 0:
        raise ValueError("no recorded distance to set the threshold from")
    return float(np.quantile(values, quantile))


def write_checks(checks: Iterable[SurpriseCheck], path: str | Path) -> Path:
    """Write the checks as CSV (temporary file, then rename: never a truncated file)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CHECK_FIELDS)
        writer.writeheader()
        for c in checks:
            writer.writerow(asdict(c))
    os.replace(tmp, path)
    return path


def read_checks(path: str | Path) -> list[SurpriseCheck]:
    """Read checks written by :func:`write_checks`."""
    out = []
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            out.append(
                SurpriseCheck(
                    episode=int(row["episode"]),
                    sim_step=int(row["sim_step"]),
                    plan_step=int(row["plan_step"]),
                    observed_step=int(row["observed_step"]),
                    actions_in_plan=int(row["actions_in_plan"]),
                    distance=float(row["distance"]),
                    replanned=row["replanned"] in ("True", "true", "1"),
                )
            )
    return out
