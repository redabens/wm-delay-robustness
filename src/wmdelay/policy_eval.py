"""Roll out a reactive policy (no world model, no planner) with delayed or noisy observations.

Used for the Push-T bonus: the LeRobot diffusion policy acts in ``gym-pusht`` through the same
:class:`wmdelay.perturb.ObservationChannel` as the world-model planners, so "a delay of ``k`` simulator steps" means
the same thing for both: at step ``t`` the policy receives the observation of step ``max(t - k, 0)``. Success and
coverage always come from the true simulator.

Everything here runs on CPU without torch, gymnasium or lerobot: the environment and the policy are duck-typed
(``env.reset(seed=...)`` / ``env.step(action)`` with the gymnasium 5-tuple, and a function from the seen observation
to an action). ``scripts/run_diffusion_pusht.py`` plugs the real ones in.
"""

from __future__ import annotations

import csv
import os
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any

from wmdelay.perturb import ObservationChannel, channel_seed

PIXELS_KEY = "pixels"
STATE_KEY = "agent_pos"


@dataclass
class PolicyEpisodeResult:
    """One episode of a reactive policy. The first columns have the same names as in ``wmdelay.results``."""

    run_id: str
    model: str
    env: str
    seed: int
    episode: int
    episode_seed: int
    success: bool
    reward: float  # sum of the rewards of the episode
    episode_time_s: float
    obs_delay_steps: int = 0
    obs_noise_std: float = 0.0  # pixel noise, 0..255 scale
    obs_proprio_noise_std: float = 0.0
    obs_drop_prob: float = 0.0
    obs_frames_dropped: int = 0
    steps: int = 0  # simulator steps executed (the episode ends at the first success)
    max_coverage: float = -1.0  # Push-T: largest overlap between the block and the target; -1 = not reported
    final_coverage: float = -1.0


CSV_FIELDS = [f.name for f in fields(PolicyEpisodeResult)]
_PARSERS: dict[str, Callable[[str], Any]] = {
    "bool": lambda v: {"True": True, "False": False}[v],
    "int": int,
    "float": float,
    "str": str,
}


def write_csv(results: Iterable[PolicyEpisodeResult], path: str | Path) -> Path:
    """Write all rows to a temporary file, then rename it over ``path`` (never leaves a truncated CSV)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        writer.writeheader()
        for r in results:
            writer.writerow(asdict(r))
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    return path


def read_results(path: str | Path) -> list[PolicyEpisodeResult]:
    """Read a CSV written by :func:`write_csv`; the last row of an episode wins, rows are sorted by episode."""
    by_episode: dict[int, PolicyEpisodeResult] = {}
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            kwargs = {f.name: _PARSERS[f.type](row[f.name]) for f in fields(PolicyEpisodeResult) if row.get(f.name)}
            result = PolicyEpisodeResult(**kwargs)
            by_episode[result.episode] = result
    return [by_episode[ep] for ep in sorted(by_episode)]


def summarize(results: Sequence[PolicyEpisodeResult]) -> dict[str, float]:
    if not results:
        raise ValueError("no episodes to summarize")
    n = len(results)
    covered = [r.max_coverage for r in results if r.max_coverage >= 0]
    return {
        "episodes": n,
        "successes": sum(bool(r.success) for r in results),
        "success_rate": sum(bool(r.success) for r in results) / n,
        "max_coverage_mean": sum(covered) / len(covered) if covered else float("nan"),
        "steps_mean": sum(r.steps for r in results) / n,
        "episode_time_s_mean": sum(r.episode_time_s for r in results) / n,
    }


@dataclass
class Rollout:
    """What :func:`run_episode` measured, before it is turned into a CSV row."""

    success: bool
    reward: float
    steps: int
    max_coverage: float
    final_coverage: float
    frames_dropped: int
    episode_time_s: float


def run_episode(
    env: Any,
    act: Callable[[Mapping[str, Any]], Any],
    channel: ObservationChannel,
    episode_seed: int,
    max_steps: int,
) -> Rollout:
    """Run one episode: the policy only sees the observations ``channel`` delivers.

    ``env`` returns dict observations with ``"pixels"`` and ``"agent_pos"``; both go through the channel together,
    so a delayed image comes with the agent position of the same (past) step. ``act`` maps the seen observation
    (a new dict with these two keys) to the action of the next simulator step. The episode stops at the first
    success, when the environment ends it, or after ``max_steps`` steps.
    """
    start = time.time()
    obs, _info = env.reset(seed=int(episode_seed))
    pixels, state = channel.reset(obs[PIXELS_KEY], obs[STATE_KEY], channel_seed(int(episode_seed)))
    success = False
    total_reward = 0.0
    max_coverage = final_coverage = -1.0
    steps = 0
    while steps < max_steps:
        action = act({PIXELS_KEY: pixels, STATE_KEY: state})
        obs, reward, terminated, truncated, info = env.step(action)
        steps += 1
        total_reward += float(reward)
        if "coverage" in info:
            final_coverage = float(info["coverage"])
            max_coverage = max(max_coverage, final_coverage)
        success = success or bool(info.get("is_success", False))
        if success or terminated or truncated:
            break
        pixels, state = channel.step(obs[PIXELS_KEY], obs[STATE_KEY])
    return Rollout(
        success=success,
        reward=total_reward,
        steps=steps,
        max_coverage=max_coverage,
        final_coverage=final_coverage,
        frames_dropped=channel.dropped,
        episode_time_s=time.time() - start,
    )
