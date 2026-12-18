"""Record what happens in an episode, step by step, for the week-6 video (``run_baseline.py --save-trajectory``).

For every simulator step the recorder keeps the true position (``info["state"]``), the step of the observation the
planner saw (``ObservationChannel.delivered_step``) and the action executed, plus, once per episode, the start and
goal positions and the layout of the Wall environment (wall position, door, borders). This is enough to redraw the
episode as the world saw it and as the planner saw it (``scripts/make_video.py``), without storing images.

Files written in the run folder:

- ``trajectory.csv``: one row per (episode, simulator step): true position, position the planner saw and its step,
  action executed to reach this step (empty for step 0);
- ``trajectory_layout.json``: per episode, the goal position and the environment layout.

Runs without a GPU or the jepa-wms environment (tensors are converted with ``.tolist()`` when they have it).
"""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

TRAJECTORY_CSV = "trajectory.csv"
LAYOUT_JSON = "trajectory_layout.json"
FIELDS = ["episode", "sim_step", "true_x", "true_y", "seen_step", "seen_x", "seen_y", "action_x", "action_y"]
# Attributes of jepa-wms' DotWall (Wall environment) and of its wall_config that describe the layout.
WALL_ATTRS = ("wall_x", "hole_y")
WALL_CONFIG_ATTRS = ("wall_width", "door_space", "border_wall_loc", "img_size")


def _vec(x: Any) -> list[float]:
    """A position or action as a flat list of floats (torch tensor, NumPy array or sequence)."""
    if hasattr(x, "detach"):
        x = x.detach().cpu()
    return [float(v) for v in np.asarray(x, dtype=np.float64).reshape(-1)]


def _scalar(x: Any) -> float:
    return float(x.item()) if hasattr(x, "item") else float(x)


def find_wall_layout(env: Any, max_depth: int = 10) -> dict[str, float]:
    """The Wall layout of a (wrapped) environment, or ``{}`` for other environments.

    Follows ``.env`` through the gym wrappers until an object has ``wall_x`` (jepa-wms ``DotWall``).
    """
    for _ in range(max_depth):
        if env is None:
            return {}
        inner = env.__dict__ if hasattr(env, "__dict__") else {}
        if "wall_x" in inner and "hole_y" in inner:
            layout = {name: _scalar(getattr(env, name)) for name in WALL_ATTRS}
            cfg = getattr(env, "wall_config", None)
            for name in WALL_CONFIG_ATTRS:
                if cfg is not None and hasattr(cfg, name):
                    layout[name] = _scalar(getattr(cfg, name))
            return layout
        env = inner.get("env")
    return {}


@dataclass
class EpisodeTrajectory:
    episode: int
    start: list[float]
    goal: list[float]
    layout: dict[str, float] = field(default_factory=dict)
    true: list[list[float]] = field(default_factory=list)  # true position at each simulator step, step 0 first
    seen_step: list[int] = field(default_factory=list)  # step of the observation the planner saw at each step
    actions: list[list[float]] = field(default_factory=list)  # action executed to reach steps 1, 2, ...


class TrajectoryRecorder:
    """Collects :class:`EpisodeTrajectory` records; :meth:`write` saves them in a run folder."""

    def __init__(self) -> None:
        self.episodes: list[EpisodeTrajectory] = []
        self._next_episode: int | None = None

    @property
    def current(self) -> EpisodeTrajectory | None:
        return self.episodes[-1] if self.episodes else None

    def begin(self, episode: int) -> None:
        """Called before an episode runs; :meth:`start` then opens it when the start and goal are known."""
        self._next_episode = episode

    def start(self, start: Any, goal: Any, layout: dict[str, float] | None = None) -> None:
        if self._next_episode is None:
            raise RuntimeError("TrajectoryRecorder.start() called before begin()")
        ep = EpisodeTrajectory(self._next_episode, _vec(start), _vec(goal), dict(layout or {}))
        ep.true.append(_vec(start))
        ep.seen_step.append(0)
        self.episodes.append(ep)
        self._next_episode = None

    def step(self, state: Any, seen_step: int, action: Any) -> None:
        ep = self.current
        if ep is None:
            raise RuntimeError("TrajectoryRecorder.step() called before start()")
        ep.true.append(_vec(state))
        ep.seen_step.append(int(seen_step))
        ep.actions.append(_vec(action))

    def rows(self) -> list[dict[str, Any]]:
        out = []
        for ep in self.episodes:
            for t, (pos, seen) in enumerate(zip(ep.true, ep.seen_step, strict=True)):
                seen_pos = ep.true[seen]
                act = ep.actions[t - 1] if t > 0 else [None, None]
                out.append(
                    {
                        "episode": ep.episode,
                        "sim_step": t,
                        "true_x": pos[0],
                        "true_y": pos[1],
                        "seen_step": seen,
                        "seen_x": seen_pos[0],
                        "seen_y": seen_pos[1],
                        "action_x": act[0],
                        "action_y": act[1] if len(act) > 1 else None,
                    }
                )
        return out

    def load(self, run_dir: Path, episodes: set[int]) -> None:
        """Keep the trajectories already written for ``episodes`` (``--resume``): :meth:`write` rewrites them."""
        path = Path(run_dir) / LAYOUT_JSON
        if not path.is_file():
            return
        saved = {int(k) for k in json.loads(path.read_text())}
        self.episodes = [read_trajectory(run_dir, ep) for ep in sorted(saved & set(episodes))]

    def write(self, run_dir: Path) -> None:
        """Write both files (all recorded episodes), through temporary files like the other run outputs."""
        run_dir = Path(run_dir)
        tmp = run_dir / (TRAJECTORY_CSV + ".tmp")
        with open(tmp, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS)
            w.writeheader()
            for row in self.rows():
                w.writerow({k: ("" if v is None else v) for k, v in row.items()})
        tmp.replace(run_dir / TRAJECTORY_CSV)
        layout = {
            str(ep.episode): {"start": ep.start, "goal": ep.goal, "layout": ep.layout, "steps": len(ep.true) - 1}
            for ep in self.episodes
        }
        tmp = run_dir / (LAYOUT_JSON + ".tmp")
        tmp.write_text(json.dumps(layout, indent=2) + "\n")
        tmp.replace(run_dir / LAYOUT_JSON)


def read_trajectory(run_dir: Path, episode: int) -> EpisodeTrajectory:
    """Read one episode back from a run folder written with ``--save-trajectory``."""
    run_dir = Path(run_dir)
    meta = json.loads((run_dir / LAYOUT_JSON).read_text())[str(episode)]
    ep = EpisodeTrajectory(episode, meta["start"], meta["goal"], meta["layout"])
    with open(run_dir / TRAJECTORY_CSV, newline="") as f:
        rows = sorted((r for r in csv.DictReader(f) if int(r["episode"]) == episode), key=lambda r: int(r["sim_step"]))
    for r in rows:
        ep.true.append([float(r["true_x"]), float(r["true_y"])])
        ep.seen_step.append(int(r["seen_step"]))
        if r["action_x"] != "":
            ep.actions.append([float(r["action_x"]), float(r["action_y"])])
    return ep


def as_arrays(ep: EpisodeTrajectory) -> dict[str, np.ndarray]:
    """True and seen positions as ``[T + 1, 2]`` arrays, for drawing."""
    true = np.asarray(ep.true, dtype=np.float64)
    seen = true[np.asarray(ep.seen_step, dtype=int)]
    return {"true": true, "seen": seen, "goal": np.asarray(ep.goal[:2], dtype=np.float64)}
