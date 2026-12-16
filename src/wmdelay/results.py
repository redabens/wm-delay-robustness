"""Per-episode results, written as CSV so every run can be compared later."""

from __future__ import annotations

import csv
import math
import os
import statistics
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass, fields
from pathlib import Path


@dataclass
class EpisodeResult:
    run_id: str
    model: str
    env: str
    seed: int
    episode: int
    episode_seed: int
    success: bool
    end_distance: float  # true final state vs goal (runs before this fix: last observed proprio vs goal)
    reward: float
    episode_time_s: float
    planner: str
    horizon: int
    num_samples: int
    iterations: int
    # Observation perturbations (see wmdelay.perturb); 0 means clean observations.
    obs_delay_steps: int = 0
    obs_noise_std: float = 0.0  # pixel noise, 0..255 scale
    obs_proprio_noise_std: float = 0.0
    obs_drop_prob: float = 0.0
    obs_frames_dropped: int = 0  # frames actually lost in this episode
    # Last observation seen by the planner vs goal (jepa-wms' end_distance); -1 = not recorded.
    observed_end_distance: float = -1.0
    # Planner actions executed before replanning; 0 = not recorded (runs before this column, all at 6 on Wall).
    num_act_stepped: int = 0
    # Delay compensation (see wmdelay.compensation): "none", "spread" or "zero"; and the simulator steps the agent
    # imagined over during the episode (sum over its planning calls).
    delay_compensation: str = "none"
    compensated_steps: int = 0
    # Replanning on surprise (see wmdelay.surprise): "none", "log" or "on"; calls to the planner in the episode
    # (0 = not recorded: runs without the trigger), and how many of them a surprise caused.
    replan_trigger: str = "none"
    plan_calls: int = 0
    surprise_replans: int = 0


CSV_FIELDS = [f.name for f in fields(EpisodeResult)]
# Annotations are strings because of ``from __future__ import annotations``.
_FIELD_TYPES = {f.name: {"bool": bool, "int": int, "float": float, "str": str}[f.type] for f in fields(EpisodeResult)}


def write_csv(results: Iterable[EpisodeResult], path: str | Path) -> Path:
    """Write all rows to a temporary file, then rename it over ``path``.

    A crash or disconnect during the write leaves the previous complete CSV in place, never a truncated one.
    """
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


def read_csv(path: str | Path) -> list[dict[str, str]]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def _parse_bool(value: str) -> bool:
    if value in ("True", "true", "1"):
        return True
    if value in ("False", "false", "0"):
        return False
    raise ValueError(f"not a boolean: {value!r}")


_PARSERS = {bool: _parse_bool, int: int, float: float, str: str}


def read_results(path: str | Path) -> list[EpisodeResult]:
    """Read a CSV written by :func:`write_csv` back into typed :class:`EpisodeResult` rows.

    Columns missing from older CSVs take the dataclass default; a missing column without default is an error.
    """
    out = []
    for row in read_csv(path):
        kwargs = {}
        for f in fields(EpisodeResult):
            if f.name in row and row[f.name] != "":
                kwargs[f.name] = _PARSERS[_FIELD_TYPES[f.name]](row[f.name])
        out.append(EpisodeResult(**kwargs))
    return out


def _mean_std(values: Sequence[float]) -> tuple[float, float]:
    clean = [v for v in values if not math.isnan(v)]
    if not clean:
        return float("nan"), float("nan")
    std = statistics.stdev(clean) if len(clean) > 1 else 0.0
    return statistics.fmean(clean), std


def summarize(results: Sequence[EpisodeResult]) -> dict[str, float]:
    if not results:
        raise ValueError("no episodes to summarize")
    time_mean, time_std = _mean_std([r.episode_time_s for r in results])
    dist_mean, dist_std = _mean_std([r.end_distance for r in results])
    return {
        "episodes": len(results),
        "successes": sum(bool(r.success) for r in results),
        "success_rate": sum(bool(r.success) for r in results) / len(results),
        "episode_time_s_mean": time_mean,
        "episode_time_s_std": time_std,
        "end_distance_mean": dist_mean,
        "end_distance_std": dist_std,
    }
