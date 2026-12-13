"""Per-episode results, written as CSV so every run can be compared later."""

from __future__ import annotations

import csv
import math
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
    end_distance: float
    reward: float
    episode_time_s: float
    planner: str
    horizon: int
    num_samples: int
    iterations: int
    # Perturbations studied in later weeks; 0 means the clean baseline.
    obs_delay_steps: int = 0
    obs_noise_std: float = 0.0


CSV_FIELDS = [f.name for f in fields(EpisodeResult)]


def write_csv(results: Iterable[EpisodeResult], path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        writer.writeheader()
        for r in results:
            writer.writerow(asdict(r))
    return path


def read_csv(path: str | Path) -> list[dict[str, str]]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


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
