"""Bootstrap confidence intervals over episodes.

Every run evaluates the same episodes (same seed, same episode seeds), so two runs of one model differ only by
the condition (delay or noise). This module gives:

- :func:`bootstrap_ci`: a percentile interval for a statistic of one run (success rate, median final distance);
- :func:`paired_bootstrap_diff`: a percentile interval for the difference between two runs on the same episodes,
  resampling episode indices jointly, which removes the variation due to which episodes were drawn.

Method: ``n_resamples`` resamples of the ``n`` episodes with replacement, the statistic on each, and the
``(1 - level) / 2`` and ``(1 + level) / 2`` percentiles of the resampled values. The generator is seeded, so the
intervals are reproducible. With 10 episodes the intervals are wide (one episode = 10 points of success rate) and
the percentile bootstrap is known to be slightly too narrow for small samples: read them as a rough guide, not
as a test.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

N_RESAMPLES = 10_000
LEVEL = 0.95
SEED = 0

# A statistic maps a (resamples, episodes) array to one value per resample (row).
Statistic = Callable[[np.ndarray], np.ndarray]


def success_rate(x: np.ndarray) -> np.ndarray:
    return np.mean(x, axis=-1)


def median(x: np.ndarray) -> np.ndarray:
    return np.median(x, axis=-1)


STATISTICS: dict[str, Statistic] = {"success_rate": success_rate, "median": median}


@dataclass(frozen=True)
class Interval:
    estimate: float  # the statistic on the observed episodes
    low: float
    high: float

    def as_dict(self, prefix: str) -> dict[str, float]:
        return {prefix: self.estimate, f"{prefix}_ci_low": self.low, f"{prefix}_ci_high": self.high}


def _resample_indices(n: int, n_resamples: int, seed: int) -> np.ndarray:
    if n < 1:
        raise ValueError("need at least one episode")
    if n_resamples < 1:
        raise ValueError("n_resamples must be >= 1")
    return np.random.default_rng(seed).integers(0, n, size=(n_resamples, n))


def _percentiles(values: np.ndarray, level: float) -> tuple[float, float]:
    if not 0 < level < 1:
        raise ValueError(f"level must be in (0, 1), got {level}")
    alpha = (1 - level) / 2
    low, high = np.quantile(values, [alpha, 1 - alpha])
    return float(low), float(high)


def bootstrap_ci(
    values: Sequence[float],
    stat: Statistic = success_rate,
    n_resamples: int = N_RESAMPLES,
    level: float = LEVEL,
    seed: int = SEED,
) -> Interval:
    """Percentile bootstrap interval for ``stat`` of one run's per-episode ``values``."""
    x = np.asarray(values, dtype=float)
    idx = _resample_indices(len(x), n_resamples, seed)
    low, high = _percentiles(stat(x[idx]), level)
    return Interval(float(stat(x[None, :])[0]), low, high)


def paired_bootstrap_diff(
    values: Sequence[float],
    reference: Sequence[float],
    stat: Statistic = success_rate,
    n_resamples: int = N_RESAMPLES,
    level: float = LEVEL,
    seed: int = SEED,
) -> Interval:
    """Interval for ``stat(values) - stat(reference)``, where both are measured on the same episodes, in order.

    The same resampled episode indices are used for both runs, so an episode that is hard in both counts once.
    """
    x = np.asarray(values, dtype=float)
    r = np.asarray(reference, dtype=float)
    if x.shape != r.shape:
        raise ValueError(f"paired runs need the same episodes, got {x.shape} and {r.shape}")
    idx = _resample_indices(len(x), n_resamples, seed)
    low, high = _percentiles(stat(x[idx]) - stat(r[idx]), level)
    return Interval(float(stat(x[None, :])[0] - stat(r[None, :])[0]), low, high)
