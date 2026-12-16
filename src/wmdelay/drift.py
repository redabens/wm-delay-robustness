"""Latent drift under observation delay: how far the planner's starting state is from the true present state.

With a delay of ``k`` simulator steps, the planner encodes the observation of step ``t - k`` while the world is at
step ``t``. For each step ``t`` of a trajectory and each delay ``k`` this module compares, in the world model's
latent space, the true present state ``z_t = encode(o_t)`` with:

- the **stale** state ``encode(o_{t-k})``: what the planner starts from without correction (weeks 2-3);
- the **predicted** state: ``encode(o_{t-k})`` rolled forward with the ``k`` actions executed since
  (``wmdelay.compensation``, week 5). Its distance to ``z_t`` is the world model's own prediction error.

**Metric.** The planner's L2 objective (jepa-wms ``ReprTargetDistMPCObjective``): mean squared difference over the
visual patch features, plus ``alpha`` times the mean squared difference over the proprio features (``alpha = 0.1``
on Wall). It is the cost the planner minimises towards the goal, so a drift of ``d`` means the planner starts as
far from the truth as a goal at cost ``d``. To compare models whose latent spaces have different scales, every
distance is also divided by the model's **scale**: the median distance between the encodings of two states from
different episodes.

**Uncertainty.** Steps of the same episode are not independent, so the episode is the bootstrap unit: each
episode's mean distance, then a percentile bootstrap of the mean over episodes (``wmdelay.bootstrap``).

Everything here is NumPy; the jepa-wms glue is in ``scripts/measure_drift.py``.
"""

from __future__ import annotations

import csv
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any

import numpy as np

from wmdelay.bootstrap import LEVEL, N_RESAMPLES, SEED, bootstrap_ci

KINDS = ("stale", "predicted")


def latent_distance(a: Any, b: Any, alpha: float = 0.1) -> float:
    """Planner L2 cost between two latents of one state each.

    ``a`` and ``b`` are arrays, or mappings with ``"visual"`` and (optionally) ``"proprio"`` arrays of matching
    shapes. With mappings: ``mean((a_v - b_v)^2) + alpha * mean((a_p - b_p)^2)``; with arrays: ``mean((a - b)^2)``.
    """
    if isinstance(a, Mapping) != isinstance(b, Mapping):
        raise TypeError("both latents must be arrays, or both mappings")
    if not isinstance(a, Mapping):
        return _mean_sq(a, b)
    if set(a) != set(b):
        raise ValueError(f"latents have different keys: {sorted(a)} vs {sorted(b)}")
    if "visual" not in a:
        raise ValueError(f"a latent mapping needs a 'visual' entry, got {sorted(a)}")
    d = _mean_sq(a["visual"], b["visual"])
    if "proprio" in a:
        d += alpha * _mean_sq(a["proprio"], b["proprio"])
    return d


def _mean_sq(a: Any, b: Any) -> float:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError(f"latent shapes differ: {a.shape} vs {b.shape}")
    return float(np.mean((a - b) ** 2))


def anchor_steps(length: int, delays: Sequence[int], every: int = 1) -> list[int]:
    """Steps ``t`` of a trajectory of ``length`` observations (steps ``0 .. length - 1``) where drift is measured.

    The same steps are used for every delay (``t >= max(delays)``), so all delays are compared on the same states.
    """
    if every < 1:
        raise ValueError(f"every must be >= 1, got {every}")
    if not delays or min(delays) < 0:
        raise ValueError(f"delays must be non-negative, got {list(delays)}")
    return list(range(max(delays), length, every))


def scale_from_pairs(latents_by_episode: Sequence[Sequence[Any]], alpha: float, n_pairs: int, seed: int) -> float:
    """Median distance between the latents of two random states from different episodes."""
    episodes = [list(e) for e in latents_by_episode if len(e)]
    if len(episodes) < 2:
        raise ValueError("need latents from at least two episodes")
    rng = np.random.default_rng(seed)
    dists = []
    for _ in range(n_pairs):
        i, j = rng.choice(len(episodes), size=2, replace=False)
        a = episodes[i][rng.integers(len(episodes[i]))]
        b = episodes[j][rng.integers(len(episodes[j]))]
        dists.append(latent_distance(a, b, alpha))
    scale = float(np.median(dists))
    if not scale > 0:
        raise ValueError("the scale is zero: all sampled states have the same latent")
    return scale


@dataclass(frozen=True)
class DriftRow:
    """One measured step: distances from the true present latent at step ``t`` (``obs_step = t - delay``)."""

    model: str
    episode: int
    t: int
    delay_steps: int
    stale: float
    predicted: float
    stale_true_shift: float  # true displacement between steps t - k and t (simulator units, NaN if unknown)


def write_rows(rows: Iterable[DriftRow], path: Path) -> None:
    rows = list(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=[x.name for x in fields(DriftRow)])
        w.writeheader()
        for r in rows:
            w.writerow(asdict(r))


def read_rows(path: Path) -> list[DriftRow]:
    with Path(path).open(newline="") as f:
        return [
            DriftRow(
                model=r["model"],
                episode=int(r["episode"]),
                t=int(r["t"]),
                delay_steps=int(r["delay_steps"]),
                stale=float(r["stale"]),
                predicted=float(r["predicted"]),
                stale_true_shift=float(r["stale_true_shift"]),
            )
            for r in csv.DictReader(f)
        ]


def episode_means(rows: Sequence[DriftRow], delay: int, kind: str) -> np.ndarray:
    """Mean ``kind`` distance of each episode at one delay, in episode order."""
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {KINDS}, got {kind!r}")
    by_ep: dict[int, list[float]] = {}
    for r in rows:
        if r.delay_steps == delay:
            by_ep.setdefault(r.episode, []).append(getattr(r, kind))
    return np.array([np.mean(by_ep[e]) for e in sorted(by_ep)], dtype=float)


def _mean(x: np.ndarray) -> np.ndarray:
    return np.mean(x, axis=-1)


def summarize(
    rows: Sequence[DriftRow],
    scale: float,
    n_resamples: int = N_RESAMPLES,
    level: float = LEVEL,
    seed: int = SEED,
) -> list[dict[str, Any]]:
    """One row per delay: mean stale and predicted distance over episodes, raw and divided by ``scale``,
    with percentile bootstrap intervals over episodes."""
    if not scale > 0:
        raise ValueError(f"scale must be > 0, got {scale}")
    models = {r.model for r in rows}
    if len(models) != 1:
        raise ValueError(f"summarize one model at a time, got {sorted(models)}")
    (model,) = models
    out = []
    for delay in sorted({r.delay_steps for r in rows}):
        row: dict[str, Any] = {"model": model, "delay_steps": delay}
        for kind in KINDS:
            per_ep = episode_means(rows, delay, kind)
            ci = bootstrap_ci(per_ep, stat=_mean, n_resamples=n_resamples, level=level, seed=seed)
            row["episodes"] = len(per_ep)
            row |= ci.as_dict(kind)
            row |= {
                f"{kind}_norm": ci.estimate / scale,
                f"{kind}_norm_ci_low": ci.low / scale,
                f"{kind}_norm_ci_high": ci.high / scale,
            }
        row["steps_per_episode"] = sum(1 for r in rows if r.delay_steps == delay) // max(row["episodes"], 1)
        row["scale"] = scale
        out.append(row)
    return out
