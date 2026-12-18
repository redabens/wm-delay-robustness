"""Collect finished runs into one table with bootstrap intervals (week-3 delay and noise sweeps).

A run is one folder ``<results>/<run_id>/`` with ``summary.json`` and ``episodes.csv``. Runs are grouped by
model, delay and pixel-noise level; the reference of a model is its run with no delay and no noise, at the same
replanning rate and seed. Everything here runs without a GPU or matplotlib.
"""

from __future__ import annotations

import csv
import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from wmdelay.bootstrap import (
    LEVEL,
    N_RESAMPLES,
    SEED,
    bootstrap_ci,
    median,
    paired_bootstrap_diff,
    success_rate,
)
from wmdelay.checkpoint import dedupe_episodes
from wmdelay.results import EpisodeResult, read_results

MODEL_LABELS = {
    "dino_wm_wall": "DINO-WM",
    "jepa_wm_wall": "JEPA-WM",
    "dreamerv3_wall": "DreamerV3",
    "dino_wm_pointmaze": "DINO-WM",
    "jepa_wm_pointmaze": "JEPA-WM",
}


@dataclass(frozen=True)
class Run:
    run_id: str
    model: str
    seed: int
    replan_every: int
    delay: int
    pixel_noise: float
    proprio_noise: float
    drop_prob: float
    episodes: list[EpisodeResult]
    gpu: str = ""  # GPU of the latest session (summary.json); "" if not recorded
    compensation: str = "none"  # delay compensation (wmdelay.compensation); "none" for runs before week 5
    replan_trigger: str = "none"  # replanning on surprise (wmdelay.surprise); "none" for runs without it
    env: str = "wall"  # environment of the episodes (episodes.csv "env" column)

    @property
    def key(self) -> tuple[str, int, float]:
        return (self.model, self.delay, self.pixel_noise)

    @property
    def is_reference(self) -> bool:
        return self.delay == 0 and self.pixel_noise == 0 and self.proprio_noise == 0 and self.drop_prob == 0


def load_run(run_dir: str | Path) -> Run | None:
    """A finished run, or ``None`` if the folder has no complete ``summary.json`` and ``episodes.csv``."""
    run_dir = Path(run_dir)
    summary_path, csv_path = run_dir / "summary.json", run_dir / "episodes.csv"
    if not (summary_path.exists() and csv_path.exists()):
        return None
    summary = json.loads(summary_path.read_text())
    if not summary.get("complete"):
        return None
    episodes = dedupe_episodes(read_results(csv_path))
    if not episodes:
        return None
    pert = summary.get("obs_perturbation") or {}
    return Run(
        run_id=summary.get("run_id", run_dir.name),
        model=episodes[0].model,
        seed=episodes[0].seed,
        replan_every=int(summary.get("num_act_stepped", 6)),
        delay=int(pert.get("delay_steps", 0)),
        pixel_noise=float(pert.get("pixel_noise_std", 0.0)),
        proprio_noise=float(pert.get("proprio_noise_std", 0.0)),
        drop_prob=float(pert.get("drop_prob", 0.0)),
        episodes=episodes,
        gpu=str(summary.get("gpu", "")),
        compensation=str(summary.get("delay_compensation", "none")),
        replan_trigger=str(summary.get("replan_trigger", "none")),
        env=episodes[0].env,
    )


def select_runs(
    runs: Iterable[Run],
    replan_every: int = 2,
    seed: int = 1,
    episodes: int | None = None,
    compensation: str = "none",
    replan_trigger: str = "none",
    env: str | None = "wall",
) -> dict[tuple[str, int, float], Run]:
    """Runs of the delay and pixel-noise sweeps (no proprio noise, no drops), keyed by (model, delay, noise).

    Only runs with the given delay compensation and replanning trigger are kept (default: none for both, the
    week-2/3 runs), and only runs on ``env`` (default: Wall; ``None`` keeps every environment).
    Raises ``ValueError`` if two runs have the same key, so a duplicate is never silently dropped.
    """
    out: dict[tuple[str, int, float], Run] = {}
    for run in runs:
        if run.replan_every != replan_every or run.seed != seed or run.proprio_noise or run.drop_prob:
            continue
        if run.compensation != compensation or run.replan_trigger != replan_trigger:
            continue
        if env is not None and run.env != env:
            continue
        if episodes is not None and len(run.episodes) != episodes:
            continue
        if run.delay and run.pixel_noise:
            continue  # combined delay + noise: not part of the reduced week-3 grid
        if run.key in out:
            raise ValueError(f"two runs for {run.key}: {out[run.key].run_id} and {run.run_id}")
        out[run.key] = run
    return out


def pool_seeds(selections: Sequence[Mapping[tuple[str, int, float], Run]]) -> dict[tuple[str, int, float], Run]:
    """Pool the runs of several seeds, one :func:`select_runs` result per seed, in the order given.

    Only keys present for every seed are kept, so a pooled point never mixes 10 and 20 episodes. The pooled run
    holds the episodes of each seed one after the other and has ``seed = -1``; two pooled runs of the same seeds
    therefore list the same episodes in the same order and can still be paired (the bootstrap then resamples the
    pooled episodes, without stratifying by seed). ``run_id`` joins the seed runs with ``+``; ``gpu`` is the common
    GPU, or the GPUs joined with ``,`` when the seeds ran on different ones.
    Raises ``ValueError`` if two seeds share an episode seed (for example seeds 1 and 2 share 4 of their first 10
    episodes, see ``wmdelay.config.episode_seed``): those episodes would be counted twice.
    """
    if not selections:
        return {}
    keys = set(selections[0]).intersection(*selections[1:])
    out: dict[tuple[str, int, float], Run] = {}
    for key in sorted(keys):
        runs = [sel[key] for sel in selections]
        episode_seeds = [e.episode_seed for r in runs for e in r.episodes]
        if len(set(episode_seeds)) != len(episode_seeds):
            raise ValueError(f"the runs {', '.join(r.run_id for r in runs)} share episode seeds; cannot pool them")
        gpus = sorted({r.gpu for r in runs})
        out[key] = replace(
            runs[0],
            run_id="+".join(r.run_id for r in runs),
            seed=-1,
            episodes=[e for r in runs for e in r.episodes],
            gpu=",".join(gpus),
        )
    return out


def _check_same_episodes(run: Run, ref: Run) -> None:
    a = [(e.episode, e.episode_seed) for e in run.episodes]
    b = [(e.episode, e.episode_seed) for e in ref.episodes]
    if a != b:
        raise ValueError(f"{run.run_id} and {ref.run_id} do not have the same episodes; cannot pair them")


def summary_rows(
    runs: Mapping[tuple[str, int, float], Run],
    n_resamples: int = N_RESAMPLES,
    level: float = LEVEL,
    seed: int = SEED,
) -> list[dict[str, Any]]:
    """One row per run: success rate and median final distance with intervals, and the paired difference with
    the model's reference run (no delay, no noise) when it exists.

    CEM planning is sensitive to the numerical differences between GPU types, so a run compared with a reference
    from another GPU gets ``gpu_differs_from_reference = True`` (see :func:`gpu_warnings`).
    """
    kw = {"n_resamples": n_resamples, "level": level, "seed": seed}
    rows = []
    for key in sorted(runs):
        run = runs[key]
        succ = [float(e.success) for e in run.episodes]
        dist = [e.end_distance for e in run.episodes]
        row: dict[str, Any] = {
            "model": run.model,
            "delay_steps": run.delay,
            "pixel_noise_std": run.pixel_noise,
            "episodes": len(run.episodes),
            "successes": int(sum(succ)),
            **bootstrap_ci(succ, success_rate, **kw).as_dict("success_rate"),
            **bootstrap_ci(dist, median, **kw).as_dict("median_end_distance"),
        }
        ref = runs.get((run.model, 0, 0.0))
        if ref is not None and ref is not run:
            _check_same_episodes(run, ref)
            ref_succ = [float(e.success) for e in ref.episodes]
            ref_dist = [e.end_distance for e in ref.episodes]
            row.update(paired_bootstrap_diff(succ, ref_succ, success_rate, **kw).as_dict("success_rate_diff"))
            row.update(paired_bootstrap_diff(dist, ref_dist, median, **kw).as_dict("median_end_distance_diff"))
            row["gpu_differs_from_reference"] = bool(run.gpu and ref.gpu and run.gpu != ref.gpu)
        row["gpu"] = run.gpu
        row["run_id"] = run.run_id
        rows.append(row)
    return rows


CSV_COLUMNS = [
    "model",
    "delay_steps",
    "pixel_noise_std",
    "episodes",
    "successes",
    "success_rate",
    "success_rate_ci_low",
    "success_rate_ci_high",
    "median_end_distance",
    "median_end_distance_ci_low",
    "median_end_distance_ci_high",
    "success_rate_diff",
    "success_rate_diff_ci_low",
    "success_rate_diff_ci_high",
    "median_end_distance_diff",
    "median_end_distance_diff_ci_low",
    "median_end_distance_diff_ci_high",
    "gpu",
    "gpu_differs_from_reference",
    "run_id",
]


def gpu_warnings(rows: Sequence[Mapping[str, Any]]) -> list[str]:
    """One line per run whose reference ran on another GPU type."""
    out = []
    for r in rows:
        if r.get("gpu_differs_from_reference"):
            out.append(
                f"{r['run_id']} ran on {r['gpu']} but the {MODEL_LABELS.get(r['model'], r['model'])} reference on "
                "another GPU: its difference with the reference mixes the GPU and the condition"
            )
    return out


def _fmt(value: Any) -> Any:
    return round(value, 4) if isinstance(value, float) else value


def write_summary_csv(rows: Sequence[Mapping[str, Any]], path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: _fmt(row.get(k, "")) for k in CSV_COLUMNS})
    return path


def markdown_table(rows: Sequence[Mapping[str, Any]]) -> str:
    """The README table: one line per run, intervals in brackets."""
    lines = [
        "| Model | Delay | Pixel noise σ | Success [95% CI] | Δ success vs. clean [95% CI] "
        "| Median final distance [95% CI] |",
        "|-------|-------|---------------|------------------|------------------------------|"
        "--------------------------------|",
    ]
    for r in rows:
        diff = "reference"
        if "success_rate_diff" in r:
            low, high = r["success_rate_diff_ci_low"], r["success_rate_diff_ci_high"]
            diff = f"{r['success_rate_diff']:+.1f} [{low:+.1f}, {high:+.1f}]"
        lines.append(
            f"| {MODEL_LABELS.get(r['model'], r['model'])} | {r['delay_steps']} | {r['pixel_noise_std']:g} "
            f"| {r['successes']}/{r['episodes']} [{r['success_rate_ci_low']:.1f}, {r['success_rate_ci_high']:.1f}] "
            f"| {diff} "
            f"| {r['median_end_distance']:.2f} [{r['median_end_distance_ci_low']:.2f}, "
            f"{r['median_end_distance_ci_high']:.2f}] |"
        )
    return "\n".join(lines)


def compensation_rows(
    plain: Mapping[tuple[str, int, float], Run],
    compensated: Mapping[tuple[str, int, float], Run],
    n_resamples: int = N_RESAMPLES,
    level: float = LEVEL,
    seed: int = SEED,
) -> list[dict[str, Any]]:
    """Delay sweep without and with delay compensation (week 5), one row per (model, delay, compensated).

    Only runs without pixel noise are used. Each compensated run is paired with the plain run of the same model and
    delay (same episodes): ``gain`` is the paired bootstrap difference, compensated minus plain. At delay 0 the
    compensation has nothing to catch up on, so the plain delay-0 run stands for both curves.
    """
    kw = {"n_resamples": n_resamples, "level": level, "seed": seed}
    rows = []
    keys = sorted({k for k in plain if k[2] == 0} | {k for k in compensated if k[2] == 0})
    for model, delay, noise in keys:
        for is_comp, runs in ((False, plain), (True, compensated)):
            run = runs.get((model, delay, noise))
            if run is None and is_comp and delay == 0:
                run = plain.get((model, delay, noise))  # compensation is a no-op without delay
            if run is None:
                continue
            succ = [float(e.success) for e in run.episodes]
            dist = [e.end_distance for e in run.episodes]
            row: dict[str, Any] = {
                "model": run.model,
                "delay_steps": delay,
                "compensated": is_comp,
                "compensation": run.compensation,
                "episodes": len(run.episodes),
                "successes": int(sum(succ)),
                **bootstrap_ci(succ, success_rate, **kw).as_dict("success_rate"),
                **bootstrap_ci(dist, median, **kw).as_dict("median_end_distance"),
            }
            ref = plain.get((model, delay, noise))
            if is_comp and ref is not None and ref is not run:
                _check_same_episodes(run, ref)
                ref_succ = [float(e.success) for e in ref.episodes]
                ref_dist = [e.end_distance for e in ref.episodes]
                row.update(paired_bootstrap_diff(succ, ref_succ, success_rate, **kw).as_dict("success_rate_gain"))
                row.update(paired_bootstrap_diff(dist, ref_dist, median, **kw).as_dict("median_end_distance_gain"))
                row["gpu_differs_from_reference"] = bool(run.gpu and ref.gpu and run.gpu != ref.gpu)
            row["gpu"] = run.gpu
            row["run_id"] = run.run_id
            rows.append(row)
    return rows


COMPENSATION_CSV_COLUMNS = [
    "model",
    "delay_steps",
    "compensated",
    "compensation",
    "episodes",
    "successes",
    "success_rate",
    "success_rate_ci_low",
    "success_rate_ci_high",
    "median_end_distance",
    "median_end_distance_ci_low",
    "median_end_distance_ci_high",
    "success_rate_gain",
    "success_rate_gain_ci_low",
    "success_rate_gain_ci_high",
    "median_end_distance_gain",
    "median_end_distance_gain_ci_low",
    "median_end_distance_gain_ci_high",
    "gpu",
    "gpu_differs_from_reference",
    "run_id",
]


def write_compensation_csv(rows: Sequence[Mapping[str, Any]], path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COMPENSATION_CSV_COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: _fmt(row.get(k, "")) for k in COMPENSATION_CSV_COLUMNS})
    return path


def compensation_markdown_table(rows: Sequence[Mapping[str, Any]]) -> str:
    """README table for week 5: success without and with compensation, and the paired gain."""
    lines = [
        "| Model | Delay | Compensation | Success [95% CI] | Gain vs. no compensation [95% CI] "
        "| Median final distance [95% CI] |",
        "|-------|-------|--------------|------------------|-----------------------------------|"
        "--------------------------------|",
    ]
    for r in rows:
        if r["compensated"] and r["delay_steps"] == 0:
            continue  # same run as the plain delay-0 row
        gain = ""
        if "success_rate_gain" in r:
            low, high = r["success_rate_gain_ci_low"], r["success_rate_gain_ci_high"]
            gain = f"{r['success_rate_gain']:+.1f} [{low:+.1f}, {high:+.1f}]"
        lines.append(
            f"| {MODEL_LABELS.get(r['model'], r['model'])} | {r['delay_steps']} "
            f"| {r['compensation'] if r['compensated'] else 'none'} "
            f"| {r['successes']}/{r['episodes']} [{r['success_rate_ci_low']:.1f}, {r['success_rate_ci_high']:.1f}] "
            f"| {gain} "
            f"| {r['median_end_distance']:.2f} [{r['median_end_distance_ci_low']:.2f}, "
            f"{r['median_end_distance_ci_high']:.2f}] |"
        )
    return "\n".join(lines)
