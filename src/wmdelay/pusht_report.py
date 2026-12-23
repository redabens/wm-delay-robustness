"""Push-T bonus: one table for the world models and the diffusion policy under the same observation delays.

The two methods play different Push-T tasks (see ``docs/experiments.md``), so each one is compared with itself:
every row gives the success rate at one delay with its bootstrap interval, and the paired difference with the same
method's run without delay, on the same episodes. A world-model run with delay compensation is also paired with the
plain run at the same delay.

Reads run folders written by ``scripts/run_baseline.py`` (``<model>_pusht_...``) and by
``scripts/run_diffusion_pusht.py`` (``diffusion_pusht_...``): only ``summary.json`` and the ``episode``,
``success``, ``obs_delay_steps`` and ``delay_compensation`` columns of ``episodes.csv`` are used, so both formats
work. Runs on CPU, without matplotlib.
"""

from __future__ import annotations

import csv
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from wmdelay.bootstrap import LEVEL, N_RESAMPLES, SEED, bootstrap_ci, paired_bootstrap_diff

METHOD_LABELS = {
    "jepa_wm_pusht": "JEPA-WM",
    "dino_wm_pusht": "DINO-WM",
    "diffusion_pusht": "Diffusion policy",
}
# The world models plan to a goal image; the diffusion policy pushes the T onto the fixed target.
TASKS = {"jepa_wm_pusht": "goal_reaching", "dino_wm_pusht": "goal_reaching", "diffusion_pusht": "fixed_target"}
CSV_COLUMNS = [
    "model",
    "method",
    "task",
    "seed",
    "delay",
    "compensation",
    "episodes",
    "successes",
    "success_rate",
    "success_rate_ci_low",
    "success_rate_ci_high",
    "diff_vs_no_delay",
    "diff_vs_no_delay_ci_low",
    "diff_vs_no_delay_ci_high",
    "diff_vs_plain",
    "diff_vs_plain_ci_low",
    "diff_vs_plain_ci_high",
    "episode_time_s_mean",
    "run_id",
]


@dataclass(frozen=True)
class PushTRun:
    run_id: str
    model: str
    seed: int
    delay: int
    compensation: str
    successes: dict[int, bool]  # episode index -> success
    episode_time_s_mean: float

    @property
    def key(self) -> tuple[str, int, str]:
        return (self.model, self.delay, self.compensation)

    def values(self) -> list[float]:
        return [float(self.successes[ep]) for ep in sorted(self.successes)]


def _parse_bool(value: str) -> bool:
    if value in ("True", "true", "1"):
        return True
    if value in ("False", "false", "0"):
        return False
    raise ValueError(f"not a boolean: {value!r}")


def load_run(run_dir: str | Path) -> PushTRun | None:
    """A finished Push-T run, or ``None`` if the folder is not one (no summary, not complete, another env)."""
    run_dir = Path(run_dir)
    summary_path, csv_path = run_dir / "summary.json", run_dir / "episodes.csv"
    if not (summary_path.exists() and csv_path.exists()):
        return None
    summary = json.loads(summary_path.read_text())
    if not summary.get("complete"):
        return None
    with open(csv_path, newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows or rows[0].get("env") != "pusht":
        return None
    perturbation = summary.get("obs_perturbation") or {}
    others = ("pixel_noise_std", "proprio_noise_std", "drop_prob")
    if any(perturbation.get(k) for k in others) or summary.get("replan_trigger", "none") != "none":
        return None  # only the delay sweep
    return PushTRun(
        run_id=run_dir.name,
        model=rows[0]["model"],
        seed=int(rows[0]["seed"]),
        delay=int(rows[0]["obs_delay_steps"]),
        compensation=rows[0].get("delay_compensation") or "none",
        successes={int(r["episode"]): _parse_bool(r["success"]) for r in rows},
        episode_time_s_mean=float(summary.get("episode_time_s_mean", float("nan"))),
    )


def select_runs(
    results_dir: str | Path, seed: int, episodes: Mapping[str, int], smoke: bool = False
) -> dict[tuple[str, int, str], PushTRun]:
    """The finished Push-T runs of ``seed`` with the expected number of episodes, by (model, delay, compensation).

    ``episodes`` maps a model name to its episode count (other models are ignored), which leaves out the
    feasibility and smoke runs. Two folders for the same setting are an error: one of them must be removed.
    """
    selected: dict[tuple[str, int, str], PushTRun] = {}
    for run_dir in sorted(p for p in Path(results_dir).iterdir() if p.is_dir()):
        if "smoke" in run_dir.name and not smoke:
            continue
        run = load_run(run_dir)
        if run is None or run.seed != seed or len(run.successes) != episodes.get(run.model):
            continue
        if run.key in selected:
            raise ValueError(f"two runs for {run.key}: {selected[run.key].run_id} and {run.run_id}")
        selected[run.key] = run
    return selected


def _paired(run: PushTRun, ref: PushTRun | None, prefix: str, **kw: Any) -> dict[str, Any]:
    empty = {prefix: None, f"{prefix}_ci_low": None, f"{prefix}_ci_high": None}
    if ref is None or ref is run:
        return empty
    if set(run.successes) != set(ref.successes):
        raise ValueError(f"{run.run_id} and {ref.run_id} do not hold the same episodes")
    return paired_bootstrap_diff(run.values(), ref.values(), **kw).as_dict(prefix)


def summary_rows(
    runs: Mapping[tuple[str, int, str], PushTRun],
    n_resamples: int = N_RESAMPLES,
    level: float = LEVEL,
    seed: int = SEED,
) -> list[dict[str, Any]]:
    """One row per run, ordered by method, delay, then plain before compensated."""
    kw = {"n_resamples": n_resamples, "level": level, "seed": seed}
    order = list(METHOD_LABELS)
    rows = []
    for run in sorted(runs.values(), key=lambda r: (order.index(r.model), r.delay, r.compensation != "none")):
        row: dict[str, Any] = {
            "model": run.model,
            "method": METHOD_LABELS[run.model],
            "task": TASKS[run.model],
            "seed": run.seed,
            "delay": run.delay,
            "compensation": run.compensation,
            "episodes": len(run.successes),
            "successes": sum(run.successes.values()),
        }
        row |= bootstrap_ci(run.values(), **kw).as_dict("success_rate")
        row |= _paired(run, runs.get((run.model, 0, "none")), "diff_vs_no_delay", **kw)
        plain = runs.get((run.model, run.delay, "none")) if run.compensation != "none" else None
        row |= _paired(run, plain, "diff_vs_plain", **kw)
        row |= {"episode_time_s_mean": run.episode_time_s_mean, "run_id": run.run_id}
        rows.append(row)
    return rows


def _fmt(value: Any) -> Any:
    if value is None:
        return ""
    return f"{value:.4g}" if isinstance(value, float) else value


def write_csv(rows: Sequence[Mapping[str, Any]], path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: _fmt(row.get(k)) for k in CSV_COLUMNS})
    return path


def _interval(row: Mapping[str, Any], prefix: str, signed: bool = False) -> str:
    if row.get(prefix) is None:
        return "-"
    sign = "+" if signed else ""
    return f"{row[prefix]:{sign}.2f} [{row[f'{prefix}_ci_low']:{sign}.2f}, {row[f'{prefix}_ci_high']:{sign}.2f}]"


def markdown_table(rows: Sequence[Mapping[str, Any]]) -> str:
    lines = [
        "| Method | Delay | Compensation | Success [95% CI] | Δ vs. no delay [95% CI] | Δ vs. plain [95% CI] |",
        "|--------|-------|--------------|------------------|-------------------------|----------------------|",
    ]
    for r in rows:
        success = f"{r['successes']}/{r['episodes']} [{r['success_rate_ci_low']:.2f}, {r['success_rate_ci_high']:.2f}]"
        cells = [
            r["method"],
            str(r["delay"]),
            "-" if r["compensation"] == "none" else r["compensation"],
            success,
            _interval(r, "diff_vs_no_delay", signed=True),
            _interval(r, "diff_vs_plain", signed=True),
        ]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)
