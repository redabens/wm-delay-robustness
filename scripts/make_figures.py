"""Regenerate the week-3 table and figures from the run folders in ``results/``.

Reads every finished run (``summary.json`` with ``"complete": true`` and ``episodes.csv``), keeps the delay sweep
(no noise) and the pixel-noise sweep (no delay) at the chosen replanning rate and seed, and writes:

- ``results/week3_summary.csv``: one row per (model, delay, noise) with bootstrap intervals over episodes and the
  paired difference with the model's clean run (see ``src/wmdelay/bootstrap.py``);
- ``figures/success_vs_delay.png`` and ``figures/success_vs_noise.png``: success rate and median final distance,
  with 95% intervals, one line per model;
- ``figures/success_overview.png``: the report figure, success rate against delay (left) and against pixel noise
  (right) side by side, with the same intervals and a shared y axis;
- with ``--env pointmaze`` (week 4, second environment): only ``results/pointmaze_summary.csv`` and
  ``figures/pointmaze_success_vs_delay.png``, from the PointMaze runs;
- when runs with delay compensation exist (week 5, ``--delay-compensation`` in ``run_baseline.py``):
  ``results/week5_compensation.csv`` (each compensated run paired with the plain run at the same delay) and
  ``figures/compensation_vs_delay.png`` (success against delay, without and with compensation); with
  ``--env pointmaze``, ``results/pointmaze_compensation.csv`` and ``figures/pointmaze_compensation_vs_delay.png``;
- with another seed (``--seed 5``) or several (``--seed 1 5``): the same outputs, named with ``_seed5`` or
  ``_seed1_5`` before the extension (``results/week5_compensation_seed1_5.csv``), so the seed-1 files are never
  overwritten. Several seeds are pooled: each point holds the episodes of every seed (20 with two seeds of 10),
  and only settings run with every seed are kept (see ``wmdelay.sweep.pool_seeds``).

It also prints the Markdown tables used in docs/experiments.md. Runs on CPU; needs matplotlib
(``pip install -e ".[analysis]"``).

Example:
    python scripts/make_figures.py --results results --figures figures
    python scripts/make_figures.py --seed 1 5   # seeds 1 and 5 pooled
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from wmdelay.bootstrap import LEVEL, N_RESAMPLES, SEED  # noqa: E402
from wmdelay.sweep import (  # noqa: E402
    MODEL_LABELS,
    compensation_markdown_table,
    compensation_rows,
    gpu_warnings,
    load_run,
    markdown_table,
    pool_seeds,
    select_runs,
    summary_rows,
    write_compensation_csv,
    write_summary_csv,
)

# An episode succeeds when the final distance to the goal (x, y) is below this (jepa-wms eval_state of each env).
SUCCESS_RADII = {"wall": 4.5, "pointmaze": 0.5}
SUCCESS_RADIUS = SUCCESS_RADII["wall"]
# The final distance in the results is jepa-wms' state_dist, over the whole simulator state. On Wall the state is
# the (x, y) position, so that distance is the one the success radius applies to. On PointMaze the state also holds
# the velocity (qpos, qvel), so the distance is not comparable with the radius and the figure draws no radius line.
END_DISTANCE_LABELS = {
    "wall": "Median final distance to goal (log)",
    "pointmaze": "Median final state distance (log)",
}
DISTANCE_NOTES = {"wall": "", "pointmaze": " Final distance: position and velocity; success uses the position only."}
STATE_IS_POSITION = {"wall": True, "pointmaze": False}
ENV_LABELS = {"wall": "Wall", "pointmaze": "PointMaze"}
# Categorical colours, fixed per model (blue, orange, then teal for the week-4 DreamerV3 baseline). A model keeps
# its colour on every environment.
MODEL_COLORS = {
    "dino_wm_wall": "#257de0",
    "jepa_wm_wall": "#f47230",
    "dreamerv3_wall": "#139e85",
    "dino_wm_pointmaze": "#257de0",
    "jepa_wm_pointmaze": "#f47230",
}
MODEL_MARKERS = {
    "dino_wm_wall": "o",
    "jepa_wm_wall": "s",
    "dreamerv3_wall": "^",
    "dino_wm_pointmaze": "o",
    "jepa_wm_pointmaze": "s",
}
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e6e6e6"


def seed_suffix(seeds: list[int]) -> str:
    """File-name suffix: none for seed 1 alone (the files of weeks 3 to 5), else ``_seed5`` or ``_seed1_5``."""
    return "" if seeds == [1] else "_seed" + "_".join(str(s) for s in seeds)


def seed_label(seeds: list[int], n: int) -> str:
    """Figure note: ``seed 1, the same 10 episodes per point`` or ``seeds 1 and 5, the same 20 episodes per point
    (10 per seed)``."""
    if len(seeds) == 1:
        return f"seed {seeds[0]}, the same {n} episodes per point"
    names = ", ".join(str(s) for s in seeds[:-1]) + f" and {seeds[-1]}"
    return f"seeds {names}, the same {n} episodes per point ({n // len(seeds)} per seed)"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results", default=str(REPO_ROOT / "results"), help="folder that holds the run folders")
    p.add_argument("--figures", default=str(REPO_ROOT / "figures"), help="where to write the PNG figures")
    p.add_argument("--csv", help="summary CSV path (default: <results>/week3_summary.csv)")
    p.add_argument("--replan-every", type=int, default=2)
    p.add_argument("--compensation", default="spread", help="delay compensation of the week-5 runs (spread or zero)")
    p.add_argument(
        "--seed",
        "--seeds",
        dest="seeds",
        type=int,
        nargs="+",
        default=[1],
        help="run seed(s); several seeds are pooled, and outputs other than seed 1 get a _seed<...> suffix",
    )
    p.add_argument("--episodes", type=int, default=10, help="keep only runs with this many episodes")
    p.add_argument(
        "--env",
        choices=sorted(ENV_LABELS),
        default="wall",
        help="environment of the runs; pointmaze writes only pointmaze_summary.csv and pointmaze_success_vs_delay.png",
    )
    p.add_argument("--n-resamples", type=int, default=N_RESAMPLES)
    p.add_argument("--level", type=float, default=LEVEL)
    p.add_argument("--bootstrap-seed", type=int, default=SEED)
    return p.parse_args()


def _style_axis(ax, xlabel: str, ylabel: str) -> None:
    ax.set_xlabel(xlabel, color=TEXT_2)
    ax.set_ylabel(ylabel, color=TEXT_2)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(TEXT_2)
    ax.tick_params(colors=TEXT_2)


def _errorbar(ax, pts: list[dict], x_key: str, stat: str, model: str, shift: float) -> None:
    x = [r[x_key] + shift for r in pts]
    y = [r[stat] for r in pts]
    err = [[r[stat] - r[f"{stat}_ci_low"] for r in pts], [r[f"{stat}_ci_high"] - r[stat] for r in pts]]
    ax.errorbar(
        x,
        y,
        yerr=err,
        color=MODEL_COLORS.get(model, TEXT_2),
        marker=MODEL_MARKERS.get(model, "o"),
        markersize=6,
        linewidth=2,
        elinewidth=1.2,
        capsize=3,
        markeredgecolor="white",
        markeredgewidth=1,
        label=MODEL_LABELS.get(model, model),
    )


def plot_sweep(
    rows: list[dict],
    x_key: str,
    xlabel: str,
    title: str,
    path: Path,
    level: float,
    legend_loc: str = "lower left",
    env: str = "wall",
    seeds: list[int] | None = None,
) -> Path | None:
    if not rows:
        return None
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker

    models = sorted({r["model"] for r in rows})
    xs_all = sorted({r[x_key] for r in rows})
    span = (max(xs_all) - min(xs_all)) or 1.0
    offset = 0.012 * span  # small horizontal shift so the two models' intervals do not overlap
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), dpi=200)
    panels = (
        ("success_rate", "Success rate", (-0.03, 1.03)),
        ("median_end_distance", END_DISTANCE_LABELS[env], None),
    )
    for ax, (stat, ylabel, ylim) in zip(axes, panels, strict=True):
        for i, model in enumerate(models):
            pts = sorted((r for r in rows if r["model"] == model), key=lambda r: r[x_key])
            _errorbar(ax, pts, x_key, stat, model, (i - (len(models) - 1) / 2) * offset)
        if stat == "median_end_distance" and STATE_IS_POSITION[env]:
            ax.axhline(SUCCESS_RADII[env], color=TEXT_2, linestyle="--", linewidth=1)
            ax.annotate(
                "success radius",
                (0, SUCCESS_RADII[env]),
                xycoords=("axes fraction", "data"),
                xytext=(4, 3),
                textcoords="offset points",
                ha="left",
                va="bottom",
                color=TEXT_2,
                fontsize=8,
            )
        if stat == "median_end_distance":
            # Log scale: the intervals reach the two far failures (distance 40 to 50) seen in every setting.
            ax.set_yscale("log")
            ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
            # Under a decade (PointMaze), matplotlib labels some minor ticks: plain numbers there too, not 4 x 10^0.
            ax.yaxis.set_minor_formatter(matplotlib.ticker.LogFormatter(labelOnlyBase=False))
        if ylim:
            ax.set_ylim(*ylim)
        ax.set_xticks(xs_all)
        ax.set_xticklabels([f"{v:g}" for v in xs_all])
        _style_axis(ax, xlabel, ylabel)
    if len(models) > 1:
        axes[0].legend(frameon=False, labelcolor=TEXT, loc=legend_loc)
    n = rows[0]["episodes"]
    fig.suptitle(title, color=TEXT, fontsize=11, x=0.01, ha="left")
    fig.text(
        0.01,
        0.01,
        f"{ENV_LABELS[env]}, {seed_label(seeds or [1], n)}. "
        f"Bars: {level:.0%} percentile bootstrap over episodes.{DISTANCE_NOTES[env]}",
        color=TEXT_2,
        fontsize=8,
    )
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, facecolor="white")
    plt.close(fig)
    return path


def plot_overview(
    delay_rows: list[dict], noise_rows: list[dict], path: Path, level: float, seeds: list[int] | None = None
) -> Path | None:
    """Success rate against delay (left) and pixel noise (right), one line per model, shared y axis.

    Each panel's leftmost point is the model's clean run (delay 0, no noise), so both panels start from the same value.
    """
    if not delay_rows or not any(r["pixel_noise_std"] > 0 for r in noise_rows):
        return None
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    models = sorted({r["model"] for r in delay_rows + noise_rows})
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), dpi=200, sharey=True)
    panels = (
        (delay_rows, "delay_steps", "Observation delay (simulator steps)", "a. Delay (no noise)"),
        (noise_rows, "pixel_noise_std", "Gaussian pixel noise σ (0..255 scale)", "b. Pixel noise (no delay)"),
    )
    for ax, (rows, x_key, xlabel, panel_title) in zip(axes, panels, strict=True):
        xs_all = sorted({r[x_key] for r in rows})
        offset = 0.012 * ((max(xs_all) - min(xs_all)) or 1.0)
        for i, model in enumerate(models):
            pts = sorted((r for r in rows if r["model"] == model), key=lambda r: r[x_key])
            if pts:
                _errorbar(ax, pts, x_key, "success_rate", model, (i - (len(models) - 1) / 2) * offset)
        ax.set_ylim(-0.03, 1.03)
        ax.set_xticks(xs_all)
        ax.set_xticklabels([f"{v:g}" for v in xs_all])
        ax.set_title(panel_title, color=TEXT, fontsize=10, loc="left")
        _style_axis(ax, xlabel, "Success rate" if ax is axes[0] else "")
    if len(models) > 1:
        # Upper right of the delay panel: empty, since success falls with the delay (lower left holds DreamerV3).
        axes[0].legend(frameon=False, labelcolor=TEXT, loc="upper right")
    n = delay_rows[0]["episodes"]
    fig.text(
        0.01,
        0.01,
        f"Wall, {seed_label(seeds or [1], n)}, replanning every 2 actions. "
        f"Bars: {level:.0%} percentile bootstrap over episodes.",
        color=TEXT_2,
        fontsize=8,
    )
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, facecolor="white")
    plt.close(fig)
    return path


def plot_compensation(
    rows: list[dict], path: Path, level: float, seeds: list[int] | None = None, env: str = "wall"
) -> Path | None:
    """Success rate against delay, one colour per model: solid without compensation, dashed with it."""
    if not any(r["compensated"] and r["delay_steps"] > 0 for r in rows):
        return None
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    models = sorted({r["model"] for r in rows})
    xs_all = sorted({r["delay_steps"] for r in rows})
    offset = 0.015 * ((max(xs_all) - min(xs_all)) or 1.0)
    fig, ax = plt.subplots(figsize=(5.2, 3.6), dpi=200)
    series = [(m, c) for m in models for c in (False, True)]
    for i, (model, comp) in enumerate(series):
        pts = sorted(
            (r for r in rows if r["model"] == model and r["compensated"] == comp), key=lambda r: r["delay_steps"]
        )
        if not pts:
            continue
        shift = (i - (len(series) - 1) / 2) * offset
        x = [r["delay_steps"] + shift for r in pts]
        y = [r["success_rate"] for r in pts]
        err = [
            [r["success_rate"] - r["success_rate_ci_low"] for r in pts],
            [r["success_rate_ci_high"] - r["success_rate"] for r in pts],
        ]
        name = MODEL_LABELS.get(model, model)
        ax.errorbar(
            x,
            y,
            yerr=err,
            color=MODEL_COLORS.get(model, TEXT_2),
            marker=MODEL_MARKERS.get(model, "o"),
            markersize=6,
            linewidth=2,
            linestyle="--" if comp else "-",
            markerfacecolor="white" if comp else MODEL_COLORS.get(model, TEXT_2),
            elinewidth=1.2,
            capsize=3,
            label=f"{name}, compensated" if comp else name,
        )
    ax.set_ylim(-0.03, 1.03)
    ax.set_xticks(xs_all)
    ax.set_xticklabels([f"{v:g}" for v in xs_all])
    _style_axis(ax, "Observation delay (simulator steps)", "Success rate")
    ax.legend(frameon=False, labelcolor=TEXT, loc="lower left", fontsize=8)
    fig.suptitle("Catching up on the delay in imagination", color=TEXT, fontsize=11, x=0.01, ha="left")
    n = rows[0]["episodes"]
    fig.text(
        0.01,
        0.01,
        f"{ENV_LABELS[env]}, {seed_label(seeds or [1], n)}. Bars: {level:.0%} bootstrap.\n"
        "At delay 0 both curves are the same run (nothing to catch up on).",
        color=TEXT_2,
        fontsize=7,
    )
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, facecolor="white")
    plt.close(fig)
    return path


def plot_env_delay_sweep(selected: dict, args: argparse.Namespace) -> None:
    """Second environment (PointMaze): the delay sweep only, with its own table and figure."""
    results, label = Path(args.results), ENV_LABELS[args.env]
    rows = summary_rows(selected, n_resamples=args.n_resamples, level=args.level, seed=args.bootstrap_seed)
    rows = [r for r in rows if r["pixel_noise_std"] == 0]
    suffix = seed_suffix(args.seeds)
    print(f"table: {write_summary_csv(rows, args.csv or results / f'{args.env}_summary{suffix}.csv')}")
    for warning in gpu_warnings(rows):
        print(f"WARNING: {warning}")
    path = plot_sweep(
        rows,
        "delay_steps",
        "Observation delay (simulator steps)",
        f"Planning on {label} with delayed observations (replanning every {args.replan_every} actions)",
        Path(args.figures) / f"{args.env}_success_vs_delay{suffix}.png",
        args.level,
        legend_loc="upper right",
        env=args.env,
        seeds=args.seeds,
    )
    if path is not None:
        print(f"figure: {path}")
    print()
    print(markdown_table(rows))


def select_seeds(runs: list, args: argparse.Namespace, compensation: str = "none") -> dict:
    """The runs of ``args.seeds`` (see ``select_runs``); several seeds are pooled with ``pool_seeds``."""
    per_seed = [
        select_runs(
            runs,
            replan_every=args.replan_every,
            seed=seed,
            episodes=args.episodes,
            compensation=compensation,
            env=args.env,
        )
        for seed in args.seeds
    ]
    return per_seed[0] if len(per_seed) == 1 else pool_seeds(per_seed)


def report_compensation(runs: list, selected: dict, args: argparse.Namespace) -> None:
    """Week-5 table and figure: each compensated run paired with the plain run at the same delay (if any exist)."""
    compensated = select_seeds(runs, args, compensation=args.compensation)
    if not compensated:
        return
    # Wall keeps its week-5 file names; another environment gets its own, prefixed with its name.
    suffix = seed_suffix(args.seeds)
    stem = ("week5_compensation", "compensation_vs_delay")
    if args.env != "wall":
        stem = (f"{args.env}_compensation", f"{args.env}_compensation_vs_delay")
    comp_rows = compensation_rows(
        selected, compensated, n_resamples=args.n_resamples, level=args.level, seed=args.bootstrap_seed
    )
    print()
    print(f"table: {write_compensation_csv(comp_rows, Path(args.results) / f'{stem[0]}{suffix}.csv')}")
    for r in comp_rows:
        if r.get("gpu_differs_from_reference"):
            print(f"WARNING: {r['run_id']} and its run without compensation ran on different GPUs")
    fig_path = plot_compensation(
        comp_rows, Path(args.figures) / f"{stem[1]}{suffix}.png", args.level, args.seeds, env=args.env
    )
    if fig_path is not None:
        print(f"figure: {fig_path}")
    print()
    print(compensation_markdown_table(comp_rows))


def main() -> None:
    # The table header has "σ": a Windows console (cp1252) cannot encode it, so print UTF-8 everywhere.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    args = parse_args()
    results = Path(args.results)
    runs = [r for d in sorted(results.iterdir()) if d.is_dir() and (r := load_run(d)) is not None]
    selected = select_seeds(runs, args)
    if not selected:
        seeds = " and ".join(str(s) for s in args.seeds)
        sys.exit(
            f"No finished {ENV_LABELS[args.env]} runs with replanning every {args.replan_every} and seed {seeds} "
            f"in {results}"
        )
    if args.env != "wall":
        plot_env_delay_sweep(selected, args)
        report_compensation(runs, selected, args)
        return
    rows = summary_rows(selected, n_resamples=args.n_resamples, level=args.level, seed=args.bootstrap_seed)
    suffix = seed_suffix(args.seeds)
    csv_path = write_summary_csv(rows, args.csv or results / f"week3_summary{suffix}.csv")
    print(f"table: {csv_path}")
    for warning in gpu_warnings(rows):
        print(f"WARNING: {warning}")
    figures = Path(args.figures)
    delay_rows = [r for r in rows if r["pixel_noise_std"] == 0]
    # Noise figures: only models with a noise run (DreamerV3 has only the delay sweep; a lone clean point is no sweep).
    noisy_models = {r["model"] for r in rows if r["pixel_noise_std"] > 0}
    noise_rows = [r for r in rows if r["delay_steps"] == 0 and r["model"] in noisy_models]
    for path in (
        plot_sweep(
            delay_rows,
            "delay_steps",
            "Observation delay (simulator steps)",
            "Planning on Wall with delayed observations (replanning every 2 actions)",
            figures / f"success_vs_delay{suffix}.png",
            args.level,
            legend_loc="upper right",
            seeds=args.seeds,
        ),
        # Only when a noise run exists: the clean run alone is not a sweep.
        plot_sweep(
            noise_rows,
            "pixel_noise_std",
            "Gaussian pixel noise σ (0..255 scale)",
            "Planning on Wall with noisy observations (no delay, replanning every 2 actions)",
            figures / f"success_vs_noise{suffix}.png",
            args.level,
            seeds=args.seeds,
        )
        if any(r["pixel_noise_std"] > 0 for r in noise_rows)
        else None,
        plot_overview(delay_rows, noise_rows, figures / f"success_overview{suffix}.png", args.level, args.seeds),
    ):
        if path is not None:
            print(f"figure: {path}")
    print()
    print(markdown_table(rows))

    report_compensation(runs, selected, args)


if __name__ == "__main__":
    main()
