"""Push-T bonus (issue #32): table and figure of success against observation delay, for the world models and the
LeRobot diffusion policy.

Reads the finished Push-T run folders in ``results/`` and writes:

- ``results/pusht_summary.csv``: one row per run, with bootstrap intervals over episodes, the paired difference
  with the same method's run without delay, and, for a run with delay compensation, the paired difference with the
  plain run at the same delay (``src/wmdelay/pusht_report.py``);
- ``figures/pusht_success_vs_delay.png``: two panels with a shared y axis, the world models on their goal-reaching
  task (left) and the diffusion policy on the fixed-target task (right). The tasks differ, so the panels are read
  for their slopes, not against each other.

It also prints the Markdown table used in docs/experiments.md. Runs on CPU; needs matplotlib
(``pip install -e ".[analysis]"``).

Example:
    python scripts/make_pusht_figure.py --results results --figures figures
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from wmdelay.bootstrap import LEVEL, N_RESAMPLES, SEED  # noqa: E402
from wmdelay.pusht_report import METHOD_LABELS, markdown_table, select_runs, summary_rows, write_csv  # noqa: E402

# Same colours as the other figures: DINO-WM blue, JEPA-WM orange; teal for the method that is not a latent planner.
COLORS = {"dino_wm_pusht": "#257de0", "jepa_wm_pusht": "#f47230", "diffusion_pusht": "#139e85"}
MARKERS = {"dino_wm_pusht": "o", "jepa_wm_pusht": "s", "diffusion_pusht": "^"}
WORLD_MODELS = ("dino_wm_pusht", "jepa_wm_pusht")
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e6e6e6"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results", default=str(REPO_ROOT / "results"), help="folder that holds the run folders")
    p.add_argument("--figures", default=str(REPO_ROOT / "figures"), help="where to write the PNG figure")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--wm-episodes", type=int, default=10, help="keep world-model runs with this many episodes")
    p.add_argument("--policy-episodes", type=int, default=50, help="keep diffusion runs with this many episodes")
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


def _errorbar(ax, pts: list[dict], model: str, shift: float, compensated: bool = False) -> None:
    label = (
        f"{METHOD_LABELS[model]}, delay compensated"
        if compensated
        else f"{METHOD_LABELS[model]} (n = {pts[0]['episodes']})"
    )
    ax.errorbar(
        [r["delay"] + shift for r in pts],
        [r["success_rate"] for r in pts],
        yerr=[
            [r["success_rate"] - r["success_rate_ci_low"] for r in pts],
            [r["success_rate_ci_high"] - r["success_rate"] for r in pts],
        ],
        color=COLORS[model],
        marker=MARKERS[model],
        markersize=7 if compensated else 6,
        linewidth=0 if compensated else 2,
        elinewidth=1.2,
        capsize=3,
        markerfacecolor="white" if compensated else COLORS[model],
        markeredgecolor=COLORS[model] if compensated else "white",
        markeredgewidth=1.6 if compensated else 1,
        label=label,
    )


def plot(rows: list[dict], path: Path, level: float, seed: int) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    delays = sorted({r["delay"] for r in rows})
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.8), sharey=True)
    panels = (
        (axes[0], [m for m in WORLD_MODELS if any(r["model"] == m for r in rows)], "World models: reach a goal image"),
        (axes[1], ["diffusion_pusht"], "Diffusion policy: push the T onto the target"),
    )
    for ax, models, title in panels:
        for i, model in enumerate(models):
            shift = (i - (len(models) - 1) / 2) * 0.08  # side by side, so the intervals stay readable
            plain = [r for r in rows if r["model"] == model and r["compensation"] == "none"]
            comp = [r for r in rows if r["model"] == model and r["compensation"] != "none"]
            if plain:
                _errorbar(ax, plain, model, shift)
            if comp:
                _errorbar(ax, comp, model, shift + 0.16, compensated=True)
        _style_axis(ax, "Observation delay (simulator steps of 0.1 s)", "Success rate" if ax is axes[0] else "")
        ax.set_title(title, color=TEXT, fontsize=11, loc="left")
        ax.set_xticks(delays)
        ax.set_ylim(-0.03, 1.03)
        if ax.get_legend_handles_labels()[0]:  # under the axis: the curves use the whole panel
            ax.legend(frameon=False, fontsize=9, labelcolor=TEXT, loc="upper left", bbox_to_anchor=(0, -0.2), ncol=2)
    fig.text(
        0.01,
        0.005,
        f"Push-T, seed {seed}, n episodes per point, {level:.0%} bootstrap intervals over episodes. The two tasks "
        "differ: compare how each curve changes with the delay, not the levels.",
        color=TEXT_2,
        fontsize=8,
    )
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    episodes = {"jepa_wm_pusht": args.wm_episodes, "dino_wm_pusht": args.wm_episodes}
    episodes["diffusion_pusht"] = args.policy_episodes
    runs = select_runs(args.results, args.seed, episodes)
    if not runs:
        sys.exit(f"No finished Push-T run of seed {args.seed} in {args.results}")
    rows = summary_rows(runs, n_resamples=args.n_resamples, level=args.level, seed=args.bootstrap_seed)
    csv_path = write_csv(rows, Path(args.results) / "pusht_summary.csv")
    fig_path = Path(args.figures) / "pusht_success_vs_delay.png"
    plot(rows, fig_path, args.level, args.seed)
    print(markdown_table(rows))
    for model in METHOD_LABELS:
        if any(r["model"] == model for r in rows) and (model, 0, "none") not in runs:
            print(f"WARNING: no run without delay for {METHOD_LABELS[model]}: its differences are empty")
    print(f"\nTable: {csv_path}\nFigure: {fig_path}")


if __name__ == "__main__":
    main()
