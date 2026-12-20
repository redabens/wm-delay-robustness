"""Draw the latent drift figure from the ``measure_drift.py`` runs in ``results/`` (issue #19).

Reads every ``<results>/*_drift_seed<S>_ep<N>/drift_summary.csv`` and writes ``figures/latent_drift_vs_delay.png``:
the planner L2 distance from the true present latent against the delay, divided by each model's scale (median
distance between two random states, see ``src/wmdelay/drift.py``). Solid lines: the stale latent the planner
starts from without correction; dashed lines: the latent predicted by rolling the model forward over the executed
actions. Bars: 95% percentile bootstrap over episodes. It also prints the Markdown table used in docs/experiments.md.

Runs on CPU; needs matplotlib (``pip install -e ".[analysis]"``).

Example:
    python scripts/plot_drift.py --results results --figures figures
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from make_figures import MODEL_COLORS, MODEL_MARKERS, TEXT, TEXT_2, _style_axis  # noqa: E402

from wmdelay.sweep import MODEL_LABELS  # noqa: E402

KIND_STYLES = {"stale": ("-", "without correction (stale latent)"), "predicted": ("--", "rolled forward (predicted)")}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results", default=str(REPO_ROOT / "results"), help="folder that holds the run folders")
    p.add_argument("--figures", default=str(REPO_ROOT / "figures"), help="where to write the PNG figure")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--episodes", type=int, default=10)
    return p.parse_args()


def load_summaries(results: Path, seed: int, episodes: int) -> list[dict]:
    """Rows of every ``*_drift_seed<seed>_ep<episodes>/drift_summary.csv``, numbers converted."""
    rows = []
    for path in sorted(Path(results).glob(f"*_drift_seed{seed}_ep{episodes}/drift_summary.csv")):
        with path.open(newline="") as f:
            for r in csv.DictReader(f):
                rows.append({k: (v if k == "model" else float(v)) for k, v in r.items()})
    for r in rows:
        r["delay_steps"] = int(r["delay_steps"])
        r["episodes"] = int(r["episodes"])
    return rows


def markdown_table(rows: list[dict]) -> str:
    lines = [
        "| Model | Delay | Stale latent [95% CI] | Rolled forward [95% CI] | Reduction |",
        "|-------|-------|-----------------------|-------------------------|-----------|",
    ]
    for r in sorted(rows, key=lambda r: (MODEL_LABELS.get(r["model"], r["model"]), r["delay_steps"])):
        cells = []
        for kind in ("stale", "predicted"):
            cells.append(f"{r[f'{kind}_norm']:.3f} [{r[f'{kind}_norm_ci_low']:.3f}, {r[f'{kind}_norm_ci_high']:.3f}]")
        reduction = 1 - r["predicted"] / r["stale"] if r["stale"] > 0 else float("nan")
        lines.append(
            f"| {MODEL_LABELS.get(r['model'], r['model'])} | {r['delay_steps']} | {cells[0]} | {cells[1]} | "
            + ("-" if reduction != reduction else f"{reduction:.0%}")
            + " |"
        )
    return "\n".join(lines)


def plot_drift(rows: list[dict], path: Path) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    models = sorted({r["model"] for r in rows}, key=lambda m: MODEL_LABELS.get(m, m))
    xs_all = sorted({r["delay_steps"] for r in rows})
    offset = 0.03 * ((max(xs_all) - min(xs_all)) or 1.0)
    fig, ax = plt.subplots(figsize=(6.4, 3.8), dpi=200)
    for i, model in enumerate(models):
        pts = sorted((r for r in rows if r["model"] == model), key=lambda r: r["delay_steps"])
        for kind, (linestyle, _label) in KIND_STYLES.items():
            shift = (i - (len(models) - 1) / 2) * offset + (offset / 3 if kind == "predicted" else 0.0)
            stat = f"{kind}_norm"
            ax.errorbar(
                [r["delay_steps"] + shift for r in pts],
                [r[stat] for r in pts],
                yerr=[[r[stat] - r[f"{stat}_ci_low"] for r in pts], [r[f"{stat}_ci_high"] - r[stat] for r in pts]],
                color=MODEL_COLORS.get(model, TEXT_2),
                marker=MODEL_MARKERS.get(model, "o"),
                markerfacecolor=MODEL_COLORS.get(model, TEXT_2) if kind == "stale" else "white",
                markersize=6,
                linewidth=2,
                linestyle=linestyle,
                elinewidth=1.2,
                capsize=3,
            )
    ax.set_xticks(xs_all)
    ax.set_xticklabels([str(v) for v in xs_all])
    ax.set_ylim(bottom=0)
    _style_axis(ax, "Observation delay (simulator steps)", "Distance to the true latent\n(÷ random-pair distance)")
    handles = [
        Line2D([], [], color=MODEL_COLORS.get(m, TEXT_2), marker=MODEL_MARKERS.get(m, "o"), linewidth=2)
        for m in models
    ] + [Line2D([], [], color=TEXT_2, linestyle=ls, linewidth=2) for ls, _ in KIND_STYLES.values()]
    labels = [MODEL_LABELS.get(m, m) for m in models] + [label for _, label in KIND_STYLES.values()]
    ax.legend(handles, labels, frameon=False, labelcolor=TEXT, loc="upper left", fontsize=8)
    title = "Latent drift on Wall: where the planner starts vs. the true present"
    fig.suptitle(title, color=TEXT, fontsize=11, x=0.01, ha="left")
    n = rows[0]["episodes"]
    fig.text(
        0.01,
        0.01,
        f"Wall, seed 1, {n} episodes of random actions, planner L2 cost. "
        "Bars: 95% percentile bootstrap over episodes.",
        color=TEXT_2,
        fontsize=7,
    )
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, facecolor="white")
    plt.close(fig)
    return path


def main() -> None:
    args = parse_args()
    rows = load_summaries(Path(args.results), args.seed, args.episodes)
    if not rows:
        sys.exit(f"No *_drift_seed{args.seed}_ep{args.episodes}/drift_summary.csv in {args.results}")
    path = plot_drift(rows, Path(args.figures) / "latent_drift_vs_delay.png")
    print(markdown_table(rows))
    print(f"Figure: {path}")


if __name__ == "__main__":
    main()
