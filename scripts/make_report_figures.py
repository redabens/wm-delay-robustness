"""Draw the two figures of the report (vector PDF) from the summary CSV files in ``results/``.

- ``report/figures/fig1_delay_noise.pdf``: success rate against observation delay (Wall: DINO-WM, JEPA-WM,
  DreamerV3; PointMaze: DINO-WM) and against pixel noise (Wall), with 95% bootstrap intervals over episodes;
- ``report/figures/fig2_drift_compensation.pdf``: latent drift of the stale and the rolled-forward state against
  the delay, and success rate against the delay without and with delay compensation.

Inputs: ``results/week3_summary.csv`` (seed 1: noise sweep, DreamerV3), ``results/week3_summary_seed1_5.csv`` and
``results/week5_compensation_seed1_5.csv`` (DINO-WM and JEPA-WM delay runs, seeds 1 and 5 pooled),
``results/pointmaze_summary.csv`` (all written by ``scripts/make_figures.py``) and
``results/*_drift_seed1_ep10/drift_summary.csv`` (``scripts/measure_drift.py``). Runs on CPU; needs matplotlib
(``pip install -e ".[analysis]"``).

Example:
    python scripts/make_report_figures.py
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

# Same colours and markers as scripts/make_figures.py: a model keeps them on every figure.
COLORS = {"dino": "#257de0", "jepa": "#f47230", "dreamer": "#139e85"}
MARKERS = {"dino": "o", "jepa": "s", "dreamer": "^"}
LABELS = {"dino": "DINO-WM", "jepa": "JEPA-WM", "dreamer": "DreamerV3"}
MODEL_KEYS = {"dino_wm_wall": "dino", "jepa_wm_wall": "jepa", "dreamerv3_wall": "dreamer"}
DRIFT_RUNS = {"dino": "dino_wm_wall_drift_seed1_ep10", "jepa": "jepa_wm_wall_drift_seed1_ep10"}
POOLED = "seed1_5"  # suffix of the summaries with seeds 1 and 5 pooled
POOLED_MODELS = ("dino", "jepa")  # the models run with both seeds
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e6e6e6"
WIDTH = 6.75  # inches, the text width of report/report.tex
PDF_METADATA = {"CreationDate": None}  # no date in the file: the same data gives the same bytes


def read_csv(path: Path) -> list[dict[str, str]]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def series(rows, x_col, y_col, lo_col, hi_col):
    rows = sorted(rows, key=lambda r: float(r[x_col]))
    x = [float(r[x_col]) for r in rows]
    y = [float(r[y_col]) for r in rows]
    lo = [float(r[y_col]) - float(r[lo_col]) for r in rows]
    hi = [float(r[hi_col]) - float(r[y_col]) for r in rows]
    return x, y, [lo, hi]


def style(ax, xlabel, ylabel):
    ax.set_xlabel(xlabel, color=TEXT)
    ax.set_ylabel(ylabel, color=TEXT)
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(TEXT_2)
    ax.tick_params(colors=TEXT_2, labelcolor=TEXT)


def plot_line(ax, x, y, err, model, *, dashed=False, hollow=False, label=None, offset=0.0, alpha=1.0):
    c = COLORS[model]
    ax.errorbar(
        [v + offset for v in x],
        y,
        yerr=err,
        color=c,
        marker=MARKERS[model],
        markersize=5,
        markerfacecolor="white" if hollow else c,
        markeredgecolor=c,
        linestyle="--" if dashed else "-",
        linewidth=1.5,
        elinewidth=0.9,
        capsize=2,
        label=label,
        alpha=alpha,
    )


def fig1(results: Path, out: Path, plt) -> None:
    wall = read_csv(results / "week3_summary.csv")
    pooled = read_csv(results / f"week3_summary_{POOLED}.csv")
    pm = read_csv(results / "pointmaze_summary.csv")
    fig, (ax_d, ax_n) = plt.subplots(1, 2, figsize=(WIDTH, 2.25), sharey=True, gridspec_kw={"width_ratios": [1.35, 1]})
    offsets = {"dino": -0.06, "jepa": 0.0, "dreamer": 0.06}
    for name, m in MODEL_KEYS.items():
        delay_rows = pooled if m in POOLED_MODELS else wall
        rows = [r for r in delay_rows if r["model"] == name and float(r["pixel_noise_std"] or 0) == 0]
        if rows:
            x, y, e = series(rows, "delay_steps", "success_rate", "success_rate_ci_low", "success_rate_ci_high")
            plot_line(ax_d, x, y, e, m, label=f"{LABELS[m]}, Wall", offset=offsets[m])
        rows = [r for r in wall if r["model"] == name and int(r["delay_steps"]) == 0]
        if len(rows) > 1:
            x, y, e = series(rows, "pixel_noise_std", "success_rate", "success_rate_ci_low", "success_rate_ci_high")
            plot_line(ax_n, x, y, e, m, label=LABELS[m], offset=offsets[m] * 25)
    rows = [r for r in pm if r["model"] == "dino_wm_pointmaze" and float(r["pixel_noise_std"] or 0) == 0]
    if rows:
        x, y, e = series(rows, "delay_steps", "success_rate", "success_rate_ci_low", "success_rate_ci_high")
        plot_line(ax_d, x, y, e, "dino", dashed=True, hollow=True, label="DINO-WM, PointMaze", offset=0.12)
    style(ax_d, "Observation delay (simulator steps)", "Success rate")
    style(ax_n, r"Pixel noise $\sigma$ (0..255), no delay", "")
    ax_d.set_xticks([0, 1, 2, 4])
    ax_n.set_xticks([0, 25, 75])
    ax_d.set_ylim(-0.04, 1.04)
    ax_d.set_title("(a) Delay", loc="left", fontsize=9, color=TEXT)
    ax_n.set_title("(b) Pixel noise (Wall)", loc="left", fontsize=9, color=TEXT)
    handles, labels = ax_d.get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, fontsize=7, loc="upper center", ncol=4)
    fig.tight_layout(rect=(0, 0, 1, 0.89))
    fig.savefig(out / "fig1_delay_noise.pdf", metadata=PDF_METADATA)
    plt.close(fig)


def fig2(results: Path, out: Path, plt) -> None:
    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(WIDTH, 2.25))
    for m, run in DRIFT_RUNS.items():
        rows = read_csv(results / run / "drift_summary.csv")
        off = -0.08 if m == "dino" else 0.08
        x, y, e = series(rows, "delay_steps", "stale_norm", "stale_norm_ci_low", "stale_norm_ci_high")
        plot_line(ax_l, x, y, e, m, dashed=True, hollow=True, offset=off)
        x, y, e = series(rows, "delay_steps", "predicted_norm", "predicted_norm_ci_low", "predicted_norm_ci_high")
        plot_line(ax_l, x, y, e, m, offset=off)
    style(ax_l, "Observation delay (simulator steps)", "Latent distance to the present\n(1 = unrelated state)")
    ax_l.set_xticks([0, 1, 2, 4, 8])
    ax_l.set_ylim(bottom=0)
    ax_l.set_title("(a) Why: the start state drifts", loc="left", fontsize=9, color=TEXT)

    comp = read_csv(results / f"week5_compensation_{POOLED}.csv")
    for name, m in MODEL_KEYS.items():
        off = -0.06 if m == "dino" else 0.06
        plain = [r for r in comp if r["model"] == name and r["compensated"] == "False"]
        fixed = [r for r in comp if r["model"] == name and r["compensated"] == "True"]
        if not fixed or all(r["compensation"] == "none" for r in fixed):
            continue
        x, y, e = series(plain, "delay_steps", "success_rate", "success_rate_ci_low", "success_rate_ci_high")
        plot_line(ax_r, x, y, e, m, dashed=True, hollow=True, offset=off)
        x, y, e = series(fixed, "delay_steps", "success_rate", "success_rate_ci_low", "success_rate_ci_high")
        plot_line(ax_r, x, y, e, m, offset=off)
    style(ax_r, "Observation delay (simulator steps)", "Success rate (Wall)")
    ax_r.set_xticks([0, 1, 2, 4])
    ax_r.set_ylim(-0.04, 1.04)
    ax_r.set_title("(b) Fix: catch up in imagination", loc="left", fontsize=9, color=TEXT)
    # One legend for both panels: colour = model, line style = without or with the correction.
    from matplotlib.lines import Line2D

    handles = [
        Line2D([], [], color=COLORS[m], marker=MARKERS[m], linestyle="-", label=LABELS[m]) for m in ("dino", "jepa")
    ]
    handles += [
        Line2D(
            [],
            [],
            color=TEXT_2,
            marker="o",
            markerfacecolor="white",
            linestyle="--",
            label="without correction",
        ),
        Line2D([], [], color=TEXT_2, marker="o", linestyle="-", label="with correction"),
    ]
    fig.legend(handles=handles, frameon=False, fontsize=7, loc="upper center", ncol=4)
    fig.tight_layout(rect=(0, 0, 1, 0.89))
    fig.savefig(out / "fig2_drift_compensation.pdf", metadata=PDF_METADATA)
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results", type=Path, default=REPO_ROOT / "results")
    p.add_argument("--out", type=Path, default=REPO_ROOT / "report" / "figures")
    args = p.parse_args(argv)

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["STIXGeneral", "DejaVu Serif"],  # Times-like, shipped with matplotlib
            "mathtext.fontset": "stix",
            "font.size": 8,
            "axes.titlesize": 9,
            "pdf.fonttype": 42,
        }
    )
    args.out.mkdir(parents=True, exist_ok=True)
    fig1(args.results, args.out, plt)
    fig2(args.results, args.out, plt)
    print(f"wrote fig1_delay_noise.pdf and fig2_drift_compensation.pdf to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
