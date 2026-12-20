"""Write every result number of the report to ``report/generated/``, from the CSV and JSON files in ``results/``.

The report (``report/report.tex``) types no result by hand: each number in its text is a key looked up with
``\\R{key}`` (for example ``\\R{jepa-d4-succ}`` gives ``1/10``), and its two tables are included whole. This script
is the only place where those numbers are read and formatted, so every number in the PDF can be traced to a file in
``results/``, and adding a seed only needs this script and a recompile.

Inputs (all written by the scripts of this repository):

- ``results/week3_summary.csv`` (``scripts/make_figures.py``): delay and pixel-noise sweeps on Wall, with bootstrap
  intervals and the paired difference with each model's clean run (seed 1);
- ``results/week3_summary_seed1_5.csv`` (``make_figures.py --seed 1 5``): the Wall delay sweep of DINO-WM and JEPA-WM
  with seeds 1 and 5 pooled (20 episodes). Its rows replace the seed-1 delay rows of these two models; the seed-1
  delay runs stay available as ``<model>-d<K>s1-*`` (references of the noise rows and of the surprise runs);
- ``results/week5_compensation_seed1_5.csv`` (same script): each compensated run paired with the plain run at its
  delay, seeds 1 and 5 pooled;
- ``results/pointmaze_summary.csv`` and ``results/pointmaze_compensation.csv`` (``make_figures.py --env pointmaze``)
  and the PointMaze baseline run folder;
- ``results/<model>_drift_seed1_ep10/drift_summary.csv`` (``scripts/measure_drift.py``): latent drift;
- the week-5b run folders ``*_surprise_seed1_ep10`` (``summary.json`` and ``surprise_checks.csv``);
- ``results/dreamerv3_wall_train_seed1/train_summary.json`` and
  ``results/dreamerv3_wall_diagnosis_seed1/diagnosis.json``.

Outputs:

- ``report/generated/numbers.tex``: one ``\\wmdset{key}{value}`` line per number;
- ``report/generated/table_wall.tex`` and ``report/generated/table_fixes.tex``: the rows of tables 1 and 2.

Example:
    python scripts/make_report_numbers.py            # then: cd report && latexmk -pdf report.tex
    python scripts/make_report_numbers.py --check    # exit 1 if report/generated/ is out of date
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections.abc import Mapping
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

# Short model names used in the keys, and the labels of the tables.
MODEL_KEYS = {"dino_wm_wall": "dino", "jepa_wm_wall": "jepa", "dreamerv3_wall": "dreamer", "dino_wm_pointmaze": "pm"}
MODEL_LABELS = {"dino": "DINO-WM", "jepa": "JEPA-WM", "dreamer": "DreamerV3", "pm": "DINO-WM"}
SURPRISE_RUNS = {
    ("dino", "d4"): "dino_wm_wall_replan2_delay4_surprise_seed1_ep10",
    ("jepa", "d4"): "jepa_wm_wall_replan2_delay4_surprise_seed1_ep10",
    ("dino", "n75"): "dino_wm_wall_replan2_noise75_surprise_seed1_ep10",
    ("jepa", "n75"): "jepa_wm_wall_replan2_noise75_surprise_seed1_ep10",
}
DRIFT_RUNS = {"dino": "dino_wm_wall_drift_seed1_ep10", "jepa": "jepa_wm_wall_drift_seed1_ep10"}
POINTMAZE_BASELINE = "dino_wm_pointmaze_baseline_seed1_ep10"
POOLED = "seed1_5"  # suffix of the summaries with seeds 1 and 5 pooled
POOLED_MODELS = ("dino", "jepa")  # the models run with both seeds (delay and compensation on Wall)
DREAMER_TRAIN = "dreamerv3_wall_train_seed1"
DREAMER_DIAGNOSIS = "dreamerv3_wall_diagnosis_seed1"
MINUS = "$-$"
PLUS = "$+$"


# ---------------------------------------------------------------------------------------------------------------
# Formatting


def fmt_rate(x: float) -> str:
    """A success rate or a difference of rates: 2 decimals, the trailing zero dropped (0.5, 1.0, 0.65)."""
    s = f"{abs(x):.2f}"
    if s.endswith("0"):
        s = s[:-1]
    return s


def fmt_signed(x: float, fmt=fmt_rate) -> str:
    """A difference, always with its sign (LaTeX math minus and plus)."""
    sign = MINUS if x < 0 and fmt(x) not in ("0.0", "0.00", "0") else PLUS
    return f"{sign}{fmt(abs(x))}"


def fmt_dist(x: float) -> str:
    return f"{x:.2f}"


def fmt_ci(lo: float, hi: float, fmt=fmt_rate, signed: bool = False) -> str:
    f = (lambda v: fmt_signed(v, fmt)) if signed else fmt
    return f"[{f(lo)}, {f(hi)}]"


def fmt_succ(successes: int, episodes: int) -> str:
    return f"{successes}/{episodes}"


def setting_key(delay: int, noise: float) -> str:
    """d0, d1, d2, d4 for the delay sweep; n25, n75 for the pixel-noise sweep."""
    if noise:
        return f"n{int(round(noise))}"
    return f"d{delay}"


# ---------------------------------------------------------------------------------------------------------------
# Readers


def read_csv(path: Path) -> list[dict[str, str]]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def flt(row: Mapping[str, str], col: str) -> float | None:
    v = row.get(col, "")
    return float(v) if v not in ("", None) else None


def sweep_numbers(rows: list[dict[str, str]], prefix_of=MODEL_KEYS.get) -> dict[str, str]:
    """Numbers of one sweep summary (week3_summary.csv or pointmaze_summary.csv)."""
    out: dict[str, str] = {}
    for row in rows:
        m = prefix_of(row["model"])
        if m is None:
            continue
        s = setting_key(int(row["delay_steps"]), float(row["pixel_noise_std"] or 0))
        k = f"{m}-{s}"
        n, succ = int(row["episodes"]), int(row["successes"])
        out[f"{k}-succ"] = fmt_succ(succ, n)
        out[f"{k}-n"] = str(n)
        out[f"{k}-ci"] = fmt_ci(flt(row, "success_rate_ci_low"), flt(row, "success_rate_ci_high"))
        out[f"{k}-med"] = fmt_dist(flt(row, "median_end_distance"))
        out[f"{k}-medci"] = fmt_ci(
            flt(row, "median_end_distance_ci_low"), flt(row, "median_end_distance_ci_high"), fmt_dist
        )
        diff = flt(row, "success_rate_diff")
        if diff is not None:
            out[f"{k}-diff"] = fmt_signed(diff)
            out[f"{k}-diffci"] = fmt_ci(
                flt(row, "success_rate_diff_ci_low"), flt(row, "success_rate_diff_ci_high"), signed=True
            )
            # 1 when the paired interval excludes zero, for sentences such as "the interval excludes zero"
            lo, hi = flt(row, "success_rate_diff_ci_low"), flt(row, "success_rate_diff_ci_high")
            out[f"{k}-sig"] = "1" if (lo > 0 or hi < 0) else "0"
    return out


def compensation_numbers(rows: list[dict[str, str]], prefix_of=MODEL_KEYS.get) -> dict[str, str]:
    out: dict[str, str] = {}
    for row in rows:
        m = prefix_of(row["model"])
        if m is None or row["compensated"] != "True" or row["compensation"] == "none":
            continue
        k = f"{m}-c{int(row['delay_steps'])}"
        n, succ = int(row["episodes"]), int(row["successes"])
        out[f"{k}-succ"] = fmt_succ(succ, n)
        out[f"{k}-ci"] = fmt_ci(flt(row, "success_rate_ci_low"), flt(row, "success_rate_ci_high"))
        out[f"{k}-med"] = fmt_dist(flt(row, "median_end_distance"))
        out[f"{k}-gain"] = fmt_signed(flt(row, "success_rate_gain"))
        lo, hi = flt(row, "success_rate_gain_ci_low"), flt(row, "success_rate_gain_ci_high")
        out[f"{k}-gainci"] = fmt_ci(lo, hi, signed=True)
        out[f"{k}-sig"] = "1" if (lo > 0 or hi < 0) else "0"
    return out


def drift_numbers(results: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    for m, run in DRIFT_RUNS.items():
        for row in read_csv(results / run / "drift_summary.csv"):
            k = int(row["delay_steps"])
            if k == 0:
                continue
            stale, pred = float(row["stale_norm"]), float(row["predicted_norm"])
            out[f"{m}-drift{k}-stale"] = f"{stale:.2f}"
            out[f"{m}-drift{k}-pred"] = f"{pred:.3f}"
            out[f"{m}-drift{k}-red"] = f"{round(100 * (1 - pred / stale))}\\%"
    return out


def surprise_numbers(results: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    for (m, s), run in SURPRISE_RUNS.items():
        summary = json.loads((results / run / "summary.json").read_text())
        checks = read_csv(results / run / "surprise_checks.csv")
        fired = sum(r["replanned"] == "True" for r in checks)
        k = f"{m}-s{s}"
        out[f"{k}-succ"] = fmt_succ(summary["successes"], summary["episodes"])
        out[f"{k}-plans"] = f"{summary['plan_calls'] / summary['episodes']:.1f}"
        out[f"{k}-fired"] = f"{fired} of {len(checks)}"
        out[f"{k}-thr"] = f"{summary['surprise_threshold']:.4f}"
    return out


def other_numbers(results: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    base = json.loads((results / POINTMAZE_BASELINE / "summary.json").read_text())
    out["pm-base-succ"] = fmt_succ(base["successes"], base["episodes"])
    train = json.loads((results / DREAMER_TRAIN / "train_summary.json").read_text())
    out["dreamer-train-hours"] = f"{train['train_hours']:.1f}"
    out["dreamer-train-steps"] = f"{train['steps']:,}".replace(",", "{,}")
    out["dreamer-params"] = f"{train['parameters'] / 1e6:.0f}M"
    diag = json.loads((results / DREAMER_DIAGNOSIS / "diagnosis.json").read_text())
    for cost, key in (("goal_posterior", "goal"), ("feat_l2", "feat"), ("proprio_l2", "proprio")):
        out[f"dreamer-rank-{key}"] = f"{diag['cost_ranking'][cost]['mean_spearman_cost_vs_real_distance']:.2f}"
    # Wall dataset vs simulator: dot displacement per stored action, and the drift when replaying dataset actions.
    out["data-step-scale"] = f"{diag['dynamics']['lag+0']['scale']:.2f}"
    replay = diag["dynamics"]["replay_error_after_steps"]
    out["data-replay-1"] = f"{replay['1']:.1f}"
    out["data-replay-30"] = f"{replay['30']:.1f}"
    return out


# ---------------------------------------------------------------------------------------------------------------
# Tables


def table_wall(n: Mapping[str, str]) -> str:
    """Table 1: success and median final distance for every Wall setting of the delay and noise sweeps."""
    lines = []
    settings = [
        ("d0", "clean"),
        ("d1", "delay 1"),
        ("d2", "delay 2"),
        ("d4", "delay 4"),
        ("n25", r"noise $\sigma$ 25"),
    ]
    settings.append(("n75", r"noise $\sigma$ 75"))
    for m in ("dino", "jepa", "dreamer"):
        rows = [(s, label) for s, label in settings if f"{m}-{s}-succ" in n]
        for i, (s, label) in enumerate(rows):
            k = f"{m}-{s}"
            model = rf"\multirow{{{len(rows)}}}{{*}}{{{MODEL_LABELS[m]}}}" if i == 0 else ""
            diff = f"{n[k + '-diff']} {n[k + '-diffci']}" if k + "-diff" in n else "reference"
            succ, med = f"{n[k + '-succ']} {n[k + '-ci']}", f"{n[k + '-med']} {n[k + '-medci']}"
            lines.append(f"{model} & {label} & {succ} & {diff} & {med} \\\\")
        lines.append(r"\midrule")
    lines[-1] = r"\bottomrule"  # here, not in report.tex: a rule right after \input in a tabular does not compile
    return "\n".join(lines) + "\n"


def table_fixes(n: Mapping[str, str]) -> str:
    """Table 2: delay compensation (paired with the plain run, seeds 1 and 5) and replanning on surprise (seed 1)."""
    lines = []
    for m in ("dino", "jepa"):
        for d in (1, 2, 4):
            k = f"{m}-c{d}"
            if k + "-succ" not in n:
                continue
            lines.append(
                f"{MODEL_LABELS[m]} & delay {d} & compensation & {n[f'{m}-d{d}-succ']} & {n[k + '-succ']} & "
                f"{n[k + '-gain']} {n[k + '-gainci']} & {n[f'{m}-d{d}-med']} $\\to$ {n[k + '-med']} \\\\"
            )
    lines.append(r"\midrule")
    for s, label, plain in (("d4", "delay 4", "d4s1"), ("n75", r"noise $\sigma$ 75", "n75")):
        for m in ("dino", "jepa"):
            k = f"{m}-s{s}"
            if k + "-succ" not in n:
                continue
            lines.append(
                f"{MODEL_LABELS[m]} & {label} & surprise & {n[f'{m}-{plain}-succ']} & {n[k + '-succ']} & "
                f"\\multicolumn{{2}}{{l}}{{{n[k + '-plans']} plans/episode, fired {n[k + '-fired']} checks}} \\\\"
            )
    lines.append(r"\bottomrule")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------------------------------------------


def collect(results: Path) -> dict[str, str]:
    n: dict[str, str] = {}
    n.update(sweep_numbers(read_csv(results / "week3_summary.csv")))
    # The seed-1 delay runs stay available as <model>-d<K>s1-*: the clean one is the reference of the noise rows and
    # the delay-4 one of the surprise runs, which have one seed.
    seed1 = re.compile(rf"^({'|'.join(POOLED_MODELS)})-(d\d+)-")
    n.update({seed1.sub(r"\1-\2s1-", k): v for k, v in n.items() if seed1.match(k)})
    pooled = read_csv(results / f"week3_summary_{POOLED}.csv")
    n.update(sweep_numbers(pooled, lambda model: m if (m := MODEL_KEYS.get(model)) in POOLED_MODELS else None))
    n.update(sweep_numbers(read_csv(results / "pointmaze_summary.csv")))
    n.update(compensation_numbers(read_csv(results / f"week5_compensation_{POOLED}.csv")))
    n.update(compensation_numbers(read_csv(results / "pointmaze_compensation.csv")))
    n.update(drift_numbers(results))
    n.update(surprise_numbers(results))
    n.update(other_numbers(results))
    return n


def render(n: Mapping[str, str]) -> dict[str, str]:
    header = "% Generated by scripts/make_report_numbers.py from results/. Do not edit by hand.\n"
    numbers = header + "".join(f"\\wmdset{{{k}}}{{{v}}}\n" for k, v in sorted(n.items()))
    return {
        "numbers.tex": numbers,
        "table_wall.tex": header + table_wall(n),
        "table_fixes.tex": header + table_fixes(n),
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results", type=Path, default=REPO_ROOT / "results")
    p.add_argument("--out", type=Path, default=REPO_ROOT / "report" / "generated")
    p.add_argument("--check", action="store_true", help="only compare with the files in --out; exit 1 if they differ")
    args = p.parse_args(argv)

    files = render(collect(args.results))
    if args.check:
        stale = [
            name
            for name, text in files.items()
            if not (args.out / name).is_file() or (args.out / name).read_text() != text
        ]
        if stale:
            print(f"out of date: {', '.join(stale)} (run scripts/make_report_numbers.py)", file=sys.stderr)
            return 1
        print("report/generated is up to date")
        return 0
    args.out.mkdir(parents=True, exist_ok=True)
    for name, text in files.items():
        (args.out / name).write_text(text)
    print(f"wrote {len(files)} files to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
