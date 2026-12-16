"""Set the threshold of ``--replan-on-surprise`` from a calibration run made with ``--replan-on-surprise log``.

The calibration run plans on validation episodes (not the test episodes) exactly as with ``--replan-every``, and
records the distance between the model's prediction and each received observation in ``surprise_checks.csv``. The
threshold is a quantile of these distances, chosen before any test run (default: the 75th percentile, so about a
quarter of the checks of a clean validation run would have triggered a replan).

Prints one JSON line, for example ``{"threshold": 0.4213, "quantile": 0.75, "checks": 60, ...}``.

Example:
    python scripts/surprise_threshold.py results/dino_wm_wall_replan2_surpriselog_seed101_ep5 --quantile 0.75
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from wmdelay.surprise import quantile_threshold, read_checks  # noqa: E402


def threshold_from_run(run_dir: str | Path, quantile: float) -> dict:
    """Threshold and a few statistics of the distances recorded in ``run_dir/surprise_checks.csv``."""
    run_dir = Path(run_dir)
    summary_path = run_dir / "summary.json"
    if not summary_path.exists():
        raise ValueError(f"{run_dir} has no summary.json")
    summary = json.loads(summary_path.read_text())
    if summary.get("replan_trigger") != "log":
        raise ValueError(f"{run_dir} was not run with --replan-on-surprise log")
    if not summary.get("complete"):
        raise ValueError(f"{run_dir} is not finished")
    distances = [c.distance for c in read_checks(run_dir / "surprise_checks.csv")]
    return {
        "threshold": quantile_threshold(distances, quantile),
        "quantile": quantile,
        "checks": len(distances),
        "median": quantile_threshold(distances, 0.5),
        "max": max(distances),
        "run": run_dir.name,
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run_dir", help="calibration run folder (made with --replan-on-surprise log)")
    p.add_argument("--quantile", type=float, default=0.75, help="quantile of the recorded distances (default 0.75)")
    args = p.parse_args()
    try:
        print(json.dumps(threshold_from_run(args.run_dir, args.quantile)))
    except ValueError as e:
        sys.exit(str(e))


if __name__ == "__main__":
    main()
