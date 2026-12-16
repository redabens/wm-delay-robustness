import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from wmdelay.drift import (
    DriftRow,
    anchor_steps,
    episode_means,
    latent_distance,
    read_rows,
    scale_from_pairs,
    summarize,
    write_rows,
)

REPO_ROOT = Path(__file__).resolve().parents[1]

# --- latent_distance --------------------------------------------------------------------------------------------


def test_distance_of_arrays_is_the_mean_squared_difference():
    a = np.zeros((1, 4, 3))
    b = np.full((1, 4, 3), 2.0)
    assert latent_distance(a, b) == pytest.approx(4.0)
    assert latent_distance(a, a) == 0.0


def test_distance_of_mappings_weights_the_proprio_by_alpha():
    a = {"visual": np.zeros((1, 16, 8)), "proprio": np.zeros((1, 1, 4))}
    b = {"visual": np.ones((1, 16, 8)), "proprio": np.full((1, 1, 4), 3.0)}
    # visual: mean 1; proprio: mean 9, times alpha
    assert latent_distance(a, b, alpha=0.1) == pytest.approx(1.0 + 0.9)
    assert latent_distance(a, b, alpha=0.0) == pytest.approx(1.0)


def test_distance_without_proprio_uses_the_visual_only():
    a = {"visual": np.zeros((2, 3))}
    b = {"visual": np.ones((2, 3))}
    assert latent_distance(a, b) == pytest.approx(1.0)


@pytest.mark.parametrize(
    ("a", "b", "error"),
    [
        (np.zeros(3), {"visual": np.zeros(3)}, TypeError),
        (np.zeros(3), np.zeros(4), ValueError),
        ({"visual": np.zeros(3)}, {"visual": np.zeros(3), "proprio": np.zeros(1)}, ValueError),
        ({"proprio": np.zeros(3)}, {"proprio": np.zeros(3)}, ValueError),
    ],
)
def test_distance_rejects_mismatched_latents(a, b, error):
    with pytest.raises(error):
        latent_distance(a, b)


# --- anchor_steps -----------------------------------------------------------------------------------------------


def test_anchors_are_shared_by_every_delay():
    assert anchor_steps(31, [0, 1, 2, 4, 8]) == list(range(8, 31))
    assert anchor_steps(31, [0, 4], every=5) == [4, 9, 14, 19, 24, 29]


def test_no_anchor_when_the_trajectory_is_shorter_than_the_delay():
    assert anchor_steps(5, [0, 8]) == []


@pytest.mark.parametrize(("delays", "every"), [([], 1), ([-1, 2], 1), ([0, 1], 0)])
def test_anchor_arguments_are_checked(delays, every):
    with pytest.raises(ValueError):
        anchor_steps(10, delays, every)


# --- scale -------------------------------------------------------------------------------------------------------


def test_scale_is_the_median_distance_between_episodes():
    # Episode i has latents all equal to i: a pair from episodes i != j is at (i - j)^2.
    eps = [[np.full(3, float(i))] * 5 for i in range(2)]
    assert scale_from_pairs(eps, alpha=0.1, n_pairs=50, seed=0) == pytest.approx(1.0)


def test_scale_needs_two_episodes_and_distinct_states():
    with pytest.raises(ValueError):
        scale_from_pairs([[np.zeros(3)]], alpha=0.1, n_pairs=10, seed=0)
    with pytest.raises(ValueError):
        scale_from_pairs([[np.zeros(3)], [np.zeros(3)]], alpha=0.1, n_pairs=10, seed=0)


# --- rows and summary ---------------------------------------------------------------------------------------------


def _rows(model="dino_wm_wall"):
    rows = []
    for ep in range(4):
        for t in range(4, 8):
            for k in (0, 2, 4):
                stale = float(k * (ep + 1))
                rows.append(DriftRow(model, ep, t, k, stale=stale, predicted=k * 0.5, stale_true_shift=k))
    return rows


def test_rows_round_trip_through_csv(tmp_path):
    rows = _rows() + [DriftRow("dino_wm_wall", 9, 8, 1, 0.1, 0.2, float("nan"))]
    path = tmp_path / "drift_steps.csv"
    write_rows(rows, path)
    back = read_rows(path)
    assert back[:-1] == rows[:-1]
    assert math.isnan(back[-1].stale_true_shift)


def test_episode_means_average_the_steps_of_each_episode():
    np.testing.assert_allclose(episode_means(_rows(), 2, "stale"), [2.0, 4.0, 6.0, 8.0])
    np.testing.assert_allclose(episode_means(_rows(), 4, "predicted"), [2.0] * 4)
    with pytest.raises(ValueError):
        episode_means(_rows(), 2, "unknown")


def test_summary_gives_one_row_per_delay_with_intervals():
    table = summarize(_rows(), scale=2.0, n_resamples=500)
    assert [r["delay_steps"] for r in table] == [0, 2, 4]
    zero, two, _ = table
    assert zero["stale"] == 0.0 and zero["predicted"] == 0.0
    assert two["episodes"] == 4 and two["steps_per_episode"] == 4
    assert two["stale"] == pytest.approx(5.0)  # mean of 2, 4, 6, 8
    assert two["stale_norm"] == pytest.approx(2.5)
    assert two["stale_ci_low"] <= two["stale"] <= two["stale_ci_high"]
    assert two["predicted_ci_low"] == two["predicted_ci_high"] == pytest.approx(1.0)


def test_summary_checks_its_inputs():
    with pytest.raises(ValueError):
        summarize(_rows(), scale=0.0)
    with pytest.raises(ValueError):
        summarize(_rows("a") + _rows("b"), scale=1.0)


# --- plot_drift.py -------------------------------------------------------------------------------------------------


def test_plot_drift_writes_the_figure_and_table(tmp_path):
    pytest.importorskip("matplotlib")
    import csv

    results = tmp_path / "results"
    for model in ("dino_wm_wall", "jepa_wm_wall"):
        table = summarize(_rows(model), scale=4.0, n_resamples=200)
        run = results / f"{model}_drift_seed1_ep4"
        run.mkdir(parents=True)
        with (run / "drift_summary.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(table[0]))
            w.writeheader()
            w.writerows(table)
    out = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts/plot_drift.py"),
            "--results",
            str(results),
            "--figures",
            str(tmp_path / "fig"),
            "--episodes",
            "4",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert (tmp_path / "fig/latent_drift_vs_delay.png").stat().st_size > 0
    assert "| DINO-WM | 2 | 1.250" in out.stdout
    assert "| JEPA-WM | 4 |" in out.stdout


def test_plot_drift_fails_without_runs(tmp_path):
    out = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts/plot_drift.py"), "--results", str(tmp_path)],
        capture_output=True,
        text=True,
    )
    assert out.returncode != 0
