from pathlib import Path

import pytest

from wmdelay.sweep import gpu_warnings, load_run, markdown_table, select_runs, summary_rows, write_summary_csv


def _load_all(root: Path):
    return [r for d in sorted(root.iterdir()) if (r := load_run(d)) is not None]


def test_load_and_select_runs(tmp_path, write_run):
    ok = [True] * 8 + [False] * 2
    write_run(tmp_path, "dino_wm_wall", 0, 0.0, ok)
    write_run(tmp_path, "dino_wm_wall", 4, 0.0, [True] * 3 + [False] * 7)
    write_run(tmp_path, "dino_wm_wall", 0, 25.0, ok)
    write_run(tmp_path, "dino_wm_wall", 2, 25.0, ok)  # combined delay + noise: skipped
    write_run(tmp_path, "dino_wm_wall", 0, 0.0, ok, replan=6)  # open-loop baseline: skipped
    write_run(tmp_path, "jepa_wm_wall", 1, 0.0, ok, complete=False)  # unfinished: skipped
    (tmp_path / "empty").mkdir()
    runs = select_runs(_load_all(tmp_path), replan_every=2, seed=1, episodes=10)
    assert sorted(runs) == [("dino_wm_wall", 0, 0.0), ("dino_wm_wall", 0, 25.0), ("dino_wm_wall", 4, 0.0)]


def test_summary_rows_pair_each_run_with_its_clean_reference(tmp_path, write_run):
    write_run(tmp_path, "dino_wm_wall", 0, 0.0, [True] * 8 + [False] * 2)
    write_run(tmp_path, "dino_wm_wall", 4, 0.0, [True] * 3 + [False] * 7)
    write_run(tmp_path, "jepa_wm_wall", 2, 0.0, [True] * 5 + [False] * 5)  # no JEPA reference yet
    rows = summary_rows(select_runs(_load_all(tmp_path)), n_resamples=500)
    by_key = {(r["model"], r["delay_steps"]): r for r in rows}
    ref, d4, jepa = by_key[("dino_wm_wall", 0)], by_key[("dino_wm_wall", 4)], by_key[("jepa_wm_wall", 2)]
    assert "success_rate_diff" not in ref and "success_rate_diff" not in jepa
    assert d4["successes"] == 3
    assert d4["success_rate_diff"] == pytest.approx(-0.5)
    assert d4["success_rate_diff_ci_high"] <= 0.0
    assert d4["median_end_distance"] > ref["median_end_distance"]
    csv_path = write_summary_csv(rows, tmp_path / "out" / "summary.csv")
    assert csv_path.read_text().splitlines()[0].startswith("model,delay_steps,pixel_noise_std")
    table = markdown_table(rows)
    assert "| DINO-WM | 4 | 0 | 3/10" in table and "reference" in table and "JEPA-WM" in table


def test_runs_on_different_episodes_are_not_paired(tmp_path, write_run):
    write_run(tmp_path, "dino_wm_wall", 0, 0.0, [True] * 10)
    write_run(tmp_path, "dino_wm_wall", 1, 0.0, [True] * 10, seed_offset=100)
    with pytest.raises(ValueError, match="same episodes"):
        summary_rows(select_runs(_load_all(tmp_path)), n_resamples=100)


def test_duplicate_runs_are_an_error(tmp_path, write_run):
    write_run(tmp_path, "dino_wm_wall", 0, 0.0, [True] * 10)
    dup = write_run(tmp_path / "copy", "dino_wm_wall", 0, 0.0, [True] * 10)
    runs = _load_all(tmp_path) + [load_run(dup)]
    with pytest.raises(ValueError, match="two runs"):
        select_runs(runs)


def test_a_reference_on_another_gpu_is_flagged(tmp_path, write_run):
    write_run(tmp_path, "jepa_wm_wall", 0, 0.0, [True] * 10, gpu="NVIDIA A100-SXM4-40GB")
    write_run(tmp_path, "jepa_wm_wall", 4, 0.0, [True] * 5 + [False] * 5, gpu="NVIDIA A100-SXM4-40GB")
    write_run(tmp_path, "dino_wm_wall", 0, 0.0, [True] * 10, gpu="Tesla T4")
    write_run(tmp_path, "dino_wm_wall", 0, 75.0, [True] * 5 + [False] * 5, gpu="NVIDIA A100-SXM4-40GB")
    rows = summary_rows(select_runs(_load_all(tmp_path)), n_resamples=100)
    flags = {(r["model"], r["delay_steps"], r["pixel_noise_std"]): r.get("gpu_differs_from_reference") for r in rows}
    assert flags == {
        ("dino_wm_wall", 0, 0.0): None,
        ("dino_wm_wall", 0, 75.0): True,
        ("jepa_wm_wall", 0, 0.0): None,
        ("jepa_wm_wall", 4, 0.0): False,
    }
    warnings = gpu_warnings(rows)
    assert len(warnings) == 1 and "dino_wm_wall_replan2_delay0_noise75" in warnings[0]


def test_compensated_runs_are_selected_apart_from_the_plain_ones(tmp_path, write_run):
    ok = [True] * 8 + [False] * 2
    write_run(tmp_path, "dino_wm_wall", 4, 0.0, [True] * 3 + [False] * 7)
    write_run(tmp_path, "dino_wm_wall", 4, 0.0, ok, compensation="spread")
    plain = select_runs(_load_all(tmp_path))
    comp = select_runs(_load_all(tmp_path), compensation="spread")
    assert plain[("dino_wm_wall", 4, 0.0)].compensation == "none"
    assert comp[("dino_wm_wall", 4, 0.0)].compensation == "spread"
    assert sum(e.success for e in comp[("dino_wm_wall", 4, 0.0)].episodes) == 8


def test_compensation_rows_pair_each_compensated_run_with_the_plain_one(tmp_path, write_run):
    from wmdelay.sweep import compensation_markdown_table, compensation_rows

    write_run(tmp_path, "dino_wm_wall", 0, 0.0, [True] * 8 + [False] * 2)
    write_run(tmp_path, "dino_wm_wall", 4, 0.0, [True] * 3 + [False] * 7)
    write_run(tmp_path, "dino_wm_wall", 4, 0.0, [True] * 8 + [False] * 2, compensation="spread")
    write_run(tmp_path, "dino_wm_wall", 0, 25.0, [True] * 8 + [False] * 2)  # noise run: not part of this table
    runs = _load_all(tmp_path)
    rows = compensation_rows(select_runs(runs), select_runs(runs, compensation="spread"), n_resamples=500)
    by_key = {(r["delay_steps"], r["compensated"]): r for r in rows}
    assert sorted(by_key) == [(0, False), (0, True), (4, False), (4, True)]
    assert by_key[(0, True)]["run_id"] == by_key[(0, False)]["run_id"]  # delay 0: the same run for both curves
    assert "success_rate_gain" not in by_key[(4, False)]
    assert by_key[(4, True)]["success_rate_gain"] == pytest.approx(0.5)
    assert by_key[(4, True)]["success_rate_gain_ci_low"] > 0
    table = compensation_markdown_table(rows)
    assert table.count("| DINO-WM | 0 |") == 1
    assert "| DINO-WM | 4 | spread | 8/10" in table


def test_runs_are_selected_by_environment(tmp_path, write_run):
    write_run(tmp_path, "dino_wm_wall", 0, 0.0, [True] * 8 + [False] * 2)
    write_run(tmp_path, "dino_wm_pointmaze", 0, 0.0, [True] * 5 + [False] * 5, env="pointmaze")
    runs = _load_all(tmp_path)
    assert {r.env for r in runs} == {"wall", "pointmaze"}
    assert list(select_runs(runs)) == [("dino_wm_wall", 0, 0.0)]  # Wall by default
    assert list(select_runs(runs, env="pointmaze")) == [("dino_wm_pointmaze", 0, 0.0)]
    assert len(select_runs(runs, env=None)) == 2


def test_pool_seeds_keeps_settings_run_with_every_seed(tmp_path, write_run):
    from wmdelay.sweep import compensation_rows, pool_seeds

    write_run(tmp_path, "dino_wm_wall", 0, 0.0, [True] * 8 + [False] * 2)
    write_run(tmp_path, "dino_wm_wall", 4, 0.0, [True] * 3 + [False] * 7)
    write_run(tmp_path, "dino_wm_wall", 4, 0.0, [True] * 7 + [False] * 3, compensation="spread")
    write_run(tmp_path, "dino_wm_wall", 0, 75.0, [True] * 6 + [False] * 4)  # seed 1 only: left out of the pool
    write_run(tmp_path, "dino_wm_wall", 0, 0.0, [True] * 9 + [False] * 1, seed=5)
    write_run(tmp_path, "dino_wm_wall", 4, 0.0, [True] * 2 + [False] * 8, seed=5)
    write_run(tmp_path, "dino_wm_wall", 4, 0.0, [True] * 6 + [False] * 4, compensation="spread", seed=5)
    runs = _load_all(tmp_path)
    plain = pool_seeds([select_runs(runs, seed=1), select_runs(runs, seed=5)])
    comp = pool_seeds(
        [select_runs(runs, seed=1, compensation="spread"), select_runs(runs, seed=5, compensation="spread")]
    )
    assert sorted(plain) == [("dino_wm_wall", 0, 0.0), ("dino_wm_wall", 4, 0.0)]
    pooled = plain[("dino_wm_wall", 4, 0.0)]
    assert len(pooled.episodes) == 20 and sum(e.success for e in pooled.episodes) == 5
    assert (
        pooled.run_id == "dino_wm_wall_replan2_delay4_noise0_seed1_ep10+dino_wm_wall_replan2_delay4_noise0_seed5_ep10"
    )
    assert pooled.gpu == "Tesla T4"
    rows = {(r["delay_steps"], r["compensated"]): r for r in compensation_rows(plain, comp, n_resamples=500)}
    assert rows[(4, True)]["episodes"] == 20
    assert rows[(4, True)]["success_rate_gain"] == pytest.approx((13 - 5) / 20)
    assert rows[(0, False)]["successes"] == 17


def test_pool_seeds_refuses_shared_episodes(tmp_path, write_run):
    from wmdelay.sweep import pool_seeds

    write_run(tmp_path, "dino_wm_wall", 4, 0.0, [True] * 3 + [False] * 7)
    write_run(tmp_path, "dino_wm_wall", 4, 0.0, [True] * 3 + [False] * 7, seed=2)  # episode seeds 4, 6, 8, 10 again
    runs = _load_all(tmp_path)
    with pytest.raises(ValueError, match="share episode seeds"):
        pool_seeds([select_runs(runs, seed=1), select_runs(runs, seed=2)])


def test_pool_of_one_seed_and_of_nothing():
    from wmdelay.sweep import pool_seeds

    assert pool_seeds([]) == {}
