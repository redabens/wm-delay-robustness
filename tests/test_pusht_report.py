import json

import pytest

from wmdelay import policy_eval
from wmdelay.pusht_report import CSV_COLUMNS, load_run, markdown_table, select_runs, summary_rows, write_csv
from wmdelay.results import EpisodeResult
from wmdelay.results import write_csv as write_wm_csv


def _wm_run(root, model, delay, successes, compensation="none", complete=True, env="pusht", seed=1):
    tag = "replan2" + (f"_delay{delay}" if delay else "") + ("_comp" if compensation != "none" else "")
    run_id = f"{model}_{tag}_seed{seed}_ep{len(successes)}"
    rows = [
        EpisodeResult(
            run_id=run_id,
            model=model,
            env=env,
            seed=seed,
            episode=i,
            episode_seed=seed * seed + i * seed,
            success=ok,
            end_distance=1.0,
            reward=0.0,
            episode_time_s=700.0,
            planner="cem",
            horizon=6,
            num_samples=300,
            iterations=30,
            obs_delay_steps=delay,
            num_act_stepped=2,
            delay_compensation=compensation,
        )
        for i, ok in enumerate(successes)
    ]
    write_wm_csv(rows, root / run_id / "episodes.csv")
    summary = {"complete": complete, "obs_perturbation": {"delay_steps": delay}, "episode_time_s_mean": 700.0}
    (root / run_id / "summary.json").write_text(json.dumps(summary))
    return run_id


def _policy_run(root, delay, successes, seed=1):
    run_id = f"diffusion_pusht_{f'delay{delay}' if delay else 'baseline'}_seed{seed}_ep{len(successes)}"
    rows = [
        policy_eval.PolicyEpisodeResult(
            run_id=run_id,
            model="diffusion_pusht",
            env="pusht",
            seed=seed,
            episode=i,
            episode_seed=seed * seed + i * seed,
            success=ok,
            reward=1.0,
            episode_time_s=90.0,
            obs_delay_steps=delay,
            steps=200,
        )
        for i, ok in enumerate(successes)
    ]
    policy_eval.write_csv(rows, root / run_id / "episodes.csv")
    summary = {"complete": True, "obs_perturbation": {"delay_steps": delay}, "episode_time_s_mean": 90.0}
    (root / run_id / "summary.json").write_text(json.dumps(summary))
    return run_id


EPISODES = {"jepa_wm_pusht": 4, "diffusion_pusht": 6}


def test_load_run_reads_both_result_formats(tmp_path):
    wm = load_run(tmp_path / _wm_run(tmp_path, "jepa_wm_pusht", 4, [True, False, False, True], "spread"))
    assert (wm.model, wm.delay, wm.compensation, wm.values()) == ("jepa_wm_pusht", 4, "spread", [1, 0, 0, 1])
    policy = load_run(tmp_path / _policy_run(tmp_path, 2, [True, True, False]))
    assert (policy.model, policy.delay, policy.compensation) == ("diffusion_pusht", 2, "none")
    assert policy.episode_time_s_mean == 90.0


def test_select_runs_leaves_out_unfinished_other_env_other_seed_and_other_sizes(tmp_path):
    kept = _wm_run(tmp_path, "jepa_wm_pusht", 0, [True] * 4)
    _wm_run(tmp_path, "jepa_wm_pusht", 1, [True] * 4, complete=False)
    _wm_run(tmp_path, "jepa_wm_wall", 0, [True] * 4, env="wall")
    _wm_run(tmp_path, "jepa_wm_pusht", 2, [True] * 4, seed=5)
    _wm_run(tmp_path, "jepa_wm_pusht", 4, [True] * 2)  # feasibility run: 2 episodes
    _policy_run(tmp_path, 0, [True] * 5)  # feasibility run: 5 episodes
    (tmp_path / "logs").mkdir()
    runs = select_runs(tmp_path, 1, EPISODES)
    assert [r.run_id for r in runs.values()] == [kept]


def test_select_runs_refuses_two_folders_for_one_setting(tmp_path):
    first = tmp_path / _wm_run(tmp_path, "jepa_wm_pusht", 0, [True] * 4)
    (tmp_path / "copy").mkdir()
    for name in ("episodes.csv", "summary.json"):
        (tmp_path / "copy" / name).write_bytes((first / name).read_bytes())
    with pytest.raises(ValueError, match="two runs"):
        select_runs(tmp_path, 1, EPISODES)


def test_summary_rows_pair_each_run_with_its_own_method(tmp_path):
    _wm_run(tmp_path, "jepa_wm_pusht", 0, [True, True, True, False])
    _wm_run(tmp_path, "jepa_wm_pusht", 4, [False, False, True, False])
    _wm_run(tmp_path, "jepa_wm_pusht", 4, [True, True, True, False], "spread")
    _policy_run(tmp_path, 0, [True, True, True, True, False, False])
    _policy_run(tmp_path, 4, [True, True, False, True, False, False])
    rows = summary_rows(select_runs(tmp_path, 1, EPISODES), n_resamples=200)
    labels = [(r["method"], r["delay"], r["compensation"]) for r in rows]
    assert labels == [
        ("JEPA-WM", 0, "none"),
        ("JEPA-WM", 4, "none"),
        ("JEPA-WM", 4, "spread"),
        ("Diffusion policy", 0, "none"),
        ("Diffusion policy", 4, "none"),
    ]
    reference, delayed, compensated, policy_ref, policy_delayed = rows
    assert reference["diff_vs_no_delay"] is None and reference["diff_vs_plain"] is None
    assert (delayed["successes"], delayed["success_rate"]) == (1, 0.25)
    assert delayed["diff_vs_no_delay"] == pytest.approx(-0.5) and delayed["diff_vs_plain"] is None
    assert compensated["diff_vs_no_delay"] == pytest.approx(0.0)
    assert compensated["diff_vs_plain"] == pytest.approx(0.5)
    assert compensated["diff_vs_plain_ci_low"] <= 0.5 <= compensated["diff_vs_plain_ci_high"]
    assert policy_ref["task"] == "fixed_target" and reference["task"] == "goal_reaching"
    assert policy_delayed["diff_vs_no_delay"] == pytest.approx(3 / 6 - 4 / 6)


def test_summary_rows_refuse_runs_on_different_episodes(tmp_path):
    _wm_run(tmp_path, "jepa_wm_pusht", 0, [True] * 4)
    run_id = _wm_run(tmp_path, "jepa_wm_pusht", 4, [True] * 4)
    runs = select_runs(tmp_path, 1, EPISODES)
    delayed = runs[("jepa_wm_pusht", 4, "none")]
    shifted = type(delayed)(run_id, delayed.model, 1, 4, "none", {i + 1: True for i in range(4)}, 700.0)
    with pytest.raises(ValueError, match="same episodes"):
        summary_rows({**runs, shifted.key: shifted}, n_resamples=50)


def test_csv_and_markdown_outputs(tmp_path):
    _wm_run(tmp_path, "jepa_wm_pusht", 0, [True, True, True, False])
    _wm_run(tmp_path, "jepa_wm_pusht", 4, [False, False, True, False])
    rows = summary_rows(select_runs(tmp_path, 1, EPISODES), n_resamples=200)
    lines = write_csv(rows, tmp_path / "out" / "pusht_summary.csv").read_text().splitlines()
    assert lines[0].split(",") == CSV_COLUMNS and len(lines) == 3
    assert ",,," in lines[1]  # the reference row has no differences
    table = markdown_table(rows).splitlines()
    assert table[2].startswith("| JEPA-WM | 0 | - | 3/4 [")
    assert "| -0.50 [" in table[3] and table[3].endswith("| - |")
