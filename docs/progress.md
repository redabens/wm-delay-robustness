# Progress and experiment log

This file records what has been run so far, with the exact code, settings and numbers, and where every output is
stored (git or Google Drive). It is written to be turned into the Method, Results and Limitations sections of the
final 4-page report. Update it after every run or merged PR (see [How to update](#how-to-update-this-file)).

Last updated: 2026-12-20 (week-6 video and final README, after PR #61; Drive listed on 2026-12-15 at 22:50 UTC). All times are UTC.

## Contents

1. [Timeline](#1-timeline)
2. [Common setup (for the Method section)](#2-common-setup-for-the-method-section)
3. [Experiments](#3-experiments)
4. [Decisions and their reasons](#4-decisions-and-their-reasons)
5. [Bugs and caveats found along the way](#5-bugs-and-caveats-found-along-the-way)
6. [Google Drive inventory](#6-google-drive-inventory)
7. [Planned work](#7-planned-work)
8. [Limitations to state in the report](#8-limitations-to-state-in-the-report)
9. [How to update this file](#how-to-update-this-file)

## 1. Timeline

| Date | PR / run | What | Merge commit |
|------|----------|------|--------------|
| 2026-12-13 | [#1](https://github.com/redabens/wm-delay-robustness/pull/1) | Week-1 setup: `setup_env.sh` (Python 3.10 venv with uv, jepa-wms pinned at `13cf1d9`), `run_baseline.py`, notebook, tests | `a15d568` |
| 2026-12-13 | [#33](https://github.com/redabens/wm-delay-robustness/pull/33) | Fix Colab setup (`UV_SYSTEM_PYTHON`) and CUDA OOM: CEM candidates scored in chunks of 50 | `62fcf97` |
| 2026-12-13 | run W1-a | First clean baseline, 6/10 (superseded, see [W1-a](#w1-a-first-baseline-superseded)) | code `62fcf97` |
| 2026-12-13 | [#34](https://github.com/redabens/wm-delay-robustness/pull/34) | Results written to Google Drive, `--resume`, per-episode seeding | `2cae45d` |
| 2026-12-14 | run W1-b, [#35](https://github.com/redabens/wm-delay-robustness/pull/35) | Clean baseline with per-episode seeding: 8/10 (reference) | `e6e1f4a` |
| 2026-12-14 | [#36](https://github.com/redabens/wm-delay-robustness/pull/36) | Observation channel (delay, pixel noise, proprio noise, frame drops), `--replan-every`, week-2 notebook | `7a5c03e` |
| 2026-12-14 | run W2-d0 | Delay 0 with replanning every 2 actions: 8/10 | code `7a5c03e` |
| 2026-12-14/15 | runs W2 old code | Delays 4 and 1 (complete), delay 2 (4 of 10 episodes, then Colab disconnected); wrong `end_distance` | code `7a5c03e` |
| 2026-12-14 | [#37](https://github.com/redabens/wm-delay-robustness/pull/37) | `end_distance` from the true state; sweep logs written locally and copied to Drive | `2df58c7` |
| 2026-12-15 | runs W2-d4, W2-d1, W2-d2 | Delays 4, 1, 2 rerun with the fix: 3/10, 8/10, 6/10 | code `2df58c7` |
| 2026-12-15 | [#38](https://github.com/redabens/wm-delay-robustness/pull/38) | Week-2 results and README table | `05c4fad` |
| 2026-12-15 | issues [#39](https://github.com/redabens/wm-delay-robustness/issues/39)-[#41](https://github.com/redabens/wm-delay-robustness/issues/41) | DreamerV3 tasks added to week 4 | - |
| 2026-12-15 | - | Reduced week-3 grid approved (see [section 7](#7-planned-work)) | - |
| 2026-12-15 | [#42](https://github.com/redabens/wm-delay-robustness/pull/42) | Week-3 code: JEPA-WM config, noise levels, paired bootstrap intervals, `make_figures.py`, `week3_reduced_grid.ipynb`; runs pending | `aeddc5d` |
| 2026-12-15 | [#43](https://github.com/redabens/wm-delay-robustness/pull/43) | This experiment log and the Drive inventory | `8b80c90` |
| 2026-12-15 | [#44](https://github.com/redabens/wm-delay-robustness/pull/44) | Week-3 runs shared between Kaggle and Colab, both on T4 | `ce1c343` |
| 2026-12-16 | runs W3 | 8 week-3 runs: JEPA-WM delays 0, 1, 2, 4 and noise 25, 75; DINO-WM noise 25, 75 (see [W3](#w3-reduced-grid-jepa-wm-and-pixel-noise)) | code `ce1c343` |
| 2026-12-16 | [#45](https://github.com/redabens/wm-delay-robustness/pull/45) | Week-3 raw results (8 run folders); `make_figures.py` prints UTF-8 on Windows | `92cfe31` |
| 2026-12-16 | - | DreamerV3 protocol approved: offline world model on DINO-WM's Wall data + the same CEM planner (see [section 4](#4-decisions-and-their-reasons)) | - |
| 2026-12-16 | [#46](https://github.com/redabens/wm-delay-robustness/pull/46) | Week-4 code (issue #39): `train_dreamer_wall.py`, DreamerV3 planning adapter, `configs/wall_dreamerv3*.yaml`, `week4_dreamerv3_wall.ipynb`; training pending | `7f63728` |
| 2026-12-16 | [#47](https://github.com/redabens/wm-delay-robustness/pull/47) | Week-3 analysis: bootstrap table for the 12 runs, `success_overview.png` (report figure), this section | `75a59a8` |
| 2026-12-16 | [#48](https://github.com/redabens/wm-delay-robustness/pull/48) | Week-5 code: delay compensation in imagination (`compensation.py`, `--delay-compensation`), compensated-vs-plain table and figure, `week5_delay_compensation.ipynb`; runs pending | `8f86cd4` |
| 2026-12-16 | Kaggle `week4-dreamerv3-wall` v1 | First DreamerV3 run (one T4, 3.56 h, 60,000 steps; validation open-loop position error 6.1 at k = 6, from 39.9): training fine, but planning **0/10** in all 5 runs (validation: `goal_posterior` 0/10, median final distance 36.0; `feat_l2` 0/10, 27.9; test baseline and delays 0, 1, 2, 4 with `feat_l2`: 0/10, about 28). Not reported as a result until diagnosed | - |
| 2026-12-16 | [#49](https://github.com/redabens/wm-delay-robustness/pull/49) | DreamerV3 diagnosis: `scripts/diagnose_dreamer_wall.py` (dataset step, render, posterior, use of actions, model vs simulator, cost ranking), a third cost `proprio_l2`, log of what the planner feeds the model, `week4_dreamerv3_diagnose.ipynb` | `d991366` |
| 2026-12-16 | Kaggle `week4-dreamerv3-diagnose` v1 | Diagnosis of the first run's model: frames and planner inputs correct, the model uses the actions, `goal_posterior` and `feat_l2` barely rank plans by real distance, `proprio_l2` does; validation with `proprio_l2` 1/10 (median 10.35) | code: PR #49 branch |
| 2026-12-16 | Kaggle `week4-dreamerv3-step-check` v1 | Dataset step 0.68 x action vs simulator 2 x action; the 10 test episodes with `proprio_l2`: 1/10 without replanning, 1, 0, 2, 0 out of 10 at delays 0, 1, 2, 4 (see [W4](#w4-dreamerv3-baseline)) | code `211ce80` |
| 2026-12-16 | [#50](https://github.com/redabens/wm-delay-robustness/pull/50) | Week-4 results in git (training logs, diagnosis, 6 `proprio_l2` runs), DreamerV3 in the delay table and figures (issues #39-#41), dataset step written as a limitation | `82f72ff` |
| 2026-12-16 | Kaggle `week5-delay-compensation` v1 | Week-5 compensated runs, DINO-WM and JEPA-WM at delays 4 and 2 (delay 1 in v2: 15 GPU hours left this week, and the 6 runs would take about 11 h 30, close to the 12 h session limit) | code `82f72ff` |
| 2026-12-16 | - | Replanning on surprise approved (plan in thread "Tester les corrections du retard"): threshold from validation episodes, delay 4 and noise 75 first | - |
| 2026-12-16 | [#51](https://github.com/redabens/wm-delay-robustness/pull/51) | Week-5b code: replan when the prediction and the received observation disagree (`surprise.py`, `--replan-on-surprise`, `surprise_threshold.py`), `week5b_replan_on_surprise.ipynb`; runs pending | `da34cb7` |
| 2026-12-16 | issues [#14](https://github.com/redabens/wm-delay-robustness/issues/14), [#15](https://github.com/redabens/wm-delay-robustness/issues/15), [#17](https://github.com/redabens/wm-delay-robustness/issues/17) | Closed: their work was merged in #42, #44, #45, #47 and #50 | - |
| 2026-12-16 | [#52](https://github.com/redabens/wm-delay-robustness/pull/52) | Latent drift against delay (issue #19): `src/wmdelay/drift.py`, `measure_drift.py`, `plot_drift.py`, `week4_latent_drift.ipynb`; run pending | `54afe83` |
| 2026-12-16 | [#53](https://github.com/redabens/wm-delay-robustness/pull/53) | PointMaze (issues #20, #21): `WITH_POINTMAZE=1` in `setup_env.sh` (MuJoCo 2.1, mujoco-py, D4RL, NumPy < 2), `configs/pointmaze_dino_wm_baseline.yaml`, `make_figures.py --env pointmaze`, `week4_pointmaze.ipynb`; runs pending | `25306f1` |
| 2026-12-17 | Kaggle `week5-delay-compensation` v1 (end) | Delays 4 and 2 with compensation: DINO-WM 7/10 and 7/10, JEPA-WM 8/10 and 9/10 (see [W5](#w5-delay-compensation)). 24,256 s; the last cell (zip) failed because `*_comp*` also matched `week5_compensation.csv`; runs and table intact | code `82f72ff` |
| 2026-12-17 | Kaggle `week5-delay-compensation` v2 | "delay 1, resumes v1": v1 output added as input, delay 1 only: DINO-WM 8/10, JEPA-WM 8/10; 11,995 s; zip cell fixed in the Kaggle copy | code `25306f1` |
| 2026-12-17 | - | Week 5b run on the author's Colab Pro subscription (already paid, no extra compute units) instead of Kaggle, whose weekly quota went to week 5 | - |
| 2026-12-17 | Colab `week5b_surprise_dino_wm` | DINO-WM: calibration (threshold 0.0217), delay 4 with the check 1/10, pixel noise 75 7/10 (see [W5b](#w5b-replanning-on-surprise)) | code `da34cb7` |
| 2026-12-17 | Colab `week5b_surprise_jepa_wm` | JEPA-WM: calibration (threshold 0.0423), delay 4 2/10, pixel noise 75 10/10 | code `25306f1` |
| 2026-12-17 | [#54](https://github.com/redabens/wm-delay-robustness/pull/54) | Week-5 and 5b results in git (12 run folders, `week5_compensation.csv`, `compensation_vs_delay.png`); notebooks: zip-cell fix and automatic `RESUME_FROM` on Kaggle | `07cd254` |
| 2026-12-17 | Colab `week4_pointmaze` (with a drift cell) | One Colab Pro T4 session: latent drift for DINO-WM and JEPA-WM (2 min), then the 5 PointMaze runs (21:43 to 09:25 UTC). Drive was not mounted (the consent prompt timed out), so the results stayed on the runtime disk and were downloaded as `week4_results.tgz` | code `25306f1` |
| 2026-12-18 | [#55](https://github.com/redabens/wm-delay-robustness/pull/55) | Week-4 latent drift and PointMaze results in git (issues #19, #20, #21); PointMaze figure without a success radius on the distance panel (its distance includes the velocity) | `cfbc93c` |
| 2026-12-18 | [#56](https://github.com/redabens/wm-delay-robustness/pull/56) | Second seed for week 5 (code only, runs pending): `week5_delay_compensation.ipynb` takes `SEED` (5) and also runs the plain delays, with a session cap (`MAX_HOURS`) and `SKIP`/`ONLY`; `make_figures.py --seed 5` and `--seed 1 5` (pooled) write `_seed5` / `_seed1_5` files | `efd76bd` |
| 2026-12-18 | - | Week-6 plan approved: 4-page LaTeX report with generated numbers, 1-minute video from 3 replayed episodes, short final README, v1.0 after the second seed (seed 5) | - |
| 2026-12-18 | [#58](https://github.com/redabens/wm-delay-robustness/pull/58) | Week-6 video tooling (issue #29): `--only-episodes`, `--save-trajectory` (`src/wmdelay/trajectory.py`), `make_video.py`, `week6_video_episodes.ipynb`; replays pending | `a44ab87` |
| 2026-12-18 | [#57](https://github.com/redabens/wm-delay-robustness/pull/57) | Week-6 report, first version (issue #28): `report/` (LaTeX, `report.pdf`), `make_report_numbers.py` (every number of the report from `results/`), `make_report_figures.py`, `tests/test_report_numbers.py`; seed 1 only | `dbf13b0` |
| 2026-12-18 | - | Issues #23 and #24 closed as done (week-5 compensation and week-5b surprise check, results in #54); #25 still needed PointMaze points | - |
| 2026-12-18 | Colab `week4_pointmaze` (compensation) | One Colab Pro T4 session, `DELAYS = [4, 2]`, `RUN_BASELINE = False`, `--delay-compensation spread` added to the smoke test and the runs: delay 4 9/10, delay 2 10/10 (see [W5-PointMaze](#w5-pointmaze-delay-compensation-on-the-second-environment)), 12:42 to 18:32 UTC. Drive not mounted (`USE_DRIVE = False`); the 6 result files were read from the notebook output and checked by SHA-256 | code `cfbc93c` |
| 2026-12-18 | [#59](https://github.com/redabens/wm-delay-robustness/pull/59) | Week-5 PointMaze results in git (issue #25, closes epic #22); `make_figures.py --env pointmaze` also writes the compensation table and figure; `week4_pointmaze.ipynb` gets a `COMPENSATION` setting (the session above set the same options by hand) | `0c1dae1` |
| 2026-12-18 | Kaggle `week5-seed5-delay-compensation` v1 | Seed 5, `MAX_HOURS = 5.0` (5.55 h of quota left): delay 4 plain (DINO-WM 1/10, JEPA-WM 1/10) and JEPA-WM compensated (10/10); DINO-WM delay 4 compensated (4 episodes) and delay 0 (2) stopped at the cap (exit code -15), as designed | code `a44ab87` |
| 2026-12-19 | Kaggle `week5-seed5-delay-compensation` v2 | Quota reset at 00:00 UTC on Saturday (not a week later). v1 output as input: `RESUME_FROM` found it, finished runs exited at once, the stopped runs resumed after 4 and 2 episodes; 9 of the 14 runs were complete when it stopped at the 11.5 h cap (DINO-WM delay 2 compensated and delay 1 plain stopped after 8 and 4 episodes, 3 runs not started) | code `0c1dae1` |
| 2026-12-19/20 | Kaggle `week5-seed5-delay-compensation` v3 | v2 output as input; the last 5 runs, "all runs finished" at 04:13 UTC; 18.0 GPU hours used this week in all | code `0c1dae1` |
| 2026-12-20 | [#60](https://github.com/redabens/wm-delay-robustness/pull/60) | Seed-5 results in git (14 run folders), `_seed5` and `_seed1_5` tables and figures | `3f11cce` |
| 2026-12-20 | [#61](https://github.com/redabens/wm-delay-robustness/pull/61) | Report at two seeds (issue #28): delay and compensation of DINO-WM and JEPA-WM on Wall from the `_seed1_5` tables (20 episodes), noise, surprise, PointMaze and DreamerV3 still seed 1; PointMaze compensation cited; still 4 pages + references | `d940607` |
| 2026-12-20 | Colab Pro `week6_video_episodes` | JEPA-WM, Wall episode 4 replayed without delay, with a 4-step delay and with the compensation (T4, `USE_DRIVE = False`, about 40 min, main `3f11cce`); the check cell found the three replays identical to the seed-1 runs (final distance 0.029, 9.511, 0.454) | code `3f11cce` |
| 2026-12-20 | this PR | Week-6 video and final README (issues #29, #27): `media/demo.mp4` and `media/demo.gif` redrawn from the three Colab run folders (`results/video_*`) so that the last card's chart uses the pooled seeds 1 and 5 (`make_video.py` now prefers `week5_compensation_seed1_5.csv`); README rewritten as a summary at two seeds, the weekly details moved to `docs/experiments.md` | - |
| 2026-12-20 | this PR | Bonus Push-T (issues #31, #32), code only: Push-T configs for JEPA-WM and DINO-WM, loading of the validation trajectories in `run_baseline.py`, `run_diffusion_pusht.py` for the LeRobot diffusion policy behind the same observation channel, `bonus_pusht.ipynb` with a feasibility mode. Nothing run on a GPU yet; the diffusion script was run on a CPU with an untrained policy only | - |
| 2026-12-21 | Kaggle `bonus-pusht-feasibility` v1 | Feasibility check (T4 x2, 13.5 min): diffusion policy 3/5 clean episodes, about 100 s per episode on a T4 (weights and GPU fine with `lerobot` 0.7.1, torch 2.15); JEPA-WM not run, the Push-T data is in the gated dataset `facebook/jepa-wms` and the notebook sent no token. Notebook fixed in this PR: `HF_TOKEN` from the secrets, stop if the data is missing, diffusion delays two at a time | code `3d22dea` |
| 2026-12-21 | Kaggle `bonus-pusht-feasibility` v2, v3 | v2 (pushed with the Kaggle CLI): stopped at the download, `HF_TOKEN` could not be read (HTTP 400 from the secrets service); a secret is attached from the editor, and a version pushed with the CLI does not seem to keep it. v3 (from the editor): stopped in 10 s, `BRANCH` still named the PR branch, deleted when PR #63 was merged | code `661be13` |
| 2026-12-21 | Kaggle `bonus-pusht-feasibility` v4 | Feasibility check passed (31 min): Push-T data 7.0 GB, JEPA-WM 1/2 clean episodes at 740 s per episode, diffusion policy 3/5 at 94 s, compensation smoke test 8 imagined steps | code `4a10c45` |
| 2026-12-22 | Kaggle `bonus-pusht-feasibility`, runs | `FEASIBILITY = False`, `MAX_HOURS = 9.0`, 8 h 51: diffusion policy 32, 21, 29, 11 out of 50 at delays 0, 1, 2, 4; JEPA-WM 7, 4, 2 out of 10 at delays 0, 2, 4 and 6/10 at delay 4 with compensation; JEPA-WM delay 1 stopped by the cap after 9 episodes (5 successes), left out (see [experiments](experiments.md#bonus-results)) | code `4a10c45` |
| 2026-12-23 | PR #64 | Push-T results in git (8 run folders), `scripts/make_pusht_figure.py`, `results/pusht_summary.csv`, `figures/pusht_success_vs_delay.png` | - |
| 2026-12-27 | Kaggle `bonus-pusht-feasibility` v9 | Last episode of JEPA-WM at delay 1: previous output added as input, `ONLY = ['jepa_wm_delay1_none']`, `MAX_HOURS = 1.5`, launched from the editor; 1 h 15 in Kaggle's GPU queue, then 20 min. `RESUME_FROM` found the 9 episodes, episode 9 failed: 5/10. Table and figure updated | code `e1ccf95` |
| 2026-12-27 | Kaggle `bonus-pusht-feasibility` v10 | DINO-WM on Push-T on Kaggle instead of Colab (quota reset the day before): `MODELS = ['dino_wm']`, `RUN_DIFFUSION = False`, `MAX_HOURS = 11.5`; 50 min in the GPU queue, then 10 h 25, two runs at a time. 5, 4, 1, 0 out of 10 at delays 0, 1, 2, 4 and 4/10 at delay 4 with compensation; 1,232 to 1,260 s per episode, peak GPU memory 2.75 GiB. Table and figure updated | code `fa33eee` |

## 2. Common setup (for the Method section)

Everything below is identical for all runs in [section 3](#3-experiments) unless a row says otherwise.

| Item | Value |
|------|-------|
| Model | `dino_wm_wall` from [facebook/jepa-wms](https://huggingface.co/facebook/jepa-wms): frozen DINOv2 ViT-S/14 encoder, 6-layer predictor. Inference only, no training. |
| Code base | [facebookresearch/jepa-wms](https://github.com/facebookresearch/jepa-wms) at commit `13cf1d9c7e476f53c17714d2e0f1dc239a883ce0`, unmodified (all changes are wrappers or per-instance patches in this repository) |
| Environment | Wall (2D navigation through a door in a wall). Random start and goal states sampled by the simulator, no dataset. Episode length 30 simulator steps, frameskip 5. Success = true final state within 4.5 units of the goal. |
| Upstream config | `configs/evals/simu_env_planning/wall/dino-wm/wall_L2_cem_sourcerandstate_H6_nas6_ctxt2_r224_alpha0.1_ep96_decode.yaml` (see `configs/wall_dino_wm_baseline.yaml`) |
| Planner | CEM, L2 latent objective, horizon 6, 300 samples, 30 iterations, 10 elites |
| Our overrides | single GPU; seed and number of episodes from the command line; decoder heads and per-iteration decoding disabled (the Wall state head is not released and decoding does not change the actions); CEM candidates scored in chunks of 50 (`--cem-chunk-size`, same costs as one batch) |
| Seeds | run seed 1; episode `i` uses episode seed `i + 1`; Python, NumPy, torch and the planner's generators are reset to the episode seed before every episode (since PR #34). The observation channel has its own generator, seeded from the episode seed. |
| Episodes | 10 per setting, the same 10 episode seeds in every setting |
| Hardware | one NVIDIA Tesla T4 (16 GB) on Google Colab; peak GPU memory 2.67 to 2.71 GiB |
| Software | Python 3.10.22, torch 2.7.0+cu126 (from `summary.json`) |
| Metrics | success (true state), final distance to the goal on the true state (`end_distance`, since PR #37), distance seen through the perturbed channel (`observed_end_distance`), time per episode |

Observation channel (`src/wmdelay/perturb.py`, PR #36). Only what the planner sees changes; the goal image is clean
and success uses the true simulator state.

- Delay `K`: at simulator step `t` the planner receives image and proprio of step `max(t - K, 0)`. Unit = simulator step (1 planned action = 5 simulator steps on Wall). On Wall the dot moves up to about 1 unit per simulator step, so delays of 1 to 4 steps are of the order of the 4.5-unit success radius.
- Pixel noise: Gaussian, std on the 0..255 scale, rounded and clipped.
- Proprio noise: Gaussian on the proprio vector (on Wall the proprio is the true state, so pixel noise alone leaves it clean).
- Frame drops: each new frame is lost with probability `P`; the previous delivered frame is shown again.

Replanning (`--replan-every N`, sets `planner.num_act_stepped`): the agent executes `N` planned actions, then replans
from a new (possibly delayed) observation. With `N = 2` an episode has 3 plans, of 6, 4 and 2 actions, made at
simulator steps 0, 10 and 20.

## 3. Experiments

### W1-a: first baseline (superseded)

- Code `62fcf97` (PR #33), clean observations, no replanning (one plan of 6 actions = whole episode), Colab T4, 2026-12-13.
- **6/10** (failures: episodes 3, 4, 5, 9), 778.8 s ± 7.6 s per episode.
- Run name `dino_wm_wall_baseline_seed1_20261213T030707Z` (timestamped, before stable names).
- Superseded because the planner's random generator was global: a resumed or reordered run did not reproduce the same numbers. PR #34 reseeds every episode, which changed the random stream; episodes 3 and 9 changed outcome. Kept only as evidence of seed sensitivity.
- Stored: not in git; CSV and summary in the local clone on the author's PC and in the project files. Not on Drive (it predates PR #34). Its videos were lost with the Colab runtime.

### W1-b: clean baseline (reference)

- Code `2cae45d` (PR #34), clean observations, no replanning, Colab T4, 2026-12-14 (about 00:10 to 02:15 UTC).
- Command: `run_baseline.py --seed 1 --episodes 10 --run-name dino_wm_wall_baseline_seed1_ep10 --resume` (notebook `week1_baseline.ipynb`).
- **8/10** (failures: episodes 4 and 5), 706.5 s ± 8.6 s per episode (about 12 min), median final distance 1.28, mean 8.84.
- Git: [`results/dino_wm_wall_baseline_seed1_ep10/`](../results/dino_wm_wall_baseline_seed1_ep10/summary.json) (PR #35).
- Wrapper check (2026-12-15, code `2df58c7`, notebook section 5): episode 0 rerun through the observation channel with no perturbation gave success and final distance 0.5587, the same as here. Output written to the runtime disk only (`results_check/`), not kept.

### W2: delay sweep, replanning every 2 actions

All rows: seed 1, 10 episodes, `--replan-every 2`, no noise, no drops, notebook `week2_delay_sweep.ipynb`, Colab T4,
about 1349 s (22.5 min) per episode.

| ID | Delay (sim. steps) | Code | Success | Failed episodes | Median final dist. | Mean final dist. | Run folder |
|----|--------------------|------|---------|-----------------|--------------------|------------------|------------|
| W1-b | 0, no replanning | `2cae45d` | 8/10 | 4, 5 | 1.28 | 8.84 | `dino_wm_wall_baseline_seed1_ep10` |
| W2-d0 | 0 | `7a5c03e` | 8/10 | 4, 5 | 0.62 | 9.69 | `dino_wm_wall_replan2_seed1_ep10` |
| W2-d1 | 1 | `2df58c7` | 8/10 | 4, 5 | 2.33 | 11.33 | `dino_wm_wall_replan2_delay1_seed1_ep10` |
| W2-d2 | 2 | `2df58c7` | 6/10 | 0, 3, 4, 5 | 4.05 | 14.13 | `dino_wm_wall_replan2_delay2_seed1_ep10` |
| W2-d4 | 4 | `2df58c7` | 3/10 | 0, 1, 2, 3, 4, 6, 9 | 5.13 | 12.41 | `dino_wm_wall_replan2_delay4_seed1_ep10` |

Run dates: W2-d0 2026-12-14; on 2026-12-15, W2-d4 about 10:41 to 14:26 UTC, W2-d1 14:26 to 18:11 UTC, W2-d2 18:12 to 21:57 UTC (from the Drive file times).
All `summary.json` files are `"complete": true` with `"resumed_episodes": 0`. Git copies (PR #38) are byte-identical
to the Drive copies (SHA-256 compared in PR #38).

Findings to report:

- Replanning without delay keeps 8/10 with the same two failures and halves the median final distance (1.28 to 0.62).
- The median final distance grows monotonically with delay: 0.62, 2.33, 4.05, 5.13. At delay 4 the median episode ends just outside the 4.5 success radius; three failures (episodes 1, 2, 6) end between 5.07 and 5.13.
- Success is flat up to delay 1 and drops at 2 and 4 (8, 8, 6, 3 out of 10).
- Episodes 4 and 5 fail in every setting, 39 to 51 units from the goal: they are hard start/goal pairs, not a delay effect.
- Means are dominated by episodes 4 and 5; report the median (and later bootstrap intervals, issue #16).
- `observed_end_distance` (distance seen through the delayed channel) differs from the true one by up to about 15 units at delay 4 (episode 5: true 3.11, observed 17.88), which shows how stale the planner's last view is.

Bootstrap intervals for these runs are in the [W3 table](#bootstrap-intervals-all-12-runs) below, with the
week-3 runs. Only delay 4 is separated from delay 0 by the paired interval.

### W3: reduced grid, JEPA-WM and pixel noise

All rows: seed 1, 10 episodes, `--replan-every 2`, code `ce1c343` (PR #44), notebook `week3_reduced_grid.ipynb`,
Tesla T4, CEM chunk size 50, 2026-12-16. All `summary.json` files are `"complete": true` with
`"resumed_episodes": 0`. Raw results in git since PR #45. The clean, delay-4 and σ 75 JEPA-WM runs ran on Colab,
the other five on Kaggle. Time per episode: about 745 to 810 s for JEPA-WM, about 1345 to 1365 s for DINO-WM.

| ID | Model | Delay | Pixel noise σ | Where | Success | Failed episodes | Median final dist. | Mean final dist. | Run folder |
|----|-------|-------|---------------|-------|---------|-----------------|--------------------|------------------|------------|
| W3-j-d0 | JEPA-WM | 0 | 0 | Colab | 9/10 | 3 | 0.37 | 3.01 | `jepa_wm_wall_replan2_seed1_ep10` |
| W3-j-d1 | JEPA-WM | 1 | 0 | Kaggle | 9/10 | 3 | 2.07 | 4.64 | `jepa_wm_wall_replan2_delay1_seed1_ep10` |
| W3-j-d2 | JEPA-WM | 2 | 0 | Kaggle | 5/10 | 0, 1, 3, 4, 9 | 4.68 | 6.21 | `jepa_wm_wall_replan2_delay2_seed1_ep10` |
| W3-j-d4 | JEPA-WM | 4 | 0 | Colab | 1/10 | all but 7 | 5.89 | 8.25 | `jepa_wm_wall_replan2_delay4_seed1_ep10` |
| W3-j-n25 | JEPA-WM | 0 | 25 | Kaggle | 9/10 | 3 | 1.22 | 2.27 | `jepa_wm_wall_replan2_noise25_seed1_ep10` |
| W3-j-n75 | JEPA-WM | 0 | 75 | Colab | 8/10 | 3, 6 | 2.28 | 8.05 | `jepa_wm_wall_replan2_noise75_seed1_ep10` |
| W3-d-n25 | DINO-WM | 0 | 25 | Kaggle | 8/10 | 3, 5 | 1.63 | 5.87 | `dino_wm_wall_replan2_noise25_seed1_ep10` |
| W3-d-n75 | DINO-WM | 0 | 75 | Kaggle | 6/10 | 0, 3, 4, 9 | 2.91 | 11.41 | `dino_wm_wall_replan2_noise75_seed1_ep10` |

#### Bootstrap intervals (all 12 runs)

From [`results/week3_summary.csv`](../results/week3_summary.csv), written by `scripts/make_figures.py` (percentile
bootstrap over episodes, 10,000 resamples, 95%, generator seed 0). Δ is the paired difference with the same
model's clean run (W2-d0 for DINO-WM, W3-j-d0 for JEPA-WM), resampling the same episode indices in both runs.

| Model | Delay | Pixel noise σ | Success [95% CI] | Δ success vs. clean [95% CI] | Median final distance [95% CI] |
|-------|-------|---------------|------------------|------------------------------|--------------------------------|
| DINO-WM | 0 | 0 | 8/10 [0.5, 1.0] | reference | 0.62 [0.29, 22.66] |
| DINO-WM | 0 | 25 | 8/10 [0.5, 1.0] | +0.0 [-0.3, +0.3] | 1.63 [0.56, 12.70] |
| DINO-WM | 0 | 75 | 6/10 [0.3, 0.9] | -0.2 [-0.6, +0.2] | 2.91 [1.45, 22.31] |
| DINO-WM | 1 | 0 | 8/10 [0.5, 1.0] | +0.0 [+0.0, +0.0] | 2.33 [1.44, 25.19] |
| DINO-WM | 2 | 0 | 6/10 [0.3, 0.9] | -0.2 [-0.5, +0.0] | 4.05 [2.06, 27.11] |
| DINO-WM | 4 | 0 | 3/10 [0.0, 0.6] | -0.5 [-0.9, -0.1] | 5.13 [3.82, 20.32] |
| JEPA-WM | 0 | 0 | 9/10 [0.7, 1.0] | reference | 0.37 [0.20, 0.72] |
| JEPA-WM | 0 | 25 | 9/10 [0.7, 1.0] | +0.0 [+0.0, +0.0] | 1.22 [0.81, 1.89] |
| JEPA-WM | 0 | 75 | 8/10 [0.5, 1.0] | -0.1 [-0.3, +0.0] | 2.28 [1.61, 14.74] |
| JEPA-WM | 1 | 0 | 9/10 [0.7, 1.0] | +0.0 [+0.0, +0.0] | 2.07 [1.58, 3.63] |
| JEPA-WM | 2 | 0 | 5/10 [0.2, 0.8] | -0.4 [-0.7, -0.1] | 4.68 [2.51, 6.04] |
| JEPA-WM | 4 | 0 | 1/10 [0.0, 0.3] | -0.8 [-1.0, -0.5] | 5.89 [4.91, 8.43] |

Figures (`scripts/make_figures.py`):

- [`figures/success_overview.png`](../figures/success_overview.png): report figure, success rate against delay (a) and against pixel noise (b), both models.
- [`figures/success_vs_delay.png`](../figures/success_vs_delay.png) and [`figures/success_vs_noise.png`](../figures/success_vs_noise.png): success rate and median final distance (log scale) for each sweep.

Findings to report:

- Delay hurts both models much more than pixel noise. Delay 4 is the only setting separated from the clean run for both models (DINO-WM -0.5 [-0.9, -0.1], JEPA-WM -0.8 [-1.0, -0.5]); JEPA-WM is also separated at delay 2 (-0.4 [-0.7, -0.1]).
- Both models keep their clean success up to delay 1; the drop starts at delay 2, where the delay (2 simulator steps, up to about 2 units) is about half the 4.5-unit success radius.
- JEPA-WM is better than DINO-WM without perturbation (9/10 vs 8/10, median final distance 0.37 vs 0.62) but drops further under delay (1/10 vs 3/10 at delay 4). With 10 episodes and one seed this crossing is a hint, not a result: the two models were not compared with a paired test.
- Pixel noise up to σ 75 costs at most 2 episodes (DINO-WM 8 to 6, JEPA-WM 9 to 8), inside the intervals, but the median final distance grows steadily (DINO-WM 0.62, 1.63, 2.91; JEPA-WM 0.37, 1.22, 2.28): the agent still reaches the goal, less precisely. The proprio stays clean under pixel noise (section 8), which may explain part of this robustness.
- At delay 4 JEPA-WM's failures end close to the goal: 8 of its 9 failures end between 4.85 and 9.51 units, just outside the 4.5 radius (the ninth is episode 3, 27.0). The agent heads to the goal but cannot finish on a stale view.
- The hard episodes differ by model: DINO-WM fails episodes 4 and 5 when clean, JEPA-WM only episode 3 (26.8 units from the goal), which also fails in every JEPA-WM run.

### W4: DreamerV3 baseline

Training: Kaggle notebook `week4-dreamerv3-wall` v1, code `75a59a8`, one Tesla T4, 2026-12-16 12:10 to 15:44 UTC,
60,000 steps (3.56 GPU hours, 0.21 s per step), seed 1, 24.0M parameters, dreamerv3-torch `6ef8646`. Validation
loss 4.15; dot position error of the imagination 4.8 at 1 step and 6.1 at 6 steps (39.9 at step 0). Files (without
`model.pt`, SHA-256 `c624e9fbf393...`, kept on Kaggle): [`results/dreamerv3_wall_train_seed1/`](../results/dreamerv3_wall_train_seed1/train_summary.json).

First planning runs (same notebook, `goal_posterior` and `feat_l2`): 0/10 everywhere (see the timeline). Their folders
are not in git: they would collide with the `proprio_l2` runs in the table (same model, delay and noise).

Planning runs below: code `211ce80`, Kaggle T4, `planning_objective: proprio_l2`, seed 1 (validation: seed 101),
10 episodes, about 1.3 to 1.9 s per episode. All `summary.json` files are `"complete": true` with
`"resumed_episodes": 0`.

| ID | Delay | Replanning | Success | Successful episodes | Median final dist. | Mean final dist. | Run folder |
|----|-------|------------|---------|---------------------|--------------------|------------------|------------|
| W4-val | 0 | every 2 | 1/10 | 0 | 10.35 | 11.23 | `dreamerv3_wall_val_proprio_l2_replan2_seed101_ep10` |
| W4-b | 0 | none | 1/10 | 8 | 15.58 | 14.92 | `dreamerv3_wall_proprio_l2_baseline_seed1_ep10` |
| W4-d0 | 0 | every 2 | 1/10 | 5 | 8.53 | 12.07 | `dreamerv3_wall_proprio_l2_replan2_delay0_seed1_ep10` |
| W4-d1 | 1 | every 2 | 0/10 | - | 11.20 | 12.90 | `dreamerv3_wall_proprio_l2_replan2_delay1_seed1_ep10` |
| W4-d2 | 2 | every 2 | 2/10 | 2, 6 | 11.50 | 12.43 | `dreamerv3_wall_proprio_l2_replan2_delay2_seed1_ep10` |
| W4-d4 | 4 | every 2 | 0/10 | - | 7.39 | 11.12 | `dreamerv3_wall_proprio_l2_replan2_delay4_seed1_ep10` |

Bootstrap rows (same method as W3, in `results/week3_summary.csv`): delay 0 1/10 [0.0, 0.3], median 8.53
[5.00, 20.90]; delay 1 0/10, Δ -0.1 [-0.3, +0.0]; delay 2 2/10 [0.0, 0.5], Δ +0.1 [-0.2, +0.4]; delay 4 0/10,
Δ -0.1 [-0.3, +0.0].

Diagnosis ([`results/dreamerv3_wall_diagnosis_seed1/diagnosis.json`](../results/dreamerv3_wall_diagnosis_seed1/diagnosis.json),
192 validation trajectories of `wall_single`, 327 s on a T4):

| Check | Result |
|-------|--------|
| 0. Dataset step | State change ≈ 0.68 x action at lag 0 (residual 0.43; lags -1 and +1: 0.54 and 0.55, residual 0.59); the simulator moves the dot by 2 x action. Replaying the dataset's actions in the simulator: 0.96, 1.81, 4.02, 5.92, 10.42 units off after 1, 2, 5, 10, 30 steps |
| 1. Render | Dataset frame t vs simulator drawn at state t: mean pixel difference 2e-6 (vs 0.30 at state t+1) |
| 2. Posterior | Dot position decoded from one frame: 4.59 units off (dataset frame), 2.22 (simulator frame) |
| 3. Open loop | Position error after 1 to 7 imagined steps: true actions 4.48 to 6.28; zero actions 5.36 to 14.60; shuffled 5.60 to 18.42; "dot does not move" 3.77 to 13.83 |
| 4. Model vs simulator | Random actions in both: 4.98 to 6.03 units apart over 6 steps; 18% of raw dataset actions lie outside [-1, 1] |
| 5. Cost ranking | 32 windows x 300 candidates: mean Spearman (cost vs real final distance) 0.24 `goal_posterior`, 0.34 `feat_l2`, 0.72 `proprio_l2`; median rank of the true actions 138.5, 269, 11 |

The planning log (what the planner feeds the model, first observation and goal of each run) is in
`results/dreamerv3_wall_diagnosis_seed1/planning_log.txt`.

Findings to report:

- DreamerV3, trained offline with default settings and planned with the same CEM planner, reaches 1/10 on Wall (DINO-WM 8/10, JEPA-WM 9/10). DINO-WM's paper reports 1.00 for its DreamerV3 baseline on Wall; we did not tune training or planning.
- With 0 to 2 successes per setting, the delay sweep shows no delay effect for DreamerV3: no paired interval excludes zero. The DreamerV3 line of the delay figure shows a weak baseline, not robustness.
- The diagnosis rules out the frames, the planner inputs and the use of actions. The first costs (`goal_posterior`, `feat_l2`) did not rank plans by real distance (0/10); `proprio_l2` does, but the model's position estimate (2 to 6 units off) is about the size of the 4.5 success radius.
- The dataset's step (0.68 x action) differs from the simulator's (2 x action). Kept as is and stated as a limitation (section 8).

### W4-drift: latent drift against delay

Colab Pro, one Tesla T4, a cell added to `week4_pointmaze.ipynb` that runs `scripts/measure_drift.py` exactly as
`week4_latent_drift.ipynb` does (seed 1, 10 Wall episodes, delays 0, 1, 2, 4, 8, random actions, 31 observations per
episode). Code `25306f1`. Under 30 s per model after loading. Folders `dino_wm_wall_drift_seed1_ep10` and
`jepa_wm_wall_drift_seed1_ep10` (`drift_steps.csv`, `drift_summary.csv`, `summary.json`, `eval_config.yaml`);
figure `figures/latent_drift_vs_delay.png`.

| Model | Delay 1 | Delay 2 | Delay 4 | Delay 8 |
|-------|---------|---------|---------|---------|
| DINO-WM stale → rolled forward | 0.089 → 0.024 | 0.136 → 0.026 | 0.201 → 0.032 | 0.257 → 0.046 |
| JEPA-WM stale → rolled forward | 0.090 → 0.020 | 0.134 → 0.023 | 0.191 → 0.032 | 0.249 → 0.037 |

Distances divided by each model's scale (1 = an unrelated state); 95% intervals in `docs/experiments.md`. Delay 0 gives 0 for
both. Findings to report: the stale latent drifts away with the delay at the same rate for both models; rolling it
forward over the executed actions removes 73 to 85% of the drift, which explains why the week-5 compensation
restores delay 4.

### W4-PointMaze: second environment

Colab Pro, one Tesla T4 (all 5 runs on the same GPU), `week4_pointmaze.ipynb`, DINO-WM
(`configs/pointmaze_dino_wm_baseline.yaml`, upstream `mz_L2_cem_sourcerandstate_H6_nas6_ctxt2_r224_alpha0.1_ep96`),
seed 1, 10 episodes, CEM chunk size 50. Code `25306f1`. All runs complete, nothing resumed.

| ID | Setting | Success | Failed episodes | Median final state dist. | Time per episode | Run folder |
|----|---------|---------|-----------------|--------------------------|------------------|------------|
| W4-pm-b | no replanning (6 actions per plan) | 9/10 | 2 | - | 500 s | `dino_wm_pointmaze_baseline_seed1_ep10` |
| W4-pm-d0 | replanning every 2, delay 0 | 10/10 | - | 1.47 | 949 s | `dino_wm_pointmaze_replan2_seed1_ep10` |
| W4-pm-d1 | delay 1 | 9/10 | 1 | 2.51 | 949 s | `dino_wm_pointmaze_replan2_delay1_seed1_ep10` |
| W4-pm-d2 | delay 2 | 9/10 | 9 | 2.30 | 949 s | `dino_wm_pointmaze_replan2_delay2_seed1_ep10` |
| W4-pm-d4 | delay 4 | 5/10 | 1, 2, 5, 6, 7 | 2.69 | 948 s | `dino_wm_pointmaze_replan2_delay4_seed1_ep10` |

Delay 4 against delay 0: -0.5 [-0.8, -0.2] (paired bootstrap, `results/pointmaze_summary.csv`); delays 1 and 2:
-0.1 [-0.3, +0.0]. The final state distance includes the velocity (`state_dist` over qpos and qvel), so it is not
comparable with the 0.5 success radius, which applies to the position only.

### W5: delay compensation

Kaggle notebook `week5-delay-compensation`, Tesla T4 x2, seed 1, 10 episodes, replanning every 2 actions,
`--delay-compensation spread`. Code: `82f72ff` for delays 2 and 4 (version 1), `25306f1` for delay 1 (version 2,
same compensation code). All `summary.json` files are `"complete": true` with `"resumed_episodes": 0`. Runs at delays
2 and 4 predate the surprise check, so their files have no `replan_trigger`, `plan_calls` or `surprise_replans`.

| ID | Model | Delay | Success | Failed episodes | Median final dist. | Time per episode | Imagined steps per episode | Run folder |
|----|-------|-------|---------|-----------------|--------------------|------------------|----------------------------|------------|
| W5-d1 | DINO-WM | 1 | 8/10 | 4, 5 | 0.33 | 1,176 s | 2 | `dino_wm_wall_replan2_delay1_comp_seed1_ep10` |
| W5-d2 | DINO-WM | 2 | 7/10 | 0, 4, 5 | 0.50 | 1,204 s | 4 | `dino_wm_wall_replan2_delay2_comp_seed1_ep10` |
| W5-d4 | DINO-WM | 4 | 7/10 | 0, 4, 5 | 0.66 | 1,204 s | 8 | `dino_wm_wall_replan2_delay4_comp_seed1_ep10` |
| W5-j1 | JEPA-WM | 1 | 8/10 | 3, 5 | 0.24 | 803 s | 2 | `jepa_wm_wall_replan2_delay1_comp_seed1_ep10` |
| W5-j2 | JEPA-WM | 2 | 9/10 | 3 | 0.42 | 783 s | 4 | `jepa_wm_wall_replan2_delay2_comp_seed1_ep10` |
| W5-j4 | JEPA-WM | 4 | 8/10 | 3, 5 | 0.49 | 783 s | 8 | `jepa_wm_wall_replan2_delay4_comp_seed1_ep10` |

Paired with the plain run at the same delay (`results/week5_compensation.csv`, paired bootstrap, 95%):

| Model | Delay | Plain → compensated | Success gain | Median distance gain |
|-------|-------|---------------------|--------------|----------------------|
| DINO-WM | 1 | 8 → 8/10 | +0.0 [+0.0, +0.0] | -2.00 [-3.88, -0.91] |
| DINO-WM | 2 | 6 → 7/10 | +0.1 [+0.0, +0.3] | -3.55 [-13.74, -1.21] |
| DINO-WM | 4 | 3 → 7/10 | +0.4 [+0.0, +0.8] | -4.47 [-13.57, +17.58] |
| JEPA-WM | 1 | 9 → 8/10 | -0.1 [-0.3, +0.0] | -1.83 [-3.03, +6.84] |
| JEPA-WM | 2 | 5 → 9/10 | +0.4 [+0.1, +0.7] | -4.25 [-5.66, -1.85] |
| JEPA-WM | 4 | 1 → 8/10 | +0.7 [+0.4, +1.0] | -5.40 [-7.45, +2.05] |

Findings to report:

- Rolling the world model over the actions sent since the delayed observation restores delays 2 and 4 to near the
  no-delay level (DINO-WM 8/10, JEPA-WM 9/10) without retraining or changing the planner.
- The final distance drops to the no-delay range (medians 0.24 to 0.66 against 0.37 to 0.62 without delay): the
  stale view, not the model, was what kept the agent 2 to 6 units short.
- DINO-WM at delay 4: episodes 1, 2, 3, 6 and 9 gained, episode 5 lost (plain successes 5, 7, 8). The remaining
  failures are the hard episodes (DINO-WM 4 and 5, JEPA-WM 3), plus DINO-WM 0 and JEPA-WM 5 (17 to 20 units).
- Delay 1: nothing to recover; JEPA-WM loses episode 5 (19.7 units), within noise.

### W5-PointMaze: delay compensation on the second environment

Colab Pro, one Tesla T4 (the GPU of the plain PointMaze runs), `week4_pointmaze.ipynb` with `DELAYS = [4, 2]`,
`RUN_BASELINE = False` and `--delay-compensation spread`, DINO-WM, seed 1, 10 episodes, replanning every 2 actions,
CEM chunk size 50. Code `cfbc93c`. Both runs complete, nothing resumed. Smoke test (1 episode, tiny planner, delay
4, compensation on) passed first: 8 imagined steps, 7 s.

| ID | Delay | Success | Failed episodes | Median final state dist. | Time per episode | Imagined steps per episode | Run folder |
|----|-------|---------|-----------------|--------------------------|------------------|----------------------------|------------|
| W5-pm-d2 | 2 | 10/10 | - | 1.50 | 1,047 s | 4 | `dino_wm_pointmaze_replan2_delay2_comp_seed1_ep10` |
| W5-pm-d4 | 4 | 9/10 | 5 | 2.56 | 1,051 s | 8 | `dino_wm_pointmaze_replan2_delay4_comp_seed1_ep10` |

Paired with the plain run at the same delay (W4-PointMaze; `results/pointmaze_compensation.csv`, paired bootstrap, 95%):

| Delay | Plain → compensated | Success gain | Median distance gain |
|-------|---------------------|--------------|----------------------|
| 2 | 9 → 10/10 | +0.1 [+0.0, +0.3] | -0.80 [-1.56, +1.09] |
| 4 | 5 → 9/10 | +0.4 [+0.1, +0.7] | -0.12 [-1.84, +0.91] |

Findings to report:

- The week-5 result holds on a second environment with no change to the method: delay 4 goes from 5/10 to 9/10
  (episodes 1, 2, 6 and 7 gained, episode 5 still fails), delay 2 back to the no-delay 10/10.
- The median final state distance barely moves at delay 4, because it includes the velocity (see W4-PointMaze); the
  success rate, which uses the position only, is the measure on PointMaze.
- Delay 1 was not run with compensation: at 9/10 there was little to recover, as on Wall.

### W5-seed5: delay compensation, second seed

Kaggle notebook `week5-seed5-delay-compensation`, Tesla T4 x2, seed 5 (episode seeds 25 to 70), 10 episodes,
replanning every 2 actions, `--delay-compensation spread` for the compensated runs; code `a44ab87` (version 1) and
`0c1dae1` (versions 2 and 3, same evaluation code), three versions joined with `--resume`. All `summary.json` files are
`"complete": true`; "Resumed episodes" is `resumed_episodes` of the final summary.

| ID | Model | Delay | Compensation | Success | Time per episode | Resumed episodes | Run folder |
|----|-------|-------|--------------|---------|------------------|------------------|------------|
| W5s-d0 | DINO-WM | 0 | none | 10/10 | 1,421 s | 2 | `dino_wm_wall_replan2_seed5_ep10` |
| W5s-d1 | DINO-WM | 1 | none | 9/10 | 1,345 s | 4 | `dino_wm_wall_replan2_delay1_seed5_ep10` |
| W5s-d1c | DINO-WM | 1 | spread | 9/10 | 1,312 s | 0 | `dino_wm_wall_replan2_delay1_comp_seed5_ep10` |
| W5s-d2 | DINO-WM | 2 | none | 7/10 | 1,521 s | 0 | `dino_wm_wall_replan2_delay2_seed5_ep10` |
| W5s-d2c | DINO-WM | 2 | spread | 10/10 | 1,475 s | 8 | `dino_wm_wall_replan2_delay2_comp_seed5_ep10` |
| W5s-d4 | DINO-WM | 4 | none | 1/10 | 1,207 s | 0 | `dino_wm_wall_replan2_delay4_seed5_ep10` |
| W5s-d4c | DINO-WM | 4 | spread | 10/10 | 1,359 s | 4 | `dino_wm_wall_replan2_delay4_comp_seed5_ep10` |
| W5s-j0 | JEPA-WM | 0 | none | 10/10 | 837 s | 0 | `jepa_wm_wall_replan2_seed5_ep10` |
| W5s-j1 | JEPA-WM | 1 | none | 10/10 | 771 s | 0 | `jepa_wm_wall_replan2_delay1_seed5_ep10` |
| W5s-j1c | JEPA-WM | 1 | spread | 10/10 | 768 s | 0 | `jepa_wm_wall_replan2_delay1_comp_seed5_ep10` |
| W5s-j2 | JEPA-WM | 2 | none | 8/10 | 839 s | 0 | `jepa_wm_wall_replan2_delay2_seed5_ep10` |
| W5s-j2c | JEPA-WM | 2 | spread | 10/10 | 839 s | 0 | `jepa_wm_wall_replan2_delay2_comp_seed5_ep10` |
| W5s-j4 | JEPA-WM | 4 | none | 1/10 | 732 s | 0 | `jepa_wm_wall_replan2_delay4_seed5_ep10` |
| W5s-j4c | JEPA-WM | 4 | spread | 10/10 | 733 s | 0 | `jepa_wm_wall_replan2_delay4_comp_seed5_ep10` |

- Paired tables: `results/week5_compensation_seed5.csv` (seed 5) and `results/week5_compensation_seed1_5.csv` (seeds
  1 and 5 pooled, 20 episodes per point; see the README, [second seed](../README.md#week-5-results-second-seed)).
- The second seed confirms week 5: at delay 4 both models fall to 1/10 without compensation and reach 10/10 with it.
  Pooled over 20 episodes, the gain at delay 4 is +0.65 for DINO-WM and +0.8 for JEPA-WM, and the intervals exclude
  zero for both models at delays 2 and 4 (with seed 1 alone, DINO-WM at delay 4 touched zero).
- Seed 5's episodes are easier than seed 1's without delay (10/10 for both models, against 8 and 9/10), but not under
  delay 4 (1/10 for both): the effect of the delay does not come from the episode draw.

### W5b: replanning on surprise

Colab Pro, one Tesla T4, `week5b_replan_on_surprise.ipynb` (one copy per model in Drive), seed 1, 10 episodes,
without delay compensation. Code: `da34cb7` (DINO-WM), `25306f1` (JEPA-WM, same surprise code). Thresholds: 75th
percentile of the calibration distances, DINO-WM 0.02167, JEPA-WM 0.04232. All runs complete, nothing resumed.

| ID | Model | Setting | Success | Failed episodes | Plans (checks triggered) | Time per episode | Run folder |
|----|-------|---------|---------|-----------------|--------------------------|------------------|------------|
| W5b-cal-d | DINO-WM | calibration, seed 101, 5 episodes, clean, `log` | 5/5 | - | 15 (15 checks, recorded only) | 1,461 s | `dino_wm_wall_replan2_surpriselog_seed101_ep5` |
| W5b-cal-j | JEPA-WM | same | 4/5 | 1 | 15 (15 checks, recorded only) | 807 s | `jepa_wm_wall_replan2_surpriselog_seed101_ep5` |
| W5b-d4 | DINO-WM | delay 4 | 1/10 | all but 7 | 35 (6 of 31) | 1,551 s | `dino_wm_wall_replan2_delay4_surprise_seed1_ep10` |
| W5b-j4 | JEPA-WM | delay 4 | 2/10 | all but 2, 9 | 38 (9 of 31) | 887 s | `jepa_wm_wall_replan2_delay4_surprise_seed1_ep10` |
| W5b-dn | DINO-WM | pixel noise 75 | 7/10 | 0, 3, 4 | 60 (50 of 50) | 2,494 s | `dino_wm_wall_replan2_noise75_surprise_seed1_ep10` |
| W5b-jn | JEPA-WM | pixel noise 75 | 10/10 | - | 60 (50 of 50) | 1,387 s | `jepa_wm_wall_replan2_noise75_surprise_seed1_ep10` |

Calibration distances (15 per model, at simulator steps 5, 15, 25): DINO-WM median 0.011, 4 values above 0.02
(0.025, 0.028, 0.100, 0.494); JEPA-WM median 0.019, largest 0.227 (episode 2, step 15), 0.633 and 0.820 (episode 1, steps 15 and 25; the episode
that fails).

Findings to report:

- Under delay 4 the check fires on 19% (DINO-WM) and 29% (JEPA-WM) of the checks, close to the 25% expected on clean
  episodes: it compares the prediction and the observation of the same past step, so staleness alone is not a
  surprise. The extra plans start from the same stale observation; 1/10 and 2/10 against 3/10 and 1/10 plain is
  within noise. DINO-WM's episodes 1 and 2 end 5.1 units from the goal, just outside the 4.5 radius.
- Under pixel noise 75 every check fires (50 of 50 for both models), so the agent replans after every action
  (6 plans per episode instead of 3, about twice the GPU time). The gain (6 → 7/10, 8 → 10/10) is within noise and
  measures replanning every action, not the detection of model errors.
- The threshold was calibrated on clean images; a noise-aware threshold and the check combined with the delay
  compensation were not tested.

## 4. Decisions and their reasons

| Decision | Reason | Where decided |
|----------|--------|---------------|
| JEPA-WM (not V-JEPA 2) as the second self-supervised model | Released with the same jepa-wms code and Wall setup as DINO-WM, so it runs through the same runner and wrapper | project chat, 2026-12-13 |
| Reseed every episode (option A), rerun the baseline | Makes `--resume` exact after Colab disconnects; costs one 2 h rerun and makes the 6/10 run incomparable | PR #34 |
| Score CEM candidates in chunks of 50 | The 300-candidate batch ran out of memory on a 16 GB T4; costs are independent per candidate, so results are unchanged | PR #33 |
| Drop Metaworld, D4RL and mujoco-py from the dependency list | Their git sources no longer resolve; Wall does not use them | PR #1 |
| Replan every 2 actions for the delay study | The upstream Wall config plans once per episode (6 actions x 5 steps = 30 steps), so the agent never sees a second observation and a delay would have no effect. Every 2 actions gives 3 plans per episode at about 16 h for 4 delays, versus about 28 h for replanning every action | thread "Ajouter le wrapper de délai et bruit", 2026-12-14 |
| Delay unit = simulator step, levels 0, 1, 2, 4 | Same order as the success radius (dot moves up to about 1 unit per step, radius 4.5) | PR #36 |
| Delay 0 with replanning (not the open-loop baseline) is the reference for the sweep | Isolates the effect of delay from the effect of replanning | PR #36 |
| Rerun delays 1, 2, 4 after the `end_distance` fix (about 11 h) | With 10 episodes the final distance shows the degradation better than success alone, so it must be correct | thread, 2026-12-15 |
| Reduced week-3 grid (see section 7) | The full grid (2 models x 5 delays x 4 noise levels x 3 seeds = 120 settings) would take about 440 GPU h | thread "Lancer la grille réduite de la semaine 3", 2026-12-15 |
| DreamerV3 added as a week-4 comparison, with a fallback | Compares a pixel-reconstruction model with an RL policy against latent planning; if training does not fit a free GPU, it becomes a stated limitation | issues #39-#41 |
| DreamerV3 trained offline without rewards on DINO-WM's `wall_single` data, and planning with the same CEM planner (not online RL with a policy, as #39 first said) | Protocol of DINO-WM's own DreamerV3 baseline (1.00 on Wall there). Same data, planner, episodes, replanning and observation channel as DINO-WM, so only the world model differs and the delay effect is directly comparable. Also cheaper: no reward to design, no environment interaction | thread "Entraîner DreamerV3 sur Wall", 2026-12-16 |
| dreamerv3-torch (NM512, PyTorch, commit `6ef8646`) rather than the official JAX code | Runs in the existing torch 2.7 environment, so the trained model plugs into jepa-wms' planner and our wrappers | same thread |
| DreamerV3 planning cost chosen on 10 validation episodes (seed 101) between `goal_posterior` and `feat_l2` | An RSSM latent is not a frozen-encoder feature, so DINO-WM's L2 objective has no exact equivalent; choosing on separate episodes keeps the 10 test episodes out of the choice | same thread |
| Week 5 correction = catch up on the delay in imagination, before replanning on prediction errors | Needs no retraining and no new hyperparameter, applies unchanged to every model with `encode` and `unroll`, and targets the cause measured in weeks 2 and 3 (the planner starts from a stale state) | thread "Corriger le retard en imagination", 2026-12-16 |
| Partial action blocks completed with the mean displacement (`spread`), `zero` kept as an option | Delays 1, 2, 4 are shorter than one model step (5 simulator steps). Both end at the true position on Wall, but zero actions never occur in the training data | same thread |
| PointMaze compensated runs (issue #25) at delays 4 and 2 only, on the author's Colab Pro (one T4, about 6 h) | Delay 4 is where PointMaze loses (5/10); delay 1 is already 9/10. Same GPU type as the plain PointMaze runs, so the pairing holds | thread "Rattraper les issues des semaines 1 à 5", 2026-12-18 |
| Week-4 issues #19-#21 (latent drift, PointMaze) done after the DreamerV3 work instead of being dropped; PointMaze moves to Bonus, with a stated limitation, if it does not install on Kaggle in one session | Open tasks of finished weeks must be done | thread "Rattraper les issues des phases terminées", 2026-12-16 |
| Diagnose DreamerV3's 0/10 before any fix or new training | One trained model, about 25 GPU minutes, separates data, model and cost problems | thread "Entraîner DreamerV3 sur Wall", 2026-12-16 |
| DreamerV3 test episodes planned with `proprio_l2` (third cost, added by the diagnosis) | Only cost whose ranking follows the real distance (Spearman 0.72 vs 0.24 and 0.34). Chosen from the cost-ranking check on `wall_single` validation windows, not from the test episodes; on the 10 validation episodes it gives 1/10 | same thread |
| Keep the dataset/simulator step mismatch as is, as a written limitation, and report DreamerV3 at 1/10 | Fixing it means retraining or rescaling actions for every model, outside the 6-week plan; the protocol is the same for the three models | same thread, 2026-12-16 |
| Second week-5 correction = replan early when the 1-step prediction and the received observation disagree, on top of replanning every 2 actions | Only adds plans, so it cannot plan from older states than the plain runs; the check compares two states of the same past step, so it stays valid under a known delay; the extra plans also measure the cost | thread "Tester les corrections du retard", 2026-12-16 |
| Surprise threshold = 75th percentile of the distances on 5 clean validation episodes (seed 101), one per model | Fixed before any test run, so the 10 test episodes play no part in it; about a quarter of clean checks would trigger, which keeps the extra GPU time moderate | same thread |
| Week 5b on Colab Pro (the author's existing subscription, no extra purchase), one notebook copy per model | Kaggle's weekly GPU quota went to week 5; Colab Pro gives one GPU session at a time, so DINO-WM then JEPA-WM | thread "Tester les corrections du retard", 2026-12-17 |
| Second seed for week 5 = seed 5, compensation only (14 runs: delays 0, 1, 2, 4 plain and 1, 2, 4 compensated, DINO-WM and JEPA-WM); week 5b not repeated | All week-5 results come from one set of 10 episodes. Episode `i` of seed `s` uses environment seed `s² + i·s`, so seed 2 would replay 4 of the 10 seed-1 episodes and seed 3 one; seed 5 shares none with seed 1 or with the validation seed 101. The seed-1 plain runs cannot be paired with other episodes, hence the plain runs. Week 5b showed no gain for a reason that holds by construction, and repeating it would cost about 23 more GPU hours | thread "Lancer une 2e graine", 2026-12-18 |
| Second seed split between Kaggle and Colab Pro: one capped Kaggle version now (5 h 32 of quota left this week: delay 4 first), DINO-WM delay 4 compensated and delay 0 on Colab Pro if compute units remain, the rest on Kaggle after the weekly reset | 14 runs take about 40 GPU hours (about 20 h of a 2 x T4 session), more than the quota left this week; all on T4, like seed 1. In the end all 14 runs ran on Kaggle (three versions): the quota was reset at 00:00 UTC on 2026-12-19, so Colab was not needed. | same thread |
| Push-T bonus: JEPA-WM and the LeRobot diffusion policy each on its own task, compared through the change of success with the delay (0, 1, 2, 4 steps; 10 and 50 episodes, seed 1); DINO-WM only on Colab, as an extra | The diffusion policy takes no goal image, so it cannot play the world model's goal-reaching episodes; planning the full 300-step task with the world model means 10 times more steps per episode and is outside what it was evaluated on. JEPA-WM is the faster model (about 13 against 22 min per episode on Wall), and about 12 h of Kaggle quota are left until 2026-12-26 | thread "Planifier les bonus Push-T", 2026-12-20 |

## 5. Bugs and caveats found along the way

- **Colab setup** (PR #33): Colab sets `UV_SYSTEM_PYTHON=true`, so `uv pip install` targeted the system Python; fixed by unsetting it and passing the venv's Python.
- **CUDA OOM** (PR #33): fixed by chunked CEM scoring (see above).
- **Wrong `end_distance` under perturbation** (PR #37): jepa-wms computes it from the last observation the planner *saw*. With a delay this is the stale view, which gave rows like `success=True, end_distance=17.9`. Success was always computed on the true state, so success rates were never affected. Since PR #37, `end_distance` is the true-state distance and the old value is `observed_end_distance`. W2-d0 ran before the fix, but with clean observations both values are equal (its CSV has no `observed_end_distance` column).
- **Frozen log on Drive** (PR #37): during the old-code delay-4 run, the log file kept open for hours on the Drive mount stopped receiving writes and the process exited with code 120. The CSV and summary were complete (they are reopened after every episode). Since PR #37 logs are written on the runtime disk and copied to Drive every minute.
- **Colab disconnects**: the old-code delay-2 run stopped after 4 of 10 episodes (2 successes) when the runtime disconnected overnight (last write 2026-12-15 01:54 UTC). Resume would have made this cheap; the rerun started from scratch anyway because the code had changed.
- **DreamerV3 planning cost** (PR #49): the first run planned 0/10 with `goal_posterior` and `feat_l2`; the diagnosis showed these costs barely follow the real final distance. Not a code bug in the planner or the adapter: frames, inputs and actions were checked.
- **Dataset step vs simulator step** (PR #49, check 0): in `wall_single` the dot moves by about 0.68 x the stored action per step, the simulator by 2 x the action. Found while replaying dataset actions in the simulator; kept as a limitation.
- **Week-5 zip cell** (2026-12-17): `MERGED.glob("*_comp*")` also matched `week5_compensation.csv`, so `copytree` failed after the table and figure were written; Kaggle marked version 1 as failed, but its runs and output were intact. Fixed in this PR (directories only). Version 2 found the previous output with an automatic `RESUME_FROM`, now in the week-5 and week-5b notebooks.
- **`surprise_thresholds.json` on Drive**: each per-model notebook copy rewrites it with its own model only (the Drive copy holds JEPA-WM's). The thresholds are also in every run's `summary.json` (`surprise_threshold`), so the file is not in git.
- **Kaggle log file empty** (2026-12-18): the notebook's `.log` in the Kaggle output was empty; the full log comes from `kaggle kernels logs` (decode it as UTF-8 on Windows: the `σ` in the tables breaks the cp1252 console). `kaggle kernels output` without `--file-pattern` also downloads `.venv-jepa` (several GB).
- **Seed sensitivity**: the same 10 episode seeds gave 6/10 before and 8/10 after the seeding change (episodes 3 and 9 flipped). Differences of one or two episodes out of 10 are within noise.
- **Kaggle secrets and the CLI** (2026-12-21): a notebook version pushed with `kaggle kernels push` could not read `HF_TOKEN` (HTTP 400), although the secret had been attached in the editor; versions saved from the editor can. Notebooks that need the gated dataset are launched from the editor.
- **Kaggle output download** (2026-12-21, 2026-12-23): `kaggle kernels output` answered 429 several times; the results zip was downloaded from the *Output* tab instead.

## 6. Google Drive inventory

The notebooks mount Google Drive on Colab and write every run to `MyDrive/wm-delay-robustness/results/` (in the
Google account used for the Colab runs). Nothing else is stored in `MyDrive/wm-delay-robustness/`.

Status: **listed in the Drive web interface on 2026-12-15 at 22:50 UTC** (folder and file names, sizes, modification
times). File contents were not re-downloaded, except that the old delay-2 `summary.json` was read. Modification
times below are converted to UTC.

```
MyDrive/wm-delay-robustness/results/
├── dino_wm_wall_baseline_seed1_ep10/                 W1-b
├── dino_wm_wall_replan2_seed1_ep10/                  W2-d0
├── dino_wm_wall_replan2_delay1_seed1_ep10/           W2-d1
├── dino_wm_wall_replan2_delay2_seed1_ep10/           W2-d2
├── dino_wm_wall_replan2_delay4_seed1_ep10/           W2-d4
├── dino_wm_wall_replan2_delay1_seed1_ep10_oldcode/   old code, wrong distances
├── dino_wm_wall_replan2_delay2_seed1_ep10_oldcode/   old code, incomplete
├── dino_wm_wall_replan2_delay4_seed1_ep10_oldcode/   old code, wrong distances
└── logs/
```

The 3 W3 runs made on Colab (JEPA-WM clean, delay 4, σ 75) were written by the notebook to this Drive folder and
also downloaded as `week3_results_seed1.zip` to the author's PC; the Drive folder has not been re-listed since, so
they are not in the tables below.

### Run folders

Every run folder contains `episodes.csv`, `summary.json`, `eval_config.yaml` (exact merged config, used by
`--resume`) and `episodes/`. In the baseline folder, `episodes/` holds
`wall-base/ep_0` ... `ep_9`, each with `visualisation/video_agent_goal_<succ|fail>.{gif,mp4,pdf}` (the planner's view
and the plan, about 80 KB per episode) and an empty `distances/` folder. Only `episodes.csv` and `summary.json` are in
git; `eval_config.yaml` and `episodes/` exist only on Drive.

| Drive folder | Run | Code commit | Last write (UTC) | Episodes | In git | Notes |
|--------------|-----|-------------|------------------|----------|--------|-------|
| `dino_wm_wall_baseline_seed1_ep10/` | W1-b | `2cae45d` | 2026-12-14 | 10 (8/10) | yes (PR #35) | 10 episode videos |
| `dino_wm_wall_replan2_seed1_ep10/` | W2-d0 | `7a5c03e` | 2026-12-14 | 10 (8/10) | yes (PR #38) | `eval_config.yaml` rewritten 2026-12-15 10:40 when the rerun skipped this complete level (config unchanged, otherwise `--resume` refuses) |
| `dino_wm_wall_replan2_delay1_seed1_ep10/` | W2-d1 | `2df58c7` | 2026-12-15 18:11 | 10 (8/10) | yes (PR #38) | |
| `dino_wm_wall_replan2_delay2_seed1_ep10/` | W2-d2 | `2df58c7` | 2026-12-15 21:57 | 10 (6/10) | yes (PR #38) | |
| `dino_wm_wall_replan2_delay4_seed1_ep10/` | W2-d4 | `2df58c7` | 2026-12-15 14:26 | 10 (3/10) | yes (PR #38) | |
| `dino_wm_wall_replan2_delay1_seed1_ep10_oldcode/` | old delay 1 | `7a5c03e` | 2026-12-15 00:22 | 10 (8/10) | no | `end_distance` is the observed (delayed) one; success valid |
| `dino_wm_wall_replan2_delay2_seed1_ep10_oldcode/` | old delay 2 | `7a5c03e` | 2026-12-15 01:54 | 4 of 10 (2/4) | no | `"complete": false`, stopped by a Colab disconnect |
| `dino_wm_wall_replan2_delay4_seed1_ep10_oldcode/` | old delay 4 | `7a5c03e` | 2026-12-14 | 10 (3/10) | no | `end_distance` is the observed one; same successful episodes (5, 7, 8) as the rerun |

The `_oldcode` folders were renamed (not deleted) on 2026-12-15 at about 10:39 UTC, before the reruns.

Integrity: PR #38 compared the 8 week-2 CSV/JSON files with the Drive copies (SHA-256). The baseline files in git
have the same SHA-256 as the copies downloaded at the end of the run. Note that the Drive web interface shows every
`summary.json` one byte smaller than the git copy (for example 670 vs 671 bytes for the baseline); this is probably a
final newline or a display rounding, and was not investigated further.

### Logs

`MyDrive/wm-delay-robustness/results/logs/`:

| File | Size | Last write (UTC) | Content |
|------|------|------------------|---------|
| `replan2_delay0_seed1_ep10.log` | 11 KB | 2026-12-15 10:41 | probably the short log of the 2026-12-15 session, where the complete delay-0 level was skipped; the original 2026-12-14 delay-0 log was likely overwritten *(content not checked)* |
| `replan2_delay1_seed1_ep10.log` | 18 KB | 2026-12-15 18:12 | W2-d1 |
| `replan2_delay2_seed1_ep10.log` | 18 KB | 2026-12-15 21:57 | W2-d2 |
| `replan2_delay4_seed1_ep10.log` | 18 KB | 2026-12-15 14:26 | W2-d4 |
| `replan2_delay1_seed1_ep10_oldcode.log` | 18 KB | renamed 2026-12-15 10:39 | old delay 1 |
| `replan2_delay2_seed1_ep10_oldcode.log` | 10 KB | renamed 2026-12-15 10:39 | old delay 2 (4 episodes) |
| `replan2_delay4_seed1_ep10_oldcode.log` | 5 KB | renamed 2026-12-15 10:39 | old delay 4; frozen after model loading (see section 5) |

There are no logs for the week-1 runs (the week-1 notebook prints to the cell output).

### Not on Drive

| Item | Where it is |
|------|-------------|
| Model weights (DINO-WM, DINOv2) | downloaded from Hugging Face and TorchHub into the Colab runtime at each session; never saved to Drive. There are no trained checkpoints: all work so far is inference. "Checkpoint" in this repository means the per-episode CSV used by `--resume`. |
| Smoke tests | `results_smoke/` on the runtime disk, discarded |
| Wrapper check (episode 0) | `results_check/` on the runtime disk, discarded; result recorded in W1-b above |
| W1-a (6/10) | local clone on the author's PC and the project files (it predates Drive saving) |
| Live sweep logs | `sweep_logs/` on the runtime disk, copied to Drive `logs/` every minute |
| W3 Kaggle runs (5 runs) | Kaggle notebook output, version "week3 kaggle_t4 runs"; `summary.json` and `episodes.csv` copied to git in PR #45. Not on Drive. |
| W4 drift and PointMaze runs | Colab runtime disk only (Drive not mounted), downloaded as `week4_results.tgz` to the author's PC; `summary.json`, `episodes.csv` (or `drift_steps.csv` and `drift_summary.csv`) and `eval_config.yaml` copied to git in this PR. |
| W5 PointMaze runs (2 runs) | Colab runtime disk only (Drive not mounted, runtime deleted after the copy); `summary.json`, `episodes.csv` and `eval_config.yaml` read from the notebook output, checked by SHA-256 and copied to git in PR #59. Logs not kept. |
| W5 runs (6 runs) | Kaggle notebook `week5-delay-compensation` output (versions 1 and 2, `week5_results_seed1.zip` in version 2); `summary.json`, `episodes.csv`, `eval_config.yaml` copied to git in this PR. Not on Drive. |
| W5 seed-5 runs (14 runs) | Kaggle notebook `week5-seed5-delay-compensation` output (versions 1 to 3, `week5_results_seed5.zip` in each); `summary.json`, `episodes.csv`, `eval_config.yaml` copied to git in this PR. Not on Drive. |
| W5b runs (6 runs) | Drive `MyDrive/wm-delay-robustness/week5b_results/` (not re-listed in this section): run folders with `episodes/` videos, `logs/`, `surprise_thresholds.json`. `summary.json`, `episodes.csv`, `eval_config.yaml` and `surprise_checks.csv` copied to git in this PR. |

## 7. Planned work

### Week 3: reduced grid (approved 2026-12-15, code in PR #42)

Delay and noise are tested separately instead of crossed, with one seed (seed 1), 10 episodes and replanning every
2 actions, as in week 2:

| Model | Delay | Pixel noise σ (0..255) | Settings | Status |
|-------|-------|------------------------|----------|--------|
| DINO-WM | 0, 1, 2, 4 | 0 | 4 | done (W2) |
| JEPA-WM | 0, 1, 2, 4 | 0 | 4 | done (W3, PR #45) |
| DINO-WM | 0 | 25, 75 | 2 | done (W3, PR #45) |
| JEPA-WM | 0 | 25, 75 | 2 | done (W3, PR #45) |

- JEPA-WM = `jepa_wm_wall` ([`configs/wall_jepa_wm.yaml`](../configs/wall_jepa_wm.yaml)): same DINOv2 ViT-S/14 encoder, AdaLN predictor trained with 2-step rollouts, same planner config as DINO-WM.
- σ = 25 and 75 on the 0..255 scale (about 0.1 and 0.3 on 0..1, close to ImageNet-C Gaussian-noise severities 2 and 4-5).
- Notebook: [`notebooks/week3_reduced_grid.ipynb`](../notebooks/week3_reduced_grid.ipynb) (JEPA-WM smoke test, then the 8 runs in pairs on 2 GPUs, then table and figures). Results and analysis are in [W3](#w3-reduced-grid-jepa-wm-and-pixel-noise).

8 new settings x 10 episodes, about 30 GPU h (versus about 440 GPU h for the full grid of issue #15). Lost: the
combined delay + noise effect, delay 8, and seed-to-seed variance. Bootstrap intervals over episodes (issue #16)
remain possible.

### Week 4: DreamerV3 comparison

- [#39](https://github.com/redabens/wm-delay-robustness/issues/39) Train DreamerV3 on Wall on a free GPU (checkpoint, config, seed, training curve; 10 clean episodes in the same format).
- [#40](https://github.com/redabens/wm-delay-robustness/issues/40) Delay sweep k = 0, 1, 2, 4 with the same observation wrapper, same episodes and seeds.
- [#41](https://github.com/redabens/wm-delay-robustness/issues/41) Figure and table, success rate vs delay, DINO-WM vs DreamerV3.
- Fallback: if training does not fit a free GPU, the three issues move to Bonus and the missing comparison is stated as a limitation.
- Protocol (approved 2026-12-16): world model trained offline, without rewards, on DINO-WM's `wall_single` dataset (gated on Hugging Face: needs `HF_TOKEN`), then the same CEM planner as DINO-WM. 60,000 steps of batches of 64 sequences of 8 model steps; about 1.2 s per step on 4 CPU cores, GPU speed to be measured by the notebook's smoke test. Notebook: [`notebooks/week4_dreamerv3_wall.ipynb`](../notebooks/week4_dreamerv3_wall.ipynb) (training, then #39 and #40). Weights (`model.pt`, about 96 MB) are not versioned in git.
- First run (2026-12-16, Kaggle, 3.6 GPU hours): training complete, planning 0/10 everywhere. Diagnosed with [`notebooks/week4_dreamerv3_diagnose.ipynb`](../notebooks/week4_dreamerv3_diagnose.ipynb) on the same trained model (PR #49), then the test episodes were planned again with `proprio_l2`.
- Status: done (this PR). #39: training files and 10 clean episodes (1/10); #40: delay sweep (1, 0, 2, 0 out of 10); #41: DreamerV3 in `success_vs_delay.png`, `success_overview.png` and the table. Results in [W4](#w4-dreamerv3-baseline).

### Week 5: delay compensation (code in PR #48, results in this PR)

| Model | Delay | Compensation | Settings | Status |
|-------|-------|--------------|----------|--------|
| DINO-WM | 1, 2, 4 | spread | 3 | done (W5): 8, 7, 7/10 |
| JEPA-WM | 1, 2, 4 | spread | 3 | done (W5): 8, 9, 8/10 |
| DreamerV3 | 1, 2, 4 | spread | 3 | not run; at 1/10 without delay a gain would be hard to measure |
| DINO-WM, PointMaze (#25) | 2, 4 | spread | 2 | done (W5-PointMaze): 10, 9/10 |

- Same seed, episodes and replanning as the plain runs (W2, W3); each compensated run is paired with the plain run at the same delay. Delay 0 needs no run (identical by construction).
- Notebook: [`notebooks/week5_delay_compensation.ipynb`](../notebooks/week5_delay_compensation.ipynb), on Kaggle T4 x2 in pairs, delay 4 first: about 11 h for DINO-WM and JEPA-WM.
- Then, optionally: replan when the model's prediction and the new image disagree (week 5b below).

### Week 5: second seed (approved 2026-12-18, code in PR #56, results in this PR)

| Model | Delay | Compensation | Runs | Status |
|-------|-------|--------------|------|--------|
| DINO-WM, JEPA-WM | 0, 1, 2, 4 | none | 8 | done (W5-seed5): DINO-WM 10, 9, 7, 1/10, JEPA-WM 10, 10, 8, 1/10 |
| DINO-WM, JEPA-WM | 1, 2, 4 | spread | 6 | done (W5-seed5): DINO-WM 9, 10, 10/10, JEPA-WM 10, 10, 10/10 |

- Seed 5 (episode seeds 25 to 70), 10 episodes, replanning every 2 actions, T4 only. Each compensated run is paired with the seed-5 plain run at the same delay; `make_figures.py --seed 5` gives the seed-5 tables and figures, `--seed 1 5` the two seeds pooled (20 episodes per point, only settings finished with both seeds).
- Notebook: [`notebooks/week5_delay_compensation.ipynb`](../notebooks/week5_delay_compensation.ipynb) with `SEED = 5`. Order: delay 4 (DINO-WM plain, JEPA-WM plain, JEPA-WM compensated, DINO-WM compensated), the delay-0 references, then delays 2 and 1. Each GPU takes the next run when free; `MAX_HOURS` stops the runs in time for the table and zip, and the next version resumes them.
- Expected cost: about 3 h 45 per DINO-WM run and 2 h 10 per JEPA-WM run, about 40 GPU hours in all.

### Week 5b: replanning on surprise (approved 2026-12-16, code in PR #51, results in this PR)

| Model | Setting | Trigger | Episodes | Status |
|-------|---------|---------|----------|--------|
| DINO-WM, JEPA-WM | clean, validation seed 101 | `log` (calibration: records only) | 5 | done (W5b) |
| DINO-WM, JEPA-WM | delay 4 | on, 75th percentile of the calibration | 10 | done (W5b): 1/10, 2/10 |
| DINO-WM, JEPA-WM | pixel noise 75 | same | 10 | done (W5b): 7/10, 10/10 |
| DINO-WM, JEPA-WM | clean | same | 10 | optional |

- Paired with the plain `replan2` runs at the same setting (W2, W3); `plan_calls` per episode measures the cost (3 without surprise).
- Notebook: [`notebooks/week5b_replan_on_surprise.ipynb`](../notebooks/week5b_replan_on_surprise.ipynb), run on Colab Pro (one T4) instead of Kaggle: DINO-WM from 2026-12-16 23:10 to about 12:00 UTC the next day, JEPA-WM on 2026-12-17 from about 13:30 to 20:53 UTC.
- Expected limits: the check compares the latest observation, which is `K` steps old under delay `K` (at delay 4 it shows only 1 step of the plan's first action); pixel noise also raises the distance and may cause plans that are not needed; 5 calibration episodes give 15 distances per model, so the threshold is coarse.

### Bonus: Push-T (approved 2026-12-20, code in this PR)

- Step 1, feasibility (`bonus_pusht.ipynb`, `FEASIBILITY = True`, about 1 h of Kaggle): dataset download and size, 2 clean JEPA-WM episodes, 5 clean diffusion episodes. Go on only if both pipelines run and a world-model episode takes 20 min or less; otherwise the bonus is dropped and the issues are closed with that reason.
- Step 2, runs (one Kaggle T4 x2 session, 6 to 7 h expected): JEPA-WM at delays 0, 1, 2, 4 and delay 4 with compensation (10 episodes, about 11 GPU hours), diffusion policy at delays 0, 1, 2, 4 (50 episodes each).
- Extra: the same five world-model runs with DINO-WM (`MODELS = ["dino_wm"]`, `RUN_DIFFUSION = False`), planned on Colab (about 18 h on one T4). Done on 2026-12-27 on Kaggle T4 x2 instead, in 10 h 25.
- Step 3, analysis (no GPU): results in git, a two-panel figure of success against delay with bootstrap intervals, a results section in `experiments.md`, a paragraph in the README. The report is not changed. Done on 2026-12-23; JEPA-WM at delay 1 added on 2026-12-27 (its last episode ran in a second session).

## 8. Limitations to state in the report

- One seed and 10 episodes per setting, except the Wall delay runs of DINO-WM and JEPA-WM with and without compensation (week 5: two seeds, 1 and 5, 20 episodes per setting): a difference of one or two successes is within noise (the seeding change alone moved the baseline from 6/10 to 8/10).
- A few hard episodes dominate the mean distance: DINO-WM fails episodes 4 and 5 in most settings, JEPA-WM fails episode 3 in every setting.
- DINO-WM and JEPA-WM are compared run against run, not with a paired test between models.
- Two environments, both 2D point-mass tasks with a low-dimensional state (Wall, and PointMaze for DINO-WM only).
- Replanning every 2 actions, not every action: the agent sees only 3 observations per episode, so the delay effect is probably underestimated compared with closed-loop control.
- Inference only, with released weights; no retraining under delay.
- The reduced week-3 grid does not measure delay and noise together.
- On Wall the proprio (exact dot position) stays clean under pixel noise, so pixel noise may hurt less than with image-only planning.
- With 10 episodes the bootstrap intervals are wide and the percentile bootstrap is slightly optimistic for small samples.
- The delay compensation knows the delay and the executed actions exactly, and on Wall the dot's displacement is the sum of its actions; real systems have uncertain delays and less simple dynamics. On PointMaze the actions are forces on a point with velocity, so the `spread` filling of a partial action block is only an approximation.
- The delay compensation and the surprise check roll the *learned* model forward. Trained on `wall_single` (about 0.68 x action per step) and run in the simulator (2 x action), the models may catch up only part of the real displacement, and their 1-step predictions are off by the same mismatch; the surprise threshold is measured in the simulator, so it includes this error.
- DreamerV3 plans poorly on Wall (1/10 without delay), so its delay sweep says nothing about a reconstruction model's robustness to delay; it is a single training run with default settings, not a tuned baseline.
- The Wall dataset (`wall_single`) moves the dot by about 0.68 x the action per step, the simulator by 2 x the action. Every model trained on it plans in a simulator whose dynamics differ from its training data; the protocol is the same for all three models, and the mismatch is not corrected.
- The week-5b runs used Colab Pro T4s, the plain runs they are compared with Colab or Kaggle T4s (same GPU model).
- The surprise check cannot see a delay by construction (it compares the same past step), and its threshold, calibrated on clean images, is exceeded at every check under pixel noise 75: in this setting it adds plans but does not select them.
- DreamerV3 sees 64 x 64 images (its usual resolution) where DINO-WM and JEPA-WM see 224 x 224, is trained by us with one seed and the default dreamerv3-torch settings (no tuning), and plans with a cost adapted to an RSSM (chosen on validation episodes), not DINO-WM's exact objective.

## How to update this file

After each run or merged PR:

1. Add a line to the [timeline](#1-timeline) (date, PR or run ID, merge commit).
2. Add the run to [section 3](#3-experiments) with: code commit (`wm_delay_robustness_commit` in `summary.json`), command or notebook cell, seed, episodes, success, failed episodes, median and mean final distance, time per episode.
3. Add its Drive folder to [section 6](#6-google-drive-inventory), and say whether the git copy was compared with Drive.
4. Record any decision (with its reason) in [section 4](#4-decisions-and-their-reasons) and any bug in [section 5](#5-bugs-and-caveats-found-along-the-way).
5. Update "Last updated" at the top.
