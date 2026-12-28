# Experiments, week by week

This file holds the detailed description of every experiment of the project, in the order they were run: what each
option does, the exact settings, the commands, and the results with their caveats. The [README](../README.md) gives
the summary, the [report](../report/report.pdf) the write-up, and [`progress.md`](progress.md) the experiment log
(commits, seeds, dates, decisions, storage).

## Status by week

| Week | Goal | Status |
|------|------|--------|
| 1 | Pretrained DINO-WM on Wall, clean baseline (10 episodes) | done: 8/10 episodes succeed (seed 1, about 12 min per episode on a T4), see [`results/`](../results/dino_wm_wall_baseline_seed1_ep10/summary.json) |
| 2 | Observation delay / noise / frame-drop wrapper, delay sweep (0, 1, 2, 4 steps) with replanning | done: success falls from 8/10 (no delay) to 3/10 (delay 4), see [results](#week-2-results) |
| 3 | Reduced grid on Wall: JEPA-WM delay sweep, pixel-noise sweep for both models, bootstrap intervals, figures | done: delay 4 drops both models (DINO-WM 8 to 3/10, JEPA-WM 9 to 1/10), pixel noise up to σ 75 costs at most 2 episodes, see [results](#week-3-results) |
| 4 | DreamerV3 baseline on Wall: offline training, clean episodes, delay sweep | done, weak baseline: trained in 3.6 GPU hours but plans 1/10 when clean, so its delay sweep (1, 0, 2, 0 out of 10) cannot show a delay effect, see [week-4 results](#week-4-results) |
| 4 | Latent drift against delay on Wall ([#19](https://github.com/redabens/wm-delay-robustness/issues/19)) | done: the stale latent drifts away with the delay (0.09 of an unrelated state at 1 step, 0.26 at 8 for DINO-WM); rolling it forward removes 73 to 85% of that drift, see [latent drift](#week-4-latent-drift-against-delay) |
| 4 | Second environment: DINO-WM on PointMaze, clean baseline and delay sweep ([#20](https://github.com/redabens/wm-delay-robustness/issues/20), [#21](https://github.com/redabens/wm-delay-robustness/issues/21)) | done: same pattern as Wall, 10/10 without delay, 9/10 at 1 and 2 steps, 5/10 at 4 steps (baseline without replanning 9/10), see [PointMaze](#week-4-pointmaze-the-second-environment) |
| 5 | Correction: catch up on the delay in imagination (DINO-WM, JEPA-WM, DreamerV3) | done for DINO-WM and JEPA-WM: delay 4 rises from 3 to 7/10 (DINO-WM) and from 1 to 8/10 (JEPA-WM), delay 2 from 6 to 7 and 5 to 9/10, delay 1 unchanged; DreamerV3 not run, see [week-5 results](#week-5-results). On PointMaze (DINO-WM, [#25](https://github.com/redabens/wm-delay-robustness/issues/25)): delay 4 from 5 to 9/10, delay 2 from 9 to 10/10, see [PointMaze](#pointmaze-with-compensation); a second seed (seed 5) confirms it: delay 4 from 1 to 10/10 for both models, see [second seed](#week-5-results-second-seed) |
| 5b | Correction: replan when the prediction and the received image disagree (DINO-WM, JEPA-WM) | done, no measurable gain: under delay 4 the check rarely fires (1 and 2/10 vs 3 and 1/10 without it); under pixel noise 75 it fires at every check, which amounts to replanning every action (7 and 10/10 vs 6 and 8/10), see [week-5b results](#week-5b-results) |
| 6 | Deliverables: 4-page report, 1-minute video, final README | done: [report](../report/report.pdf) (numbers generated from `results/`, delay and compensation at two seeds), [video](../media/demo.mp4) (JEPA-WM, Wall episode 4 replayed without delay, with a 4-step delay and with the compensation; the three replays reproduce the seed-1 runs: final distance 0.03, 9.51 and 0.45, runs in `results/video_*`) |
| Bonus | Push-T: JEPA-WM and DINO-WM against the LeRobot diffusion policy under the same delays ([#31](https://github.com/redabens/wm-delay-robustness/issues/31), [#32](https://github.com/redabens/wm-delay-robustness/issues/32)) | done: a 4-step delay costs every method most of its successes (diffusion policy 32/50 to 11/50, JEPA-WM 7/10 to 2/10, DINO-WM 5/10 to 0/10), and the compensation brings JEPA-WM back to 6/10 and DINO-WM to 4/10, see [Bonus results](#bonus-results) |

No results are reported here until they have been produced by the scripts in this repository.

The full experiment log (exact commits, seeds, numbers, decisions, caveats and the inventory of the Google Drive
backups) is in [`progress.md`](progress.md).

## Delayed and noisy observations (week 2)

`src/wmdelay/perturb.py` puts an observation channel between the simulator and the planner. Only what the planner
sees changes: the goal image is clean, and success is decided on the true simulator state.

| Option | Effect |
|--------|--------|
| `--obs-delay K` | at simulator step `t` the planner gets the image and proprio of step `max(t - K, 0)` |
| `--obs-noise-std S` | Gaussian noise on the pixels (std `S` on the 0..255 scale, rounded and clipped) |
| `--obs-proprio-noise-std S` | Gaussian noise on the proprio vector (off by default) |
| `--obs-drop-prob P` | each new frame is lost with probability `P`; the planner sees the previous one again |
| `--replan-every N` | the agent executes `N` planned actions, then replans from a new observation |

**Replanning is needed to study delay.** The upstream Wall config plans once per episode: 6 planned actions x 5
simulator steps (frameskip) = the whole 30-step episode. The agent never looks at a second observation, so a delay
has no effect on it. The week-2 sweep therefore uses `--replan-every 2` (plans of 6, 4 and 2 actions at simulator
steps 0, 10 and 20) and compares delays of 0, 1, 2 and 4 simulator steps. On Wall the dot moves up to about 1 unit per
simulator step and an episode succeeds within 4.5 units of the goal, so these delays are of the same order as the
success radius.

Notes:
- The delay is in simulator steps, not planner steps (1 planned action = 5 simulator steps on Wall).
- The channel has its own random generator, seeded from the episode seed: noise and drops are reproducible,
  `--resume` stays exact, and the planner's random numbers are the same as without perturbation.
- On Wall, the proprio given to the model is the true simulator state. Pixel noise alone leaves it
  clean, which is why proprio noise is a separate option.
- The episode videos written by jepa-wms show what the planner saw (delayed, noisy frames).

Run [`notebooks/week2_delay_sweep.ipynb`](../notebooks/week2_delay_sweep.ipynb) (same setup as week 1). Each level
is its own run folder, for example `dino_wm_wall_replan2_delay4_seed1_ep10`. Measured cost on a T4: about 22.5 min
per episode with replanning every 2 actions, so about 3 h 45 per level of 10 episodes and about 15 h for the 4 delays. On Kaggle with 2 GPUs the notebook runs two levels at the same time.

### Week-2 results

DINO-WM on Wall, seed 1, the same 10 episodes for every row, CEM planner (horizon 6, 300 samples, 30 iterations).
The final distance is measured on the true simulator state; an episode succeeds below 4.5.

| Run | Replan every | Delay (sim. steps) | Success | Median final distance | Mean final distance |
|-----|--------------|--------------------|---------|-----------------------|---------------------|
| [week-1 baseline](../results/dino_wm_wall_baseline_seed1_ep10/summary.json) | 6 (open loop) | 0 | 8/10 | 1.28 | 8.84 |
| [replan2](../results/dino_wm_wall_replan2_seed1_ep10/summary.json) | 2 | 0 | 8/10 | 0.62 | 9.69 |
| [replan2_delay1](../results/dino_wm_wall_replan2_delay1_seed1_ep10/summary.json) | 2 | 1 | 8/10 | 2.33 | 11.33 |
| [replan2_delay2](../results/dino_wm_wall_replan2_delay2_seed1_ep10/summary.json) | 2 | 2 | 6/10 | 4.05 | 14.13 |
| [replan2_delay4](../results/dino_wm_wall_replan2_delay4_seed1_ep10/summary.json) | 2 | 4 | 3/10 | 5.13 | 12.41 |

Observations (one seed, 10 episodes: differences of one or two episodes are within noise):
- Without delay, replanning keeps 8/10 with the same two failures as week 1 (episodes 4 and 5), and halves the
  median final distance. A delay of 1 step still gives 8/10 with the same failures.
- The median final distance grows with the delay: 0.62, 2.33, 4.05, 5.13. With a delay of 4 steps the median
  episode ends just outside the success radius, and three failures end between 5.0 and 5.2.
- Episodes 4 and 5 fail in every setting, far from the goal (about 40 to 50): delay does not explain them.
- The mean final distance is dominated by these two episodes; the median is the better summary here.

The delay-0 run used the week-2 wrapper code before the final-distance fix (commit `7a5c03e`): with clean
observations the recorded distance is already the true one, and its CSV has no `observed_end_distance` column.
The other runs record both the true final distance and the one seen through the delayed channel
(`observed_end_distance`).

## Week 3: reduced grid

The planned week-3 grid crossed everything: 2 models x 5 delays x 4 noise levels x 3 seeds = 120 runs of 10
episodes, about 440 GPU hours at 22 min per episode. That does not fit in a week on free GPUs, so delay and noise
are tested **separately**, with **one seed** (seed 1, the same 10 episodes everywhere) and replanning every 2
actions as in week 2:

| Runs | Model | Delay (sim. steps) | Pixel noise σ (0..255) |
|------|-------|--------------------|------------------------|
| done in week 2 | DINO-WM | 0, 1, 2, 4 | 0 |
| 4 | JEPA-WM | 0, 1, 2, 4 | 0 |
| 2 | DINO-WM | 0 | 25, 75 |
| 2 | JEPA-WM | 0 | 25, 75 |

8 new runs, about 30 GPU hours (15 h on Kaggle's 2 x T4). The reference of each model is its delay-0, no-noise run.
What this gives up: the combined effect of delay and noise, and the variance across seeds; the intervals below
only cover the variation across episodes.

- **JEPA-WM** (`configs/wall_jepa_wm.yaml`) is the `jepa_wm_wall` checkpoint released with JEPA-WMs: the same
  DINOv2 ViT-S/14 encoder as DINO-WM, an AdaLN predictor trained with 2-step rollouts, and the same planner config
  (CEM, horizon 6, 300 samples, 30 iterations, L2 objective with proprio weight 0.1).
- **Noise levels**: σ = 25 and σ = 75 on the 0..255 scale, about 0.1 and 0.3 on a 0..1 scale (close to ImageNet-C
  Gaussian-noise severities 2 and 4-5), added to the 224 x 224 image the planner sees.
- **Limitation**: on Wall the planner also gets the proprio, which is the exact dot position, and it stays clean
  under pixel noise. Pixel noise alone may therefore hurt less than it would with image-only planning.

Run [`notebooks/week3_reduced_grid.ipynb`](../notebooks/week3_reduced_grid.ipynb) (same setup as week 1). It runs a
smoke test first, then its runs (two at a time on 2 GPUs), and ends with the table, the figures and a zip of the CSV
and JSON files. The runs can be shared between two machines with `RUN_SET`:

| `RUN_SET` | Runs | Where |
|-----------|------|-------|
| `"colab_t4"` (default on Colab) | JEPA-WM delay 0 (its reference), delay 4, σ = 75 | Colab Pro, T4, one after the other |
| `"kaggle_t4"` (default on Kaggle) | DINO-WM σ = 75, σ = 25; JEPA-WM delay 1, 2, σ = 25 | Kaggle, 2 x T4, in pairs |
| `"dino_noise"` / `"jepa"` | DINO-WM's 2 runs / JEPA-WM's 6 runs | if Colab uses a faster GPU: each model on one GPU type |
| `"all"` | the 8 runs | one machine |

The default runs everything on T4, like DINO-WM's week-2 reference, so every run is comparable with every other and
the 8 runs are balanced over the 3 GPUs (about 11 h on each side at T4 speed).

The rule is that **a run and its reference use the same GPU type**: CEM planning is sensitive to small numerical
differences between GPUs, so a difference measured across GPU types would mix the GPU with the delay or noise.
`summary.json` records the GPU, and `scripts/make_figures.py` prints a warning (and sets
`gpu_differs_from_reference` in the CSV) when a run and its reference differ. On a large GPU the notebook scores more
CEM candidates per pass (`--cem-chunk-size`: 150 from 20 GB, all 300 from 39 GB), which gives the same costs faster.

### Confidence intervals

`src/wmdelay/bootstrap.py` computes **percentile bootstrap** intervals over episodes: 10,000 resamples of the 10
episodes with replacement, 95% level, generator seed 0 (so the numbers are reproducible). Two kinds of interval:

- for one run: the success rate and the median final distance;
- for a difference with the model's clean run: a **paired** bootstrap, where both runs are resampled with the same
  episode indices. All runs use the same 10 episodes, so this removes the part of the variation that comes from
  which episodes were drawn (an episode that fails in both runs counts once).

With 10 episodes the intervals are wide (one episode is 10 points of success rate), and the percentile bootstrap
is slightly optimistic for small samples: read them as a guide, not as a significance test.

### Regenerating the table and figures

```bash
pip install -e ".[analysis]"
python scripts/make_figures.py   # reads results/, writes results/week3_summary.csv and figures/*.png
```

The script keeps every finished run with replanning every 2 actions and seed 1 (`--replan-every`, `--seed` to
change), and prints the Markdown table below. It writes three figures: `success_overview.png` (success rate
against delay and against noise, side by side, for the report), and `success_vs_delay.png` and
`success_vs_noise.png` (success rate and median final distance for each sweep). The noise figures are written once
a noise run exists. With another seed (`--seed 5`) every file name ends in `_seed5`; with several (`--seed 1 5`)
the seeds are pooled, 20 episodes per point, only for the settings run with every seed, and the names end in
`_seed1_5`. The seed-1 files are never overwritten.

### Week-3 results

![Success rate vs. observation delay and pixel noise, DINO-WM, JEPA-WM and DreamerV3](../figures/success_overview.png)

The DreamerV3 line (delay panel only) is discussed in the [week-4 results](#week-4-results); its rows are not
repeated in this table.

| Model | Delay | Pixel noise σ | Success [95% CI] | Δ success vs. clean [95% CI] | Median final distance [95% CI] |
|-------|-------|---------------|------------------|------------------------------|--------------------------------|
| DINO-WM | 0 | 0 | 8/10 [0.5, 1.0] | reference | 0.62 [0.29, 22.66] |
| DINO-WM | 1 | 0 | 8/10 [0.5, 1.0] | +0.0 [+0.0, +0.0] | 2.33 [1.44, 25.19] |
| DINO-WM | 2 | 0 | 6/10 [0.3, 0.9] | -0.2 [-0.5, +0.0] | 4.05 [2.06, 27.11] |
| DINO-WM | 4 | 0 | 3/10 [0.0, 0.6] | -0.5 [-0.9, -0.1] | 5.13 [3.82, 20.32] |
| JEPA-WM | 0 | 0 | 9/10 [0.7, 1.0] | reference | 0.37 [0.20, 0.72] |
| JEPA-WM | 0 | 25 | 9/10 [0.7, 1.0] | +0.0 [+0.0, +0.0] | 1.22 [0.81, 1.89] |
| JEPA-WM | 0 | 75 | 8/10 [0.5, 1.0] | -0.1 [-0.3, +0.0] | 2.28 [1.61, 14.74] |
| JEPA-WM | 1 | 0 | 9/10 [0.7, 1.0] | +0.0 [+0.0, +0.0] | 2.07 [1.58, 3.63] |
| JEPA-WM | 2 | 0 | 5/10 [0.2, 0.8] | -0.4 [-0.7, -0.1] | 4.68 [2.51, 6.04] |
| JEPA-WM | 4 | 0 | 1/10 [0.0, 0.3] | -0.8 [-1.0, -0.5] | 5.89 [4.91, 8.43] |

Observations (one seed, 10 episodes):
- **Delay hurts more than pixel noise.** The paired interval separates delay 4 from the clean run for both models
  (DINO-WM -0.5 [-0.9, -0.1], JEPA-WM -0.8 [-1.0, -0.5]), and delay 2 for JEPA-WM (-0.4 [-0.7, -0.1]). Delay 1
  succeeds on exactly the same episodes as no delay for both models, so its paired interval is zero.
- **Pixel noise** up to σ = 75 costs at most 2 episodes, inside the intervals, but the median final distance grows
  steadily (DINO-WM 0.62, 1.63, 2.91; JEPA-WM 0.37, 1.22, 2.28): the agent still reaches the goal, less precisely.
  The clean proprio (see the limitation above) may explain part of this.
- **JEPA-WM** is better than DINO-WM when clean (9/10, median 0.37) but falls further under delay (1/10 at delay 4,
  with 8 of 9 failures ending 4.9 to 9.5 units from the goal, just outside the 4.5 radius). With one seed and no
  paired test between the two models, this crossing is a hint, not a result.
- The DINO-WM median-distance intervals reach 20 to 27 because two episodes (4 and 5) fail far from the goal in most
  settings; JEPA-WM's hard episode is episode 3. The distance figures use a log scale for that reason.

## Week 4: DreamerV3 baseline

DreamerV3 is the reconstruction-based comparison: its world model (an RSSM with 32 x 32 discrete latents) is trained
to reconstruct pixels, whereas DINO-WM and JEPA-WM predict in the feature space of a frozen DINOv2 encoder. It
follows the protocol of DINO-WM's own DreamerV3 baseline, so that **only the world model differs**:

- **Training** (`scripts/train_dreamer_wall.py`, `configs/wall_dreamerv3_train.yaml`): offline, without rewards, on
  DINO-WM's Wall dataset (`wall_single`: 1,920 random trajectories of 50 steps, from the gated Hugging Face dataset
  [facebook/jepa-wms](https://huggingface.co/datasets/facebook/jepa-wms)). Networks and losses are those of
  [dreamerv3-torch](https://github.com/NM512/dreamerv3-torch) (pinned commit, default model size, 24M parameters)
  without the reward and continue heads and without the actor-critic. Inputs: 64 x 64 image and the dot position.
  One model step is 5 simulator steps, as for DINO-WM, so an action is 5 simulator actions (10 numbers). The
  dataset frames go through the same 224 x 224 resize as the simulator frames the planners see, and the training log
  checks that a dataset frame and the simulator drawn at the same position are identical.
- **Planning** (`configs/wall_dreamerv3.yaml`, `src/wmdelay/dreamer_wm.py`): the trained model is wrapped in the
  interface jepa-wms' planner expects (`encode`, `unroll`), so `scripts/run_baseline.py` runs it with the same CEM
  planner, episodes, seeds, replanning and observation channel as DINO-WM. The cost differs, since an RSSM state
  is not a frozen-encoder feature: by default (`goal_posterior`) it is the squared distance between the latent
  distribution the model predicts after the last planned action and the one it would infer from the goal frame at
  the same recurrent state. `feat_l2` (distance to the goal's feature, like DINO-WM) is the alternative; the
  notebook picks one of the two on 10 validation episodes (seed 101) before any test episode is run.
- **Outputs** of a training run: `model.pt` (what planning needs), `checkpoint.pt` (to continue training),
  `train_log.csv`, `val_log.csv` (with the imagination error of the dot position 1 to 7 steps ahead),
  `training_curve.png`, `train_summary.json` (steps, GPU hours per session, GPU type, commits, render check).

Run [`notebooks/week4_dreamerv3_wall.ipynb`](../notebooks/week4_dreamerv3_wall.ipynb) on Kaggle (one T4, Internet on,
a Hugging Face read token in *Secrets* as `HF_TOKEN`) with *Save & Run All*. It trains (stopping at `MAX_HOURS`,
9 h by default, and continuing from a checkpoint when run again), then runs the 10 clean test episodes (#39) and the
delay sweep 0, 1, 2, 4 with replanning every 2 actions (#40). The first run planned 0/10 everywhere;
[`notebooks/week4_dreamerv3_diagnose.ipynb`](../notebooks/week4_dreamerv3_diagnose.ipynb) and
`scripts/diagnose_dreamer_wall.py` check, on that trained model, whether the cause is the frames, the model's use of
the actions or the planning cost, and plan the test episodes again with the cost the diagnosis supports
(`proprio_l2`). From a shell:

```bash
WITH_DREAMERV3=1 bash wm-delay-robustness/scripts/setup_env.sh && source jepa_env.sh
$PY jepa-wms/src/scripts/download_data.py --dataset wall          # needs HF_TOKEN with access to the dataset
$PY wm-delay-robustness/scripts/train_dreamer_wall.py --data-dir $JEPAWM_DSET/wall_single \
    --out wm-delay-robustness/results/dreamerv3_wall_train_seed1
$PY wm-delay-robustness/scripts/run_baseline.py --config wm-delay-robustness/configs/wall_dreamerv3.yaml \
    --checkpoint wm-delay-robustness/results/dreamerv3_wall_train_seed1/model.pt --resume --replan-every 2 --obs-delay 4
```

### Week-4 results

**Training** ([`results/dreamerv3_wall_train_seed1/`](../results/dreamerv3_wall_train_seed1/train_summary.json)): one
Kaggle T4, 60,000 steps in 3.56 GPU hours (0.21 s per step), 24.0M parameters, seed 1. Final validation loss 4.15;
the dot position imagined 1 and 6 steps ahead is off by 4.8 and 6.1 units (39.9 before training). Weights
(`model.pt`, SHA-256 `c624e9fb...`) stay on Kaggle, not in git.

![DreamerV3 training and validation loss, and the imagined position error 6 steps ahead](../results/dreamerv3_wall_train_seed1/training_curve.png)

**Planning** with the `proprio_l2` cost (distance between the dot position decoded from the imagined state and the
one decoded from the goal), seed 1, the same 10 test episodes, planner and observation channel as DINO-WM:

| Model | Delay | Success [95% CI] | Δ success vs. delay 0 [95% CI] | Median final distance [95% CI] |
|-------|-------|------------------|--------------------------------|--------------------------------|
| DreamerV3 | 0 | 1/10 [0.0, 0.3] | reference | 8.53 [5.00, 20.90] |
| DreamerV3 | 1 | 0/10 [0.0, 0.0] | -0.1 [-0.3, +0.0] | 11.20 [8.35, 17.81] |
| DreamerV3 | 2 | 2/10 [0.0, 0.5] | +0.1 [-0.2, +0.4] | 11.50 [7.57, 17.88] |
| DreamerV3 | 4 | 0/10 [0.0, 0.0] | -0.1 [-0.3, +0.0] | 7.39 [5.52, 18.21] |

Without replanning (one plan per episode, like the week-1 baseline) DreamerV3 also reaches 1/10 (median 15.58), and
1/10 on the 10 validation episodes (seed 101, median 10.35). The delay curve is in the
[overview figure](../figures/success_overview.png) and in
[`figures/success_vs_delay.png`](../figures/success_vs_delay.png).

Observations (one seed, 10 episodes):
- **DreamerV3, trained this way, is a weak planner on Wall**: 1/10 without delay against 8/10 for DINO-WM and 9/10
  for JEPA-WM, and its median final distance (8.5) is about twice the 4.5 success radius. With so few successes the
  delay sweep cannot show a delay effect: no paired interval separates a delay from delay 0. This is far from the
  1.00 that DINO-WM's paper reports for its own DreamerV3 baseline on Wall; we did not tune training or planning.
- **What the diagnosis rules out** ([`results/dreamerv3_wall_diagnosis_seed1/diagnosis.json`](../results/dreamerv3_wall_diagnosis_seed1/diagnosis.json)):
  the frames are right (a dataset frame and the simulator drawn at the same state differ by 2e-6 on average), the
  planner feeds the model what it was trained on, and the model uses the actions (dot position error after 7
  imagined steps: 6.3 with the true actions, 14.6 with zero actions, 18.4 with shuffled ones).
- **What it found**: the first two costs barely rank plans by their real final distance (mean Spearman correlation
  0.24 for `goal_posterior`, 0.34 for `feat_l2`, over 32 windows of 300 candidates), which explains the 0/10 of the
  first run. `proprio_l2` ranks them much better (0.72) and is used above. The remaining limit is precision: from a
  single frame the model places the dot 2.2 (simulator frame) to 4.6 units (dataset frame) from its true position,
  and 4.5 to 6.3 units after 1 to 7 imagined steps, about the size of the 4.5 success radius.
- **Limitation, the dataset's step**: in DINO-WM's `wall_single` data the dot moves by about 0.68 x the stored
  action per step, whereas the simulator moves it by 2 x the action (least squares over 192 validation
  trajectories; replaying the dataset's actions in the simulator drifts 1.0 unit after 1 step and 10.4 after 30).
  jepa-wms points its Wall training at this same `wall_single` folder, so a model trained on it learns the dataset's
  dynamics and then plans in the simulator's. DINO-WM and JEPA-WM still reach 8/10 and 9/10 under the same
  protocol, so the mismatch does not explain DreamerV3's 1/10 on its own. It is upstream and not corrected here (no
  retraining, no rescaling of the actions); the report states it as a limitation.

## Week 4: latent drift against delay

Why does success fall with the delay? `scripts/measure_drift.py` measures how far the state the planner starts from
is from the true present state, in each model's own latent space (`src/wmdelay/drift.py`). On the 10 Wall evaluation
episodes (seed 1, the same start states as the planning runs) the simulator is driven by random actions, drawn like
the CEM planner's first samples (standard normal in the normalised action space). For every step `t` and delay `k`
(0, 1, 2, 4, 8 simulator steps) it compares the true latent `encode(o_t)` with:

- the **stale** latent `encode(o_{t-k})`: what the planner starts from without correction (weeks 2 and 3);
- the **predicted** latent: `encode(o_{t-k})` rolled forward over the `k` executed actions, as the week-5
  compensation does. Its distance to the truth is the world model's own prediction error.

**Metric.** The planner's L2 cost (`ReprTargetDistMPCObjective` in jepa-wms): mean squared difference of the visual
patch features plus 0.1 x that of the proprio features. To put the three models on one axis, each distance is
divided by the model's scale, the median distance between the latents of two random states from different episodes
(1 = as far from the truth as an unrelated state). Steps of one episode are not independent, so the bootstrap
resamples episodes (each episode's mean distance). DreamerV3 latents are a single feature vector: its distance is
the mean squared difference of that vector.

```bash
python scripts/measure_drift.py --config configs/wall_dino_wm_baseline.yaml   # GPU, about 5 minutes
python scripts/measure_drift.py --config configs/wall_jepa_wm.yaml
python scripts/plot_drift.py      # CPU: figures/latent_drift_vs_delay.png and the Markdown table
```

Kaggle or Colab entry point: [`notebooks/week4_latent_drift.ipynb`](../notebooks/week4_latent_drift.ipynb).

**Results** (Colab Pro, one T4, DINO-WM and JEPA-WM; distance divided by the model's scale, mean over the 10
episodes, 95% bootstrap interval over episodes; `results/*_drift_seed1_ep10/`):

| Model | Delay | Stale latent [95% CI] | Rolled forward [95% CI] | Reduction |
|-------|-------|-----------------------|-------------------------|-----------|
| DINO-WM | 1 | 0.089 [0.082, 0.096] | 0.024 [0.019, 0.029] | 73% |
| DINO-WM | 2 | 0.136 [0.126, 0.146] | 0.026 [0.021, 0.032] | 81% |
| DINO-WM | 4 | 0.201 [0.182, 0.222] | 0.032 [0.025, 0.038] | 84% |
| DINO-WM | 8 | 0.257 [0.214, 0.304] | 0.046 [0.032, 0.062] | 82% |
| JEPA-WM | 1 | 0.090 [0.077, 0.103] | 0.020 [0.016, 0.025] | 78% |
| JEPA-WM | 2 | 0.134 [0.116, 0.151] | 0.023 [0.018, 0.030] | 83% |
| JEPA-WM | 4 | 0.191 [0.166, 0.214] | 0.032 [0.024, 0.039] | 83% |
| JEPA-WM | 8 | 0.249 [0.196, 0.299] | 0.037 [0.026, 0.049] | 85% |

At delay 0 both distances are exactly 0 (sanity check). The stale latent moves away from the present roughly like
the square root of the delay, and the two models drift almost identically. Rolled forward over the executed
actions, the latent stays within 0.02 to 0.05 of the truth, so the world model's own prediction error is 4 to 7
times smaller than the drift it corrects. This is the mechanism behind the week-5 result: compensation works
because the model predicts a few steps ahead much better than a stale observation describes the present. The
actions are random here, not the planner's, and the distances are in latent space, not in the simulator.

![Latent drift against delay](../figures/latent_drift_vs_delay.png)

## Week 4: PointMaze, the second environment

Does the delay result hold outside Wall? Pretrained DINO-WM plans on PointMaze (D4RL `maze2d-umaze`, a point mass
in a U-shaped MuJoCo maze) with the same CEM planner, seed and number of episodes
([`configs/pointmaze_dino_wm_baseline.yaml`](../configs/pointmaze_dino_wm_baseline.yaml)): a clean baseline without
replanning (issue #20), then delays 0, 1, 2, 4 with replanning every 2 actions (issue #21). An episode succeeds
when the point ends within 0.5 of the goal (jepa-wms `eval_state`; the maze is about 3 x 3 units).

**Install.** PointMaze needs MuJoCo 2.1 through mujoco-py and D4RL, which the Wall setup leaves out.
`WITH_POINTMAZE=1 bash scripts/setup_env.sh` adds them: the OpenGL headers (apt), the MuJoCo 2.1.0 binaries,
mujoco-py compiled once for CPU rendering with OSMesa (`MUJOCO_PY_FORCE_CPU=1`), and D4RL from a pinned commit
without its dependencies. mujoco-py fails to import with NumPy 2, so this environment is resolved with
[`envs/constraints-pointmaze.txt`](../envs/constraints-pointmaze.txt) (NumPy < 2, opencv-python < 4.12). The install
was checked on Linux without a GPU and then on Colab (one T4), where the runs below were made.

```bash
WITH_POINTMAZE=1 bash scripts/setup_env.sh && source ../jepa_env.sh
python scripts/run_baseline.py --config configs/pointmaze_dino_wm_baseline.yaml --resume            # issue #20
python scripts/run_baseline.py --config configs/pointmaze_dino_wm_baseline.yaml --replan-every 2 --obs-delay 4 --resume
python scripts/make_figures.py --env pointmaze   # results/pointmaze_summary.csv, figures/pointmaze_success_vs_delay.png
```

Colab or Kaggle entry point: [`notebooks/week4_pointmaze.ipynb`](../notebooks/week4_pointmaze.ipynb) (results on
Google Drive on Colab, `--resume` after a disconnection). `make_figures.py` keeps Wall runs by default, so the
week-3 table and figures are unchanged when PointMaze runs sit in the same `results/` folder.

**Results** (Colab Pro, one T4, seed 1, 10 episodes; `results/pointmaze_summary.csv`, paired bootstrap against
delay 0):

| Run | Success [95% CI] | Δ success vs. delay 0 [95% CI] | Time per episode |
|-----|------------------|--------------------------------|------------------|
| Baseline, no replanning (#20) | 9/10 | - | 500 s |
| Delay 0, replanning every 2 actions | 10/10 [1.0, 1.0] | reference | 949 s |
| Delay 1 | 9/10 [0.7, 1.0] | -0.1 [-0.3, +0.0] | 949 s |
| Delay 2 | 9/10 [0.7, 1.0] | -0.1 [-0.3, +0.0] | 949 s |
| Delay 4 | 5/10 [0.2, 0.8] | -0.5 [-0.8, -0.2] | 948 s |

The Wall result holds on a second environment: a 1- or 2-step delay costs at most one episode, and a 4-step delay
halves the success rate, the only drop whose interval excludes 0 (Wall: DINO-WM 8/10 to 3/10, JEPA-WM 9/10 to 1/10).
PointMaze's final distance is over the whole state, position and velocity (jepa-wms `state_dist`), while success
uses the position only, so an episode can succeed with a distance above 0.5; the figure therefore draws no success
radius on PointMaze, and the success rate is the measure to report.

![Success against delay on PointMaze](../figures/pointmaze_success_vs_delay.png)

## Week 5: catching up on the delay in imagination

With a delay of `K` simulator steps, the planner sees the world as it was `K` steps ago, but it knows the actions it
has sent since. With `--delay-compensation`, before each plan the agent encodes the delayed observation as usual,
rolls its world model forward over those actions (`unroll`, the same function the planner uses), and the CEM planner
starts from this predicted present state instead of the stale one (`src/wmdelay/compensation.py`). Nothing is
retrained, and the planner, its objective and its settings are unchanged. It works for every model with the
jepa-wms interface: DINO-WM, JEPA-WM and the DreamerV3 adapter.

- The actions are known exactly: the observation channel records which simulator step the delivered observation
  comes from, and the environment wrapper records the actions executed. This also covers dropped frames, whose frozen
  observation is older than the delay.
- One world-model step is 5 simulator steps, so its action is a block of 5 simulator actions. Delays 1, 2 and 4 are
  shorter than a block, so the last block is completed. `spread` (default) gives each of the 5 sub-steps the mean
  displacement of the executed actions; `zero` appends zero actions. On Wall the dot moves by the sum of its actions
  (unless it hits the wall), so both end at the true position, but zero actions never occur in the training data
  (each training step moves the dot by 0.2 to 1.8), so `spread` stays closer to what the models have seen.
- At delay 0 there is nothing to catch up on and the run is identical to the plain one.
- Each run records `delay_compensation` and `compensated_steps` (simulator steps imagined in the episode; with
  delay `K` and replanning every 2 actions, `2K`) in `episodes.csv` and `summary.json`; the run name ends in `_comp`
  (`_compzero` for `zero`). `--resume` refuses to mix runs with and without compensation.

Run [`notebooks/week5_delay_compensation.ipynb`](../notebooks/week5_delay_compensation.ipynb) on Kaggle (*GPU T4 x2*):
DINO-WM and JEPA-WM at delays 4, 2 and 1 with compensation, one run per GPU (about 11 h for the 6 runs), plus
DreamerV3 if its checkpoint is given. `scripts/make_figures.py` then pairs each compensated run with the plain run at
the same delay (`results/week5_compensation.csv`, paired bootstrap of the gain) and draws
`figures/compensation_vs_delay.png`.

```bash
$PY wm-delay-robustness/scripts/run_baseline.py --config wm-delay-robustness/configs/wall_jepa_wm.yaml \
    --seed 1 --episodes 10 --resume --replan-every 2 --obs-delay 4 --delay-compensation spread
```

### Week-5 results

Kaggle T4 x2, seed 1, the same 10 episodes and replanning every 2 actions as the plain runs, `spread` compensation
(run folders `results/*_replan2_delay{1,2,4}_comp_seed1_ep10/`). Each row pairs the compensated run with the plain
run at the same delay (weeks 2 and 3); the gain and its 95% interval come from the paired bootstrap over episodes
([`results/week5_compensation.csv`](../results/week5_compensation.csv), written by `scripts/make_figures.py`).

| Model | Delay | Plain | Compensated | Gain [95% CI] | Median final distance, plain → compensated | Failed episodes (compensated) |
|-------|-------|-------|-------------|---------------|--------------------------------------------|-------------------------------|
| DINO-WM | 1 | 8/10 | 8/10 | +0.0 [+0.0, +0.0] | 2.33 → 0.33 | 4, 5 |
| DINO-WM | 2 | 6/10 | 7/10 | +0.1 [+0.0, +0.3] | 4.05 → 0.50 | 0, 4, 5 |
| DINO-WM | 4 | 3/10 | **7/10** | +0.4 [+0.0, +0.8] | 5.13 → 0.66 | 0, 4, 5 |
| JEPA-WM | 1 | 9/10 | 8/10 | -0.1 [-0.3, +0.0] | 2.07 → 0.24 | 3, 5 |
| JEPA-WM | 2 | 5/10 | **9/10** | +0.4 [+0.1, +0.7] | 4.68 → 0.42 | 3 |
| JEPA-WM | 4 | 1/10 | **8/10** | +0.7 [+0.4, +1.0] | 5.89 → 0.49 | 3, 5 |

Without delay: DINO-WM 8/10 (median 0.62, fails episodes 4 and 5), JEPA-WM 9/10 (median 0.37, fails episode 3).

![Success rate against delay, with and without compensation](../figures/compensation_vs_delay.png)

- Catching up on the delay in imagination brings delays 2 and 4 back close to the no-delay level, for both models.
  The paired interval excludes zero for JEPA-WM at delays 2 and 4; for DINO-WM at delay 4 it touches zero
  (5 episodes gained, episode 5 lost).
- The median final distance falls to 0.24-0.66 at every delay, close to the no-delay 0.37-0.62: without
  compensation the agent ends 2 to 6 units from the goal (median), with it on the goal.
- The remaining failures are mostly the hard episodes that also fail without delay (DINO-WM 4 and 5, JEPA-WM 3).
- At delay 1 there was nothing to recover (8/10 and 9/10 already); one JEPA-WM episode (5) is lost, within noise.
- The compensation adds no plans (3 per episode), only a few imagined model steps before each: about 1,200 s per
  episode for DINO-WM and 790 s for JEPA-WM on a T4.
- Caveats: one seed and 10 episodes; the delay and the executed actions are known exactly; the models were trained on
  data whose step differs from the simulator's (see [`docs/progress.md`](progress.md#8-limitations-to-state-in-the-report)).
  DreamerV3 was not run with compensation: at 1/10 without delay, a gain could not be measured.

### Week-5 results, second seed

Kaggle T4 x2, seed 5 (episode seeds 25 to 70, none shared with seed 1), 10 episodes, replanning every 2 actions,
`spread` compensation. The plain runs were rerun with seed 5, so each compensated run is paired with a plain run on
the same episodes (run folders `results/*_seed5_ep10/`, three Kaggle versions joined with `--resume`). Tables:
[`results/week5_compensation_seed5.csv`](../results/week5_compensation_seed5.csv) (seed 5) and
[`results/week5_compensation_seed1_5.csv`](../results/week5_compensation_seed1_5.csv) (seeds 1 and 5 pooled, 20 episodes
per point), from `scripts/make_figures.py --seed 5` and `--seed 1 5`.

| Model | Delay | Seed 5: plain → compensated | Gain [95% CI] | Seeds 1 + 5: plain → compensated | Gain [95% CI] |
|-------|-------|-----------------------------|---------------|----------------------------------|---------------|
| DINO-WM | 1 | 9 → 9/10 | +0.0 [+0.0, +0.0] | 17 → 17/20 | +0.00 [+0.00, +0.00] |
| DINO-WM | 2 | 7 → 10/10 | +0.3 [+0.0, +0.6] | 13 → 17/20 | +0.20 [+0.05, +0.40] |
| DINO-WM | 4 | 1 → **10/10** | +0.9 [+0.7, +1.0] | 4 → **17/20** | +0.65 [+0.40, +0.90] |
| JEPA-WM | 1 | 10 → 10/10 | +0.0 [+0.0, +0.0] | 19 → 18/20 | -0.05 [-0.15, +0.00] |
| JEPA-WM | 2 | 8 → 10/10 | +0.2 [+0.0, +0.5] | 13 → 19/20 | +0.30 [+0.10, +0.50] |
| JEPA-WM | 4 | 1 → **10/10** | +0.9 [+0.7, +1.0] | 2 → **18/20** | +0.80 [+0.60, +0.95] |

Without delay: seed 5 DINO-WM 10/10, JEPA-WM 10/10; seeds 1 + 5 pooled 18/20 and 19/20.

![Success rate against delay, with and without compensation, seeds 1 and 5 pooled](../figures/compensation_vs_delay_seed1_5.png)

- The second seed confirms week 5: at delay 4 both models fall to 1/10 without compensation and reach 10/10 with it.
  Pooled over 20 episodes, the gain at delay 4 is +0.65 for DINO-WM and +0.8 for JEPA-WM, and the intervals exclude
  zero for both models at delays 2 and 4 (with seed 1 alone, DINO-WM at delay 4 touched zero).
- Seed 5's episodes are easier than seed 1's without delay (10/10 for both models, against 8 and 9/10), but not under
  delay 4 (1/10 for both): the effect of the delay does not come from the episode draw.
- Delay 1 still has nothing to recover (DINO-WM 17 → 17/20, JEPA-WM 19 → 18/20).
- Caveats: two seeds and 20 episodes; the pooled bootstrap resamples the 20 episodes without stratifying by seed;
  DINO-WM runs averaged 1,210 to 1,520 s per episode on Kaggle T4 (1,180 to 1,350 s for seed 1), same GPU type.

### PointMaze with compensation

DINO-WM on PointMaze (the second environment of week 4), Colab Pro T4, seed 1, the same 10 episodes and replanning
every 2 actions as the plain PointMaze runs, `spread` compensation, delays 2 and 4 (run folders
`results/dino_wm_pointmaze_replan2_delay{2,4}_comp_seed1_ep10/`). Same pairing and bootstrap as on Wall
([`results/pointmaze_compensation.csv`](../results/pointmaze_compensation.csv), written by
`scripts/make_figures.py --env pointmaze`). To run them: [`notebooks/week4_pointmaze.ipynb`](../notebooks/week4_pointmaze.ipynb)
with `DELAYS = [4, 2]`, `RUN_BASELINE = False` and `COMPENSATION = "spread"` (about 6 h on one T4).

| Delay | Plain | Compensated | Gain [95% CI] | Median final state distance, plain → compensated | Failed episodes (compensated) |
|-------|-------|-------------|---------------|--------------------------------------------------|-------------------------------|
| 2 | 9/10 | 10/10 | +0.1 [+0.0, +0.3] | 2.30 → 1.50 | - |
| 4 | 5/10 | **9/10** | +0.4 [+0.1, +0.7] | 2.69 → 2.56 | 5 |

Without delay: 10/10 (median 1.47).

![PointMaze success rate against delay, with and without compensation](../figures/pointmaze_compensation_vs_delay.png)

- The same correction, unchanged, restores delay 4 on a second environment: 9/10 against 5/10 without it, with a
  paired interval that excludes zero. Delay 2 goes back to the no-delay 10/10.
- The final state distance includes the velocity, so it stays above the 0.5 success radius even when every episode
  succeeds (as in the [week-4 PointMaze runs](#week-4-pointmaze-the-second-environment)); success is the measure here.
- On PointMaze the actions are forces on a point with velocity, so filling a partial action block with the mean
  action (`spread`) is an approximation, not the exact displacement it is on Wall.
- Cost: about 1,050 s per episode on a T4, against 949 s for the plain runs.
- Caveats as on Wall: one seed, 10 episodes, the delay and the executed actions known exactly; DINO-WM only.

## Week 5b: replanning when prediction and image disagree

With `--replan-every 2` the agent executes 2 planned actions, then replans. With `--replan-on-surprise THRESHOLD`,
it follows the same plan one action at a time. Before the second action it compares two latent states of the same
past simulator step, the step of the observation it has just received (`src/wmdelay/surprise.py`):

- the **prediction**: the encoding of the observation the plan started from, rolled forward with the world model
  over the simulator actions executed since (the same action blocks as the delay compensation);
- the **observation**: the encoding of the observation just received.

If their distance (the planner's L2 objective: visual latents plus 0.1 x proprio) exceeds the threshold, the agent
drops the rest of the plan and replans at once. It never follows a plan longer than `--replan-every` actions, so it
only adds plans; `plan_calls` and `surprise_replans` in `episodes.csv` and `summary.json` measure the cost (3 plans
per episode without surprise). Under a delay of `K` steps the received observation is `K` steps old, but the
prediction is made for that same step, so the comparison stays aligned. With `--delay-compensation`, new plans
still start from the predicted present state.

The threshold is fixed before the test runs. `--replan-on-surprise log` plans exactly as `--replan-every` and only
records the distances (`surprise_checks.csv`); on 5 clean *validation* episodes (seed 101) its 75th percentile,
computed by `scripts/surprise_threshold.py`, is the threshold of each model. Run
[`notebooks/week5b_replan_on_surprise.ipynb`](../notebooks/week5b_replan_on_surprise.ipynb) on Kaggle (*GPU T4 x2*):
calibration, then DINO-WM and JEPA-WM at delay 4 and at pixel noise 75 (optionally clean), each paired with the plain
run at the same setting.

```bash
$PY wm-delay-robustness/scripts/run_baseline.py --config wm-delay-robustness/configs/wall_jepa_wm.yaml \
    --seed 101 --episodes 5 --resume --replan-every 2 --replan-on-surprise log
python wm-delay-robustness/scripts/surprise_threshold.py results/jepa_wm_wall_replan2_surpriselog_seed101_ep5
$PY wm-delay-robustness/scripts/run_baseline.py --config wm-delay-robustness/configs/wall_jepa_wm.yaml \
    --seed 1 --episodes 10 --resume --replan-every 2 --obs-delay 4 --replan-on-surprise <threshold>
```

### Week-5b results

Colab Pro T4, seed 1, 10 episodes, replanning at least every 2 actions, without delay compensation (run folders
`results/*_replan2_{delay4,noise75}_surprise_seed1_ep10/`, calibration in `results/*_surpriselog_seed101_ep5/`).
Each run is compared with the plain run at the same setting (weeks 2 and 3).

| Model | Setting | Plain | With surprise check | Plans per episode (plain: 3) | Checks that triggered | Threshold |
|-------|---------|-------|---------------------|------------------------------|-----------------------|-----------|
| DINO-WM | delay 4 | 3/10 | 1/10 | 3.5 | 6 of 31 | 0.0217 |
| JEPA-WM | delay 4 | 1/10 | 2/10 | 3.8 | 9 of 31 | 0.0423 |
| DINO-WM | pixel noise 75 | 6/10 | 7/10 | 6.0 | 50 of 50 | 0.0217 |
| JEPA-WM | pixel noise 75 | 8/10 | 10/10 | 6.0 | 50 of 50 | 0.0423 |

Calibration (5 clean validation episodes, 15 distances per model): DINO-WM median 0.011, maximum 0.49; JEPA-WM median
0.019, maximum 0.82. The thresholds are their 75th percentiles.

- **Delay 4: no gain.** The check compares the prediction and the observation of the *same* past step, so a correct
  but stale observation is not a surprise, by design; it fires on 19% and 29% of the checks, and the extra plans
  start from the same stale observation. 1/10 and 2/10 against 3/10 and 1/10 is within noise. The delay has to be
  caught up (week 5), not detected.
- **Pixel noise 75: the check always fires.** The noisy image's encoding is always farther from the prediction than
  the threshold, so the agent replans after every action: this measures replanning every action (twice the
  planning cost) rather than surprise detection. It gains one and two episodes, within noise.
- Not tested: a threshold calibrated under noise, the check combined with the delay compensation, and paired
  bootstrap intervals for these runs.

## Bonus: Push-T

Notebook: [`notebooks/bonus_pusht.ipynb`](../notebooks/bonus_pusht.ipynb) (a feasibility mode, then the runs). Results:
[Bonus results](#bonus-results).

**Question.** Does a policy that maps observations to actions directly suffer from a delay as much as a world model
that plans? Issue #32 compares a world model with the
[LeRobot diffusion policy](https://huggingface.co/lerobot/diffusion_pusht) on Push-T, with the same delays.

**Two tasks, one delay.** The two methods cannot play the same episodes:

| | World model (JEPA-WM, DINO-WM) | Diffusion policy |
|---|---|---|
| Script | `scripts/run_baseline.py --config configs/pusht_jepa_wm.yaml` | `scripts/run_diffusion_pusht.py` |
| Simulator | jepa-wms' Push-T (pymunk, 10 Hz) | `gym-pusht` (pymunk, 10 Hz) |
| Task | reach the state 30 steps later in a validation trajectory, given as a goal image | push the T onto the fixed target, no goal input |
| Episode | 30 simulator steps, replanning every 2 actions (10 steps) | at most 300 steps, 8 actions executed per prediction |
| Success | T within 20 px and 20 degrees of the goal pose at the end | overlap with the target above 95% at any step |
| Episodes | 10 per delay, seed 1 | 50 per delay, seed 1 |

So the comparison is the change of each method's success rate with the delay, not the absolute rates. The delay is
the same quantity for both: `--obs-delay k` delivers the observation (image and proprioception) of `k` simulator
steps earlier, through the same `ObservationChannel`, and one simulator step is 0.1 s in both simulators. Delays:
0, 1, 2 and 4 steps, as on Wall. Episode `i` of seed `s` uses the environment seed `s² + i·s` in both scripts.

**World model.** Same planner and settings as on Wall. Push-T takes its start and goal states from the validation
trajectories of the Push-T dataset (`goal_source: dset`), so the dataset must be downloaded
(`jepa-wms/src/scripts/download_data.py --dataset pusht`, into `$JEPAWM_DSET/pusht_noise`; the dataset is gated on
Hugging Face and needs `HF_TOKEN`); `run_baseline.py` loads
the validation split only. The compensation (`--delay-compensation spread`) is run at delay 4.

**Diffusion policy.** Released weights, inference only, through LeRobot's own observation and normalization
pipeline; only the observations are delayed. It keeps its 2-observation input and its 16-action predictions, of
which 8 are executed before the next prediction, so part of every action chunk is executed open-loop even without
delay. It runs in its own environment (`scripts/setup_diffusion_env.sh`, Python 3.12, `lerobot` 0.7.1), because
jepa-wms needs Python 3.10.

```bash
# world model (jepa-wms environment with the Push-T extras, and the Push-T data)
WITH_PUSHT=1 bash wm-delay-robustness/scripts/setup_env.sh && source jepa_env.sh
$PY jepa-wms/src/scripts/download_data.py --dataset pusht
$PY wm-delay-robustness/scripts/run_baseline.py --config wm-delay-robustness/configs/pusht_jepa_wm.yaml \
    --seed 1 --episodes 10 --replan-every 2 --obs-delay 4 --resume
# diffusion policy (its own environment)
bash wm-delay-robustness/scripts/setup_diffusion_env.sh
.venv-lerobot/bin/python wm-delay-robustness/scripts/run_diffusion_pusht.py --seed 1 --episodes 50 --obs-delay 4 --resume
```

**Feasibility check, first run** (Kaggle, 2026-12-21, T4 x2, code `3d22dea`, 13.5 min in all). The diffusion policy
runs: released weights loaded with `lerobot` 0.7.1, torch 2.15 sees the T4, 3 of 5 clean episodes succeed, about
100 s per episode. The world model did not run: its weights loaded, but the Push-T data is in the gated Hugging Face
dataset `facebook/jepa-wms` and the notebook sent no token. The notebook now reads `HF_TOKEN` from the secrets, as
the week-4 DreamerV3 notebook does, and stops if the data is missing.

The second feasibility run (2026-12-21, code `4a10c45`, 31 min) passed with the token: the Push-T data takes 7.0 GB
on disk, a JEPA-WM episode took 740 s and the compensation ran on Push-T (8 imagined steps in the smoke test).

### Bonus results

Kaggle T4 x2, 2026-12-22, code `4a10c45`, one session of 8 h 51 (`MAX_HOURS = 9.0`), seed 1. The session's time
cap stopped JEPA-WM at delay 1 after 9 episodes; its last episode ran on 2026-12-27 in a second session that
continued the run (`--resume`, code `e1ccf95`, same planning code). DINO-WM ran on 2026-12-27 in its own Kaggle
T4 x2 session (10 h 25, code `fa33eee`, same planning code and same episodes as JEPA-WM). Run folders:
`results/jepa_wm_pusht_*_seed1_ep10/`, `results/dino_wm_pusht_*_seed1_ep10/` and
`results/diffusion_pusht_*_seed1_ep50/`; table
`results/pusht_summary.csv` and figure from `scripts/make_pusht_figure.py`. Intervals: 95% bootstrap over episodes;
differences are paired on the same episodes of the same method.

| Method | Delay | Compensation | Success [95% CI] | Δ vs. no delay [95% CI] | Δ vs. plain [95% CI] |
|--------|-------|--------------|------------------|-------------------------|----------------------|
| JEPA-WM | 0 | - | 7/10 [0.40, 1.00] | - | - |
| JEPA-WM | 1 | - | 5/10 [0.20, 0.80] | -0.20 [-0.50, +0.00] | - |
| JEPA-WM | 2 | - | 4/10 [0.10, 0.70] | -0.30 [-0.70, +0.10] | - |
| JEPA-WM | 4 | - | 2/10 [0.00, 0.50] | -0.50 [-0.80, -0.20] | - |
| JEPA-WM | 4 | spread | 6/10 [0.30, 0.90] | -0.10 [-0.30, +0.00] | +0.40 [+0.10, +0.70] |
| DINO-WM | 0 | - | 5/10 [0.20, 0.80] | - | - |
| DINO-WM | 1 | - | 4/10 [0.10, 0.70] | -0.10 [-0.30, +0.00] | - |
| DINO-WM | 2 | - | 1/10 [0.00, 0.30] | -0.40 [-0.70, -0.10] | - |
| DINO-WM | 4 | - | 0/10 [0.00, 0.00] | -0.50 [-0.80, -0.20] | - |
| DINO-WM | 4 | spread | 4/10 [0.10, 0.70] | -0.10 [-0.30, +0.00] | +0.40 [+0.10, +0.70] |
| Diffusion policy | 0 | - | 32/50 [0.50, 0.78] | - | - |
| Diffusion policy | 1 | - | 21/50 [0.28, 0.56] | -0.22 [-0.40, -0.04] | - |
| Diffusion policy | 2 | - | 29/50 [0.44, 0.72] | -0.06 [-0.18, +0.06] | - |
| Diffusion policy | 4 | - | 11/50 [0.10, 0.34] | -0.42 [-0.58, -0.24] | - |

![Success rate against observation delay on Push-T, world models and diffusion policy](../figures/pusht_success_vs_delay.png)

- **A policy without a world model is hurt by the delay too.** With observations 4 steps (0.4 s) late, the
  diffusion policy falls from 32/50 to 11/50 (paired difference -0.42 [-0.58, -0.24]), although it already executes
  8 actions per prediction without looking. Its mean best overlap with the target falls from 0.90 to 0.78.
- **JEPA-WM shows the Wall pattern on a contact-rich task.** 7/10 without delay, 5/10 at delay 1, 4/10 at delay 2, 2/10 at delay 4
  (-0.50 [-0.80, -0.20]). The two episodes that survive delay 4 (1 and 7) also succeed in every other setting.
- **DINO-WM follows the same pattern from a lower start.** 5/10 without delay, 4/10 at delay 1, 1/10 at delay 2
  (-0.40 [-0.70, -0.10]) and 0/10 at delay 4 (-0.50 [-0.80, -0.20]). No episode succeeds under a delay that
  failed without it. The 0/10 interval [0.00, 0.00] is a limit of the bootstrap with 10 episodes, not a measured
  certainty.
- **The compensation carries over.** At delay 4 it gives 6/10: the two episodes that survived plus four recovered
  (3, 5, 6, 9), none lost (+0.40 [+0.10, +0.70]), one episode short of the run without delay. For DINO-WM it
  gives 4/10 from 0/10 (+0.40 [+0.10, +0.70]): episodes 1, 3, 7 and 9, four of its five clean successes. Nothing
  was tuned for Push-T, and here the block's motion under contact is part of what the model must imagine.
- **Delays 1 and 2 of the diffusion policy are not ordered**: 21/50 at delay 1 and 29/50 at delay 2. The same 50
  starting states are used, but a sampled action sequence that differs slightly sends an episode elsewhere, so
  single episodes flip in both directions; only the delay-4 drop is clear of that noise. No claim is made about
  delays 1 and 2.
- The drops of the diffusion policy and of the world models (-0.42 and -0.50 at delay 4) look alike, but the tasks, the episode lengths and the
  success criteria differ, so this is not evidence that they are equally sensitive.

Caveats and what is missing:

- One seed; 10 episodes per world-model run, so one episode is 10 points. The paired intervals that exclude zero
  are the delay-4 drop and the compensation gain of both world models, and the delay-2 drop of DINO-WM. For
  JEPA-WM, delays 1 and 2 (5/10 and 4/10) are one episode apart.
- JEPA-WM against DINO-WM without delay (7/10 and 5/10) is two episodes: no claim about which model is better
  on Push-T.
- A DINO-WM episode took 1,232 to 1,260 s on a T4 against about 800 s for JEPA-WM.
- The diffusion runs shared one GPU two at a time and the machine's CPU with the planner: an episode took 196 to
  264 s against 94 s alone. Timing does not change the results (the simulator is stepped, not real time).
- The final distance of the world-model runs is jepa-wms' distance over the whole Push-T state (agent, block, angle,
  velocity); success uses the block's position and angle only, so an episode can succeed with a large distance.

## Running from a shell

```bash
git clone https://github.com/redabens/wm-delay-robustness.git
bash wm-delay-robustness/scripts/setup_env.sh            # creates ../jepa-wms and ../.venv-jepa
source jepa_env.sh
$PY wm-delay-robustness/scripts/run_baseline.py --seed 1 --episodes 10 --resume
# week 2: replan every 2 actions, observations delayed by 4 simulator steps
$PY wm-delay-robustness/scripts/run_baseline.py --seed 1 --episodes 10 --resume --replan-every 2 --obs-delay 4
```

Pretrained weights are downloaded from the [facebook/jepa-wms](https://huggingface.co/facebook/jepa-wms)
Hugging Face repository (DINO-WM) and from TorchHub (DINOv2 encoder). The Wall task samples random start and
goal states in the simulator, so no dataset download is needed.

## Setup details

- **Model**: `dino_wm_wall` (DINOv2 ViT-S/14 encoder, 6-layer predictor), as released with JEPA-WMs.
- **Planner**: the upstream Wall evaluation config: CEM, L2 latent objective, horizon 6, 300 samples,
  30 iterations, 10 elites, 6 actions executed per plan.
- **Changes to the upstream config** (`src/wmdelay/config.py`): single GPU, number of episodes and seed set
  from the command line, decoder heads and per-iteration decoding disabled (the Wall state head is not
  released and decoding does not affect actions).
- **GPU memory**: the 300 CEM candidates are scored in chunks of 50 (`--cem-chunk-size`), so planning fits
  on a 16 GB T4. Each candidate's cost is independent of the others, so the costs are the same as in one batch.
- **Seeding**: every episode resets the Python, NumPy and torch generators (including the planner's CEM
  generator) to its own episode seed. An episode's result therefore does not depend on which episodes ran
  before it in the same session, which is what makes `--resume` exact.
- **Dependencies**: `envs/requirements-jepa-wall.txt` is jepa-wms' dependency list minus Metaworld, D4RL and
  mujoco-py, whose git sources no longer resolve and which Wall does not use.

## Outputs

Each run writes `<out>/<run_id>/`, where `<out>` is `--out` (default `results/`) and `<run_id>` is
`<model>_<setting>_seed<S>_ep<N>` (or `--run-name`), where `<setting>` is `baseline` for the clean run or names the
options used, for example `replan2_delay4`:

| File | Content |
|------|---------|
| `episodes.csv` | one row per episode: seed, episode seed, success, final distance to goal, time, planner settings (including `num_act_stepped`), delay / noise / drop levels and frames dropped, delay compensation and the simulator steps it imagined |
| `summary.json` | success rate, mean and std time per episode, observation perturbation, GPU, torch version, commits of both repositories |
| `eval_config.yaml` | the exact merged config used |
| `episodes/` | per-episode videos and plots written by jepa-wms (not versioned in git) |

`episodes.csv` and `summary.json` are rewritten after every episode (through a temporary file, so a crash never
leaves a truncated file); `summary.json` has `"complete": false` until all episodes are done. Running the
same command with `--resume` skips the finished episodes. It refuses to resume if the merged config (including
the replanning rate and the observation perturbation) differs from the saved `eval_config.yaml`, and without `--resume` it refuses to touch a run that already has results.
