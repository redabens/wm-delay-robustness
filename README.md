# wm-delay-robustness

**How well do self-supervised world models plan when observations arrive late or noisy?**

Latent world models such as [DINO-WM](https://arxiv.org/abs/2411.04983) and
[JEPA-WMs](https://arxiv.org/abs/2512.24497) plan by imagining futures in the feature space of a frozen
self-supervised encoder. They are usually evaluated with clean, instantaneous observations. Real robots
see the world through cameras with latency and noise. This project measures how planning success
degrades under **delayed** and **noisy** observations, compares with a reconstruction-based model
(DreamerV3), and tests simple corrections.

All experiments are inference-only and run on a free or consumer GPU (Google Colab or Kaggle).

## Status

| Week | Goal | Status |
|------|------|--------|
| 1 | Pretrained DINO-WM on Wall, clean baseline (10 episodes) | done: 8/10 episodes succeed (seed 1, about 12 min per episode on a T4), see [`results/`](results/dino_wm_wall_baseline_seed1_ep10/summary.json) |
| 2 | Observation delay / noise / frame-drop wrapper, delay sweep (0, 1, 2, 4 steps) with replanning | wrapper done, sweep to run |
| 3+ | Noise and frame-drop sweeps, corrections, DreamerV3 comparison | planned |

No results are reported here until they have been produced by the scripts in this repository.

## Quick start (Colab or Kaggle)

Open [`notebooks/week1_baseline.ipynb`](notebooks/week1_baseline.ipynb) in
[Colab](https://colab.research.google.com/github/redabens/wm-delay-robustness/blob/main/notebooks/week1_baseline.ipynb)
or Kaggle, select a GPU runtime (T4 is enough), and *Run all*. The notebook:

1. clones this repository,
2. on Colab, mounts Google Drive and writes all results to `MyDrive/wm-delay-robustness/results/`
   (set `USE_DRIVE = False` to use the runtime disk; Kaggle and local runs use the work directory),
3. runs `scripts/setup_env.sh`, which builds a Python 3.10 environment (required by jepa-wms) with
   [uv](https://github.com/astral-sh/uv) and installs a pinned commit of `facebookresearch/jepa-wms`,
4. runs a one-episode smoke test,
5. runs the 10-episode baseline with `--resume` and shows the results.

If the runtime disconnects, *Run all* again: the episodes already in the run's CSV are skipped and the run
continues from the first missing one.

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

Run [`notebooks/week2_delay_sweep.ipynb`](notebooks/week2_delay_sweep.ipynb) (same setup as week 1). Each level
is its own run folder, for example `dino_wm_wall_replan2_delay4_seed1_ep10`. Estimated cost on a T4: about 24 min
per episode with replanning every 2 actions, so about 4 h per level of 10 episodes and about 16 h for the 4 delays
(to be confirmed by the first runs). On Kaggle with 2 GPUs the notebook runs two levels at the same time.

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
| `episodes.csv` | one row per episode: seed, episode seed, success, final distance to goal, time, planner settings (including `num_act_stepped`), delay / noise / drop levels and frames dropped |
| `summary.json` | success rate, mean and std time per episode, observation perturbation, GPU, torch version, commits of both repositories |
| `eval_config.yaml` | the exact merged config used |
| `episodes/` | per-episode videos and plots written by jepa-wms (not versioned in git) |

`episodes.csv` and `summary.json` are rewritten after every episode (through a temporary file, so a crash never
leaves a truncated file); `summary.json` has `"complete": false` until all episodes are done. Running the
same command with `--resume` skips the finished episodes. It refuses to resume if the merged config (including
the replanning rate and the observation perturbation) differs from the saved `eval_config.yaml`, and without `--resume` it refuses to touch a run that already has results.

## Repository layout

```
configs/      run configs (point to an upstream jepa-wms eval config + overrides)
envs/         pinned dependency list for the jepa-wms environment
notebooks/    Colab / Kaggle entry points
scripts/      setup_env.sh, run_baseline.py (all runs: clean or perturbed)
src/wmdelay/  config merging, observation perturbations and result logging (tested without a GPU)
tests/        pytest unit tests
results/      run outputs (CSV and JSON are versioned, videos are not)
```

## Development

```bash
pip install -e ".[dev]"
ruff check . && ruff format --check .
pytest
```

## Acknowledgements

Built on [facebookresearch/jepa-wms](https://github.com/facebookresearch/jepa-wms) (Terver et al., 2025) and
[DINO-WM](https://github.com/gaoyuezhou/dino_wm) (Zhou et al., 2024). Their code and weights are under their own
licenses.
