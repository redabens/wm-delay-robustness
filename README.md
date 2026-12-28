# wm-delay-robustness

**How well do self-supervised world models plan when observations arrive late or noisy, and what fixes it?**

[Report (PDF, 4 pages)](report/report.pdf) · [Video (1 min)](media/demo.mp4) ·
[Open in Colab](https://colab.research.google.com/github/redabens/wm-delay-robustness/blob/main/notebooks/week5_delay_compensation.ipynb) ·
[Experiments, week by week](docs/experiments.md)

![The same Wall episode without delay, with a 4-step delay, and with the delay and the compensation](media/demo.gif)

Latent world models such as [DINO-WM](https://arxiv.org/abs/2411.04983) and
[JEPA-WMs](https://arxiv.org/abs/2512.24497) plan by imagining futures in the feature space of a frozen
self-supervised encoder. They are evaluated with clean, instantaneous observations, but a real robot sees the world
through a camera that is late and noisy. This project measures how their planning degrades under **delayed** and
**noisy** observations, explains why, and tests two simple corrections. DINO-WM and JEPA-WM are used inference-only
with their released weights; a DreamerV3 world model, trained here on the same data, is the reconstruction-based
reference. Everything runs on a free or consumer GPU (Colab or Kaggle T4).

## Key results

Wall navigation task, replanning every 2 actions, 95% bootstrap intervals over episodes. Delay and compensation
for DINO-WM and JEPA-WM: two seeds (1 and 5), 20 episodes per setting; the other results: seed 1, 10 episodes.
Details and every number's source: [report](report/report.pdf), [experiments](docs/experiments.md).

- **Delay hurts much more than pixel noise.** A 4-step observation delay takes DINO-WM from 18/20 to 4/20 and
  JEPA-WM from 19/20 to 2/20 (paired difference -0.70 [-0.90, -0.45] and -0.85 [-1.00, -0.70]). Gaussian pixel noise
  of σ = 75 costs at most 2 episodes out of 10. The same pattern holds on PointMaze (DINO-WM 10/10 to 5/10 at
  delay 4).
- **Why: the planner starts from a stale latent.** The latent of a 4-step-old frame is 0.20 of an unrelated state
  away from the present, for both models; rolled forward with the world model over the actions sent since, it is
  0.03 away (84% less).
- **Fix: catch up on the delay in imagination.** Starting the planner from that rolled-forward latent brings delay 4
  back to 17/20 (DINO-WM, +0.65 [+0.40, +0.90]) and 18/20 (JEPA-WM, +0.80 [+0.60, +0.95]), with no retraining. On
  PointMaze it brings DINO-WM at delay 4 from 5/10 to 9/10.
- **Replanning on surprise does not help.** Replanning early when the prediction and the received image disagree
  cannot see a delay (both describe the same past step) and fires at every check under pixel noise.
- **The DreamerV3 reference is weak** (1/10 without delay, untuned), so it says nothing about reconstruction models
  under delay.

![Success rate against delay and pixel noise](figures/success_overview.png)

**Bonus, Push-T** (after the report; seed 1, details in [experiments](docs/experiments.md#bonus-push-t)). On a
contact-rich task, JEPA-WM goes from 7/10 to 2/10 with a 4-step delay and back to 6/10 with the compensation
(+0.40 [+0.10, +0.70]); DINO-WM goes from 5/10 to 0/10 and back to 4/10 (+0.40 [+0.10, +0.70]). The [LeRobot diffusion policy](https://huggingface.co/lerobot/diffusion_pusht), which has no
world model to catch up with, falls from 32/50 to 11/50 under the same delay on its own Push-T task
(-0.42 [-0.58, -0.24]). The two tasks differ, so only each method's own drop is compared.

![Success rate against observation delay on Push-T](figures/pusht_success_vs_delay.png)

## Reproduce in 3 commands

On a machine with an NVIDIA GPU (a 16 GB T4 is enough), the main result, JEPA-WM on Wall with a 4-step delay and the
compensation, about 2 hours for 10 episodes:

```bash
git clone https://github.com/redabens/wm-delay-robustness.git
bash wm-delay-robustness/scripts/setup_env.sh && source jepa_env.sh   # Python 3.10 env with jepa-wms (pinned)
$PY wm-delay-robustness/scripts/run_baseline.py --config wm-delay-robustness/configs/wall_jepa_wm.yaml \
    --seed 1 --episodes 10 --replan-every 2 --obs-delay 4 --delay-compensation spread
```

Remove `--delay-compensation spread` for the plain delayed run, or `--obs-delay 4` too for the clean one. Tables,
figures and the report are rebuilt from the CSV files in `results/` without a GPU:

```bash
pip install -e ".[analysis]"
python scripts/make_figures.py && python scripts/make_report_numbers.py && python scripts/make_report_figures.py
cd report && latexmk -pdf report.tex
```

## Notebooks

Each notebook clones the repository, installs the environment, runs a smoke test, then its runs with `--resume` (a
disconnected runtime continues where it stopped), and ends with a table and a zip of the results.

| Week | Notebook | What it runs | Time on a T4 |
|------|----------|--------------|--------------|
| 1 | [`week1_baseline`](notebooks/week1_baseline.ipynb) | DINO-WM on Wall, clean baseline | about 2 h |
| 2 | [`week2_delay_sweep`](notebooks/week2_delay_sweep.ipynb) | DINO-WM, delays 0, 1, 2, 4 with replanning | about 15 h |
| 3 | [`week3_reduced_grid`](notebooks/week3_reduced_grid.ipynb) | JEPA-WM delays, pixel noise for both models, bootstrap table | about 30 GPU h |
| 4 | [`week4_dreamerv3_wall`](notebooks/week4_dreamerv3_wall.ipynb), [`week4_dreamerv3_diagnose`](notebooks/week4_dreamerv3_diagnose.ipynb) | DreamerV3: offline training, test episodes, delay sweep, diagnosis | 3.6 h of training, then the planning runs |
| 4 | [`week4_latent_drift`](notebooks/week4_latent_drift.ipynb) | latent drift against delay | about 5 min |
| 4 | [`week4_pointmaze`](notebooks/week4_pointmaze.ipynb) | DINO-WM on PointMaze, baseline and delays | about 12 h |
| 5 | [`week5_delay_compensation`](notebooks/week5_delay_compensation.ipynb) | delays 0, 1, 2, 4 with and without compensation, both models (`SEED = 5` for the second seed) | about 11 h on 2 x T4 per seed |
| 5b | [`week5b_replan_on_surprise`](notebooks/week5b_replan_on_surprise.ipynb) | replanning on surprise: calibration, delay 4, noise 75 | about 20 h |
| 6 | [`week6_video_episodes`](notebooks/week6_video_episodes.ipynb) | one episode replayed in 3 settings, then the video | about 40 min |
| Bonus | [`bonus_pusht`](notebooks/bonus_pusht.ipynb) | Push-T: JEPA-WM or DINO-WM delays and compensation, LeRobot diffusion policy delays (needs `HF_TOKEN`) | about 9 h on 2 x T4 (JEPA-WM and diffusion), 10 h 30 (DINO-WM) |

Open any of them in Colab with `https://colab.research.google.com/github/redabens/wm-delay-robustness/blob/main/notebooks/<name>.ipynb`,
or import it in Kaggle.

## What is in this repository

```
report/       the 4-page report: LaTeX source, PDF, generated numbers and figures (report/README.md)
media/        the 1-minute video and its GIF (scripts/make_video.py)
docs/         experiments.md (every experiment in detail) and progress.md (experiment log, decisions, storage)
results/      one folder per run: episodes.csv, summary.json, eval_config.yaml; summary CSV files of the sweeps
figures/      figures of the sweeps (scripts/make_figures.py, scripts/plot_drift.py)
notebooks/    Colab / Kaggle entry points, one per week
configs/      run configs (an upstream jepa-wms eval config + overrides)
envs/         pinned dependency lists for the jepa-wms environment
scripts/      run_baseline.py (every planning run: clean, delayed, noisy, compensated), run_diffusion_pusht.py and
              make_pusht_figure.py (Push-T bonus), setup_env.sh, setup_diffusion_env.sh, make_figures.py,
              make_report_numbers.py, make_report_figures.py, make_video.py, train_dreamer_wall.py,
              diagnose_dreamer_wall.py, measure_drift.py, plot_drift.py, surprise_threshold.py
src/wmdelay/  observation channel, delay compensation, surprise check, latent drift, trajectories, bootstrap
              intervals, config merging and result logging, DreamerV3 data, model and planning adapter
tests/        pytest unit tests (no GPU needed)
```

## Limitations

- Small samples: 20 episodes (two seeds) for delay and compensation on Wall, 10 (one seed) elsewhere. A difference
  of one or two episodes is noise, and only differences whose paired interval excludes zero are claimed.
- Two 2D point-mass tasks (PointMaze for DINO-WM only); on Wall the proprio input stays clean under pixel noise.
- Replanning every 2 actions (3 observations per episode), not closed-loop control at every step.
- The compensation knows the delay and the executed actions exactly.
- The released Wall dataset moves the dot by about 0.68 x the action per step, unlike the simulator; all models were
  trained on it, and it is not corrected. DreamerV3 is a single untuned run.

## Development

```bash
pip install -e ".[dev]"
ruff check . && ruff format --check .
pytest
```

The DreamerV3 tests (`tests/test_dreamer_wm.py`) also need torch and a dreamerv3-torch checkout in `DREAMERV3_DIR`;
without them they are skipped.

## Citation

```bibtex
@misc{bensemane2027stale,
  title  = {Planning with Stale Eyes: Self-Supervised Latent World Models under Delayed and Noisy Observations},
  author = {Bensemane, Mohamed Reda},
  year   = {2027},
  url    = {https://github.com/redabens/wm-delay-robustness}
}
```

## Acknowledgements

Built on [facebookresearch/jepa-wms](https://github.com/facebookresearch/jepa-wms) (Terver et al., 2025) and
[DINO-WM](https://github.com/gaoyuezhou/dino_wm) (Zhou et al., 2024). The DreamerV3 baseline (Hafner et al., 2023)
uses the PyTorch implementation [NM512/dreamerv3-torch](https://github.com/NM512/dreamerv3-torch) (MIT). Their code,
weights and data are under their own licenses.
