"""Measure latent drift against observation delay on Wall (issue #19, week 4).

For each of the evaluation episodes (same seeds and start states as ``run_baseline.py``), the simulator is driven
by random actions drawn like the CEM planner's first samples (standard normal in the model's normalised action
space, then denormalised). Every observation is encoded. For each step ``t`` and delay ``k`` the script records the
planner L2 distance from the true present latent ``encode(o_t)`` to:

- ``stale``: ``encode(o_{t-k})``, the state the planner starts from without correction;
- ``predicted``: ``encode(o_{t-k})`` rolled forward with the ``k`` executed actions (``wmdelay.compensation``).

See ``src/wmdelay/drift.py`` for the metric and the scale used to compare models. No planning is done, so a run
takes a few minutes on a T4. Needs a CUDA GPU and the jepa-wms environment (``scripts/setup_env.sh``).

Outputs ``<out>/<model>_drift_seed<S>_ep<N>/``: ``drift_steps.csv`` (one row per step and delay),
``drift_summary.csv`` (one row per delay, with bootstrap intervals over episodes) and ``summary.json``.

Examples:
    python scripts/measure_drift.py --config configs/wall_dino_wm_baseline.yaml
    python scripts/measure_drift.py --config configs/wall_jepa_wm.yaml
    python scripts/measure_drift.py --config configs/wall_dreamerv3.yaml --checkpoint <train run>/model.pt
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import os
import platform
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from wmdelay.compensation import PADDINGS, DelayCompensator  # noqa: E402
from wmdelay.config import build_run_config, episode_seed, load_yaml, save_yaml  # noqa: E402
from wmdelay.drift import (  # noqa: E402
    DriftRow,
    anchor_steps,
    latent_distance,
    scale_from_pairs,
    summarize,
    write_rows,
)

log = logging.getLogger("measure_drift")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=str(REPO_ROOT / "configs/wall_dino_wm_baseline.yaml"))
    p.add_argument("--episodes", type=int, help="override the number of episodes (default: the config's, 10)")
    p.add_argument("--seed", type=int, help="override the seed (default: the config's, 1)")
    p.add_argument("--delays", type=int, nargs="+", default=[0, 1, 2, 4, 8], help="delays, in simulator steps")
    p.add_argument("--padding", choices=PADDINGS, default="spread", help="how a partial action block is completed")
    p.add_argument("--scale-pairs", type=int, default=2000, help="random state pairs for the model's distance scale")
    p.add_argument("--out", default=str(REPO_ROOT / "results"), help="parent directory for the run output")
    p.add_argument("--run-name", help="run directory name (default: <model>_drift_seed<S>_ep<N>)")
    p.add_argument(
        "--jepa-wms-dir",
        default=os.environ.get("JEPA_WMS_DIR", str(REPO_ROOT.parent / "jepa-wms")),
        help="path to the facebookresearch/jepa-wms checkout",
    )
    g = p.add_argument_group("DreamerV3 (configs/wall_dreamerv3.yaml)")
    g.add_argument("--checkpoint", help="model.pt written by scripts/train_dreamer_wall.py (overrides the config)")
    g.add_argument(
        "--dreamer-dir",
        default=os.environ.get("DREAMERV3_DIR", str(REPO_ROOT.parent / "dreamerv3-torch")),
        help="path to the dreamerv3-torch checkout",
    )
    return p.parse_args()


def _last_frame(z):
    """Latent ``[1, tau, ...]`` (tensor or TensorDict) -> NumPy latent of its last frame (array or dict)."""
    if hasattr(z, "keys"):
        return {k: z[k][:, -1].float().cpu().numpy() for k in z.keys()}
    return z[:, -1].float().cpu().numpy()


def _state_shift(info_a: dict, info_b: dict) -> float:
    import numpy as np

    try:
        a = np.asarray(info_a["state"], dtype=float).reshape(-1)
        b = np.asarray(info_b["state"], dtype=float).reshape(-1)
        return float(np.linalg.norm(a[:2] - b[:2]))  # Wall: the dot's (x, y) position comes first
    except (KeyError, TypeError, ValueError):
        return float("nan")


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    run_cfg = load_yaml(args.config)
    if args.seed is not None:
        run_cfg["seed"] = args.seed
    if args.episodes is not None:
        run_cfg["episodes"] = args.episodes
    model_type = run_cfg.get("model_type", "jepa_wms")
    if model_type not in ("jepa_wms", "dreamerv3"):
        sys.exit(f"Unknown model_type {model_type!r} in {args.config}")
    dreamer_ckpt = None
    if model_type == "dreamerv3":
        dreamer_ckpt = Path(args.checkpoint or run_cfg.get("checkpoint") or "")
        if not dreamer_ckpt.is_absolute():
            dreamer_ckpt = REPO_ROOT / dreamer_ckpt
        if not dreamer_ckpt.is_file():
            sys.exit(f"DreamerV3 checkpoint not found: {dreamer_ckpt} (train it, then pass --checkpoint)")

    jepa_dir = Path(args.jepa_wms_dir).resolve()
    if not (jepa_dir / "hubconf.py").exists():
        sys.exit(f"jepa-wms checkout not found at {jepa_dir} (set --jepa-wms-dir or JEPA_WMS_DIR)")
    model_name = run_cfg["model_name"]
    seed, n_episodes = int(run_cfg["seed"]), int(run_cfg["episodes"])
    run_id = args.run_name or f"{model_name}_drift_seed{seed}_ep{n_episodes}"
    run_dir = Path(args.out).resolve() / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    try:
        eval_cfg = build_run_config(run_cfg, jepa_dir, out_dir=run_dir)
    except ValueError as e:
        sys.exit(f"Invalid run config: {e}")
    eval_cfg_path = run_dir / "eval_config.yaml"
    save_yaml(eval_cfg, eval_cfg_path)

    # Heavy imports only from here, so --help works without the jepa-wms environment.
    sys.path.insert(0, str(jepa_dir))
    os.chdir(jepa_dir)
    import torch
    from omegaconf import OmegaConf

    if not torch.cuda.is_available():
        sys.exit("No CUDA GPU found. On Kaggle: Accelerator > GPU.")
    from evals.simu_env_planning.envs.init import make_env
    from evals.simu_env_planning.planning.common.parser import parse_cfg
    from evals.simu_env_planning.planning.utils import make_td, set_seed
    from evals.utils import prepare_obs
    from run_baseline import _git_commit, _init_single_process_group

    _init_single_process_group()
    t0 = time.time()
    if model_type == "dreamerv3":
        from wmdelay.dreamer_wm import load_planning_model

        model, preprocessor, _meta = load_planning_model(dreamer_ckpt, "cuda:0", "proprio_l2", args.dreamer_dir)
    else:
        import hubconf

        model, preprocessor = hubconf._load_model_with_config(
            str(eval_cfg_path), model_name=model_name, device="cuda:0", pretrained=True
        )
    log.info("Model loaded in %.1fs", time.time() - t0)

    eval_cfg["frameskip"] = eval_cfg["model_kwargs"]["data"]["custom"]["frameskip"]
    eval_cfg["work_dir"] = str(run_dir / "episodes")
    cfg = parse_cfg(OmegaConf.create(eval_cfg))
    cfg.rank, cfg.world_size, cfg.device = 0, 1, "cuda:0"
    cfg.local_seed = cfg.meta.seed
    if cfg.task_specification.goal_source != "random_state":
        sys.exit(f"Only goal_source random_state is supported, got {cfg.task_specification.goal_source}")
    if getattr(model, "action_skip", 1) != 1 or cfg.planner.repeat_actskip:
        sys.exit("The roll-forward assumes one world-model action = frameskip simulator actions (Wall)")
    make_env(cfg)  # sets max_episode_steps / action dims on cfg, as upstream does
    env = make_env(cfg)
    frameskip = int(cfg.frameskip)
    alpha = float(cfg.planner.planning_objective.get("alpha", 1.0))
    obs_type = cfg.task_specification.obs
    n_steps = int(cfg.task_specification.max_episode_steps)
    log.info("frameskip %d, alpha %.3g, %d steps per episode, delays %s", frameskip, alpha, n_steps, args.delays)

    @torch.no_grad()
    def encode(obs, info):
        x = prepare_obs(obs_type, make_td(obs, info)).to("cuda:0").unsqueeze(0)
        return model.encode(x, act=True)

    rows: list[DriftRow] = []
    latents_by_episode = []
    t_start = time.time()
    for ep in range(n_episodes):
        ep_seed = episode_seed(int(cfg.local_seed), ep)
        set_seed(ep_seed)
        env.reset(seed=ep_seed, task_idx=0)
        env.seed(ep_seed)
        init_state, _goal_state = env.sample_random_init_goal_states(ep_seed)
        gen = torch.Generator().manual_seed(ep_seed)
        norm_actions = torch.randn(n_steps, int(env.action_dim), generator=gen)
        sim_actions = preprocessor.denormalize_actions(norm_actions).float()
        obses, infos = env.rollout(ep_seed, init_state, sim_actions)
        n_obs = len(obses)  # the initial observation + one per executed step
        actions_np = sim_actions[: n_obs - 1].cpu().numpy()
        z = [encode(obses[i], infos[i]) for i in range(n_obs)]
        z_last = [_last_frame(x) for x in z]
        latents_by_episode.append(z_last)
        for t in anchor_steps(n_obs, args.delays):
            for k in args.delays:
                compensator = DelayCompensator(
                    model, preprocessor, lambda a=actions_np, t=t, k=k: a[t - k : t], frameskip, args.padding
                )
                with torch.no_grad():
                    pred = _last_frame(compensator(z[t - k]))
                rows.append(
                    DriftRow(
                        model=model_name,
                        episode=ep,
                        t=t,
                        delay_steps=k,
                        stale=latent_distance(z_last[t - k], z_last[t], alpha),
                        predicted=latent_distance(pred, z_last[t], alpha),
                        stale_true_shift=_state_shift(infos[t - k], infos[t]),
                    )
                )
        log.info("Episode %d: %d observations, %d rows so far", ep, n_obs, len(rows))

    scale = scale_from_pairs(latents_by_episode, alpha, args.scale_pairs, seed=seed)
    write_rows(rows, run_dir / "drift_steps.csv")
    table = summarize(rows, scale)
    with (run_dir / "drift_summary.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(table[0]))
        w.writeheader()
        w.writerows(table)
    summary = {
        "run_id": run_id,
        "model": model_name,
        "seed": seed,
        "episodes": n_episodes,
        "delays": args.delays,
        "padding": args.padding,
        "alpha": alpha,
        "frameskip": frameskip,
        "simulator_steps_per_episode": n_steps,
        "actions": "standard normal in the model's normalised action space, denormalised (CEM's first samples)",
        "scale": scale,
        "scale_pairs": args.scale_pairs,
        "time_s": round(time.time() - t_start, 1),
        "gpu": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "python": platform.python_version(),
        "jepa_wms_commit": _git_commit(jepa_dir),
        "wm_delay_robustness_commit": _git_commit(REPO_ROOT),
        "by_delay": table,
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    for r in table:
        print(
            f"delay {r['delay_steps']}: stale {r['stale_norm']:.3f} "
            f"[{r['stale_norm_ci_low']:.3f}, {r['stale_norm_ci_high']:.3f}], "
            f"predicted {r['predicted_norm']:.3f} "
            f"[{r['predicted_norm_ci_low']:.3f}, {r['predicted_norm_ci_high']:.3f}]"
        )
    print(f"Outputs: {run_dir}")


if __name__ == "__main__":
    main()
