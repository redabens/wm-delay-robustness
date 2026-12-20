"""Evaluate the LeRobot diffusion policy on Push-T with delayed or noisy observations (bonus, issue #32).

The policy (``lerobot/diffusion_pusht``, inference only) acts in ``gym-pusht``: push the T onto the fixed target
within 300 steps; an episode succeeds when the overlap exceeds 95%. At every simulator step the policy receives the
image and the agent position that ``wmdelay.perturb.ObservationChannel`` delivers, so ``--obs-delay k`` gives it the
observation of ``k`` steps earlier (one step = 0.1 s, as in jepa-wms' Push-T). The policy itself is unchanged: it
still predicts 16 actions from its last 2 received observations and executes 8 of them before predicting again.

This is not the task of the world models (``scripts/run_baseline.py`` with ``configs/pusht_*.yaml`` reaches a goal
image 30 steps away), so the two are compared through their change of success with the delay, not through their
absolute success rates.

Runs in its own environment (lerobot needs Python >= 3.12): ``bash scripts/setup_diffusion_env.sh``. Each episode is
seeded on its own and the CSV is rewritten after every episode, so ``--resume`` continues an interrupted run.

Examples:
    python scripts/run_diffusion_pusht.py --episodes 50 --seed 1 --resume
    python scripts/run_diffusion_pusht.py --episodes 50 --seed 1 --obs-delay 4 --resume
    python scripts/run_diffusion_pusht.py --smoke
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from wmdelay.checkpoint import config_diff, remaining_episodes, run_name  # noqa: E402
from wmdelay.config import episode_seed, load_yaml, save_yaml  # noqa: E402
from wmdelay.perturb import ObservationChannel, ObsPerturbation, run_tag  # noqa: E402
from wmdelay.policy_eval import (  # noqa: E402
    PIXELS_KEY,
    STATE_KEY,
    PolicyEpisodeResult,
    read_results,
    run_episode,
    summarize,
    write_csv,
)

log = logging.getLogger("run_diffusion_pusht")

MODEL_NAME = "diffusion_pusht"
ENV_ID = "gym_pusht/PushT-v0"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--policy", default="lerobot/diffusion_pusht", help="Hugging Face repo id or local folder")
    p.add_argument("--revision", help="revision of the policy repo (default: its main branch)")
    p.add_argument("--episodes", type=int, default=50)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--max-steps", type=int, default=300, help="episode length limit (gym-pusht default: 300)")
    p.add_argument("--out", default=str(REPO_ROOT / "results"), help="parent directory for run outputs")
    p.add_argument("--run-name", help="name of the run directory (default: diffusion_pusht_<setting>_seed<S>_ep<N>)")
    p.add_argument("--resume", action="store_true", help="skip the episodes already in the run directory")
    p.add_argument("--device", default="auto", help="auto (cuda if available), cuda or cpu")
    g = p.add_argument_group("observation perturbations (default: clean observations)")
    g.add_argument("--obs-delay", type=int, default=0, help="observation delay, in simulator steps (0.1 s each)")
    g.add_argument("--obs-noise-std", type=float, default=0.0, help="Gaussian pixel noise std, on the 0..255 scale")
    g.add_argument("--obs-proprio-noise-std", type=float, default=0.0, help="Gaussian noise std on the agent position")
    g.add_argument("--obs-drop-prob", type=float, default=0.0, help="probability that a frame is lost")
    p.add_argument(
        "--smoke",
        action="store_true",
        help="2 episodes of 40 steps, to check that the environment and the policy run (numbers are meaningless)",
    )
    p.add_argument(
        "--random-init",
        action="store_true",
        help="untrained policy with the default Push-T config instead of the released weights: no download, "
        "only to test the pipeline",
    )
    return p.parse_args()


def _git_commit(path: Path) -> str:
    try:
        return subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def _write_json(data: dict, path: Path) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=2))
    os.replace(tmp, path)


def load_policy(args: argparse.Namespace, device: str):
    """Return ``(policy, preprocessor, postprocessor)``: the lerobot policy and its normalization pipelines."""
    from lerobot.policies.diffusion.configuration_diffusion import DiffusionConfig
    from lerobot.policies.diffusion.modeling_diffusion import DiffusionPolicy
    from lerobot.policies.factory import make_pre_post_processors

    if args.random_init:
        import torch
        from lerobot.configs.types import FeatureType, PolicyFeature

        # The Push-T settings of the released policy (horizon 16, 8 actions per prediction, 84x84 crops).
        cfg = DiffusionConfig(
            device=device,
            horizon=16,
            n_action_steps=8,
            crop_shape=(84, 84),
            pretrained_backbone_weights=None,
            input_features={
                "observation.image": PolicyFeature(type=FeatureType.VISUAL, shape=(3, 96, 96)),
                "observation.state": PolicyFeature(type=FeatureType.STATE, shape=(2,)),
            },
            output_features={"action": PolicyFeature(type=FeatureType.ACTION, shape=(2,))},
        )
        policy = DiffusionPolicy(cfg)
        stats = {
            "observation.image": {"mean": torch.full((3, 1, 1), 0.5), "std": torch.full((3, 1, 1), 0.5)},
            "observation.state": {"min": torch.zeros(2), "max": torch.full((2,), 512.0)},
            "action": {"min": torch.zeros(2), "max": torch.full((2,), 512.0)},
        }
        preprocessor, postprocessor = make_pre_post_processors(cfg, dataset_stats=stats)
    else:
        policy = DiffusionPolicy.from_pretrained(args.policy, revision=args.revision)
        policy.config.device = device
        preprocessor, postprocessor = make_pre_post_processors(
            policy.config,
            pretrained_path=args.policy,
            pretrained_revision=args.revision,
            preprocessor_overrides={"device_processor": {"device": device}},
        )
    policy.to(device)
    policy.eval()
    return policy, preprocessor, postprocessor


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    try:
        perturbation = ObsPerturbation(
            delay_steps=args.obs_delay,
            pixel_noise_std=args.obs_noise_std,
            proprio_noise_std=args.obs_proprio_noise_std,
            drop_prob=args.obs_drop_prob,
        )
    except ValueError as e:
        sys.exit(f"Invalid observation perturbation: {e}")
    if args.smoke:
        args.episodes, args.max_steps = 2, 40
    total_episodes = int(args.episodes)
    tag = run_tag(perturbation)
    if args.run_name:
        run_id = args.run_name
    elif args.smoke:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        smoke_tag = "smoke" if tag == "baseline" else f"smoke_{tag}"
        run_id = f"{run_name(MODEL_NAME, smoke_tag, args.seed, total_episodes)}_{stamp}"
    else:
        run_id = run_name(MODEL_NAME, tag, args.seed, total_episodes)
    run_dir = Path(args.out).resolve() / run_id
    csv_path = run_dir / "episodes.csv"
    cfg_path = run_dir / "eval_config.yaml"
    summary_path = run_dir / "summary.json"
    if csv_path.exists() and not args.resume:
        sys.exit(f"{run_dir} already has results. Add --resume to continue it, or pass a new --run-name.")

    # Everything that changes the result of an episode: --resume refuses to mix episodes of two settings.
    run_cfg = {
        "model_name": MODEL_NAME,
        "env": "pusht",
        "env_id": ENV_ID,
        "policy": "random_init" if args.random_init else args.policy,
        "revision": args.revision,
        "seed": int(args.seed),
        "episodes": total_episodes,
        "max_steps": int(args.max_steps),
        "obs_perturbation": perturbation.to_dict(),
    }
    completed: list[PolicyEpisodeResult] = []
    if cfg_path.exists():
        diff = config_diff(load_yaml(cfg_path) or {}, run_cfg)
        if diff:
            sys.exit(f"Cannot resume {run_dir}: config changed since the run started ({', '.join(diff)})")
        if csv_path.exists():
            completed = read_results(csv_path)
    elif csv_path.exists():
        sys.exit(f"Cannot resume {run_dir}: {csv_path} exists but {cfg_path} is missing")
    run_dir.mkdir(parents=True, exist_ok=True)
    save_yaml(run_cfg, cfg_path)
    todo = remaining_episodes(total_episodes, completed)
    log.info("Run %s -> %s", run_id, run_dir)
    if completed:
        log.info("Resuming: %d episode(s) already done, %d to run", len(completed), len(todo))
    if not todo and summary_path.exists() and json.loads(summary_path.read_text()).get("complete"):
        print(summary_path.read_text())
        print(f"All {total_episodes} episodes already done. CSV: {csv_path}")
        return

    # Heavy imports only from here, so --help works without the lerobot environment.
    import gym_pusht  # noqa: F401  (registers the environment)
    import gymnasium as gym
    import lerobot
    import numpy as np
    import torch
    from lerobot.envs.utils import preprocess_observation

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
        if device == "cpu":
            log.warning("No CUDA GPU visible to torch %s: running on the CPU, much slower", torch.__version__)
    t0 = time.time()
    policy, preprocessor, postprocessor = load_policy(args, device)
    load_time = time.time() - t0
    cfg = policy.config
    log.info(
        "Policy loaded in %.1fs on %s: %d observations in, %d actions predicted, %d executed per prediction",
        load_time,
        device,
        cfg.n_obs_steps,
        cfg.horizon,
        cfg.n_action_steps,
    )
    env = gym.make(ENV_ID, obs_type="pixels_agent_pos", max_episode_steps=int(args.max_steps))
    channel = ObservationChannel(perturbation)

    def act(seen: dict) -> np.ndarray:
        # Same path as lerobot's own evaluation: gym observation -> policy inputs -> normalization -> policy.
        observation = preprocess_observation(
            {PIXELS_KEY: np.asarray(seen[PIXELS_KEY]), STATE_KEY: np.asarray(seen[STATE_KEY], dtype=np.float32)}
        )
        with torch.inference_mode():
            action = postprocessor(policy.select_action(preprocessor(observation)))
        return action.squeeze(0).to("cpu").numpy()

    def write_summary(results: list[PolicyEpisodeResult]) -> dict:
        summary = summarize(results) | {
            "run_id": run_id,
            "complete": len(results) == total_episodes,
            "episodes_planned": total_episodes,
            "resumed_episodes": len(completed),
            "obs_perturbation": perturbation.to_dict(),
            "obs_frames_dropped": sum(r.obs_frames_dropped for r in results),
            "policy": run_cfg["policy"],
            "revision": args.revision,
            "n_obs_steps": int(cfg.n_obs_steps),
            "horizon": int(cfg.horizon),
            "n_action_steps": int(cfg.n_action_steps),
            "model_load_time_s": round(load_time, 1),
            "device": device,
            "gpu": torch.cuda.get_device_name(0) if device.startswith("cuda") else "none",
            "torch": torch.__version__,
            "lerobot": lerobot.__version__,
            "python": platform.python_version(),
            "wm_delay_robustness_commit": _git_commit(REPO_ROOT),
        }
        _write_json(summary, summary_path)
        return summary

    results = list(completed)
    for ep in todo:
        ep_seed = episode_seed(int(args.seed), ep)
        # The diffusion sampler draws its noise from torch's default generators: seed them per episode, so an
        # episode gives the same result whether or not the episodes before it ran in the same session.
        torch.manual_seed(ep_seed)
        np.random.seed(ep_seed % 2**32)
        policy.reset()
        rollout = run_episode(env, act, channel, ep_seed, int(args.max_steps))
        results.append(
            PolicyEpisodeResult(
                run_id=run_id,
                model=MODEL_NAME,
                env="pusht",
                seed=int(args.seed),
                episode=ep,
                episode_seed=ep_seed,
                success=rollout.success,
                reward=round(rollout.reward, 6),
                episode_time_s=round(rollout.episode_time_s, 3),
                obs_delay_steps=perturbation.delay_steps,
                obs_noise_std=perturbation.pixel_noise_std,
                obs_proprio_noise_std=perturbation.proprio_noise_std,
                obs_drop_prob=perturbation.drop_prob,
                obs_frames_dropped=rollout.frames_dropped,
                steps=rollout.steps,
                max_coverage=round(rollout.max_coverage, 6),
                final_coverage=round(rollout.final_coverage, 6),
            )
        )
        results.sort(key=lambda r: r.episode)
        write_csv(results, csv_path)
        summary = write_summary(results)
        log.info(
            "Episode %d: success=%s steps=%d max_coverage=%.3f time=%.1fs (%d/%d done)",
            ep,
            rollout.success,
            rollout.steps,
            rollout.max_coverage,
            rollout.episode_time_s,
            len(results),
            total_episodes,
        )
    env.close()
    if not todo:  # all episodes in the CSV but no final summary
        summary = write_summary(results)
    print(json.dumps(summary, indent=2))
    print(f"CSV: {csv_path}")


if __name__ == "__main__":
    main()
