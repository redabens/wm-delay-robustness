"""Plan with a world model (Wall, PointMaze or Push-T) and save one CSV row per episode.

The world model is a pretrained jepa-wms model (DINO-WM, JEPA-WM: inference only) or, with
``configs/wall_dreamerv3.yaml``, the DreamerV3 world model trained by ``scripts/train_dreamer_wall.py``. Both plan with
jepa-wms' CEM planner and evaluator, with the same settings. Needs a CUDA GPU (jepa-wms' planning agent assumes one).

The observations given to the planner can be delayed, noisy or dropped (``--obs-*`` options, see
``src/wmdelay/perturb.py``), and ``--replan-every`` makes the agent replan during the episode. Without these
options the run is the clean week-1 baseline. ``--delay-compensation`` makes the agent catch up on the delay in
imagination before each plan (``src/wmdelay/compensation.py``), and ``--replan-on-surprise`` makes it replan early
when its prediction and the received observation disagree (``src/wmdelay/surprise.py``). For the week-6 video,
``--only-episodes`` replays chosen episodes of a run with their usual seeds and ``--save-trajectory`` records the true
and the seen position at every simulator step (``src/wmdelay/trajectory.py``).

Each episode is seeded on its own, and the CSV is rewritten after every episode, so an interrupted run can be
continued with ``--resume``: finished episodes are skipped and the summary covers all of them.

Examples:
    python scripts/run_baseline.py --config configs/wall_dino_wm_baseline.yaml --episodes 10 --seed 1 --resume
    python scripts/run_baseline.py --replan-every 2 --obs-delay 4 --episodes 10 --seed 1 --resume
    python scripts/run_baseline.py --replan-every 2 --obs-delay 4 --delay-compensation spread --resume
    python scripts/run_baseline.py --replan-every 2 --replan-on-surprise log --seed 101 --episodes 5 --resume
    python scripts/run_baseline.py --replan-every 2 --obs-delay 4 --replan-on-surprise 0.42 --resume
    python scripts/run_baseline.py --config configs/wall_dreamerv3.yaml --checkpoint <train run>/model.pt --resume
    python scripts/run_baseline.py --config configs/wall_jepa_wm.yaml --seed 1 --episodes 10 --only-episodes 4 \
        --replan-every 2 --obs-delay 4 --save-trajectory --run-name video_jepa_wm_wall_replan2_delay4_seed1_ep4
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

from wmdelay.checkpoint import load_completed, remaining_episodes, run_name  # noqa: E402
from wmdelay.chunking import patch_planner_cost, patch_planner_cost_function  # noqa: E402
from wmdelay.compensation import MODES as COMPENSATION_MODES  # noqa: E402
from wmdelay.compensation import DelayCompensator, patch_agent_plan  # noqa: E402
from wmdelay.config import build_run_config, episode_seed, load_yaml, save_yaml  # noqa: E402
from wmdelay.perturb import (  # noqa: E402
    ObservationChannel,
    ObsPerturbation,
    PerturbedObservationEnv,
    patch_set_episode,
    run_tag,
)
from wmdelay.results import EpisodeResult, summarize, write_csv  # noqa: E402
from wmdelay.surprise import (  # noqa: E402
    SurpriseReplanner,
    parse_trigger,
    patch_agent_surprise,
    read_checks,
    write_checks,
)
from wmdelay.trajectory import TrajectoryRecorder  # noqa: E402

log = logging.getLogger("run_baseline")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=str(REPO_ROOT / "configs/wall_dino_wm_baseline.yaml"))
    p.add_argument("--episodes", type=int, help="override the number of episodes")
    p.add_argument("--seed", type=int, help="override the seed")
    p.add_argument(
        "--out",
        default=str(REPO_ROOT / "results"),
        help="parent directory for run outputs (e.g. a mounted Google Drive folder)",
    )
    p.add_argument(
        "--run-name",
        help="name of the run directory (default: <model>_baseline_seed<S>_ep<N>; smoke runs add a timestamp)",
    )
    p.add_argument(
        "--resume",
        action="store_true",
        help="if the run directory already has results, skip the finished episodes (the config must match)",
    )
    p.add_argument(
        "--jepa-wms-dir",
        default=os.environ.get("JEPA_WMS_DIR", str(REPO_ROOT.parent / "jepa-wms")),
        help="path to the facebookresearch/jepa-wms checkout",
    )
    g = p.add_argument_group("DreamerV3 (configs/wall_dreamerv3.yaml)")
    g.add_argument("--checkpoint", help="model.pt written by scripts/train_dreamer_wall.py (overrides the config)")
    g.add_argument("--planning-objective", help="DreamerV3 planning cost: goal_posterior, feat_l2 or proprio_l2")
    g.add_argument(
        "--dreamer-dir",
        default=os.environ.get("DREAMERV3_DIR", str(REPO_ROOT.parent / "dreamerv3-torch")),
        help="path to the dreamerv3-torch checkout",
    )
    p.add_argument(
        "--cem-chunk-size",
        type=int,
        default=50,
        help="CEM candidates scored per forward pass (same results, less GPU memory); 0 = all at once",
    )
    g = p.add_argument_group("replanning and observation perturbations (default: the clean baseline)")
    g.add_argument(
        "--replan-every",
        type=int,
        help="planned actions executed before replanning (planner.num_act_stepped; Wall upstream: 6 = no replanning)",
    )
    g.add_argument("--obs-delay", type=int, help="observation delay, in simulator steps (5 per planned action)")
    g.add_argument("--obs-noise-std", type=float, help="Gaussian pixel noise std, on the 0..255 scale")
    g.add_argument("--obs-proprio-noise-std", type=float, help="Gaussian noise std on the proprio vector")
    g.add_argument("--obs-drop-prob", type=float, help="probability that a frame is lost (previous one shown again)")
    g.add_argument(
        "--delay-compensation",
        choices=COMPENSATION_MODES,
        help="roll the world model forward over the actions sent since the observation before planning: "
        "spread or zero padding of a partial action block (default: none)",
    )
    g.add_argument(
        "--replan-on-surprise",
        metavar="log|THRESHOLD",
        help="follow each plan one action at a time (at most --replan-every actions) and replan early when the "
        "latent distance between the model's prediction and the received observation exceeds THRESHOLD; 'log' "
        "only records the distances (to set the threshold), the agent then plans as with --replan-every",
    )
    p.add_argument(
        "--only-episodes",
        type=int,
        nargs="+",
        metavar="I",
        help="run only these episode indices (0-based) of the run, each with its usual episode seed, so the result "
        "is the one the full run gets (week-6 video); combine with --run-name",
    )
    p.add_argument(
        "--save-trajectory",
        action="store_true",
        help="also write trajectory.csv and trajectory_layout.json: true position, position the planner saw and "
        "action at every simulator step (see src/wmdelay/trajectory.py)",
    )
    p.add_argument(
        "--smoke",
        action="store_true",
        help="1 episode with a tiny planner, to check the install in about a minute",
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


def _seed_episode(agent, seed: int) -> None:
    """Reset every RNG the planner uses, so an episode's result does not depend on the episodes run before it."""
    from evals.simu_env_planning.planning.utils import set_seed

    set_seed(seed)  # python, numpy, torch (CPU and CUDA default generators)
    agent.local_generator.manual_seed(seed)
    agent.local_gpu_generator.manual_seed(seed)  # the same object is used by the CEM planner


def _load_goal_dataset(cfg, preprocessor, normalize_action: bool = True):
    """Validation trajectories that jepa-wms samples start and goal states from (``goal_source: dset``, Push-T).

    Upstream builds them with ``evals.utils.make_datasets``, which also loads the training split and data loaders;
    only the validation trajectories are used by the evaluator, so only they are loaded here.
    """
    task = str(cfg.task_specification.task)
    if not task.startswith("pusht-"):
        sys.exit(f"goal_source {cfg.task_specification.goal_source!r} is only supported for Push-T here, not {task}")
    from app.plan_common.datasets.pusht_dset import PushTDataset

    root = Path(os.environ.get("JEPAWM_DSET", "")) / "pusht_noise" / "val"
    if not (root / "states.pth").exists():
        sys.exit(
            f"Push-T validation trajectories not found in {root}. Set JEPAWM_DSET and download them with "
            "jepa-wms' src/scripts/download_data.py --dataset pusht"
        )
    return PushTDataset(
        n_rollout=None,
        transform=preprocessor.transform,
        data_path=str(root),
        normalize_action=normalize_action,
        with_velocity=True,
    )


def _init_single_process_group() -> None:
    """jepa-wms calls torch.distributed (barrier, world size) even on one GPU."""
    import torch.distributed as dist

    if dist.is_initialized():
        return
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", "29517")
    dist.init_process_group(backend="gloo", rank=0, world_size=1)


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    run_cfg = load_yaml(args.config)
    if args.seed is not None:
        run_cfg["seed"] = args.seed
    if args.episodes is not None:
        run_cfg["episodes"] = args.episodes
    if args.replan_every is not None:
        run_cfg["replan_every"] = args.replan_every
    pert_cfg = dict(run_cfg.get("obs_perturbation") or {})
    for key, value in (
        ("delay_steps", args.obs_delay),
        ("pixel_noise_std", args.obs_noise_std),
        ("proprio_noise_std", args.obs_proprio_noise_std),
        ("drop_prob", args.obs_drop_prob),
    ):
        if value is not None:
            pert_cfg[key] = value
    try:
        perturbation = ObsPerturbation.from_mapping(pert_cfg)
    except ValueError as e:
        sys.exit(f"Invalid observation perturbation: {e}")
    run_cfg["obs_perturbation"] = perturbation.to_dict()
    if args.delay_compensation is not None:
        run_cfg["delay_compensation"] = args.delay_compensation
    compensation = run_cfg.get("delay_compensation") or "none"
    if compensation not in COMPENSATION_MODES:
        sys.exit(f"Invalid delay_compensation {compensation!r}: choose one of {COMPENSATION_MODES}")
    if args.replan_on_surprise is not None:
        try:
            mode, threshold = parse_trigger(args.replan_on_surprise)
        except ValueError as e:
            sys.exit(f"Invalid --replan-on-surprise: {e}")
        run_cfg["replan_trigger"] = {"mode": mode, "threshold": threshold}
    trigger_mode = (run_cfg.get("replan_trigger") or {}).get("mode", "none")
    tag = run_tag(perturbation, run_cfg.get("replan_every"), compensation, trigger_mode)
    model_type = run_cfg.get("model_type", "jepa_wms")
    if model_type not in ("jepa_wms", "dreamerv3"):
        sys.exit(f"Unknown model_type {model_type!r} in {args.config}")
    dreamer_ckpt = None
    if model_type == "dreamerv3":
        from wmdelay.dreamer_wm import file_sha256  # needs torch, which the planning environment has

        if args.checkpoint:
            run_cfg["checkpoint"] = args.checkpoint
        if args.planning_objective:
            run_cfg["planning_objective"] = args.planning_objective
        dreamer_ckpt = Path(run_cfg.get("checkpoint") or "")
        if not dreamer_ckpt.is_absolute():
            dreamer_ckpt = REPO_ROOT / dreamer_ckpt
        if not dreamer_ckpt.is_file():
            sys.exit(f"DreamerV3 checkpoint not found: {dreamer_ckpt} (train it, then pass --checkpoint)")
        # Recorded in eval_config.yaml, so --resume refuses to mix episodes of two checkpoints or objectives.
        run_cfg["overrides"] = {
            **(run_cfg.get("overrides") or {}),
            "dreamerv3": {
                "checkpoint_sha256": file_sha256(dreamer_ckpt),
                "planning_objective": run_cfg.get("planning_objective", "goal_posterior"),
            },
        }
    if args.smoke:
        run_cfg["episodes"] = 1
        run_cfg.setdefault("overrides", {})
        run_cfg["overrides"] = {
            **(run_cfg["overrides"] or {}),
            "planner.iterations": 2,
            "planner.num_samples": 10,
            "planner.num_elites": 2,
        }

    jepa_dir = Path(args.jepa_wms_dir).resolve()
    if not (jepa_dir / "hubconf.py").exists():
        sys.exit(f"jepa-wms checkout not found at {jepa_dir} (set --jepa-wms-dir or JEPA_WMS_DIR)")

    total_episodes = int(run_cfg["episodes"])
    if args.run_name:
        run_id = args.run_name
    elif args.smoke:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        smoke_tag = "smoke" if tag == "baseline" else f"smoke_{tag}"
        run_id = f"{run_name(run_cfg['model_name'], smoke_tag, run_cfg['seed'], total_episodes)}_{stamp}"
    else:
        run_id = run_name(run_cfg["model_name"], tag, run_cfg["seed"], total_episodes)
    run_dir = Path(args.out).resolve() / run_id
    if (run_dir / "episodes.csv").exists() and not args.resume:
        sys.exit(f"{run_dir} already has results. Add --resume to continue it, or pass a new --run-name.")
    try:
        eval_cfg = build_run_config(run_cfg, jepa_dir, out_dir=run_dir)
    except ValueError as e:
        sys.exit(f"Invalid run config: {e}")
    run_dir.mkdir(parents=True, exist_ok=True)
    try:
        completed = load_completed(run_dir, eval_cfg)
    except ValueError as e:
        sys.exit(f"Cannot resume {run_dir}: {e}")
    todo = remaining_episodes(total_episodes, completed)
    if args.only_episodes:
        bad = sorted(set(args.only_episodes) - set(range(total_episodes)))
        if bad:
            sys.exit(f"--only-episodes {bad}: the run has episodes 0 to {total_episodes - 1}")
        todo = [ep for ep in todo if ep in set(args.only_episodes)]
    eval_cfg_path = run_dir / "eval_config.yaml"
    save_yaml(eval_cfg, eval_cfg_path)
    log.info("Run %s -> %s", run_id, run_dir)
    if completed:
        log.info("Resuming: %d episode(s) already done, %d to run", len(completed), len(todo))
    summary_path = run_dir / "summary.json"
    if not todo and summary_path.exists() and json.loads(summary_path.read_text()).get("complete"):
        print(summary_path.read_text())
        print(f"All {total_episodes} episodes already done. CSV: {run_dir / 'episodes.csv'}")
        return

    # Heavy imports only from here, so --help works without the jepa-wms environment.
    sys.path.insert(0, str(jepa_dir))
    os.chdir(jepa_dir)
    import torch
    from omegaconf import OmegaConf

    if not torch.cuda.is_available():
        sys.exit("No CUDA GPU found. On Colab: Runtime > Change runtime type > GPU. On Kaggle: Accelerator > GPU.")

    from evals.simu_env_planning.envs.init import make_env
    from evals.simu_env_planning.planning.common.parser import parse_cfg
    from evals.simu_env_planning.planning.gc_agent import GC_Agent
    from evals.simu_env_planning.planning.plan_evaluator import PlanEvaluator
    from evals.simu_env_planning.planning.utils import set_seed

    model_meta: dict = {}  # DreamerV3 checkpoint metadata (training step), filled when the model is loaded

    def write_summary(results: list[EpisodeResult], load_time: float) -> dict:
        summary = summarize(results) | {
            "run_id": run_id,
            "complete": len(results) == total_episodes,
            "episodes_planned": total_episodes,
            "resumed_episodes": len(completed),
            "planner_seeding": "per_episode",
            "model_load_time_s": round(load_time, 1),
            "cem_chunk_size": args.cem_chunk_size,
            "num_act_stepped": int(eval_cfg["planner"]["num_act_stepped"]),
            "obs_perturbation": perturbation.to_dict(),
            "obs_frames_dropped": sum(r.obs_frames_dropped for r in results),
            "delay_compensation": compensation,
            "compensated_steps": sum(r.compensated_steps for r in results),
            "replan_trigger": trigger_mode,
            "surprise_threshold": (eval_cfg.get("replan_trigger") or {}).get("threshold"),
            "plan_calls": sum(r.plan_calls for r in results),
            "surprise_replans": sum(r.surprise_replans for r in results),
            # Peak of the latest session only, when the run was resumed.
            "peak_gpu_memory_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2),
            "gpu": torch.cuda.get_device_name(0),
            "torch": torch.__version__,
            "python": platform.python_version(),
            "jepa_wms_commit": _git_commit(jepa_dir),
            "wm_delay_robustness_commit": _git_commit(REPO_ROOT),
        }
        if model_type == "dreamerv3":
            summary |= {
                "model_checkpoint": str(dreamer_ckpt),
                "model_sha256": eval_cfg["dreamerv3"]["checkpoint_sha256"],
                "model_train_step": model_meta.get("step"),
                "planning_objective": eval_cfg["dreamerv3"]["planning_objective"],
                "dreamerv3_torch_commit": _git_commit(Path(args.dreamer_dir)),
            }
        _write_json(summary, summary_path)
        return summary

    csv_path = run_dir / "episodes.csv"
    results: list[EpisodeResult] = list(completed)
    if not todo:  # all episodes in the CSV but no final summary (crash right after the last episode)
        summary = write_summary(results, load_time=0.0)
        print(json.dumps(summary, indent=2))
        print(f"CSV: {csv_path}")
        return

    _init_single_process_group()
    torch.backends.cudnn.benchmark = True

    t0 = time.time()
    if model_type == "dreamerv3":
        from wmdelay.dreamer_wm import load_planning_model

        model, preprocessor, meta = load_planning_model(
            dreamer_ckpt, "cuda:0", eval_cfg["dreamerv3"]["planning_objective"], args.dreamer_dir
        )
        model_meta.update(meta)
    else:
        import hubconf

        model, preprocessor = hubconf._load_model_with_config(
            str(eval_cfg_path), model_name=run_cfg["model_name"], device="cuda:0", pretrained=True
        )
    load_time = time.time() - t0
    log.info("Model loaded in %.1fs", load_time)

    # Same setup as evals.simu_env_planning.eval.main_distributed_episodes_eval, for one process.
    eval_cfg["frameskip"] = eval_cfg["model_kwargs"]["data"]["custom"]["frameskip"]
    eval_cfg["work_dir"] = str(run_dir / "episodes")
    cfg = parse_cfg(OmegaConf.create(eval_cfg))
    set_seed(cfg.meta.seed)
    cfg.rank, cfg.world_size, cfg.device = 0, 1, "cuda:0"
    cfg.num_active_gpus, cfg.active_ranks = 1, [0]
    cfg.action_ratio = 1 if cfg.planner.repeat_actskip else cfg.frameskip // model.action_skip
    cfg.local_seed = cfg.meta.seed
    make_env(cfg)  # sets max_episode_steps / action dims on cfg, as upstream does
    # Wall and PointMaze draw random start and goal states; Push-T takes them from validation trajectories.
    dset = None
    if cfg.task_specification.goal_source in ("dset", "random_action"):
        custom = eval_cfg["model_kwargs"]["data"]["custom"]
        dset = _load_goal_dataset(cfg, preprocessor, bool(custom.get("normalize_action", True)))
        log.info("Goal dataset: %d validation trajectories", len(dset))
    agent = GC_Agent(cfg, model, dset=dset, preprocessor=preprocessor)
    if model_type == "dreamerv3":
        patch_planner_cost(agent.planner, model.planning_cost, args.cem_chunk_size)
    else:
        patch_planner_cost_function(agent.planner, args.cem_chunk_size)
    # The planner sees the world through this channel; goals and success checks use the true simulator.
    # With no perturbation the channel passes observations through unchanged.
    recorder = None
    if args.save_trajectory:
        recorder = TrajectoryRecorder()
        recorder.load(run_dir, {r.episode for r in completed})
    env = PerturbedObservationEnv(make_env(cfg), ObservationChannel(perturbation), recorder)
    evaluator = PlanEvaluator(cfg, agent)
    patch_set_episode(evaluator, env)
    compensator = None
    if compensation != "none":
        if model.action_skip != 1 or cfg.planner.repeat_actskip:
            sys.exit("--delay-compensation assumes one world-model action = frameskip simulator actions (Wall)")
        # The agent rolls its world model forward over the actions sent since the observation it sees.
        compensator = DelayCompensator(
            model, preprocessor, env.actions_since_observation, frameskip=int(cfg.frameskip), padding=compensation
        )
        patch_agent_plan(agent, compensator)
    replanner = None
    checks_path = run_dir / "surprise_checks.csv"
    if trigger_mode != "none":
        if model.action_skip != 1 or cfg.planner.repeat_actskip:
            sys.exit("--replan-on-surprise assumes one world-model action = frameskip simulator actions (Wall)")
        # Applied after the compensation: checks see the received observation, new plans start from the present.
        replanner = SurpriseReplanner(
            model,
            preprocessor,
            env,
            frameskip=int(cfg.frameskip),
            max_actions=int(cfg.planner.num_act_stepped),
            mode=trigger_mode,
            threshold=eval_cfg["replan_trigger"]["threshold"],
            alpha=float(eval_cfg["planner"].get("planning_objective", {}).get("alpha", 1.0)),
        )
        if checks_path.exists():  # keep the checks of the episodes already done (--resume)
            done = {r.episode for r in completed}
            replanner.checks = [c for c in read_checks(checks_path) if c.episode in done]
        patch_agent_surprise(agent, replanner)
    log.info(
        "Replanning every %d planned action(s); observations: %s; delay compensation: %s; replan on surprise: %s",
        cfg.planner.num_act_stepped,
        perturbation,
        compensation,
        trigger_mode if trigger_mode != "on" else f"on, threshold {eval_cfg['replan_trigger']['threshold']:.6g}",
    )

    for ep in todo:
        _seed_episode(agent, episode_seed(int(cfg.local_seed), ep))
        if compensator is not None:
            compensator.reset()
        if replanner is not None:
            replanner.reset(ep)
        if recorder is not None:
            recorder.begin(ep)
        start = time.time()
        out = evaluator.eval(cfg, agent, env, task_idx=0, ep=ep)
        torch.cuda.synchronize()
        elapsed = time.time() - start
        _expert_success, success, reward, _sd, observed_end_distance = out[:5]
        # jepa-wms' end_distance (out[4]) compares the goal with the last observation the planner saw, which is
        # delayed or noisy here. state_dist (out[8]) uses the true simulator state, like the success check.
        end_distance = out[8]
        results.append(
            EpisodeResult(
                run_id=run_id,
                model=run_cfg["model_name"],
                env=run_cfg.get("env", "wall"),
                seed=int(cfg.meta.seed),
                episode=ep,
                episode_seed=episode_seed(int(cfg.local_seed), ep),
                success=bool(success),
                end_distance=float(end_distance),
                observed_end_distance=float(observed_end_distance),
                reward=float(reward),
                episode_time_s=round(elapsed, 3),
                planner=str(cfg.planner.planner_name),
                horizon=int(cfg.planner.horizon),
                num_samples=int(cfg.planner.num_samples),
                iterations=int(cfg.planner.iterations),
                obs_delay_steps=perturbation.delay_steps,
                obs_noise_std=perturbation.pixel_noise_std,
                obs_proprio_noise_std=perturbation.proprio_noise_std,
                obs_drop_prob=perturbation.drop_prob,
                obs_frames_dropped=env.channel.dropped,
                num_act_stepped=int(cfg.planner.num_act_stepped),
                delay_compensation=compensation,
                compensated_steps=compensator.compensated_steps if compensator is not None else 0,
                replan_trigger=trigger_mode,
                plan_calls=replanner.plan_calls if replanner is not None else 0,
                surprise_replans=replanner.surprise_replans if replanner is not None else 0,
            )
        )
        results.sort(key=lambda r: r.episode)
        if replanner is not None:  # before episodes.csv: a resumed run never misses the checks of a done episode
            write_checks(sorted(replanner.checks, key=lambda c: (c.episode, c.sim_step)), checks_path)
        if recorder is not None:  # before episodes.csv, like the surprise checks
            recorder.write(run_dir)
        write_csv(results, csv_path)  # rewrite after each episode: survives a Colab disconnect
        summary = write_summary(results, load_time)
        log.info(
            "Episode %d: success=%s time=%.1fs end_dist=%.3f (%d/%d done)",
            ep,
            bool(success),
            elapsed,
            float(end_distance),
            len(results),
            total_episodes,
        )
        if replanner is not None:
            log.info(
                "Plans in episode %d: %d, of which %d after a surprise",
                ep,
                replanner.plan_calls,
                replanner.surprise_replans,
            )

    print(json.dumps(summary, indent=2))
    print(f"CSV: {csv_path}")


if __name__ == "__main__":
    main()
