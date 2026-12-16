"""Train the DreamerV3 world model offline on DINO-WM's Wall dataset (``wall_single``), for the CEM planner.

Protocol of DINO-WM's DreamerV3 baseline: same offline random trajectories as DINO-WM, no rewards, no actor-critic;
plans are then made by the same CEM planner as DINO-WM (``scripts/run_baseline.py --config
configs/wall_dreamerv3.yaml``). See ``src/wmdelay/dreamer_wm.py`` for the model and ``src/wmdelay/dreamer_data.py``
for the data handling.

Outputs, in ``--out``:

- ``model.pt``: weights, config and normalisation statistics (what planning needs), rewritten at every checkpoint;
- ``checkpoint.pt``: the same plus optimiser and random-generator states, to continue an interrupted run;
- ``train_log.csv`` (training losses) and ``val_log.csv`` (validation losses, and the imagination error of the dot
  position k = 1..7 model steps ahead), ``training_curve.png``;
- ``train_config.yaml`` and ``train_summary.json`` (steps, GPU hours per session, platform, commits).

Running the same command again continues from ``checkpoint.pt`` until ``train_steps`` is reached. ``--max-hours``
stops a session cleanly (Kaggle sessions end after 12 h).

Examples:
    python scripts/train_dreamer_wall.py --data-dir $JEPAWM_DSET/wall_single --out results/dreamerv3_wall_train_seed1
    python scripts/train_dreamer_wall.py --data-dir ... --out /tmp/smoke --smoke
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import os
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from wmdelay.config import load_yaml, save_yaml  # noqa: E402
from wmdelay.dreamer_data import (  # noqa: E402
    DreamerWallConfig,
    NormStats,
    sequence_actions,
    sequence_indices,
    split_trajectories,
)

log = logging.getLogger("train_dreamer_wall")

TRAIN_FIELDS = ["step", "train_hours", "loss", "image_loss", "proprio_loss", "kl", "dyn_loss", "rep_loss", "grad_norm"]
VAL_BATCHES = 4  # fixed validation batches (4 x 64 sequences), sampled once
EVAL_HORIZON = 6  # planner horizon on Wall: the open-loop error at this step is the headline validation number


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=str(REPO_ROOT / "configs/wall_dreamerv3_train.yaml"))
    p.add_argument("--data-dir", required=True, help="wall_single folder (states.pth, actions.pth, obses/)")
    p.add_argument("--out", required=True, help="run folder (created; reused to continue a run)")
    p.add_argument("--steps", type=int, help="override train_steps")
    p.add_argument("--seed", type=int, help="override the training seed")
    p.add_argument("--max-hours", type=float, default=0.0, help="stop this session after this long (0 = no limit)")
    p.add_argument("--checkpoint-minutes", type=float, default=20.0)
    p.add_argument("--log-every", type=int, default=250)
    p.add_argument("--eval-every", type=int, default=2000)
    p.add_argument("--max-trajectories", type=int, help="use only the first N trajectories (tests)")
    p.add_argument("--device", default="cuda:0")
    p.add_argument(
        "--dreamer-dir",
        default=os.environ.get("DREAMERV3_DIR", str(REPO_ROOT.parent / "dreamerv3-torch")),
        help="dreamerv3-torch checkout",
    )
    p.add_argument(
        "--jepa-wms-dir",
        default=os.environ.get("JEPA_WMS_DIR", str(REPO_ROOT.parent / "jepa-wms")),
        help="jepa-wms checkout (only for the render check)",
    )
    p.add_argument("--smoke", action="store_true", help="50 steps to check the install and measure the speed")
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


def _append_csv(path: Path, fields: list[str], row: dict) -> None:
    new = not path.exists()
    with open(path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        if new:
            writer.writeheader()
        writer.writerow(row)


def _frames_nchw(raw, torch):
    """One episode's frames as ``[F, 3, H, W]`` whatever their stored layout (``[F, H, W, 3]`` or ``[F, 3, H, W]``)."""
    x = torch.as_tensor(raw)
    if x.ndim != 4:
        raise ValueError(f"expected 4-D frames, got shape {tuple(x.shape)}")
    if x.shape[1] == 3:
        return x
    if x.shape[-1] == 3:
        return x.permute(0, 3, 1, 2)
    raise ValueError(f"cannot find the colour channel in frames of shape {tuple(x.shape)}")


def load_wall_data(data_dir: Path, cfg: DreamerWallConfig, device, max_trajectories: int | None):
    """Load ``wall_single`` like jepa-wms' ``WallDataset`` and convert the frames to the model's resolution.

    Returns ``images`` (uint8 tensor ``[N, F, S, S, 3]`` on ``device``), ``proprios [N, F, P]`` and
    ``actions [N, F - 1, 2]`` (NumPy, raw units), and the dataset's wall and door positions.
    """
    import torch

    from wmdelay.dreamer_wm import env_view, to_model_images

    states = torch.load(data_dir / "states.pth", map_location="cpu").float().numpy()
    actions = torch.load(data_dir / "actions.pth", map_location="cpu").float().numpy()
    walls = torch.load(data_dir / "wall_locations.pth", map_location="cpu")
    doors = torch.load(data_dir / "door_locations.pth", map_location="cpu")
    n = len(states) if not max_trajectories else min(max_trajectories, len(states))
    log.info("states %s, actions %s, using %d trajectories", states.shape, actions.shape, n)
    if states.shape[-1] < cfg.proprio_dim:
        raise ValueError(f"states have {states.shape[-1]} dims, need {cfg.proprio_dim}")
    images, num_frames = [], None
    for i in range(n):
        raw = torch.load(data_dir / "obses" / f"episode_{i:03d}.pth", map_location="cpu")
        frames = _frames_nchw(raw, torch).to(device)
        if i == 0:
            log.info("frames: stored shape %s, dtype %s, max %s", tuple(raw.shape), raw.dtype, float(raw.max()))
        f = min(frames.shape[0], states.shape[1], actions.shape[1] + 1)
        num_frames = f if num_frames is None else min(num_frames, f)
        small = to_model_images(env_view(frames[:f].float()), cfg.image_size)  # [F, S, S, 3] in 0..1, 8-bit steps
        images.append((small * 255).round().to(torch.uint8))
    images = torch.stack([im[:num_frames] for im in images])
    proprios = states[:n, :num_frames, : cfg.proprio_dim]
    actions = actions[:n, : num_frames - 1]
    gb = images.numel() / 1e9
    log.info("model frames %s (%.2f GB), %d frames per trajectory", tuple(images.shape), gb, num_frames)
    return images, proprios, actions, np.asarray(walls)[:n], np.asarray(doors)[:n]


def render_check(jepa_dir: Path, data_dir: Path, proprio0: np.ndarray, walls, doors) -> dict:
    """Compare the dataset's first frame with the planners' simulator rendered at the same dot position.

    The world model is trained on the dataset frames and plans on simulator frames, so they must look the same
    (same wall, door and dot rendering). Returns the numbers; never raises.
    """
    try:
        import torch

        sys.path.insert(0, str(jepa_dir))
        from evals.simu_env_planning.envs.wall_env.envs.wall import DotWall
        from evals.simu_env_planning.envs.wall_gym_wrap import DEFAULT_CFG

        env = DotWall(wall_config=DEFAULT_CFG)
        obs, _ = env.reset(location=torch.tensor(proprio0[:2], dtype=torch.float32))
        sim = obs["visual"].float()  # [3, 65, 65], 0..255
        raw = _frames_nchw(torch.load(data_dir / "obses" / "episode_000.pth", map_location="cpu"), torch)[0].float()
        if raw.max() <= 1.0:
            raw = raw * 255
        out = {
            "sim_shape": list(sim.shape),
            "data_shape": list(raw.shape),
            "env_wall_x": float(env.wall_x),
            "env_door_y": float(env.hole_y),
            "data_wall_x": [float(v) for v in np.unique(np.asarray(walls).reshape(-1))[:5]],
            "data_door_y": [float(v) for v in np.unique(np.asarray(doors).reshape(-1))[:5]],
        }
        if sim.shape == raw.shape:
            out["mean_abs_pixel_diff"] = float((sim - raw).abs().mean())
            out["max_abs_pixel_diff"] = float((sim - raw).abs().max())
        return out
    except Exception as e:  # informative only
        return {"error": repr(e)}


def main() -> None:
    args = parse_args()
    session_start = time.time()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    import torch

    from wmdelay.dreamer_wm import WallWorldModel, file_sha256, save_model

    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    ckpt_path, model_path = out / "checkpoint.pt", out / "model.pt"
    cfg_path, summary_path = out / "train_config.yaml", out / "train_summary.json"

    raw_cfg = load_yaml(args.config) or {}
    if args.steps is not None:
        raw_cfg["train_steps"] = args.steps
    if args.seed is not None:
        raw_cfg["seed"] = args.seed
    if args.smoke:
        raw_cfg["train_steps"] = 50
    cfg = DreamerWallConfig.from_mapping(raw_cfg)
    resuming = ckpt_path.exists()
    if resuming and cfg_path.exists():
        saved = DreamerWallConfig.from_mapping(load_yaml(cfg_path))
        diff = {k for k, v in saved.to_dict().items() if k != "train_steps" and cfg.to_dict()[k] != v}
        if diff:
            sys.exit(f"{out} was trained with another config ({', '.join(sorted(diff))}); use a new --out")
    save_yaml(cfg.to_dict(), cfg_path)

    device = torch.device(args.device if torch.cuda.is_available() or not args.device.startswith("cuda") else "cpu")
    if device.type != "cuda":
        log.warning("No CUDA GPU: training on %s (only for tests)", device)
    np_rng = np.random.default_rng(cfg.seed)
    torch.manual_seed(cfg.seed)

    data_dir = Path(args.data_dir)
    images, proprios, actions, walls, doors = load_wall_data(data_dir, cfg, device, args.max_trajectories)
    num_traj, num_frames = images.shape[:2]
    stats = NormStats.from_data(actions, proprios)
    norm_actions = stats.normalize_actions(actions).astype(np.float32)
    norm_proprios = torch.as_tensor(stats.normalize_proprios(proprios), dtype=torch.float32, device=device)
    proprio_std = torch.tensor(stats.proprio_std, dtype=torch.float32, device=device)
    train_ids, val_ids = split_trajectories(num_traj, cfg.val_fraction, cfg.split_seed)
    log.info("trajectories: %d train, %d validation", len(train_ids), len(val_ids))
    check = render_check(Path(args.jepa_wms_dir), data_dir, proprios[0, 0], walls, doors)
    log.info("render check (dataset frame vs simulator): %s", check)

    def make_batch(rng, ids, batch_size):
        traj, frames = sequence_indices(rng, ids, num_frames, cfg, batch_size)
        t_traj = torch.as_tensor(traj, device=device)[:, None]
        t_frames = torch.as_tensor(frames, device=device)
        is_first = torch.zeros(frames.shape, device=device)
        is_first[:, 0] = 1.0
        return {
            "image": images[t_traj, t_frames].float() / 255.0,
            "proprio": norm_proprios[t_traj, t_frames],
            "action": torch.as_tensor(sequence_actions(norm_actions, traj, frames, cfg.frameskip), device=device),
            "is_first": is_first,
        }

    val_rng = np.random.default_rng(0)
    val_ids_or_train = val_ids if len(val_ids) else train_ids
    val_batches = [make_batch(val_rng, val_ids_or_train, cfg.batch_size) for _ in range(VAL_BATCHES)]

    wm = WallWorldModel(cfg, device, args.dreamer_dir)
    opt = wm.make_optimizer()
    num_params = sum(p.numel() for p in wm.parameters())
    log.info("DreamerV3 world model: %.1fM parameters", num_params / 1e6)

    step, train_seconds, sessions = 0, 0.0, []
    if resuming:
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        wm.load_state_dict(ckpt["model"])
        opt._opt.load_state_dict(ckpt["optimizer"])
        opt._scaler.load_state_dict(ckpt["scaler"])
        step, train_seconds, sessions = ckpt["step"], ckpt["train_seconds"], ckpt["sessions"]
        np_rng.bit_generator.state = ckpt["np_rng"]
        torch.set_rng_state(ckpt["torch_rng"])
        if device.type == "cuda" and ckpt.get("cuda_rng") is not None:
            torch.cuda.set_rng_state(ckpt["cuda_rng"], device)
        log.info("Continuing %s from step %d (%.2f h of training so far)", out, step, train_seconds / 3600)

    session = {
        "started": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "platform": "kaggle" if Path("/kaggle").exists() else "colab" if "COLAB_RELEASE_TAG" in os.environ else "?",
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "start_step": step,
    }
    data_info = {
        "data_dir": str(data_dir),
        "states_sha256": file_sha256(data_dir / "states.pth"),
        "actions_sha256": file_sha256(data_dir / "actions.pth"),
        "trajectories": int(num_traj),
        "frames_per_trajectory": int(num_frames),
        "train_trajectories": len(train_ids),
        "val_trajectories": len(val_ids),
    }
    last_val: dict = {}

    def run_validation() -> dict:
        wm.eval()
        losses, errors = [], []
        with torch.no_grad():
            for batch in val_batches:
                losses.append(wm.loss(batch)[1])
                errors.append(wm.open_loop_proprio_error(batch, proprio_std))
        wm.train()
        err = torch.stack(errors).mean(0).cpu().numpy()
        row = {"step": step, "train_hours": round(train_seconds / 3600, 4)}
        row.update({f"val_{k}": float(np.mean([m[k] for m in losses])) for k in losses[0]})
        row.update({f"openloop_err_k{k + 1}": float(e) for k, e in enumerate(err)})
        _append_csv(out / "val_log.csv", list(row), row)
        log.info(
            "step %d: val loss %.2f, open-loop position error at k=%d: %.2f",
            step,
            row["val_loss"],
            EVAL_HORIZON,
            row.get(f"openloop_err_k{EVAL_HORIZON}", float("nan")),
        )
        return row

    def write_outputs(complete: bool) -> None:
        sess = dict(
            session,
            ended=datetime.now(timezone.utc).isoformat(timespec="seconds"),
            end_step=step,
            wall_hours=round((time.time() - session_start) / 3600, 3),
        )
        all_sessions = sessions + [sess]
        meta = {"step": step, "train_hours": train_seconds / 3600}
        save_model(model_path, wm, stats, meta)
        tmp = ckpt_path.with_name(ckpt_path.name + ".tmp")
        torch.save(
            {
                "model": wm.state_dict(),
                "optimizer": opt._opt.state_dict(),
                "scaler": opt._scaler.state_dict(),
                "step": step,
                "train_seconds": train_seconds,
                "sessions": all_sessions,
                "np_rng": np_rng.bit_generator.state,
                "torch_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
                "config": cfg.to_dict(),
                "stats": stats.to_dict(),
            },
            tmp,
        )
        os.replace(tmp, ckpt_path)
        summary = {
            "complete": complete,
            "steps": step,
            "train_steps": cfg.train_steps,
            "train_hours": round(train_seconds / 3600, 3),  # time in training steps only
            "session_hours": round(sum(s["wall_hours"] for s in all_sessions), 3),  # GPU time used, all sessions
            "seconds_per_step": round(train_seconds / max(step, 1), 4),
            "parameters": num_params,
            "sessions": all_sessions,
            "last_validation": last_val,
            "render_check": check,
            "data": data_info,
            "model_sha256": file_sha256(model_path),
            "torch": torch.__version__,
            "python": platform.python_version(),
            "wm_delay_robustness_commit": _git_commit(REPO_ROOT),
            "dreamerv3_torch_commit": _git_commit(Path(args.dreamer_dir)),
        }
        _write_json(summary, summary_path)
        plot_curves(out)

    last_ckpt = time.time()
    interval: list[dict] = []
    wm.train()
    stopped_early = False
    if not resuming:
        last_val = run_validation()
    while step < cfg.train_steps:
        t0 = time.time()
        batch = make_batch(np_rng, train_ids, cfg.batch_size)
        loss, metrics = wm.loss(batch)
        opt_metrics = opt(loss, wm.parameters())
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        train_seconds += time.time() - t0
        step += 1
        metrics["grad_norm"] = float(opt_metrics["model_grad_norm"])
        interval.append(metrics)
        if not np.isfinite(metrics["loss"]):
            write_outputs(complete=False)
            sys.exit(f"Loss is {metrics['loss']} at step {step}; stopped (checkpoint written).")
        if step % args.log_every == 0 or step == cfg.train_steps:
            row = {"step": step, "train_hours": round(train_seconds / 3600, 4)}
            row.update({k: float(np.mean([m[k] for m in interval])) for k in TRAIN_FIELDS[2:]})
            _append_csv(out / "train_log.csv", TRAIN_FIELDS, row)
            log.info("step %d/%d: loss %.2f (%.3f s/step)", step, cfg.train_steps, row["loss"], train_seconds / step)
            interval = []
        if step % args.eval_every == 0 or step == cfg.train_steps:
            last_val = run_validation()
        if time.time() - last_ckpt > args.checkpoint_minutes * 60:
            write_outputs(complete=False)
            last_ckpt = time.time()
        if args.max_hours and time.time() - session_start > args.max_hours * 3600:
            log.warning("--max-hours reached at step %d; run the same command again to continue", step)
            stopped_early = True
            break
    if args.smoke:
        projected = train_seconds / max(step, 1) * DreamerWallConfig.from_mapping(load_yaml(args.config)).train_steps
        log.info("smoke: %.3f s/step -> about %.1f h for the configured steps", train_seconds / step, projected / 3600)
    write_outputs(complete=step >= cfg.train_steps and not stopped_early)
    print(summary_path.read_text())


def plot_curves(out: Path) -> None:
    """``training_curve.png``: training loss, validation loss and open-loop position error against steps."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    train = list(csv.DictReader(open(out / "train_log.csv"))) if (out / "train_log.csv").exists() else []
    val = list(csv.DictReader(open(out / "val_log.csv"))) if (out / "val_log.csv").exists() else []
    if not train and not val:
        return
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9, 3.4))
    if train:
        ax1.plot([int(r["step"]) for r in train], [float(r["loss"]) for r in train], color="#257de0", label="train")
    if val:
        val_steps = [int(r["step"]) for r in val]
        ax1.plot(val_steps, [float(r["val_loss"]) for r in val], color="#f47230", label="validation")
        key = f"openloop_err_k{EVAL_HORIZON}"
        if key in val[0]:
            ax2.plot([int(r["step"]) for r in val], [float(r[key]) for r in val], color="#f47230", marker="o", ms=3)
    ax1.set_yscale("log")
    ax1.set_xlabel("step")
    ax1.set_ylabel("world-model loss")
    ax1.legend(frameon=False)
    ax2.axhline(4.5, color="#666666", lw=0.8, ls="--")
    ax2.set_xlabel("step")
    ax2.set_ylabel(f"position error after {EVAL_HORIZON} imagined steps")
    for ax in (ax1, ax2):
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out / "training_curve.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
