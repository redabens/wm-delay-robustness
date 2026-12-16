"""Diagnose why the DreamerV3 world model fails to plan on Wall (0/10 in the first Kaggle run).

Loads a trained ``model.pt`` (``scripts/train_dreamer_wall.py``) and the ``wall_single`` dataset, and runs five
checks that separate the possible causes. No training, no planner from jepa-wms: everything here is direct calls to
the model and to the Wall simulator (``DotWall``), so each number has one explanation.

0. ``dynamics``: does replaying the dataset's actions in ``DotWall`` give the dataset's states? Least-squares step
   scale between stored actions and state changes (at lags -1, 0, +1), and replay error after 1 to 30 steps.
1. ``render``: are the simulator frames the planner sees the same as the dataset frames the model was trained on?
   Pixel difference at the model's 64 x 64 resolution between the dataset frame ``t`` and the simulator drawn at
   ``states[t]`` (and at ``states[t + 1]``, to catch an off-by-one between frames and states), and the dot position
   read from the dataset frame against ``states[t]``.
2. ``posterior``: does the model know where the dot is after one frame? Position decoded from the posterior of the
   first frame, from the dataset frame and from the simulator frame.
3. ``open_loop``: does the model use the actions? Error of the imagined position ``k`` model steps ahead, on
   validation sequences, with the true actions, with zero actions, with the actions of another sequence, and for
   "the dot does not move".
4. ``sim_vs_model``: is the model still right for the actions CEM tries? Same error, but for random action sequences
   drawn like CEM's first iteration (independent normalised Gaussians), simulated in ``DotWall``.
5. ``cost_ranking``: does each planning cost prefer the action sequences that really get closer to the goal? From
   validation start frames, with the frame 6 model steps later as the goal, 300 candidates (the true actions and
   299 random ones) are scored by each cost and simulated; reported: the Spearman correlation between the cost and
   the real final distance to the goal, the rank of the true actions, and the real final distance of the
   candidate each cost likes best.

Writes ``diagnosis.json`` and prints a summary. Needs the Python 3.10 environment of ``scripts/setup_env.sh`` with
``WITH_DREAMERV3=1``.

Example:
    python scripts/diagnose_dreamer_wall.py --checkpoint results/dreamerv3_wall_train_seed1/model.pt \\
        --data-dir $JEPAWM_DSET/wall_single --out results/dreamerv3_wall_diagnosis_seed1
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import logging
import os
import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from wmdelay.dreamer_data import (  # noqa: E402
    sequence_actions,
    sequence_indices,
    split_trajectories,
)

log = logging.getLogger("diagnose_dreamer_wall")
COSTS = ("goal_posterior", "feat_l2", "proprio_l2")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", required=True, help="model.pt written by scripts/train_dreamer_wall.py")
    p.add_argument("--data-dir", required=True, help="wall_single folder (states.pth, actions.pth, obses/)")
    p.add_argument("--out", required=True, help="output folder for diagnosis.json")
    p.add_argument("--jepa-wms-dir", default=os.environ.get("JEPA_WMS_DIR", str(REPO_ROOT.parent / "jepa-wms")))
    p.add_argument("--dreamer-dir", default=os.environ.get("DREAMERV3_DIR"))
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--max-trajectories", type=int, help="load only the first N trajectories (tests)")
    p.add_argument("--sequences", type=int, default=256, help="validation sequences for checks 2-4")
    p.add_argument("--cost-windows", type=int, default=32, help="start/goal pairs for check 5")
    p.add_argument("--candidates", type=int, default=300, help="action sequences per start/goal pair in check 5")
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def _load_train_module():
    path = REPO_ROOT / "scripts" / "train_dreamer_wall.py"
    spec = importlib.util.spec_from_file_location("train_dreamer_wall", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class Simulator:
    """``DotWall`` positions only: the same transition and wall collisions as the planner's environment."""

    def __init__(self, jepa_dir: Path):
        import torch

        sys.path.insert(0, str(jepa_dir))
        from evals.simu_env_planning.envs.wall_env.envs.wall import DotWall
        from evals.simu_env_planning.envs.wall_gym_wrap import DEFAULT_CFG

        self.torch = torch
        self.env = DotWall(wall_config=DEFAULT_CFG)
        self.env.reset(location=torch.zeros(2))

    def frame(self, position: np.ndarray):
        """Simulator frame ``[3, 65, 65]`` (0..255) with the dot at ``position``."""
        obs, _ = self.env.reset(location=self.torch.tensor(position, dtype=self.torch.float32))
        return obs["visual"].float().cpu()

    def rollout(self, start: np.ndarray, sim_actions: np.ndarray) -> np.ndarray:
        """Positions after each simulator action, ``[T, 2]``, from ``start`` with ``sim_actions [T, 2]``."""
        torch = self.torch
        self.env.dot_position = torch.tensor(start, dtype=torch.float32)
        out = np.empty((len(sim_actions), 2), dtype=np.float32)
        for t, a in enumerate(sim_actions):
            self.env.dot_position = self.env._calculate_next_position(torch.tensor(a, dtype=torch.float32))
            out[t] = self.env.dot_position.cpu().numpy()
        return out


def dot_position(image_hw3: np.ndarray, size: int) -> np.ndarray:
    """Dot centre ``(x, y)`` in simulator units (65 px) from a model image ``[S, S, 3]`` in 0..1 (red dot on white).

    The dot lowers the green channel; walls are black in every channel and are left out.
    """
    red = image_hw3[..., 0]
    weight = np.clip(red - image_hw3[..., 1], 0, None)  # dot: red high, green low; walls and background: ~0
    weight = np.where(weight > 0.3 * weight.max(), weight, 0)
    ys, xs = np.mgrid[0:size, 0:size]
    scale = 65 / size
    total = weight.sum() + 1e-8
    return np.array([(xs * weight).sum() / total, (ys * weight).sum() / total]) * scale + (scale - 1) / 2


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    import torch

    from wmdelay.dreamer_wm import env_view, load_planning_model, to_model_images

    t0 = time.time()
    device = torch.device(args.device if torch.cuda.is_available() or not args.device.startswith("cuda") else "cpu")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)

    model, pre, meta = load_planning_model(args.checkpoint, device, "goal_posterior", args.dreamer_dir)
    wm, cfg, stats = model.wm, model.wm.cfg, pre.stats
    log.info("model: step %s, %s", meta.get("step"), cfg.to_dict())

    train = _load_train_module()
    images, proprios, actions, _, _ = train.load_wall_data(Path(args.data_dir), cfg, device, args.max_trajectories)
    num_traj, num_frames = images.shape[:2]
    _, val_ids = split_trajectories(num_traj, cfg.val_fraction, cfg.split_seed)
    if not len(val_ids):
        val_ids = np.arange(num_traj)
    norm_actions = stats.normalize_actions(actions).astype(np.float32)
    p_mean = torch.tensor(stats.proprio_mean, dtype=torch.float32, device=device)
    p_std = torch.tensor(stats.proprio_std, dtype=torch.float32, device=device)
    sim = Simulator(Path(args.jepa_wms_dir))
    size, fs, A = cfg.image_size, cfg.frameskip, cfg.sim_action_dim
    report: dict = {"checkpoint": str(args.checkpoint), "model_step": meta.get("step")}
    report["val_trajectories"] = len(val_ids)

    def model_image(frame_chw):  # simulator frame [3, 65, 65] 0..255 -> model image [S, S, 3] 0..1 (8-bit steps)
        return (to_model_images(env_view(frame_chw[None].to(device)), size)[0] * 255).round() / 255

    def posterior(img, prop):  # img [B, S, S, 3] 0..1, prop [B, P] raw -> posterior state
        embed = wm.embed(img[:, None], ((prop - p_mean) / p_std)[:, None])[:, 0]
        return model._observe_first(embed)

    def decode(state):  # -> raw positions [B, P]
        return model.decode_proprio(model._feat(state)) * p_std + p_mean

    # ----- 0. dataset dynamics vs simulator -----
    # How far does the dot move per stored action in the data, and does replaying the stored actions in DotWall
    # reproduce the stored states? DotWall moves the dot by 2 x action per step (then wall collisions).
    delta = proprios[:, 1:] - proprios[:, :-1]  # [N, F-1, P]: state t -> t+1
    dyn: dict = {}
    for lag in (-1, 0, 1):  # delta[t] against actions[t + lag]
        lo, hi = max(0, -lag), delta.shape[1] - max(0, lag)
        d = delta[:, lo:hi].reshape(-1, A)
        a = actions[:, lo + lag : hi + lag].reshape(-1, A)
        scale = float((d * a).sum() / ((a * a).sum() + 1e-8))  # least-squares delta = scale * action
        dyn[f"lag{lag:+d}"] = {
            "scale": round(scale, 3),
            "residual": round(float(np.linalg.norm(d - scale * a, axis=-1).mean()), 3),
            "step_length_data": round(float(np.linalg.norm(d, axis=-1).mean()), 3),
        }
    replay = []
    for i in val_ids[: min(64, len(val_ids))]:
        sim_states = sim.rollout(proprios[i, 0], actions[i, : num_frames - 1])
        replay.append(np.linalg.norm(sim_states - proprios[i, 1:], axis=-1))
    replay = np.stack(replay).mean(0)
    dyn["replay_error_after_steps"] = {
        str(k): round(float(replay[k - 1]), 3) for k in (1, 2, 5, 10, 30) if k <= len(replay)
    }
    report["dynamics"] = dyn
    log.info("0. dataset dynamics: %s", dyn)

    # ----- 1. render -----
    n_render = min(32, len(val_ids))
    diffs_t, diffs_t1, centre_t, centre_t1 = [], [], [], []
    for i in val_ids[:n_render]:
        data_img = images[i, 0].float().cpu().numpy() / 255
        for t_state, diffs in ((0, diffs_t), (1, diffs_t1)):
            sim_img = model_image(sim.frame(proprios[i, t_state])).cpu().numpy()
            diffs.append(np.abs(sim_img - data_img).mean() * 255)
        c = dot_position(data_img, size)
        centre_t.append(np.linalg.norm(c - proprios[i, 0]))
        centre_t1.append(np.linalg.norm(c - proprios[i, 1]))
    report["render"] = {
        "mean_abs_pixel_diff_sim_at_state_t": float(np.mean(diffs_t)),
        "mean_abs_pixel_diff_sim_at_state_t_plus_1": float(np.mean(diffs_t1)),
        "dot_in_frame_t_vs_state_t": float(np.mean(centre_t)),
        "dot_in_frame_t_vs_state_t_plus_1": float(np.mean(centre_t1)),
        "trajectories": n_render,
    }
    log.info("1. render: %s", report["render"])

    # ----- 2-3. posterior and open loop on validation sequences -----
    traj, frames = sequence_indices(rng, val_ids, num_frames, cfg, args.sequences)
    t_traj = torch.as_tensor(traj, device=device)[:, None]
    t_frames = torch.as_tensor(frames, device=device)
    seq_img = images[t_traj, t_frames].float() / 255  # [B, L, S, S, 3]
    seq_prop = torch.as_tensor(proprios[traj[:, None], frames], dtype=torch.float32, device=device)  # [B, L, P]
    seq_act = torch.as_tensor(sequence_actions(norm_actions, traj, frames, fs), device=device)  # [B, L, A*fs]

    with torch.no_grad():
        start = posterior(seq_img[:, 0], seq_prop[:, 0])
        err_post_data = (decode(start) - seq_prop[:, 0]).norm(dim=-1)
        sim_imgs = torch.stack([model_image(sim.frame(p)) for p in seq_prop[:, 0].cpu().numpy()])
        err_post_sim = (decode(posterior(sim_imgs, seq_prop[:, 0])) - seq_prop[:, 0]).norm(dim=-1)
        report["posterior"] = {
            "position_error_dataset_frame": float(err_post_data.mean()),
            "position_error_simulator_frame": float(err_post_sim.mean()),
        }
        log.info("2. posterior: %s", report["posterior"])

        def open_loop(acts):  # acts [B, L, A*fs]: acts[:, t] led to frame t; returns error per k = 1..L-1
            prior = wm.dynamics.imagine_with_action(acts[:, 1:], start)
            pred = decode(prior)
            return (pred - seq_prop[:, 1:]).norm(dim=-1).mean(0).cpu().numpy()

        zero = torch.as_tensor(
            np.tile(stats.normalize_actions(np.zeros((1, A), np.float32)), fs), dtype=torch.float32, device=device
        ).expand_as(seq_act)  # normalised value of "no movement"
        shuffled = seq_act[torch.as_tensor(rng.permutation(len(seq_act)), device=device)]
        static = (seq_prop[:, :1] - seq_prop[:, 1:]).norm(dim=-1).mean(0).cpu().numpy()
        report["open_loop"] = {
            name: [round(float(v), 3) for v in values]
            for name, values in (
                ("true_actions", open_loop(seq_act)),
                ("zero_actions", open_loop(zero.contiguous())),
                ("shuffled_actions", open_loop(shuffled)),
                ("dot_does_not_move", static),
            )
        }
        log.info("3. open loop (k = 1..%d): %s", cfg.seq_len - 1, report["open_loop"])

    # ----- 4. model vs simulator for CEM-like random actions -----
    horizon = 6
    n4 = min(args.sequences, 128)
    starts = seq_prop[:n4, 0].cpu().numpy()
    norm_rand = rng.standard_normal((n4, horizon, fs * A)).astype(np.float32)
    a_std, a_mean = np.asarray(stats.action_std, np.float32), np.asarray(stats.action_mean, np.float32)
    raw_rand = norm_rand.reshape(n4, horizon * fs, A) * a_std + a_mean
    sim_pos = np.stack([sim.rollout(s, a)[fs - 1 :: fs] for s, a in zip(starts, raw_rand, strict=True)])  # [n4, H, 2]
    with torch.no_grad():
        start_sim = posterior(sim_imgs[:n4], seq_prop[:n4, 0])
        prior = wm.dynamics.imagine_with_action(torch.as_tensor(norm_rand, device=device), start_sim)
        pred = decode(prior).cpu().numpy()
    err4 = np.linalg.norm(pred - sim_pos, axis=-1).mean(0)
    moved = np.linalg.norm(sim_pos - starts[:, None], axis=-1).mean(0)
    clipped = np.mean(np.abs(raw_rand) > 1.0)
    report["sim_vs_model"] = {
        "random_actions_error": [round(float(v), 3) for v in err4],
        "random_actions_dot_does_not_move": [round(float(v), 3) for v in moved],
        "fraction_of_raw_actions_outside_minus1_1": float(clipped),
        "dataset_action_std": [float(v) for v in stats.action_std],
        "dataset_action_mean": [float(v) for v in stats.action_mean],
    }
    log.info("4. simulator vs model, CEM-like actions: %s", report["sim_vs_model"])

    # ----- 5. cost ranking -----
    windows = rng.choice(val_ids, size=args.cost_windows, replace=len(val_ids) < args.cost_windows)
    span = horizon * fs
    per_cost = {c: {"spearman": [], "true_rank": [], "best_final_distance": []} for c in COSTS}
    oracle_best, true_final, start_dist = [], [], []
    for i in windows:
        t0_frame = int(rng.integers(0, num_frames - 1 - span + 1))
        goal_frame = t0_frame + span
        start_pos, goal_pos = proprios[i, t0_frame], proprios[i, goal_frame]
        true_norm = norm_actions[i, t0_frame : t0_frame + span].reshape(horizon, fs * A)
        cands = rng.standard_normal((args.candidates, horizon, fs * A)).astype(np.float32)
        cands[0] = true_norm
        raw = cands.reshape(args.candidates, span, A) * a_std + a_mean
        final = np.stack([sim.rollout(start_pos, a)[-1] for a in raw])
        real_dist = np.linalg.norm(final - goal_pos, axis=-1)
        start_dist.append(float(np.linalg.norm(start_pos - goal_pos)))
        true_final.append(float(real_dist[0]))
        oracle_best.append(float(real_dist.min()))
        start_img = model_image(sim.frame(start_pos))[None]
        goal_img = model_image(sim.frame(goal_pos))[None]
        goal_obs = {
            "visual": (goal_img.permute(0, 3, 1, 2)[:, None] * 255),
            "proprio": torch.as_tensor(goal_pos[None, None], dtype=torch.float32),
        }
        start_obs = {
            "visual": (start_img.permute(0, 3, 1, 2)[:, None] * 255),
            "proprio": torch.as_tensor(start_pos[None, None], dtype=torch.float32),
        }
        acts = torch.as_tensor(cands, device=device).permute(1, 0, 2).contiguous()  # [H, N, A]
        for cost in COSTS:
            model.objective = cost
            model.encode(goal_obs, act=False)
            z = model.encode(start_obs, act=True)
            values = model.planning_cost(acts, z).float().cpu().numpy()
            per_cost[cost]["spearman"].append(spearman(values, real_dist))
            per_cost[cost]["true_rank"].append(int((values < values[0]).sum()) + 1)
            per_cost[cost]["best_final_distance"].append(float(real_dist[int(values.argmin())]))
    report["cost_ranking"] = {
        "windows": int(args.cost_windows),
        "candidates": int(args.candidates),
        "median_start_to_goal_distance": float(np.median(start_dist)),
        "median_true_actions_final_distance": float(np.median(true_final)),
        "median_best_candidate_final_distance": float(np.median(oracle_best)),
        **{
            cost: {
                "mean_spearman_cost_vs_real_distance": float(np.mean(v["spearman"])),
                "median_rank_of_true_actions": float(np.median(v["true_rank"])),
                "true_actions_in_top_10": float(np.mean(np.array(v["true_rank"]) <= 10)),
                "median_final_distance_of_preferred_candidate": float(np.median(v["best_final_distance"])),
            }
            for cost, v in per_cost.items()
        },
    }
    log.info("5. cost ranking: %s", json.dumps(report["cost_ranking"], indent=1))

    report["seconds"] = round(time.time() - t0, 1)
    (out / "diagnosis.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    print("written:", out / "diagnosis.json")


if __name__ == "__main__":
    main()
