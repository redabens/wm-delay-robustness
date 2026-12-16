"""DreamerV3 world model on Wall, and the adapter that lets jepa-wms' CEM planner plan with it.

The networks (CNN + MLP encoder, RSSM with 32 x 32 discrete latents, CNN + MLP decoder) and the losses
(reconstruction, KL balancing with free bits) are those of `dreamerv3-torch <https://github.com/NM512/dreamerv3-torch>`_
(MIT licence, pinned in ``scripts/setup_env.sh``). As in DINO-WM's DreamerV3 baseline, the world model is trained
offline without rewards, so the reward and continue heads and the actor-critic are left out.

:class:`DreamerPlanningModel` exposes the interface jepa-wms' ``GC_Agent`` / ``CEMPlanner`` / ``PlanEvaluator``
expect from a world model (``encode``, ``unroll``, ``action_dim``, ``tubelet_size_enc``, ``action_skip``,
``decode_unroll``), so DreamerV3 runs through ``scripts/run_baseline.py`` with the same planner settings, episodes,
seeds, replanning and observation channel (delay, noise) as DINO-WM and JEPA-WM. Only the cost differs, because an
RSSM state is not a frozen-encoder feature (see :meth:`DreamerPlanningModel.planning_cost`).
"""

from __future__ import annotations

import hashlib
import importlib
import logging
import os
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from wmdelay.dreamer_data import DreamerWallConfig, NormStats

OBJECTIVES = ("goal_posterior", "feat_l2", "proprio_l2")
log = logging.getLogger(__name__)


def import_dreamerv3(dreamer_dir: str | Path | None = None) -> tuple[Any, Any]:
    """Import ``networks`` and ``tools`` from a dreamerv3-torch checkout (``DREAMERV3_DIR`` by default)."""
    dreamer_dir = dreamer_dir or os.environ.get("DREAMERV3_DIR")
    if not dreamer_dir or not (Path(dreamer_dir) / "networks.py").exists():
        raise FileNotFoundError(f"dreamerv3-torch checkout not found at {dreamer_dir!r} (set DREAMERV3_DIR)")
    path = str(Path(dreamer_dir).resolve())
    if path not in sys.path:
        sys.path.insert(0, path)
    return importlib.import_module("networks"), importlib.import_module("tools")


def _mlp_default_device(networks: Any, device: str) -> None:
    """dreamerv3-torch's ``MLP`` defaults to ``device="cuda"`` (for a tensor our heads never use). CPU tests only."""
    defaults = networks.MLP.__init__.__defaults__
    networks.MLP.__init__.__defaults__ = tuple(device if d == "cuda" else d for d in defaults)


def to_model_images(visual: torch.Tensor, size: int) -> torch.Tensor:
    """Simulator frames ``[N, C, H, W]`` on the 0..255 scale -> model input ``[N, size, size, C]`` on 0..1.

    Area resampling, then rounding to 8 bits, so training frames (cached as uint8) and planning frames go through
    exactly the same steps. Frames are first brought to the planners' 224 x 224 view (see ``env_view``).
    """
    x = F.interpolate(visual.float(), size=(size, size), mode="area")
    x = x.round().clamp(0, 255)
    return (x / 255.0).permute(0, 2, 3, 1).contiguous()


def env_view(frames: torch.Tensor) -> torch.Tensor:
    """Raw 65 x 65 Wall frames ``[N, C, H, W]`` -> the 224 x 224 frames the planners receive from the simulator.

    Same transform as jepa-wms' ``wall_gym_wrap.TRANSFORM`` (bilinear resize applied to the float image), so the
    dataset frames used for training look like the frames seen at planning time.
    """
    from torchvision import transforms

    return transforms.Resize((224, 224))(frames.float())


class WallWorldModel(nn.Module):
    """DreamerV3 encoder, RSSM and decoder (dreamerv3-torch), with image and proprio inputs and no reward head."""

    def __init__(self, cfg: DreamerWallConfig, device: str | torch.device, dreamer_dir: str | Path | None = None):
        super().__init__()
        networks, tools = import_dreamerv3(dreamer_dir)
        self._tools = tools
        self.cfg = cfg
        self.device = torch.device(device)
        if self.device.type != "cuda":
            _mlp_default_device(networks, "cpu")
        shapes = {"image": (cfg.image_size, cfg.image_size, 3), "proprio": (cfg.proprio_dim,)}
        common = dict(act="SiLU", norm=True, cnn_depth=cfg.cnn_depth, kernel_size=4, minres=4)
        mlp = dict(mlp_layers=cfg.mlp_layers, mlp_units=cfg.mlp_units)
        self.encoder = networks.MultiEncoder(
            shapes, mlp_keys="proprio", cnn_keys="image", symlog_inputs=True, **common, **mlp
        )
        self.dynamics = networks.RSSM(
            stoch=cfg.dyn_stoch,
            deter=cfg.dyn_deter,
            hidden=cfg.dyn_hidden,
            rec_depth=1,
            discrete=cfg.dyn_discrete,
            act="SiLU",
            norm=True,
            mean_act="none",
            std_act="sigmoid2",
            min_std=0.1,
            unimix_ratio=cfg.unimix_ratio,
            initial="learned",
            num_actions=cfg.action_dim,
            embed=self.encoder.outdim,
            device=str(self.device),
        )
        self.feat_size = cfg.dyn_stoch * cfg.dyn_discrete + cfg.dyn_deter
        self.decoder = networks.MultiDecoder(
            self.feat_size,
            shapes,
            mlp_keys="proprio",
            cnn_keys="image",
            cnn_sigmoid=False,
            image_dist="mse",
            vector_dist="symlog_mse",
            outscale=1.0,
            **common,
            **mlp,
        )
        self.to(self.device)

    def make_optimizer(self) -> Any:
        c = self.cfg
        return self._tools.Optimizer(
            "model", self.parameters(), c.lr, c.opt_eps, c.grad_clip, 0.0, opt="adam", use_amp=c.precision == 16
        )

    def embed(self, image: torch.Tensor, proprio: torch.Tensor) -> torch.Tensor:
        """``image [B, T, S, S, 3]`` on 0..1 and normalised ``proprio [B, T, P]`` -> embeddings ``[B, T, E]``."""
        return self.encoder({"image": image, "proprio": proprio})

    def loss(self, batch: Mapping[str, torch.Tensor]) -> tuple[torch.Tensor, dict[str, float]]:
        """DreamerV3 world-model loss on a batch of sequences (reward and continue terms removed).

        ``batch``: ``image [B, T, S, S, 3]`` (0..1), ``proprio [B, T, P]``, ``action [B, T, A]`` (``action[t]``
        led to frame ``t``), ``is_first [B, T]``.
        """
        c = self.cfg
        with torch.autocast(device_type=self.device.type, dtype=torch.float16, enabled=c.precision == 16):
            embed = self.embed(batch["image"], batch["proprio"])
            post, prior = self.dynamics.observe(embed, batch["action"], batch["is_first"])
            kl_loss, kl_value, dyn_loss, rep_loss = self.dynamics.kl_loss(
                post, prior, c.kl_free, c.dyn_scale, c.rep_scale
            )
            dists = self.decoder(self.dynamics.get_feat(post))
            image_loss = -dists["image"].log_prob(batch["image"])
            proprio_loss = -dists["proprio"].log_prob(batch["proprio"])
            total = (image_loss + proprio_loss + kl_loss).mean()
        metrics = {
            "loss": total.item(),
            "image_loss": image_loss.mean().item(),
            "proprio_loss": proprio_loss.mean().item(),
            "kl": kl_value.mean().item(),
            "dyn_loss": dyn_loss.mean().item(),
            "rep_loss": rep_loss.mean().item(),
        }
        return total, metrics

    @torch.no_grad()
    def open_loop_proprio_error(self, batch: Mapping[str, torch.Tensor], proprio_std: torch.Tensor) -> torch.Tensor:
        """Imagination error, in simulator units, of the dot position decoded ``k`` steps ahead (``k = 1 .. T-1``).

        The model sees only the first frame of each sequence, then imagines the rest from the actions, like the
        planner does. Returns the mean L2 position error for each ``k``, shape ``[T - 1]``.
        """
        embed = self.embed(batch["image"][:, :1], batch["proprio"][:, :1])
        post, _ = self.dynamics.observe(embed, batch["action"][:, :1], batch["is_first"][:, :1])
        start = {k: v[:, -1] for k, v in post.items()}
        prior = self.dynamics.imagine_with_action(batch["action"][:, 1:], start)
        pred = self.decoder(self.dynamics.get_feat(prior))["proprio"].mode()
        err = (pred - batch["proprio"][:, 1:]) * proprio_std
        return err.norm(dim=-1).mean(0)


class DreamerPreprocessor:
    """The two methods of jepa-wms' preprocessor used at planning time: proprio and action (de)normalisation."""

    def __init__(self, stats: NormStats, device: str | torch.device = "cpu"):
        self.stats = stats
        t = lambda v: torch.tensor(v, dtype=torch.float32)  # noqa: E731
        self.action_mean, self.action_std = t(stats.action_mean), t(stats.action_std)
        self.proprio_mean, self.proprio_std = t(stats.proprio_mean), t(stats.proprio_std)

    def normalize_proprios(self, p: torch.Tensor) -> torch.Tensor:
        return (p - self.proprio_mean.to(p.device)) / self.proprio_std.to(p.device)

    def normalize_actions(self, a: torch.Tensor) -> torch.Tensor:
        return (a - self.action_mean.to(a.device)) / self.action_std.to(a.device)

    def denormalize_actions(self, a: torch.Tensor) -> torch.Tensor:
        """``[..., sim_action_dim]`` normalised actions -> simulator actions."""
        return a * self.action_std.to(a.device) + self.action_mean.to(a.device)


class DreamerPlanningModel(nn.Module):
    """jepa-wms world-model interface around a trained :class:`WallWorldModel`.

    A latent ``z`` is the RSSM feature ``[stoch (32 x 32 one-hot, flattened), deter]`` of the posterior state after
    one observation, as Dreamer computes it at the first step of an episode. Each planning call starts from the
    current (possibly delayed or noisy) observation alone, like DINO-WM with one frame of context.

    Planning cost (``objective``):

    - ``"goal_posterior"`` (default): squared L2 distance between the predicted latent distribution after the last
      planned action, ``p(z_T | h_T)``, and the posterior the model would infer if it saw the goal frame at that
      point, ``q(z_T | h_T, goal)``. Both use the same recurrent state ``h_T``, so the cost only measures whether
      the imagined frame and the goal frame agree.
    - ``"feat_l2"``: squared L2 distance between the imagined feature at ``T`` and the goal's feature, as DINO-WM
      compares frozen-encoder features. ``h`` of the goal comes from one observation, so it is not on the same
      footing as an imagined ``h_T``; kept as an alternative.
    - ``"proprio_l2"``: squared L2 distance, in normalised units, between the dot position decoded from the
      imagined state at ``T`` and the one decoded from the goal's posterior. Added to diagnose the planning
      failures of the first run (``scripts/diagnose_dreamer_wall.py``): it tells whether the dynamics are good
      enough to plan with when the cost only looks at the position.
    """

    tubelet_size_enc = 1
    action_skip = 1
    decode_unroll = None

    def __init__(self, wm: WallWorldModel, preprocessor: DreamerPreprocessor, objective: str = "goal_posterior"):
        super().__init__()
        if objective not in OBJECTIVES:
            raise ValueError(f"objective must be one of {OBJECTIVES}, got {objective!r}")
        self.wm = wm
        self.preprocessor = preprocessor
        self.objective = objective
        self.action_dim = wm.cfg.action_dim
        self.device = wm.device
        self._stoch_size = wm.cfg.dyn_stoch * wm.cfg.dyn_discrete
        self._goal_embed: torch.Tensor | None = None
        self._goal_feat: torch.Tensor | None = None
        self._goal_proprio: torch.Tensor | None = None
        self._logged_inputs: set[str] = set()

    # ----- jepa-wms interface -----

    @torch.no_grad()
    def encode(self, obs: Any, act: bool = True) -> torch.Tensor:
        """Observations ``{"visual": [B, T, C, H, W] (0..255), "proprio": [B, T, P]}`` -> latents ``[B, 1, D]``.

        Only the last frame is used. ``GC_Agent.set_goal`` calls this with ``act=False``: the goal's embedding is
        then kept for the planning cost.
        """
        embed = self._embed(obs)
        feat = self._feat(self._observe_first(embed))
        kind = "observation" if act else "goal"
        if kind not in self._logged_inputs:  # once per kind: what the planner really feeds the model
            self._logged_inputs.add(kind)
            self._log_input(kind, obs, feat)
        if not act:
            self._goal_embed, self._goal_feat = embed, feat
            self._goal_proprio = self.decode_proprio(feat)
        return feat[:, None]

    @torch.no_grad()
    def unroll(self, z_ctxt: torch.Tensor, act_suffix: torch.Tensor) -> torch.Tensor:
        """Imagine from ``z_ctxt [1 or B, 1, D]`` with actions ``[T, B, A]``; returns ``[T + 1, B, D]`` features."""
        state = self._expand(self._unpack(z_ctxt[:, -1]), act_suffix.shape[1])
        feats = [self._feat(state)]
        for t in range(act_suffix.shape[0]):
            state = self.wm.dynamics.img_step(state, act_suffix[t].to(self.device), sample=False)
            feats.append(self._feat(state))
        return torch.stack(feats)

    @torch.no_grad()
    def planning_cost(self, actions: torch.Tensor, z_init: torch.Tensor) -> torch.Tensor:
        """Cost of each candidate action sequence ``[T, B, A]`` from ``z_init``, shape ``[B]`` (lower is better)."""
        if self._goal_embed is None:
            raise RuntimeError("no goal: encode(goal, act=False) must be called first (GC_Agent.set_goal does it)")
        actions = actions.to(self.device)
        horizon, batch = actions.shape[:2]
        state = self._expand(self._unpack(z_init[:, -1]), batch)
        if self.objective in ("feat_l2", "proprio_l2"):
            for t in range(horizon):
                state = self.wm.dynamics.img_step(state, actions[t], sample=False)
            if self.objective == "proprio_l2":
                return (self.decode_proprio(self._feat(state)) - self._goal_proprio).pow(2).sum(-1)
            return (self._feat(state) - self._goal_feat).pow(2).sum(-1)
        for t in range(horizon - 1):
            state = self.wm.dynamics.img_step(state, actions[t], sample=False)
        goal_embed = self._goal_embed.expand(batch, -1)
        # obs_step imagines the last action (prior) and infers the posterior given the goal frame at the same h_T.
        post, prior = self.wm.dynamics.obs_step(
            state, actions[-1], goal_embed, torch.zeros(batch, device=self.device), sample=False
        )
        return (F.softmax(prior["logit"], -1) - F.softmax(post["logit"], -1)).pow(2).sum((-2, -1))

    @torch.no_grad()
    def decode_proprio(self, feat: torch.Tensor) -> torch.Tensor:
        """RSSM features ``[..., D]`` -> decoded normalised dot positions ``[..., P]``."""
        return self.wm.decoder._mlp(feat)["proprio"].mode()  # the proprio head only, not the image decoder

    # ----- helpers -----

    def _log_input(self, kind: str, obs: Any, feat: torch.Tensor) -> None:
        visual, proprio = obs["visual"], obs["proprio"][:, -1, : self.wm.cfg.proprio_dim].float()
        decoded = self.preprocessor.proprio_std.to(feat.device) * self.decode_proprio(feat)
        decoded = decoded + self.preprocessor.proprio_mean.to(feat.device)
        log.info(
            "first %s given to DreamerV3: visual %s %s range %.3f..%.3f mean %.3f | proprio %s | "
            "position decoded from it %s",
            kind,
            tuple(visual.shape),
            visual.dtype,
            float(visual.float().min()),
            float(visual.float().max()),
            float(visual.float().mean()),
            [round(v, 2) for v in proprio[0].tolist()],
            [round(v, 2) for v in decoded[0].tolist()],
        )

    def _embed(self, obs: Any) -> torch.Tensor:
        visual = obs["visual"][:, -1].to(self.device)
        proprio = obs["proprio"][:, -1, : self.wm.cfg.proprio_dim].to(self.device, dtype=torch.float32)
        image = to_model_images(visual, self.wm.cfg.image_size)
        prop = self.preprocessor.normalize_proprios(proprio)
        return self.wm.embed(image[:, None], prop[:, None])[:, 0]

    def _observe_first(self, embed: torch.Tensor) -> dict[str, torch.Tensor]:
        batch = embed.shape[0]
        is_first = torch.ones(batch, device=self.device)
        post, _ = self.wm.dynamics.obs_step(None, None, embed, is_first, sample=False)
        return post

    def _feat(self, state: Mapping[str, torch.Tensor]) -> torch.Tensor:
        return self.wm.dynamics.get_feat(state)

    def _unpack(self, feat: torch.Tensor) -> dict[str, torch.Tensor]:
        c = self.wm.cfg
        feat = feat.to(self.device)
        stoch = feat[..., : self._stoch_size].reshape(*feat.shape[:-1], c.dyn_stoch, c.dyn_discrete)
        return {"stoch": stoch, "deter": feat[..., self._stoch_size :]}

    @staticmethod
    def _expand(state: Mapping[str, torch.Tensor], batch: int) -> dict[str, torch.Tensor]:
        return {k: v.expand(batch, *v.shape[1:]) if v.shape[0] == 1 else v for k, v in state.items()}


def file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def save_model(path: str | Path, wm: WallWorldModel, stats: NormStats, extra: Mapping[str, Any]) -> Path:
    """Write the weights, config and normalisation statistics needed for planning (atomic rename)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    torch.save({"model": wm.state_dict(), "config": wm.cfg.to_dict(), "stats": stats.to_dict(), **extra}, tmp)
    os.replace(tmp, path)
    return path


def load_planning_model(
    path: str | Path,
    device: str | torch.device = "cuda:0",
    objective: str = "goal_posterior",
    dreamer_dir: str | Path | None = None,
) -> tuple[DreamerPlanningModel, DreamerPreprocessor, dict[str, Any]]:
    """Load ``model.pt`` written by ``scripts/train_dreamer_wall.py`` for planning.

    Returns the model, its preprocessor and the checkpoint's metadata (everything but the weights).
    """
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    cfg = DreamerWallConfig.from_mapping(ckpt["config"])
    wm = WallWorldModel(cfg, device, dreamer_dir)
    wm.load_state_dict(ckpt["model"])
    wm.eval()
    stats = NormStats.from_mapping(ckpt["stats"])
    pre = DreamerPreprocessor(stats)
    meta = {k: v for k, v in ckpt.items() if k != "model"}
    return DreamerPlanningModel(wm, pre, objective), pre, meta
