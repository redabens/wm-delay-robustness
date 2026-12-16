"""Turn an upstream jepa-wms planning config into a single-GPU, inference-only run config."""

from __future__ import annotations

import copy
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import yaml

from wmdelay.compensation import MODES as COMPENSATION_MODES
from wmdelay.perturb import ObsPerturbation
from wmdelay.surprise import TRIGGER_MODES, parse_trigger

_MISSING = object()


def get_by_path(cfg: Mapping[str, Any], dotted: str, default: Any = _MISSING) -> Any:
    """Read ``cfg["a"]["b"]["c"]`` given ``"a.b.c"``."""
    node: Any = cfg
    for key in dotted.split("."):
        if not isinstance(node, Mapping) or key not in node:
            if default is _MISSING:
                raise KeyError(dotted)
            return default
        node = node[key]
    return node


def set_by_path(cfg: dict, dotted: str, value: Any) -> None:
    """Set ``cfg["a"]["b"]["c"] = value`` given ``"a.b.c"``, creating dicts on the way."""
    keys = dotted.split(".")
    node = cfg
    for key in keys[:-1]:
        child = node.get(key)
        if not isinstance(child, dict):
            child = {}
            node[key] = child
        node = child
    node[keys[-1]] = value


def apply_overrides(cfg: Mapping[str, Any], overrides: Mapping[str, Any]) -> dict:
    """Return a deep copy of ``cfg`` with dotted-key ``overrides`` applied."""
    out = copy.deepcopy(dict(cfg))
    for dotted, value in overrides.items():
        set_by_path(out, dotted, value)
    return out


def baseline_overrides(seed: int, episodes: int, out_dir: str | Path) -> dict[str, Any]:
    """Overrides that make the upstream config run on one GPU, without decoder heads.

    The upstream Wall configs point to a state-decoding head that is not released, and decode
    planner iterations for visualisation. Neither is needed to measure success rate.
    """
    return {
        "folder": str(out_dir),
        "tag": None,
        "nodes": 1,
        "tasks_per_node": 1,
        "meta.seed": int(seed),
        "meta.eval_episodes": int(episodes),
        "meta.quick_debug": False,
        "logging.optional_plots": False,
        "logging.tqdm_silent": True,
        "planner.decode_each_iteration": False,
        "model_kwargs.pretrain_kwargs.heads_cfg.pretrain_dec_path": None,
    }


def episode_seed(local_seed: int, episode: int) -> int:
    """Environment seed used by jepa-wms' ``PlanEvaluator.eval`` for a given episode index."""
    return (local_seed * local_seed + episode * local_seed) % (2**32 - 2)


def load_yaml(path: str | Path) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def save_yaml(cfg: Mapping[str, Any], path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        yaml.safe_dump(dict(cfg), f, sort_keys=False)


def perturbation_overrides(run_cfg: Mapping[str, Any], horizon: int | None = None) -> dict[str, Any]:
    """Overrides for the replanning rate and the observation perturbation of a run config.

    ``replan_every`` sets ``planner.num_act_stepped``: how many planned actions run before the agent replans
    from a new observation. ``obs_perturbation`` is copied to the eval config (only when it changes something,
    so clean runs keep the same config as before), which also makes ``--resume`` refuse a changed perturbation.
    ``delay_compensation`` (``wmdelay.compensation``) is copied the same way when it is not ``"none"``, and so is
    ``replan_trigger`` (``wmdelay.surprise``: ``{"mode": "log"}`` or ``{"mode": "on", "threshold": x}``).
    """
    overrides: dict[str, Any] = {}
    replan_every = run_cfg.get("replan_every")
    if replan_every is not None:
        if int(replan_every) < 1 or (horizon is not None and int(replan_every) > int(horizon)):
            raise ValueError(f"replan_every must be between 1 and the planner horizon ({horizon}), got {replan_every}")
        overrides["planner.num_act_stepped"] = int(replan_every)
    perturbation = ObsPerturbation.from_mapping(run_cfg.get("obs_perturbation"))
    if not perturbation.is_identity:
        overrides["obs_perturbation"] = perturbation.to_dict()
    compensation = run_cfg.get("delay_compensation") or "none"
    if compensation not in COMPENSATION_MODES:
        raise ValueError(f"delay_compensation must be one of {COMPENSATION_MODES}, got {compensation!r}")
    if compensation != "none":
        overrides["delay_compensation"] = compensation
    trigger = dict(run_cfg.get("replan_trigger") or {})
    mode = trigger.get("mode", "none")
    if mode not in TRIGGER_MODES:
        raise ValueError(f"replan_trigger.mode must be one of {TRIGGER_MODES}, got {mode!r}")
    if mode != "none":
        threshold = None
        if mode == "on":
            if trigger.get("threshold") is None:
                raise ValueError("replan_trigger mode 'on' needs a threshold")
            _, threshold = parse_trigger(trigger["threshold"])
        if replan_every is None or int(replan_every) < 2:
            raise ValueError("replanning on surprise needs replan_every >= 2 (the longest a plan is followed)")
        overrides["replan_trigger"] = {"mode": mode, "threshold": threshold}
    return overrides


def build_run_config(run_cfg: Mapping[str, Any], jepa_wms_dir: str | Path, out_dir: str | Path) -> dict:
    """Merge our run config (``configs/*.yaml``) into the upstream eval config it points to."""
    upstream = load_yaml(Path(jepa_wms_dir) / run_cfg["upstream_config"])
    overrides = baseline_overrides(run_cfg["seed"], run_cfg["episodes"], out_dir)
    overrides.update(perturbation_overrides(run_cfg, horizon=get_by_path(upstream, "planner.horizon", default=None)))
    overrides.update(run_cfg.get("overrides") or {})
    return apply_overrides(upstream, overrides)
