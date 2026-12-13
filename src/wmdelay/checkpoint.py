"""Resume an interrupted run: stable run names, completed-episode bookkeeping and config checks.

A run directory holds ``eval_config.yaml`` and ``episodes.csv`` (rewritten after every episode). Running the
same command again with ``--resume`` skips the episodes already in the CSV. This is only valid if the
configuration is unchanged and every episode is seeded on its own (see ``scripts/run_baseline.py``), so that an
episode gives the same result whether or not the episodes before it ran in the same session.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

import yaml

from wmdelay.results import EpisodeResult, read_results


def run_name(model: str, tag: str, seed: int, episodes: int) -> str:
    """Deterministic run directory name, so the same command finds its own earlier output."""
    return f"{model}_{tag}_seed{seed}_ep{episodes}"


def flatten(cfg: Mapping[str, Any], prefix: str = "") -> dict[str, Any]:
    """``{"a": {"b": 1}}`` -> ``{"a.b": 1}``."""
    out: dict[str, Any] = {}
    for key, value in cfg.items():
        dotted = f"{prefix}{key}"
        if isinstance(value, Mapping) and value:
            out.update(flatten(value, dotted + "."))
        else:
            out[dotted] = value
    return out


# Keys that only say where outputs go: a run copied to another machine (Drive -> Kaggle) can still resume.
IGNORED_KEYS = frozenset({"folder"})


def config_diff(old: Mapping[str, Any], new: Mapping[str, Any], ignore: Iterable[str] = IGNORED_KEYS) -> list[str]:
    """Dotted keys whose values differ between two nested configs (added, removed or changed)."""
    a, b = flatten(old), flatten(new)
    ignored = set(ignore)
    return sorted(
        k for k in a.keys() | b.keys() if k not in ignored and a.get(k, "<missing>") != b.get(k, "<missing>")
    )


def load_completed(run_dir: str | Path, eval_cfg: Mapping[str, Any]) -> list[EpisodeResult]:
    """Episodes already finished in ``run_dir``, after checking that the run used the same config.

    Returns ``[]`` for a new or empty run directory. Raises ``ValueError`` if the saved config differs
    from ``eval_cfg``, because mixing episodes from two configs would silently corrupt the results.
    """
    run_dir = Path(run_dir)
    cfg_path = run_dir / "eval_config.yaml"
    csv_path = run_dir / "episodes.csv"
    if not cfg_path.exists():
        if csv_path.exists():
            raise ValueError(f"{csv_path} exists but {cfg_path} is missing; cannot check the config")
        return []
    with open(cfg_path) as f:
        saved = yaml.safe_load(f) or {}
    # Round-trip the new config through YAML so both sides have the same types (tuples -> lists, ...).
    diff = config_diff(saved, yaml.safe_load(yaml.safe_dump(dict(eval_cfg))))
    if diff:
        shown = ", ".join(diff[:10]) + (" ..." if len(diff) > 10 else "")
        raise ValueError(f"config changed since the run started ({shown}); use a new --run-name")
    if not csv_path.exists():
        return []
    return dedupe_episodes(read_results(csv_path))


def dedupe_episodes(results: Iterable[EpisodeResult]) -> list[EpisodeResult]:
    """Keep the last row for each episode index, sorted by episode."""
    by_ep = {r.episode: r for r in results}
    return [by_ep[ep] for ep in sorted(by_ep)]


def remaining_episodes(total: int, completed: Iterable[EpisodeResult]) -> list[int]:
    """Episode indices in ``range(total)`` that have no result yet."""
    done = {r.episode for r in completed}
    return [ep for ep in range(total) if ep not in done]
