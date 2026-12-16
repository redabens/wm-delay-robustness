"""Evaluate CEM candidates in chunks so planning fits on a 16 GB GPU.

The upstream planner scores all candidate action sequences (300 for Wall) in one batch, which needs more
memory than a Colab/Kaggle T4 has. Each candidate's cost only depends on its own actions, so scoring them in
chunks and concatenating gives the same costs with a lower memory peak. The planner settings are unchanged.
"""

from __future__ import annotations

import types
from collections.abc import Callable
from typing import Any


def chunked_cost(
    unroll: Callable[[Any, Any], Any],
    objective: Callable[[Any, Any], Any],
    actions: Any,
    z_init: Any,
    chunk_size: int,
) -> Any:
    """Cost of each candidate, computed ``chunk_size`` candidates at a time.

    Args:
        unroll: world-model rollout, ``unroll(z_init, actions) -> predicted encodings``.
        objective: planning objective, ``objective(encodings, actions) -> cost of shape [B]``.
        actions: candidate actions, shape ``[H, B, A]`` (candidates on dim 1).
        z_init: encoding of the current observation, broadcast over candidates by ``unroll``.
        chunk_size: candidates per forward pass; ``<= 0`` or ``>= B`` means a single pass.
    """
    import torch

    num_candidates = actions.shape[1]
    if chunk_size <= 0 or chunk_size >= num_candidates:
        return objective(unroll(z_init, actions), actions)
    costs = []
    for start in range(0, num_candidates, chunk_size):
        chunk = actions[:, start : start + chunk_size]
        costs.append(objective(unroll(z_init, chunk), chunk))
    return torch.cat(costs, dim=0)


def patch_planner_cost(planner: Any, cost: Callable[[Any, Any], Any], chunk_size: int) -> None:
    """Make ``cost(actions, z_init) -> [B]`` the planner's cost, scored ``chunk_size`` candidates at a time.

    Changes this planner instance only.

    For world models whose cost is not ``objective(unroll(...))``, such as DreamerV3 (``wmdelay.dreamer_wm``).
    """
    import torch

    def cost_function(self: Any, actions: Any, z_init: Any) -> Any:
        num_candidates = actions.shape[1]
        if chunk_size <= 0 or chunk_size >= num_candidates:
            return cost(actions, z_init)
        return torch.cat(
            [cost(actions[:, s : s + chunk_size], z_init) for s in range(0, num_candidates, chunk_size)], dim=0
        )

    planner.cost_function = types.MethodType(cost_function, planner)


def patch_planner_cost_function(planner: Any, chunk_size: int) -> None:
    """Replace ``planner.cost_function`` (jepa-wms ``Planner``) by its chunked version, on this instance only."""

    def cost_function(self: Any, actions: Any, z_init: Any) -> Any:
        return chunked_cost(self.unroll, self.objective, actions, z_init, chunk_size)

    planner.cost_function = types.MethodType(cost_function, planner)
