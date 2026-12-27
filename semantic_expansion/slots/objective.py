"""Train a one-step stochastic generator without averaging over its valid targets.

A regression of random (seed, target) pairs has the mean of the targets as its optimum. Here each step draws several
seeds for one category, assigns every seed to one target so that all targets get the same number of seeds, and pulls
each seed only towards its own target. The seeds learn different targets, and no target is left out.
"""

from __future__ import annotations

import numpy as np
import torch


def cosine_cost(slots: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Mean of ``1 - cos`` over aligned tokens. ``(K, N, D)`` and ``(T, N, D)`` give ``(K, T)``."""
    if slots.shape[1:] != targets.shape[1:]:
        raise ValueError(f"slots {tuple(slots.shape)} and targets {tuple(targets.shape)} differ in tokens or width")
    a, b = (torch.nn.functional.normalize(x.float(), dim=-1) for x in (slots, targets))
    return 1 - torch.einsum("knd,tnd->kt", a, b) / slots.shape[1]


def lowest_cost_columns(cost: np.ndarray) -> np.ndarray:
    """Return the column of each row in the one-to-one assignment with the lowest total cost (Hungarian method)."""
    n = len(cost)
    if cost.shape != (n, n) or not np.isfinite(cost).all():
        raise ValueError("the cost must be a finite square matrix")
    # Row and column 0 are a sentinel. ``owner[j]`` is the row that holds column j.
    row_price, column_price, owner = np.zeros(n + 1), np.zeros(n + 1), np.zeros(n + 1, int)
    for row in range(1, n + 1):
        owner[0], column = row, 0
        slack, previous, visited = np.full(n + 1, np.inf), np.zeros(n + 1, int), np.zeros(n + 1, bool)
        while owner[column]:
            visited[column] = True
            held = owner[column]
            reduced = cost[held - 1] - row_price[held] - column_price[1:]
            better = ~visited[1:] & (reduced < slack[1:])
            slack[1:][better], previous[1:][better] = reduced[better], column
            following = 1 + int(np.where(visited[1:], np.inf, slack[1:]).argmin())
            step = slack[following]
            row_price[owner[visited]] += step
            column_price[visited] -= step
            slack[~visited] -= step
            column = following
        while column:
            owner[column] = owner[previous[column]]
            column = previous[column]
    columns = np.empty(n, int)
    columns[owner[1:] - 1] = np.arange(n)
    return columns


def assign(cost: torch.Tensor) -> torch.Tensor:
    """Return the target of each seed. Every target gets the same number of seeds, at the lowest total cost."""
    seeds, targets = cost.shape
    if seeds % targets:
        raise ValueError(f"{seeds} seeds cannot cover {targets} targets equally")
    repeated = cost.detach().double().cpu().repeat(1, seeds // targets).numpy()
    return torch.as_tensor(lowest_cost_columns(repeated) % targets, device=cost.device)


def assignment_loss(slots: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """``slots`` come from different seeds of one category. ``targets`` are all its names with this token count."""
    cost = cosine_cost(slots, targets)
    return cost.gather(1, assign(cost)[:, None]).mean()


def random_pair_loss(slots: torch.Tensor, targets: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
    """Ablation: independent pairs. Its optimum ignores the seed and returns an average."""
    chosen = torch.randint(len(targets), (len(slots),), generator=generator).to(slots.device)
    return cosine_cost(slots, targets).gather(1, chosen[:, None]).mean()
