"""Train a one-step stochastic generator without averaging over its valid targets.

A regression of random (seed, target) pairs has the mean of the targets as its optimum. Here each step draws several
seeds for one category, assigns every seed to one target so that all targets get the same number of seeds, and pulls
each seed only towards its own target. The seeds learn different targets, and no target is left out.
"""

from __future__ import annotations

import torch


def cosine_cost(slots: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Mean of ``1 - cos`` over aligned tokens. ``(K, N, D)`` and ``(T, N, D)`` give ``(K, T)``."""
    if slots.shape[1:] != targets.shape[1:]:
        raise ValueError(f"slots {tuple(slots.shape)} and targets {tuple(targets.shape)} differ in tokens or width")
    a, b = (torch.nn.functional.normalize(x.float(), dim=-1) for x in (slots, targets))
    return 1 - torch.einsum("knd,tnd->kt", a, b) / slots.shape[1]


def assign(cost: torch.Tensor) -> torch.Tensor:
    """Return the target of each seed. Every target gets the same number of seeds, at the lowest total cost."""
    from scipy.optimize import linear_sum_assignment

    seeds, targets = cost.shape
    if seeds % targets:
        raise ValueError(f"{seeds} seeds cannot cover {targets} targets equally")
    repeated = cost.detach().float().cpu().repeat(1, seeds // targets).numpy()
    rows, columns = linear_sum_assignment(repeated)
    return torch.as_tensor(columns, device=cost.device)[torch.as_tensor(rows, device=cost.device).argsort()] % targets


def assignment_loss(slots: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """``slots`` come from different seeds of one category. ``targets`` are all its names with this token count."""
    cost = cosine_cost(slots, targets)
    return cost.gather(1, assign(cost)[:, None]).mean()


def random_pair_loss(slots: torch.Tensor, targets: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
    """Ablation: independent pairs. Its optimum ignores the seed and returns an average."""
    chosen = torch.randint(len(targets), (len(slots),), generator=generator).to(slots.device)
    return cosine_cost(slots, targets).gather(1, chosen[:, None]).mean()
