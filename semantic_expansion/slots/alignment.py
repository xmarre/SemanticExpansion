"""Compare rows with the tokens of a name when their numbers differ.

A name has as many tokens as its spelling needs, and a generator cannot know this number. The cost is therefore the
cheapest monotone alignment: every row belongs to a token, every token has a row, and the order is kept. A name with
fewer tokens than rows can reach zero, because neighboring rows may share a token.
"""

from __future__ import annotations

from collections.abc import Sequence
from functools import lru_cache

import torch


def token_cost(rows: torch.Tensor, tokens: torch.Tensor) -> torch.Tensor:
    """``1 - cos`` for ``(..., K, D)`` and ``(..., N, D)``, as ``(..., K, N)``."""
    a, b = (torch.nn.functional.normalize(x.float(), dim=-1) for x in (rows, tokens))
    return 1 - a @ b.transpose(-1, -2)


LISTED = (6, 6)  # up to this size, all monotone paths are listed and compared at once


@lru_cache(maxsize=None)
def _paths(rows: int, tokens: int) -> tuple[torch.Tensor, torch.Tensor]:
    """All monotone paths from the first cell as ``(P, rows * tokens)``, and the token of their last cell."""
    found: list[tuple[tuple[int, int], ...]] = []

    def walk(way: tuple[tuple[int, int], ...]) -> None:
        i, j = way[-1]
        if i == rows - 1:
            found.append(way)
        for a, b in ((1, 1), (1, 0), (0, 1)):
            if i + a < rows and j + b < tokens:
                walk((*way, (i + a, j + b)))

    walk(((0, 0),))
    table = torch.zeros(len(found), rows * tokens)
    for p, way in enumerate(found):
        table[p, [i * tokens + j for i, j in way]] = 1
    return table, torch.tensor([way[-1][1] for way in found])


@torch.no_grad()
def _listed(cost: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
    size, rows, tokens = cost.shape
    table, last = (x.to(cost.device) for x in _paths(rows, tokens))
    flat, ends, out = cost.detach().float().flatten(1), lengths.to(cost.device) - 1, torch.empty(size, rows, tokens, device=cost.device)
    for k in range(0, size, 16384):
        total = (flat[k : k + 16384] @ table.T).masked_fill_(last != ends[k : k + 16384, None], torch.inf)
        best = table[total.argmin(1)]
        out[k : k + 16384] = (best / best.sum(1, keepdim=True)).unflatten(1, (rows, tokens))
    return out.to(cost)


@torch.no_grad()
def path(cost: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
    """Weights ``(B, K, N)`` of the cheapest monotone path through ``cost``. Each path has weight 1 in total.

    ``lengths`` holds the number of real tokens. The mean over the path keeps the cost comparable between lengths.
    """
    if cost.shape[1] <= LISTED[0] and cost.shape[2] <= LISTED[1]:
        return _listed(cost, lengths)
    c = cost.detach().double().cpu()
    size, rows, tokens = c.shape
    total, steps = torch.full((size, rows, tokens), torch.inf, dtype=torch.float64), torch.zeros(size, rows, tokens, dtype=torch.long)
    for i in range(rows):
        for j in range(tokens):
            if i == j == 0:
                total[:, 0, 0] = c[:, 0, 0]
                continue
            before = torch.stack([total[:, i - 1, j - 1] if i and j else total.new_full((size,), torch.inf),
                                  total[:, i - 1, j] if i else total.new_full((size,), torch.inf),
                                  total[:, i, j - 1] if j else total.new_full((size,), torch.inf)], 1)  # fmt: skip
            best, steps[:, i, j] = before.min(1)
            total[:, i, j] = best + c[:, i, j]
    weight, every = torch.zeros_like(c), torch.arange(size)
    i, j = torch.full((size,), rows - 1), lengths.cpu() - 1
    active = torch.ones(size, dtype=torch.bool)
    while active.any():
        weight[every[active], i[active], j[active]] = 1
        active = active & ((i > 0) | (j > 0))
        step = steps[every, i.clamp_min(0), j.clamp_min(0)]
        i, j = torch.where(active & (step != 2), i - 1, i), torch.where(active & (step != 1), j - 1, j)
    return (weight / weight.sum((1, 2), keepdim=True)).to(cost)


def aligned_cost(rows: torch.Tensor, tokens: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
    """Cost of each pair ``(B, K, D)``, ``(B, N, D)``. ``tokens`` is padded after ``lengths``."""
    cost = token_cost(rows, tokens)
    return (cost * path(cost, lengths)).sum((1, 2))


def table(rows: torch.Tensor, tokens: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
    """Aligned cost of every ``(A, K, D)`` with every ``(B, N, D)``, as ``(A, B)``. All rows on the left are real."""
    a, b = (torch.nn.functional.normalize(x.float(), dim=-1) for x in (rows, tokens))
    cost = 1 - torch.einsum("akd,bnd->abkn", a, b)
    weight = path(cost.flatten(0, 1), lengths.repeat(len(rows))).view_as(cost)
    return (cost * weight).sum((2, 3))


def pad(states: Sequence[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
    lengths = torch.tensor([len(s) for s in states])
    out = states[0].new_zeros(len(states), int(lengths.max()), states[0].shape[-1])
    for i, s in enumerate(states):
        out[i, : len(s)] = s
    return out, lengths


def distances(a: Sequence[torch.Tensor], b: Sequence[torch.Tensor], part: int = 8192) -> torch.Tensor:
    """Aligned cost between all states of two sets, for any mix of lengths."""
    (x, n), (y, m) = pad(a), pad(b)
    left, right = (i.flatten() for i in torch.meshgrid(torch.arange(len(a)), torch.arange(len(b)), indexing="ij"))
    out = []
    for i, j in zip(left.split(part), right.split(part)):
        cost = token_cost(x[i.to(x.device)], y[j.to(y.device)])
        # Rows after the end of the left state get no weight: each length is aligned apart.
        found = cost.new_zeros(len(i))
        for rows in n[i].unique().tolist():
            mask = n[i] == rows
            own = cost[mask.to(cost.device), :rows]
            found[mask.to(cost.device)] = (own * path(own, m[j[mask]])).sum((1, 2))
        out.append(found)
    return torch.cat(out).unflatten(0, (len(a), len(b)))
