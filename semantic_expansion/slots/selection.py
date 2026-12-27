"""Objectives for the choice of a kind, in the space of identity codes.

One signal cannot tell all bad answers from good ones, so each has its own task:

* ``energy``: the answers of many seeds cover the listed kinds. It does not see blends.
* ``Critic.real``: one answer looks like a single real kind of *any* category, and not like a blend or noise.
* ``Critic.fits``: the answer belongs to the category of the prompt.

The critic is fitted before the selector and then frozen. Its use needs evidence on kinds and categories that it never saw.
"""

from __future__ import annotations

import torch
from torch import nn


def unit(x: torch.Tensor) -> torch.Tensor:
    return torch.nn.functional.normalize(x, dim=-1)


def gap(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Euclidean distance of unit vectors. The small number keeps the gradient finite for equal vectors."""
    return (2 - 2 * unit(a) @ unit(b).transpose(-1, -2)).clamp_min(0).add(1e-6).sqrt()


def energy(drawn: torch.Tensor, listed: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
    """Energy distance of ``(..., S, D)`` drawn and ``(..., T, D)`` listed codes, without pairs of a code with itself.

    ``mask`` marks the real entries of ``listed``. The value is an unbiased estimate and can be negative.
    """
    count = drawn.shape[-2]
    mask = torch.ones(listed.shape[:-1], dtype=torch.bool, device=listed.device) if mask is None else mask
    weight = mask / mask.sum(-1, keepdim=True)
    across = (gap(drawn, listed) * weight[..., None, :]).sum((-1, -2)) / count
    inner = gap(drawn, drawn)
    inner = (inner.sum((-1, -2)) - inner.diagonal(dim1=-2, dim2=-1).sum(-1)) / (count * (count - 1))
    n = mask.sum(-1)
    pairs = gap(listed, listed) * mask[..., None, :] * mask[..., :, None]
    own = (pairs.sum((-1, -2)) - pairs.diagonal(dim1=-2, dim2=-1).sum(-1)) / (n * (n - 1)).clamp_min(1)
    return 2 * across - inner - own


def block(size: int, width: int, out: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(size, width), nn.SiLU(), nn.LayerNorm(width), nn.Linear(width, width), nn.SiLU(), nn.LayerNorm(width), nn.Linear(width, out))


class Selector(nn.Module):
    """Context and seed to one identity code. The seed also scales the hidden values, so it can switch between kinds."""

    def __init__(self, context: int, code: int, seed: int = 16, width: int = 512):
        super().__init__()
        self.seed_dim = seed
        self.read = nn.Sequential(nn.Linear(context, width), nn.SiLU(), nn.LayerNorm(width))
        self.turn = nn.Sequential(nn.Linear(seed, width), nn.SiLU(), nn.Linear(width, 2 * width))
        self.body = block(width, width, code)

    def forward(self, context: torch.Tensor, seeds: torch.Tensor) -> torch.Tensor:
        """``context`` ``(..., C)`` and ``seeds`` ``(..., S, Z)`` give unit codes ``(..., S, D)``."""
        scale, shift = self.turn(seeds).chunk(2, -1)
        return unit(self.body(self.read(context)[..., None, :] * (1 + scale) + shift))


class Critic(nn.Module):
    def __init__(self, context: int, code: int, width: int = 512):
        super().__init__()
        self.realness = block(code, width, 1)
        self.left, self.right = block(context, width, 64), block(code, width, 64)
        self.level = nn.Parameter(torch.zeros(()))

    def real(self, codes: torch.Tensor) -> torch.Tensor:
        return self.realness(codes)[..., 0]

    def fits(self, context: torch.Tensor, codes: torch.Tensor) -> torch.Tensor:
        return 10 * (unit(self.left(context))[..., None, :] * unit(self.right(codes))).sum(-1) + self.level

    def table(self, context: torch.Tensor, codes: torch.Tensor) -> torch.Tensor:
        """``fits`` of every context ``(C, H)`` with every code ``(N, D)``."""
        return 10 * unit(self.left(context)) @ unit(self.right(codes)).T + self.level


def false_kinds(codes: torch.Tensor, mask: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
    """Negatives for ``real`` from ``(C, T, D)`` listed codes: blends of two or three, averages, noise around the centre.

    Every form keeps the category. A critic can thus not use the category as a hint.
    """
    size, most, dim = codes.shape
    device = codes.device
    rand = lambda *s: torch.rand(*s, generator=generator, device=device)  # noqa: E731
    share = -(rand(size, most, most).clamp_min(1e-9)).log() * mask[:, None]
    # Keep the two or three largest shares, so that a blend holds few kinds.
    keep = 2 + (rand(size, most, 1) < 0.5).long()
    order = share.argsort(-1, descending=True).argsort(-1)
    blend = (share * (order < keep)) / (share * (order < keep)).sum(-1, keepdim=True).clamp_min(1e-9)
    blend = 0.2 / keep + 0.8 * blend  # no partner is negligible
    blend = blend * (order < keep) * mask[:, None]
    centre = (codes * mask[..., None]).sum(1, keepdim=True) / mask.sum(1)[:, None, None]
    spread = ((codes - centre) * mask[..., None]).norm(dim=-1).sum(1) / mask.sum(1)
    noise = unit(torch.randn(size, most, dim, generator=generator, device=device)) * spread[:, None, None]
    part = rand(size, most, 1)
    # Noise that follows the differences between the kinds of all categories, and noise in all directions.
    pool = (codes - centre)[mask]
    mixed = torch.randn(size, most, len(pool), generator=generator, device=device) @ pool / len(pool) ** 0.5
    noise = torch.where(rand(size, most, 1) < 0.5, noise, mixed)
    return unit(torch.where(part < 0.6, blend @ codes, torch.where(part < 0.7, centre + 0.1 * noise, centre + noise)))


def critic_loss(critic: Critic, context: torch.Tensor, codes: torch.Tensor, mask: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
    """``context`` ``(C, H)``, listed codes ``(C, T, D)``. Other categories of the batch are the negatives of ``fits``."""
    bce = nn.functional.binary_cross_entropy_with_logits
    size, most, dim = codes.shape
    noisy = unit(codes + 0.02 * torch.randn(codes.shape, generator=generator, device=codes.device))
    yes, no = critic.real(noisy)[mask], critic.real(false_kinds(codes, mask, generator))[mask]
    loss = bce(yes, torch.ones_like(yes)) + bce(no, torch.zeros_like(no))
    pairs = critic.table(context, codes.flatten(0, 1))
    own = torch.eye(size, dtype=torch.bool, device=codes.device).repeat_interleave(most, 1)
    used = mask.flatten().expand(size, -1)
    return loss + bce(pairs[own & used], torch.ones(int((own & used).sum()), device=codes.device)) + bce(pairs[~own & used], torch.zeros(int((~own & used).sum()), device=codes.device))


def selection_loss(drawn: torch.Tensor, context: torch.Tensor, listed: torch.Tensor, mask: torch.Tensor, critic: Critic | None, real: float = 0.1, fits: float = 0.1) -> dict[str, torch.Tensor]:
    out = {"energy": energy(drawn, listed, mask).mean()}
    if critic is not None:
        out |= {"real": real * nn.functional.softplus(-critic.real(drawn)).mean(), "fits": fits * nn.functional.softplus(-critic.fits(context, drawn)).mean()}
    return out


class Codebook(nn.Module):
    """Residual quantization: a code is the sum of one entry from each level.

    ``levels`` times ``entries`` vectors describe ``entries ** levels`` combinations. No entry stands for one kind, and
    combinations that never occurred can be written. ``fit`` uses plain k-means on each level.
    """

    def __init__(self, dim: int, levels: int = 4, entries: int = 64):
        super().__init__()
        self.register_buffer("table", torch.zeros(levels, entries, dim))

    @torch.no_grad()
    def fit(self, codes: torch.Tensor, generator: torch.Generator, rounds: int = 25) -> Codebook:
        left = codes.clone()
        levels, entries, _ = self.table.shape
        for level in range(levels):
            order = torch.randperm(len(left), generator=generator, device=left.device)
            pick = order.repeat(-(-entries // len(left)))[:entries]
            centres = left[pick]
            for _ in range(rounds):
                owner = torch.cdist(left, centres).argmin(1)
                total = torch.zeros_like(centres).index_add_(0, owner, left)
                count = torch.bincount(owner, minlength=entries).to(left)[:, None]
                # An empty entry restarts at a random code.
                fresh = left[torch.randint(len(left), (entries,), generator=generator, device=left.device)]
                centres = torch.where(count > 0, total / count.clamp_min(1), fresh)
            self.table[level] = centres
            left = left - centres[torch.cdist(left, centres).argmin(1)]
        return self

    @torch.no_grad()
    def write(self, codes: torch.Tensor, width: int = 8) -> torch.Tensor:
        """Entries ``(..., levels)`` of the nearest sum, by a beam search of this width."""
        flat = codes.flatten(0, -2)
        rows = torch.arange(len(flat), device=flat.device)[:, None]
        left, found = flat[:, None], torch.zeros(len(flat), 1, 0, dtype=torch.long, device=flat.device)
        for table in self.table:
            cost = torch.cdist(left, table.expand(len(flat), -1, -1)).flatten(1)
            best = cost.topk(min(width, cost.shape[1]), largest=False).indices
            parent, entry = best // len(table), best % len(table)
            left, found = left[rows, parent] - table[entry], torch.cat([found[rows, parent], entry[..., None]], -1)
        return found[:, 0].unflatten(0, codes.shape[:-1])

    def read(self, entries: torch.Tensor) -> torch.Tensor:
        return sum(self.table[level][entries[..., level]] for level in range(len(self.table)))


class Best:
    """Keep the weights with the lowest loss on held-out contexts. Longer training stores the contexts and loses kinds."""

    def __init__(self, model: nn.Module, loss):
        self.model, self.loss, self.value, self.step, self.weights, self.curve = model, loss, torch.inf, 0, None, []

    @torch.no_grad()
    def look(self, step: int) -> None:
        mode = self.model.training
        value = float(self.loss(self.model.eval()))
        self.model.train(mode)
        self.curve.append((step, round(value, 4)))
        if value < self.value:
            self.value, self.step, self.weights = value, step, {k: v.detach().clone() for k, v in self.model.state_dict().items()}

    def restore(self) -> None:
        if self.weights is not None:
            self.model.load_state_dict(self.weights)


class Levels(nn.Module):
    """One small network for each level, stored together. Training runs all levels in one product."""

    def __init__(self, levels: int, width: int, entries: int):
        super().__init__()
        start = lambda *shape: nn.Parameter(torch.empty(levels, *shape).uniform_(-(width**-0.5), width**-0.5))  # noqa: E731
        self.scale, self.shift = nn.Parameter(torch.ones(levels, 1, width)), nn.Parameter(torch.zeros(levels, 1, width))
        self.first, self.first_bias, self.last, self.last_bias = start(width, width), start(1, width), start(width, entries), start(1, entries)

    def forward(self, x: torch.Tensor, level: int | slice = slice(None)) -> torch.Tensor:
        """``(L, N, W)`` gives ``(L, N, entries)``."""
        level = slice(level, level + 1) if isinstance(level, int) else level
        x = nn.functional.layer_norm(x, x.shape[-1:]) * self.scale[level] + self.shift[level]
        x = nn.functional.silu(torch.baddbmm(self.first_bias[level], x, self.first[level]))
        return torch.baddbmm(self.last_bias[level], x, self.last[level])


class DiscreteSelector(nn.Module):
    """Choose a kind as a sum of code entries, one level after the other, plus a predicted category centre.

    Every choice sees the context and the entries before it. The loss is the negative log likelihood of the listed
    kinds. A distance rewards an average of several kinds, but here each sample is one combination, so the average costs
    more than any listed kind. The seed holds one uniform number for each level: one seed gives one kind, repeatably.
    """

    def __init__(self, context: int, codebook: Codebook, width: int = 512, dropout: float = 0.1, centre: torch.Tensor | None = None):
        """With ``centre``, codes are relative to this one vector. Without it, the model predicts a centre for each prompt."""
        super().__init__()
        self.codebook = codebook
        self.levels, entries, dim = codebook.table.shape
        self.drop = nn.Dropout(dropout)
        self.read = nn.Sequential(nn.Linear(context, width), nn.SiLU(), nn.LayerNorm(width), nn.Linear(width, width), nn.SiLU())
        self.before = nn.Linear(dim, width, bias=False)
        self.steps = Levels(self.levels, width, entries)
        self.middle = nn.Linear(width, dim) if centre is None else None
        self.register_buffer("centre", centre)

    def hidden(self, context: torch.Tensor) -> torch.Tensor:
        return self.read(self.drop(context))

    def loss(self, context: torch.Tensor, codes: torch.Tensor, mask: torch.Tensor, entries: torch.Tensor | None = None, middle: float = 4.0) -> torch.Tensor:
        """``context`` ``(C, H)`` and target ``codes`` ``(C, T, D)``. ``mask`` holds the weight of each target of a prompt.
        ``entries`` saves the search if the code entries of the targets are known."""
        hidden, weight = self.hidden(context), mask / mask.sum(1, keepdim=True)
        if self.middle is None:
            total, left = 0.0, codes - self.centre
        else:
            centre = (codes * weight[..., None]).sum(1)
            total, left = middle * (self.middle(hidden) - centre).square().sum(-1).mean(), codes - centre[:, None]
        entries = self.codebook.write(left) if entries is None else entries
        # (L, C, T, D): the entries of every level, and the sum of the entries before each level.
        chosen = torch.stack([self.codebook.table[level][entries[..., level]] for level in range(self.levels)])
        so_far = chosen.cumsum(0) - chosen
        hidden = self.drop(hidden.expand(self.levels, -1, -1))[:, :, None]
        logits = self.steps((hidden + self.before(so_far)).flatten(1, 2))
        each = nn.functional.cross_entropy(logits.flatten(0, 1), entries.movedim(-1, 0).flatten(), reduction="none").view(self.levels, *mask.shape)
        return total + (each * weight).sum((0, 2)).mean()

    def forward(self, context: torch.Tensor, seeds: torch.Tensor, temperature: float = 1.0) -> torch.Tensor:
        """``context`` ``(C, H)`` and uniform ``seeds`` ``(C, S, levels)`` give unit codes ``(C, S, D)``."""
        hidden = self.hidden(context)
        so_far = torch.zeros(*seeds.shape[:2], self.codebook.table.shape[-1], device=context.device)
        for level in range(self.levels):
            logits = self.steps((hidden[:, None] + self.before(so_far)).flatten(0, 1)[None], level)[0].unflatten(0, seeds.shape[:2])
            share = (logits / temperature).softmax(-1).cumsum(-1)
            # The last sum can be slightly below 1, so the seed is scaled to it.
            chosen = (share <= seeds[..., level : level + 1] * share[..., -1:]).sum(-1).clamp_max(share.shape[-1] - 1)
            so_far = so_far + self.codebook.table[level][chosen]
        return unit((self.centre if self.middle is None else self.middle(hidden)[:, None]) + so_far)
