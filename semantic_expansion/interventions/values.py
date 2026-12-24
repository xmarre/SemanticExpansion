"""Values that an edit writes into the selected text rows."""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Sequence

import torch

from semantic_expansion.interventions.rows import RowPlan
from semantic_expansion.interventions.session import Context

MODES = ("donor", "random", "tap_permuted")


def tap_permutation(taps: int, seed: int) -> torch.Tensor:
    """Return a permutation that moves every tap."""
    generator = torch.Generator().manual_seed(seed)
    while True:
        order = torch.randperm(taps, generator=generator)
        if taps < 2 or not (order == torch.arange(taps)).any():
            return order


def _sample_generator(seed: int, sample_seed: int) -> torch.Generator:
    """The hash keeps the draw apart from the diffusion noise, which uses the sample seed itself."""
    digest = hashlib.sha256(f"direction/{seed}/{sample_seed}".encode()).digest()
    return torch.Generator().manual_seed(int.from_bytes(digest[:7], "big"))


def row_writer(
    plan: RowPlan,
    donor: Callable[[Context], torch.Tensor],
    *,
    mode: str = "donor",
    strength: float = 1.0,
    seed: int = 0,
    taps: Sequence[int] | None = None,
    sample_seeds: Sequence[int] | None = None,
) -> Callable[[torch.Tensor, Context], torch.Tensor]:
    """Return the ``change`` function of a ``StateEdit``. ``plan`` has a batch axis.

    * ``donor``: ``x + strength * (d - x)``. At strength 1 the donor state is copied without arithmetic.
    * ``random``: a random direction with the length of ``strength * (d - x)`` for each token and tap. Rows without a
      recipient state get a random vector with the length of ``d``. The direction is equal for all steps. It is equal for
      all samples, or drawn from ``seed`` and the seed of each sample if ``sample_seeds`` is given.
    * ``tap_permuted``: donor states with the tap axis in a wrong order.

    ``taps`` limits the change to some taps, at sites that have a tap axis.
    """
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
    if strength != 1.0 and mode != "random" and bool(plan.added.any()):
        raise ValueError("added rows have no recipient state, so partial strength is undefined")
    if taps is not None and bool(plan.added.any()):
        raise ValueError("added rows have no recipient state, so all taps must come from the donor")

    def change(state: torch.Tensor, context: Context) -> torch.Tensor:
        device, trailing = state.device, state.ndim - 2
        if trailing != 2 and (mode == "tap_permuted" or taps is not None):
            raise ValueError("this site has no tap axis")
        index = plan.source.to(device).reshape(*plan.source.shape, *[1] * trailing).expand_as(state)
        value = donor(context).to(state).expand_as(state).gather(1, index)
        select = plan.select.to(device).reshape(*plan.select.shape, *[1] * trailing)
        if mode == "tap_permuted":
            value = value[:, :, tap_permutation(state.shape[2], seed).to(device)]
        if mode == "random":
            added = plan.added.to(device).reshape(*plan.added.shape, *[1] * trailing)
            base = state.float().masked_fill(added, 0.0)
            length = (value.float() - base).norm(dim=-1, keepdim=True)
            if sample_seeds is None:
                noise = torch.randn(state.shape[1:], generator=torch.Generator().manual_seed(seed))
            else:
                noise = torch.stack([torch.randn(state.shape[1:], generator=_sample_generator(seed, s)) for s in sample_seeds])
            noise = noise.to(device)
            value = (base + strength * length * noise / noise.norm(dim=-1, keepdim=True)).to(state.dtype)
        elif strength != 1.0:
            value = torch.lerp(state.float(), value.float(), strength).to(state.dtype)
        if taps is not None:
            chosen = torch.zeros(state.shape[2], dtype=torch.bool, device=device)
            chosen[list(taps)] = True
            select = select & chosen[None, None, :, None]
        return torch.where(select, value, state)

    return change
