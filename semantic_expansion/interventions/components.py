"""Measure how strongly generic runs already point in the direction that a name gives to the image rows.

``Replay`` first repeats known images and compares their file hashes. ``changes`` runs the generic text and the same text
with added name rows on equal latents, so the image rows differ only by the name. ``directions`` turns these changes into
one unit vector for each kind, block and step. ``projections`` reads other generic runs along these vectors. No state is
changed in the measured runs, and no label is read. A projection is descriptive: it shows no use by the model.
"""

from __future__ import annotations

import hashlib
import io
import math
from collections.abc import Callable, Mapping, Sequence
from contextlib import contextmanager

import torch

from semantic_expansion.backends import krea2 as k2
from semantic_expansion.interventions.application import Application
from semantic_expansion.interventions.rows import plan_rows, stack_plans
from semantic_expansion.interventions.session import Capture, Session, Site, StateEdit
from semantic_expansion.interventions.values import row_writer

Cell = tuple[int, int]
"""A block and a step."""


class _Reached(Exception):
    pass


@contextmanager
def _stop_after(transformer, block: int):
    """End a model call after ``block``. Enter it after the session, so that the hooks of the session run first."""

    def stop(*_):
        raise _Reached

    handle = transformer.transformer_blocks[block].register_forward_hook(stop)
    try:
        yield
    except _Reached:
        pass
    finally:
        handle.remove()


def png_hash(image) -> str:
    """Return the SHA-256 of the PNG file that ``generate.run`` would write."""
    file = io.BytesIO()
    image.save(file, format="PNG")
    return hashlib.sha256(file.getvalue()).hexdigest()


class Reader:
    """Run generic trajectories of one sampler. ``steps`` and ``blocks`` select what is measured."""

    def __init__(self, sampler, generic: str, blocks: Sequence[int], steps: Sequence[int], tick: Callable[[float], None] = lambda work: None):
        if sampler.config.guidance:
            raise ValueError("the measurement supports only runs without guidance")
        if not 0 <= min(steps) <= max(steps) < sampler.config.steps:
            raise ValueError(f"steps {list(steps)} do not fit in {sampler.config.steps}")
        self.sampler, self.generic, self.tick = sampler, generic, tick
        self.blocks, self.steps = sorted(blocks), sorted(steps)
        self.started: dict[tuple[int, int], torch.Tensor] = {}

    def _denoise(self, seeds: Sequence[int], call: Callable, steps: int) -> torch.Tensor:
        s = self.sampler
        noise = k2.initial_noise(seeds, s.config, s.dtype, s.device)
        cond = s.text.encode([self.generic] * len(seeds))
        return k2.denoise(call, noise, s.config.sigmas()[: steps + 1], s.config, cond)

    @torch.no_grad()
    def replay(self, seeds: Sequence[int]) -> list[str | None]:
        """Repeat unchanged images in memory and return their hashes. Keep the latents at the start of each measured step."""
        s, step = self.sampler, -1

        def call(**kwargs):
            nonlocal step
            step += 1
            if step in self.steps:
                for seed, latents in zip(seeds, kwargs["hidden_states"]):
                    self.started[seed, step] = latents.detach().to("cpu", copy=True)
            self.tick(len(seeds))
            return s.transformer(**kwargs)

        latents = self._denoise(seeds, call, s.config.steps)
        finite = latents.isfinite().flatten(1).all(1).tolist()
        images = s.decoder.decode(latents.nan_to_num(), s.config)
        return [png_hash(image) if ok else None for image, ok in zip(images, finite)]

    def _measure(self, seeds: Sequence[int], at: Callable[[int, dict, dict], None], reduce: Callable[[Cell], Callable | None]) -> None:
        """Run the generic text up to the last measured step. ``at`` receives the step, the call and the image rows by block."""
        s, step = self.sampler, -1

        def call(**kwargs):
            nonlocal step
            step += 1
            self.tick(len(seeds))
            if step not in self.steps:
                return s.transformer(**kwargs)
            for seed, latents in zip(seeds, kwargs["hidden_states"]):
                if (seed, step) in self.started and not torch.equal(self.started[seed, step], latents.cpu()):
                    raise RuntimeError(f"seed {seed}: the latents of step {step} differ from those of the replayed image")
            captures = [Capture(f"block.{b:02d}.image", reduce=reduce((b, step))) for b in self.blocks]
            with Session(s.transformer, _cond(kwargs), captures=captures) as session:
                out = session(**kwargs)
            at(step, kwargs, _by_block(session))
            return out

        self._denoise(seeds, call, max(self.steps) + 1)

    @torch.no_grad()
    def changes(self, seeds: Sequence[int], names: Sequence[str], site: str) -> dict[Cell, torch.Tensor]:
        """Return ``cell -> (names, seeds, dim)``: the change of the image rows by each name, averaged over positions.

        The name rows are read after ``site`` from a run of ``generic, name`` on the same latents, and are added there.
        """
        s, before = self.sampler, Site.parse(site)
        if before.order < 100 or before.stream != "text" or before.order - 100 >= min(self.blocks):
            raise ValueError(f"the name rows need a text site before block {min(self.blocks)}, got {site}")
        recipient, n = s.rows_of(self.generic, self.generic), len(seeds)
        texts = [f"{self.generic}, {name}" for name in names]
        plans = [stack_plans([plan_rows(recipient, s.rows_of(self.generic, t), ("name",))] * n) for t in texts]
        conds = [s.text.encode([t] * n).to(s.device) for t in texts]
        found: dict[Cell, list[torch.Tensor]] = {(b, t): [] for b in self.blocks for t in self.steps}

        def at(step, kwargs, generic) -> None:
            for plan, cond in zip(plans, conds):
                call = {**kwargs, "encoder_hidden_states": cond.embeds, "encoder_attention_mask": cond.mask}
                with Session(s.transformer, cond, captures=[Capture(site)]) as donor, _stop_after(s.transformer, before.order - 100):
                    donor(**call)
                ((_, state),) = donor.states.items()
                writer = row_writer(plan, lambda _context, state=state: state)
                # Each session below holds one model call, which is its step 0.
                edit = StateEdit(site, writer, plan.mask.to(s.device), frozenset({0}))
                watch = Application(edit, plan.select[0] & plan.mask[0])
                captures = [Capture(f"block.{b:02d}.image") for b in self.blocks]
                with Session(s.transformer, _cond(kwargs), edits=[watch.edit], captures=captures) as session:
                    handle = watch.listen(session)
                    try:
                        with _stop_after(s.transformer, max(self.blocks)):
                            session(**kwargs)
                    finally:
                        handle.remove()
                watch.report(seeds)
                for block, rows in _by_block(session).items():
                    found[block, step].append((rows.float() - generic[block].float()).mean(1).double().cpu())
                depth = len(s.transformer.transformer_blocks)
                self.tick(n * (before.order - 99 + max(self.blocks) + 1) / depth)

        self._measure(seeds, at, lambda cell: None)
        return {cell: torch.stack(parts) for cell, parts in found.items()}

    @torch.no_grad()
    def projections(self, seeds: Sequence[int], units: Mapping[Cell, torch.Tensor]) -> dict[Cell, torch.Tensor]:
        """Return ``cell -> (seeds, kinds, positions)``: the image rows along the unit vectors ``(kinds, dim)``."""
        found: dict[Cell, torch.Tensor] = {}

        def reduce(cell):
            return lambda state: (state.float() @ units[cell].to(state.device, torch.float32).T).transpose(1, 2)

        def at(step, _kwargs, rows) -> None:
            found.update({(block, step): value.cpu() for block, value in rows.items()})

        self._measure(seeds, at, reduce)
        return found


def _cond(kwargs: Mapping) -> k2.TextConditioning:
    return k2.TextConditioning(kwargs["encoder_hidden_states"], kwargs["encoder_attention_mask"])


def _by_block(session: Session) -> dict[int, torch.Tensor]:
    return {Site.parse(site).order - 100: state for (site, _, _), state in session.states.items()}


def contrast(changes: torch.Tensor) -> torch.Tensor:
    """Return for each kind the mean change over seeds minus the mean of this value over the other kinds.

    The results sum to zero over the kinds. One kind therefore depends on the choice of the others, and some negative
    cosines between kinds follow from the formula alone.
    """
    mean = changes.mean(1)
    return mean - (mean.sum(0, keepdim=True) - mean) / (len(mean) - 1)


def directions(changes: torch.Tensor) -> tuple[torch.Tensor, dict]:
    """Return unit vectors ``(kinds, dim)`` and their report from changes ``(kinds, seeds, dim)``."""
    if changes.shape[0] < 2 or changes.shape[1] < 2 or changes.shape[1] % 2:
        raise ValueError(f"directions need two kinds and an even number of seeds, got {tuple(changes.shape)}")
    whole, half = contrast(changes), changes.shape[1] // 2
    length = whole.norm(dim=1)
    if not whole.isfinite().all() or not (length > 0).all():
        raise ValueError("a direction has no length or is not finite")
    units = whole / length[:, None]
    first, second = (contrast(part) for part in (changes[:, :half], changes[:, half:]))
    first, second = first / first.norm(dim=1, keepdim=True), second / second.norm(dim=1, keepdim=True)
    # The next two values use only directions from the other half of the seeds. The first is the whole change by one name.
    # The second is its contrasted change, and only this one can be compared with ``length``.
    held_out = torch.cat([torch.einsum("ksd,kd->ks", changes[:, :half], second), torch.einsum("ksd,kd->ks", changes[:, half:], first)], 1)
    contrasted = ((contrast(changes[:, :half]) * second).sum(1) + (contrast(changes[:, half:]) * first).sum(1)) / 2
    along = torch.einsum("ksd,jd->ksj", changes, units)
    raw, raw_halves = changes.mean(1), [changes[:, :half].mean(1), changes[:, half:].mean(1)]
    cosine = torch.nn.functional.cosine_similarity
    return units, {
        "length": length.tolist(),
        "half_cosine": (first * second).sum(1).tolist(),
        "mean_change_along": along.mean(1).diagonal().tolist(),
        "mean_change_along_other_half": held_out.mean(1).tolist(),
        "mean_contrast_along_other_half": contrasted.tolist(),
        "change_along": along.tolist(),
        "cosine_between_kinds": (units @ units.T).tolist(),
        # The same without the contrast: the mean change by each name, whatever the other kinds are.
        "raw_length": raw.norm(dim=1).tolist(),
        "raw_half_cosine": cosine(*raw_halves, dim=1).tolist(),
        "raw_cosine_between_kinds": cosine(raw[:, None], raw[None], dim=-1).tolist(),
    }


def summary(values: torch.Tensor, share: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the mean over positions and the mean of the highest ``share`` of positions.

    The highest positions are not centered: places that are high in every image count. ``positions`` separates them.
    """
    count = max(1, math.ceil(share * values.shape[-1]))
    return values.double().mean(-1), values.double().topk(count, dim=-1).values.mean(-1)


def positions(values: torch.Tensor, share: float, grid: tuple[int, int]) -> dict:
    """Describe the highest ``share`` of positions of ``values`` ``(seeds, kinds, positions)`` with and without fixed places.

    ``highest_centered`` first subtracts the mean over all given seeds at each position. ``border_share`` is the part of
    the highest positions on the outer ring of the ``grid`` (rows, columns), for each kind, against ``border_expected``.
    """
    rows, columns = grid
    if values.shape[0] < 2 or values.shape[-1] != rows * columns:
        raise ValueError(f"needs two seeds and {rows}x{columns} positions, got {tuple(values.shape)}")
    border = torch.zeros(rows, columns, dtype=torch.double, device=values.device)
    border[[0, -1]] = border[:, [0, -1]] = 1
    border, raw = border.flatten(), values.double()
    centered = raw - raw.mean(0)
    count = max(1, math.ceil(share * values.shape[-1]))
    place = {name: border[x.topk(count, dim=-1).indices].mean((0, 2)).tolist() for name, x in (("raw", raw), ("centered", centered))}
    return {
        "highest_centered": centered.topk(count, dim=-1).values.mean(-1).tolist(),
        "border_share": place, "border_expected": border.mean().item(),
    }  # fmt: skip
