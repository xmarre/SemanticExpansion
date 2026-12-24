"""Measure whether a change of rows reached the model.

The distance between the state and the written rows is the intended change. The next module then reads the state back. A swap that was not applied stops the run, so an image without the donor's plant is never a failed write.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace

import torch

from semantic_expansion.interventions.session import Context, Session, Site, StateEdit


def _relative(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Return ``|a - b| / |b|`` for each sample."""
    a, b = a.float().flatten(1), b.float().flatten(1)
    return (a - b).norm(dim=1) / b.norm(dim=1).clamp_min(1e-12)


class Application:
    """Watch rows that an edit writes. ``rows`` selects the written text tokens, ``None`` all image rows."""

    def __init__(self, edit: StateEdit, rows: torch.Tensor | None):
        self.site, self.steps = Site.parse(edit.site), edit.steps
        self.rows = rows
        self.written: tuple[int, torch.Tensor] | None = None
        self.lengths: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        self.intended: dict[int, torch.Tensor] = {}
        self.residual: dict[int, torch.Tensor] = {}
        self.unchanged: torch.Tensor | None = None
        self.restored: dict[int, torch.Tensor] = {}
        self.edit = replace(edit, change=self._watched(edit.change))

    def _pick(self, state: torch.Tensor) -> torch.Tensor:
        return state if self.rows is None else state[:, self.rows.to(state.device)]

    def _watched(self, change):
        def watched(state: torch.Tensor, context: Context) -> torch.Tensor:
            new = change(state, context)
            before, after = self._pick(state), self._pick(new)
            self.unchanged = None if self.site.seed_dependent else before
            self.written = (context.step, after)
            self.intended[context.step] = _relative(before, after).cpu()
            self.lengths[context.step] = tuple(x.float().norm(dim=-1).cpu() for x in (before, after))
            return new

        return watched

    def listen(self, session: Session):
        """Attach the readback to the module after the site. Remove the returned handle after sampling."""
        model = session.transformer
        if self.site.name == "taps":
            module = model.text_fusion.layerwise_blocks[0]
        elif self.site.order >= 100 and self.site.order - 99 < len(model.transformer_blocks):
            module = model.transformer_blocks[self.site.order - 99]
        else:
            return None

        def hook(_module, args):
            context = session._here()
            if context is None or context.branch != "cond":
                return
            active = context.step in self.steps
            if not active and (self.unchanged is None or context.step < max(self.steps)):
                return
            step, written = self.written or (None, None)
            if active and step != context.step:
                raise RuntimeError(f"{self.site.name}: no state was written in step {context.step}")
            seen = args[0].unflatten(0, (context.batch, context.text_len)) if self.site.name == "taps" else self.site.read(args[0], context)
            if active:
                self.residual[context.step] = _relative(self._pick(seen), written).cpu()
            else:
                # Text states before block 0 do not depend on the image, so the recipient state must come back exactly.
                self.restored[context.step] = _relative(self._pick(seen), self.unchanged).cpu()

        return module.register_forward_pre_hook(hook)

    def _each(self, which: int, sample: int) -> list | None:
        """Return the length of each written text token, by step. Image rows give ``None``."""
        if self.rows is None or self.site.has_taps:
            return None
        return [[round(float(v), 3) for v in self.lengths[s][which][sample]] for s in sorted(self.steps)]

    def report(self, seeds: Sequence[int]) -> list[dict]:
        """Return one record per image. Raise if a planned step was missed or the next module read another state."""
        if set(self.intended) != self.steps or set(self.residual) != self.steps or any(r.any() for r in self.residual.values()):
            raise RuntimeError(f"{self.site.name}: the swap was not applied in every step of {sorted(self.steps)}")
        if any(r.any() for r in self.restored.values()):
            raise RuntimeError(f"{self.site.name}: the change continued after step {max(self.steps)}")
        return [
            {
                "seed": seed, "site": self.site.name, "steps": sorted(self.steps),
                "intended_change": [float(self.intended[s][i]) for s in sorted(self.steps)],
                "residual_after": [float(self.residual[s][i]) for s in sorted(self.steps)],
                "restored_steps": sorted(self.restored),
                "token_length_before": [float(self.lengths[s][0][i].mean()) for s in sorted(self.steps)],
                "token_length_after": [float(self.lengths[s][1][i].mean()) for s in sorted(self.steps)],
                "tokens_before": self._each(0, i), "tokens_after": self._each(1, i),
            }
            for i, seed in enumerate(seeds)
        ]  # fmt: skip
