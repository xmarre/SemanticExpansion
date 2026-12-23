"""Measure whether a donor swap reached the model.

The distance between recipient and donor before the write is the intended change. The next module then reads the state
back. A swap that was not applied stops the run, so an image without the donor's plant is never a failed write.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import replace

import torch

from semantic_expansion.interventions.session import Context, Session, Site, StateEdit


def _relative(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Return ``|a - b| / |b|`` for each sample."""
    a, b = a.float().flatten(1), b.float().flatten(1)
    return (a - b).norm(dim=1) / b.norm(dim=1).clamp_min(1e-12)


class Application:
    """Watch one full replacement by a donor. ``rows`` selects the text tokens of the donor, ``None`` all image rows."""

    def __init__(self, edit: StateEdit, donor: Callable[[Context], torch.Tensor], rows: torch.Tensor | None):
        self.site, self.steps = Site.parse(edit.site), edit.steps
        self.donor, self.rows = donor, rows
        self.intended: dict[int, torch.Tensor] = {}
        self.residual: dict[int, torch.Tensor] = {}
        self.edit = replace(edit, change=self._watched(edit.change))

    def _pick(self, state: torch.Tensor) -> torch.Tensor:
        return state if self.rows is None else state[:, self.rows.to(state.device)]

    def _watched(self, change):
        def watched(state: torch.Tensor, context: Context) -> torch.Tensor:
            donor = self.donor(context).to(state)
            self.intended[context.step] = _relative(self._pick(state), self._pick(donor)).cpu()
            return change(state, context)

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
            if context is None or context.branch != "cond" or context.step not in self.steps:
                return
            donor = self.donor(context).to(args[0])
            seen = args[0].unflatten(0, (context.batch, context.text_len)) if self.site.name == "taps" else self.site.read(args[0], context)
            self.residual[context.step] = _relative(self._pick(seen), self._pick(donor)).cpu()

        return module.register_forward_pre_hook(hook)

    def report(self, seeds: Sequence[int]) -> list[dict]:
        """Return one record per image. Raise if a planned step was missed or a state differs from the donor."""
        if set(self.intended) != self.steps or set(self.residual) != self.steps or any(r.any() for r in self.residual.values()):
            raise RuntimeError(f"{self.site.name}: the swap was not applied in every step of {sorted(self.steps)}")
        return [
            {
                "seed": seed, "site": self.site.name, "steps": sorted(self.steps),
                "intended_change": [float(self.intended[s][i]) for s in sorted(self.steps)],
                "residual_after": [float(self.residual[s][i]) for s in sorted(self.steps)],
            }
            for i, seed in enumerate(seeds)
        ]  # fmt: skip
