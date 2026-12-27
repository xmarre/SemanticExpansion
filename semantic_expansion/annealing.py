"""Condition-annealed sampling for the 12-layer text states of Krea 2.

The rule is the one of CADS (arXiv 2310.17347, equations 1 to 4): ``sqrt(g) * y + s * sqrt(1 - g) * n``, then a rescale
to the clean mean and standard deviation. ``g`` falls from 1 at ``tau1`` to 0 at ``tau2``, and new noise is drawn in
every step. Where ``g`` is 0, the rescaled result is pure noise and ``s`` has no effect.

``independent`` follows the paper: every value gets its own noise and one mean and deviation hold for the whole
condition. ``shared`` is an adaptation to Krea 2: the 12 encoder layers read one residual stream, so one noise vector
per token is used for all layers, scaled to the deviation of each layer. This keeps the noise consistent across the
layers that the fusion stage combines.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass, replace

STRUCTURES = ("independent", "shared")


@dataclass(frozen=True)
class Annealing:
    structure: str
    tau1: float
    tau2: float
    scale: float

    def __post_init__(self) -> None:
        if self.structure not in STRUCTURES:
            raise ValueError(f"structure must be one of {STRUCTURES}")
        if not 0 <= self.tau1 < self.tau2 <= 1 or self.scale < 0:
            raise ValueError("expected 0 <= tau1 < tau2 <= 1 and a scale of at least 0")

    def gamma(self, sigma: float) -> float:
        return min(1.0, max(0.0, (self.tau2 - sigma) / (self.tau2 - self.tau1)))

    def record(self, sigmas: Sequence[float]) -> dict:
        return {**asdict(self), "gamma": [round(self.gamma(s), 6) for s in sigmas[:-1]]}

    def apply(self, cond, sigma: float, seeds: Sequence[int], step: int):
        """Return new conditioning for one step. ``seeds`` gives each image its own noise, whatever the batch."""
        import torch

        gamma = self.gamma(sigma)
        if gamma == 1:
            return cond
        clean = cond.embeds.expand(len(seeds), -1, -1, -1)
        mask = cond.mask.expand(len(seeds), -1)
        result = clean.clone()
        for i, seed in enumerate(seeds):
            y = clean[i][mask[i]].float()  # valid tokens, layers, dim
            key = hashlib.sha256(f"annealing/{seed}/{step}".encode()).digest()
            generator = torch.Generator("cpu").manual_seed(int.from_bytes(key[:8], "big") >> 1)
            layers = 1 if self.structure == "shared" else y.shape[1]
            noise = torch.randn(y.shape[0], layers, y.shape[2], generator=generator).to(y)
            axes = (0, 2) if self.structure == "shared" else (0, 1, 2)
            mean, std = y.mean(axes, keepdim=True), y.std(axes, keepdim=True)
            if self.structure == "shared":
                noise = noise * std
            z = math.sqrt(gamma) * y + self.scale * math.sqrt(1 - gamma) * noise
            if gamma == 0:
                z = noise
            z = (z - z.mean(axes, keepdim=True)) / z.std(axes, keepdim=True) * std + mean
            result[i][mask[i]] = z.to(result.dtype)
        return type(cond)(result, mask)


def fused_change(transformer, cond, annealing: Annealing, sigmas: Sequence[float], seeds: Sequence[int]) -> list[float]:
    """Mean relative change of the fused text in each step. This is the strength that the image blocks receive."""
    import torch

    def fuse(c):
        return transformer.text_fusion(c.embeds, attention_mask=c.mask[:, None, None, :]).float()

    with torch.inference_mode():
        mask = cond.mask.expand(len(seeds), -1)
        whole = type(cond)(cond.embeds.expand(len(seeds), -1, -1, -1), mask)
        clean = fuse(whole)
        changes = []
        for step, sigma in enumerate(sigmas[:-1]):
            difference = fuse(annealing.apply(whole, float(sigma), seeds, step)) - clean
            ratios = [(d[m].norm() / c[m].norm()).item() for d, c, m in zip(difference, clean, mask)]
            changes.append(sum(ratios) / len(ratios))
    return changes


def match_scale(transformer, cond, annealing: Annealing, target: Annealing, sigmas, seeds) -> tuple[Annealing, dict]:
    """Choose the scale of ``annealing`` that gives the fused change of ``target`` in the steps with partial noise.

    Steps with ``g = 0`` do not depend on the scale, so they are reported and not matched.
    """
    partial = [i for i, s in enumerate(sigmas[:-1]) if 0 < target.gamma(float(s)) < 1]

    def strength(a: Annealing) -> float:
        changes = fused_change(transformer, cond, a, sigmas, seeds)
        return sum(changes[i] for i in partial) / len(partial)

    wanted, low, high = strength(target), 0.0, 4.0
    if not strength(replace(annealing, scale=high)) >= wanted:
        raise ValueError("no scale up to 4 reaches the wanted change of the fused text")
    for _ in range(12):
        middle = (low + high) / 2
        low, high = (middle, high) if strength(replace(annealing, scale=middle)) < wanted else (low, middle)
    result = replace(annealing, scale=round(high, 4))
    return result, {
        "seeds": list(seeds),
        "matched_steps": partial,
        "target_change": [round(v, 4) for v in fused_change(transformer, cond, target, sigmas, seeds)],
        "change": [round(v, 4) for v in fused_change(transformer, cond, result, sigmas, seeds)],
    }


# The first two use the values that the paper lists for Stable Diffusion. With them, the first three Turbo steps
# receive no text at all. The other two are the fixed fallback, in which only the first step receives none.
# The scale of the shared form is a start value. The runner matches it to the independent form with match_scale.
ANNEALINGS = {
    f"cads-{structure}{suffix}": Annealing(structure, 0.6, tau2, 0.25)
    for suffix, tau2 in (("", 0.9), ("-late", 1.0))
    for structure in STRUCTURES
}
