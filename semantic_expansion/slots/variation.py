"""Seeded, spatially coherent change of the image rows at one block of the frozen image transformer.

At the output of one block, image rows ``h`` (tokens, width) of one image become

    h' = h - (1 - keep) * mu + scale * d

``mu`` is the spatial mean of ``h`` over the image rows of this image in this forward pass, shape (1, width). It needs no
second diffusion seed and no further forward pass. ``d`` is one fixed tensor (tokens, width). Text rows do not change here.
Both strengths follow ``sigma / sigma of the first active step``.

``d`` is noise ``e`` of the semantic seed (tokens, width) with a low-pass spectrum, times the square root of the feature
covariance of the unmodified image: ``d ~ e V S V'``. The product does not depend on the sign or the order of the columns
of ``V``, nor on a rotation inside equal singular values. The basis is computed once, and ``d`` is reused in all steps, so
the choice of a seed cannot change on the way. The control ``e V S R'`` keeps the spatial fields, the rank and the weights and
replaces only the feature directions by random orthonormal ones ``R``.
"""

from __future__ import annotations

import contextlib
import hashlib
import math
from collections.abc import Callable

import torch


def stream(*names) -> torch.Generator:
    """An own generator for each purpose, independent of the diffusion noise."""
    digest = hashlib.sha256("/".join(map(str, ("transformer variation", *names))).encode()).digest()
    return torch.Generator("cpu").manual_seed(int.from_bytes(digest[:8], "big") >> 1)


def basis(h: torch.Tensor, components: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Leading right singular vectors (width, components) and singular values of the centred rows."""
    x = h.float() - h.float().mean(0, keepdim=True)
    values, left = torch.linalg.eigh(x @ x.T)
    n = min(components, len(x) - 1, x.shape[1])
    s, left = values[-n:].flip(0).clamp_min(0).sqrt(), left[:, -n:].flip(1)
    v, r = torch.linalg.qr(x.T @ left / s.clamp_min(1e-6 * s[0]))
    return v * r.diagonal().sign(), s


def random_basis(width: int, components: int, *names) -> torch.Tensor:
    return torch.linalg.qr(torch.randn(width, components, generator=stream("directions", *names)))[0]


def coherent(noise: torch.Tensor, exponent: float) -> torch.Tensor:
    """Low-pass ``noise`` (side, side, width) with the amplitude ``1 / (1 + cycles per image) ** exponent``."""
    side = noise.shape[0]
    f = torch.fft.fftfreq(side, 1 / side, device=noise.device)
    radius = (f[:, None] ** 2 + f[None, :] ** 2).sqrt()
    return torch.fft.ifft2(torch.fft.fft2(noise, dim=(0, 1)) / (1 + radius[..., None]) ** exponent, dim=(0, 1)).real


def fields(seed: int, tokens: int, v: torch.Tensor, s: torch.Tensor, exponent: float) -> torch.Tensor:
    """Weighted coefficients (tokens, components) of a semantic seed. Equal for own and random directions."""
    side = math.isqrt(tokens)
    if side * side != tokens:
        raise ValueError("the image rows must form a square")
    noise = torch.randn(side, side, v.shape[0], generator=stream("semantic", seed)).to(v.device)
    return coherent(noise, exponent).flatten(0, 1) @ v * (s / s.mean())


def direction(weighted: torch.Tensor, columns: torch.Tensor, size: float) -> torch.Tensor:
    d = weighted @ columns.T
    return d * (size / d.norm())


class Change:
    """One arm at one site. ``fraction`` is the schedule value of the current step. ``None`` as ``d`` adds nothing."""

    def __init__(self, d: torch.Tensor | None, scale: float, keep: float):
        self.d, self.scale, self.keep, self.fraction, self.seen = d, scale, keep, 1.0, None

    def __call__(self, h: torch.Tensor) -> torch.Tensor:
        x = h.float()
        mu = x.mean(1, keepdim=True)
        y = x - self.fraction * (1 - self.keep) * mu
        if self.d is not None:
            y = y + self.fraction * self.scale * self.d
        out = y.to(h.dtype)
        centred = (x - mu).norm()
        self.seen = torch.stack([x.norm(), mu.norm() * x.shape[1] ** 0.5, centred, (out.float() - x).norm(), out.float().norm(), out.float().abs().max(), x.abs().max()])
        return out

    def table(self) -> dict:
        total, mean, centred, change, after, high, before = self.seen.tolist()
        return {"norm": total, "norm of the spatial mean": mean, "norm of the centred part": centred, "relative change": change / total, "change against the centred part": change / centred, "norm after": after, "largest value": before, "largest value after": high}


@contextlib.contextmanager
def changed(transformer, block: int, change: Callable[[torch.Tensor], torch.Tensor]):
    """``change`` acts on the image rows behind ``block``."""
    text = [0]

    def lengths(_module, _args, kwargs):
        text[0] = kwargs["encoder_hidden_states"].shape[1]

    def hook(_module, _args, out):
        return torch.cat([out[:, : text[0]], change(out[:, text[0] :])], 1)

    hooks = [transformer.register_forward_pre_hook(lengths, with_kwargs=True), transformer.transformer_blocks[block].register_forward_hook(hook)]
    try:
        yield
    finally:
        for h in hooks:
            h.remove()


def match(effect: Callable[[float], float], target: float, start: float, low: float, high: float, tries: int) -> tuple[float, list[tuple[float, float]]]:
    """Find the scale whose effect is ``target`` by steps in the logarithms. Returns the next best scale and all readings."""
    seen, x = [], min(max(start, low), high)
    for _ in range(tries):
        seen.append((x, effect(x)))
        power = 1.0
        if len(seen) > 1 and seen[-1][0] != seen[-2][0]:
            power = math.log(max(seen[-1][1], 1e-9) / max(seen[-2][1], 1e-9)) / math.log(seen[-1][0] / seen[-2][0])
        x = min(max(x * (target / max(seen[-1][1], 1e-9)) ** (1 / min(max(power, 0.5), 2.0)), low), high)
    return x, seen
