"""Extra text rows for the image transformer, and the directions to which its velocity responds most.

**Place.** The text fusion and the text projection run on the unmodified prompt. The extra rows enter behind the projection,
at the input of the first joint block, as copies of the category rows. The text refiner therefore never sees them.

**Copies without extra weight.** All text rows have the same rotary position (zero), so a copy has the same key and value as its
original. Two equal keys would get twice the softmax weight. A bias of ``-log 2`` on both, for every query in every joint
block, splits the weight: ``2 * exp(z - log 2) = exp(z)``. Without a change of the copies, all rows keep their states exactly, apart from
rounding.

**Jacobian.** ``x`` holds the change of the copies (rows, width), every row in units of the length of its base row. ``v(x)`` is the
velocity (image rows, channels) at fixed latents and timestep. ``J = dv/dx`` at zero. Its leading right singular vectors come from
a randomized decomposition without the matrix: probes ``U``, ``G = U'J`` by vector-Jacobian products, ``Q = orth(G')``,
``Y = JQ`` by finite differences, ``W = orth(Y)``, ``B = W'J`` by vector-Jacobian products, and the decomposition of the small ``B``.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence

import torch
import torch.nn.functional as F

from semantic_expansion.backends import krea2
from semantic_expansion.slots import variation


class Model:
    """The frozen transformer with text rows given behind the text projection. Same operations as its own forward pass."""

    def __init__(self, transformer, config, dtype, device):
        self.transformer, self.config, self.dtype, self.device = transformer.requires_grad_(False), config, dtype, device
        self.passes = 0

    @torch.no_grad()
    def rows(self, cond: krea2.TextConditioning) -> torch.Tensor:
        """The open text rows of one prompt behind the projection, (rows, width)."""
        t, mask = self.transformer, cond.mask.to(self.device)
        return t.txt_in(t.text_fusion(cond.embeds.to(self.device), attention_mask=mask[:, None, None, :]))[0][mask[0]]

    def velocity(self, latents: torch.Tensor, sigma: torch.Tensor, text: torch.Tensor, bias: torch.Tensor | None = None, checkpoint: bool = False) -> torch.Tensor:
        """``bias`` (text rows): added to the logits of the text keys for every query. ``None``: no mask at all."""
        t, n = self.transformer, len(text)
        self.passes += 1
        temb = t.time_embed(sigma.to(self.device, torch.float32).expand(1).to(self.dtype), dtype=self.dtype)
        modulation = t.time_mod_proj(F.gelu(temb, approximate="tanh"))
        mask = None if bias is None else F.pad(bias.to(self.device, self.dtype), (0, latents.shape[1]))[None, None, None]
        h = torch.cat([text[None].to(self.dtype), t.img_in(latents)], 1)
        rotary = t.rotary_emb(krea2.position_ids(n, self.config, self.device))
        for block in t.transformer_blocks:
            if checkpoint:
                h = torch.utils.checkpoint.checkpoint(block, h, modulation, rotary, mask, use_reentrant=False)
            else:
                h = block(h, modulation, rotary, mask)
        return t.final_layer(h[:, n:], temb)[0]


class Copies:
    """The text of one category with one copy of each category row at the end."""

    def __init__(self, text: torch.Tensor, category: slice):
        self.text, self.category = text, category
        self.base = text[category].float()
        self.scale = self.base.norm(dim=1, keepdim=True)
        self.count = len(self.base)

    def bias(self, split: bool = True) -> torch.Tensor:
        out = torch.zeros(len(self.text) + self.count, device=self.text.device)
        if split:
            out[self.category] = out[-self.count :] = -math.log(2)
        return out

    def rows(self, x: torch.Tensor | None = None, original: torch.Tensor | None = None) -> torch.Tensor:
        """The text rows with the change ``x`` of the copies, and for a check with a change of the originals."""
        copies = self.base if x is None else self.base + self.scale * x
        head = self.text
        if original is not None:
            c = self.category
            head = torch.cat([head[: c.start], (self.base + self.scale * original).to(head.dtype), head[c.stop :]])
        return torch.cat([head, copies.to(self.text.dtype)])


def orthonormal(rows: torch.Tensor) -> torch.Tensor:
    """An orthonormal basis (size, count) of the span of ``rows`` (count, size)."""
    return torch.linalg.qr(rows.float().T)[0]


def far(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a.float() - b.float()).norm() / b.float().norm())


def participation(values: torch.Tensor) -> float:
    e = values.square()
    return float(e.sum().square() / e.square().sum())


class Sketch:
    """Leading right singular vectors of ``J`` for one category. ``v`` is (size, components) with orthonormal columns."""

    def __init__(self, model: Model, latents, sigma, copies: Copies, probes: int, keep: int, step: float, name: str, gate: Callable[[float], None] = lambda _: None, checkpoint: bool = False, clock: Callable[[], float] | None = None):
        r, d = copies.count, copies.base.shape[1]
        bias = copies.bias()
        x = torch.zeros(r, d, device=copies.base.device, requires_grad=True)
        own = torch.zeros_like(x, requires_grad=True)
        with torch.enable_grad():
            out = model.velocity(latents, sigma, copies.rows(x, own), bias, checkpoint)
        self.zero = out.detach().float()
        self.asymmetry: list[torch.Tensor] = []

        def pull(probe: torch.Tensor) -> torch.Tensor:
            """One vector-Jacobian product, for the copies. The product for the originals is only a check."""
            g, o = torch.autograd.grad(out, (x, own), probe.view_as(out).to(out.dtype), retain_graph=True)
            self.asymmetry.append((g - o).norm() / g.norm())
            return g.flatten()

        size, root = out.numel(), out.numel() ** 0.5
        u = torch.randn(probes, size, generator=variation.stream("probes", name)).to(x.device)
        first = []
        for i, row in enumerate(u):
            began = clock() if clock else 0.0
            first.append(pull(row))
            if clock and i == 1:
                gate(clock() - began)
        g = torch.stack(first)
        q = orthonormal(g)
        with torch.no_grad():
            y = torch.stack([(model.velocity(latents, sigma, copies.rows(step * math.sqrt(r) * c.view(r, d)), bias).float() - self.zero).flatten() / (step * math.sqrt(r)) for c in q.T])
        w = orthonormal(y)
        b = torch.stack([pull(c * root) for c in w.T]) / root
        del out
        finite = bool(torch.stack([g.isfinite().all(), y.isfinite().all(), b.isfinite().all()]).all())
        if not finite:
            raise FloatingPointError(f"the gradients of {name} are not finite")
        _, s, v = torch.linalg.svd(b, full_matrices=False)
        self.b, self.s, self.v = b, s, v[:keep].T
        # The same products from both sides: probes against finite differences, u'(Jq) = (u'J)q.
        left, right = (u @ y.T).flatten(), (g @ q).flatten()
        self.report = {
            "singular values": [round(float(a), 4) for a in s], "singular values of the finite differences": [round(float(a), 4) for a in torch.linalg.svdvals(y)],
            "effective rank among the probes": round(participation(s), 3), "rows": r, "probes": probes, "kept": keep,
            "vector-Jacobian products against finite differences": {"cosine": round(float(F.cosine_similarity(left, right, dim=0)), 4), "relative difference": round(far(left, right), 4)},
            "share of the kept directions inside the first sketch": round(float((q.T @ self.v).square().sum() / keep), 4),
            "copies against originals, largest relative difference of the gradient": round(float(torch.stack(self.asymmetry).max()), 6),
            "orthogonality error": float((self.v.T @ self.v - torch.eye(keep, device=x.device)).abs().max()),
            "share of each row in the kept directions": [round(float(a), 4) for a in self.v.T.reshape(keep, r, d).square().sum((0, 2)) / keep],
        }  # fmt: skip


# One semantic choice


def coefficients(seed: int, count: int) -> torch.Tensor:
    """The same numbers for both arms and all categories. The stream is not the one of the diffusion noise."""
    return torch.randn(count, generator=variation.stream("semantic rows", seed))


def choice(v: torch.Tensor, seed: int, rows: int) -> torch.Tensor:
    """Unit change (rows, width) in the span of ``v``. All kept directions have equal expected weight."""
    x = v @ coefficients(seed, v.shape[1]).to(v)
    return (x / x.norm()).view(rows, -1)


def random_like(x: torch.Tensor, seed: int, count: int, name: str) -> torch.Tensor:
    """The same coefficients in a random subspace of equal dimension, with the row lengths of ``x``."""
    v = torch.linalg.qr(torch.randn(x.numel(), count, generator=variation.stream("random rows", name)))[0].to(x)
    y = choice(v, seed, len(x))
    return y * x.norm(dim=1, keepdim=True) / y.norm(dim=1, keepdim=True)


# What the subspace holds. Every share is a part of the squared length.


def share(rows: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    return (rows @ v).square().sum(1) / rows.square().sum(1)


def summary(values: torch.Tensor) -> dict:
    q = torch.quantile(values.float(), torch.tensor([0.25, 0.5, 0.75], device=values.device)).tolist()
    return {"n": len(values), "median": round(q[1], 5), "quartiles": [round(q[0], 5), round(q[2], 5)]}


def principal(rows: torch.Tensor, count: int) -> torch.Tensor | None:
    return variation.basis(rows, count)[0] if len(rows) > count else None


def differences(states: Sequence[torch.Tensor]) -> list[tuple[int, int, torch.Tensor]]:
    return [(i, j, states[i] - states[j]) for i in range(len(states)) for j in range(i) if len(states[i]) == len(states[j])]


def content(sketch: Sketch, copies: Copies, names: Mapping[str, torch.Tensor], unrelated: Mapping[str, torch.Tensor], others: Sequence[torch.Tensor], name: str) -> dict:
    """Parts of known states inside the response subspace, against equal dimensions of high variance and of random directions.

    ``names``: rows of each kind behind the category. ``unrelated``: rows of objects outside it behind the same words. ``others``:
    the rows of other category words. *Whole*: only states with as many rows as the copies, aligned in order. *By row*: states of
    any length, every row on its own in the space that the rows of the directions span. Nothing is averaged over rows.
    """
    r, d, k = copies.count, copies.base.shape[1], sketch.v.shape[1]
    base, scale = copies.base, copies.scale
    fits = lambda states: [s.float() for s in states if len(s) == r]
    flat = lambda states: torch.stack([(s / scale).flatten() for s in states]) if len(states) else torch.empty(0, r * d, device=base.device)
    own, far_off, words = fits(names.values()), fits(unrelated.values()), fits(others)
    gain = lambda x: (x @ sketch.b.T).norm(dim=1) / x.norm(dim=1)
    whole = {"response": sketch.v, "high variance": principal(flat(words), k), "random": variation.random_basis(r * d, k, "whole", name).to(base)}
    pairs = differences(own)
    kinds = {"named states": flat(own), "named minus generic": flat([s - base for s in own]), "between kinds": flat([x for _, _, x in pairs]), "between unrelated objects": flat([x for _, _, x in differences(far_off)]), "between category words": flat([s - base for s in words])}
    noise = gain(torch.randn(64, r * d, generator=variation.stream("gain", name)).to(base)).median()
    out: dict = {"dimensions": {"whole": k}, "whole": {}, "gain of the velocity against random directions": {}}
    for kind, x in kinds.items():
        if len(x):
            out["whole"][kind] = {n: summary(share(x, v)) for n, v in whole.items() if v is not None}
            out["gain of the velocity against random directions"][kind] = summary(gain(x) / noise)
    if len(own) >= k + 3:
        x = flat(own)
        rest = lambda i, j: x[[a for a in range(len(own)) if a not in (i, j)]]
        out["whole"]["between kinds"]["the other kinds"] = summary(torch.cat([share((x[i] - x[j])[None], principal(rest(i, j), k)) for i, j, _ in pairs]))

    spans = orthonormal((sketch.v.T.reshape(k, r, d) * scale).reshape(k * r, d))
    m = spans.shape[1]
    natural = torch.cat([s.float() for s in others])
    single = {"response": spans, "high variance": principal(natural, m), "random": variation.random_basis(d, m, "rows", name).to(base)}
    out["dimensions"]["by row"] = m
    every = [s.float() for s in names.values()]
    pairs = differences(every)
    row_wise = lambda states: (torch.stack([s.square().sum() for s in states]), states)

    def table(states: Sequence[torch.Tensor]) -> dict:
        total, states = row_wise(states)
        return {n: summary(torch.stack([(s @ v).square().sum() for s in states]) / total) for n, v in single.items() if v is not None}

    objects = [s.float() for s in unrelated.values()]
    out["by row"] = {kind: table(states) for kind, states in {
        "named states": every, "named minus the last category row": [s - base[-1] for s in every], "between kinds": [x for _, _, x in pairs],
        "between unrelated objects": [x for _, _, x in differences(objects)], "between category words": [s - base for s in words]}.items() if states}  # fmt: skip
    values = []
    for i, j, x in pairs:
        v = principal(torch.cat([s for a, s in enumerate(every) if a not in (i, j)]), m)
        if v is not None:
            values.append((x @ v).square().sum() / x.square().sum())
    if values:
        out["by row"]["between kinds"]["the other kinds"] = summary(torch.stack(values))
    return out


def reading(table: Mapping, limits: Mapping) -> dict:
    """Fixed reading of one table: does the response subspace hold differences between kinds?"""
    kinds, objects = table["between kinds"], table["between unrelated objects"]
    m = {n: x["median"] for n, x in kinds.items()}
    out = {"against random": round(m["response"] / max(m["random"], 1e-9), 3), "against high variance": round(m["response"] / max(m["high variance"], 1e-9), 3) if "high variance" in m else None,
           "against unrelated objects": round(m["response"] / max(objects["response"]["median"], 1e-9), 3)}  # fmt: skip
    out["holds differences between kinds"] = out["against random"] >= limits["random"] and (out["against high variance"] or 0) >= limits["high_variance"]
    out["specific to the category"] = out["holds differences between kinds"] and out["against unrelated objects"] >= limits["unrelated"]
    return out


class Range:
    """Natural spread of single rows: names, unrelated objects and category words."""

    def __init__(self, rows: torch.Tensor, copies: Copies):
        self.rows, self.copies = rows.float(), copies
        self.lengths = self.rows.norm(dim=1)
        unit = self.rows / self.lengths[:, None]
        near = (unit @ unit.T).fill_diagonal_(-1).max(1).values
        self.near = torch.quantile(near, 0.05)
        self.sizes = torch.cdist(copies.base, self.rows) / copies.scale

    def table(self) -> dict:
        q = torch.quantile(self.sizes.flatten(), torch.tensor([0.05, 0.5, 0.95], device=self.sizes.device)).tolist()
        return {"rows": len(self.rows), "length, lowest and highest": [round(float(self.lengths.min()), 2), round(float(self.lengths.max()), 2)], "length of the category rows": [round(float(x), 2) for x in self.copies.scale.flatten()],
                "distance from a category row in its lengths, 5, 50 and 95%": [round(x, 3) for x in q], "cosine to the nearest other row, 5%": round(float(self.near), 4)}  # fmt: skip

    def of(self, x: torch.Tensor) -> dict:
        y = self.copies.base + self.copies.scale * x
        length = y.norm(dim=1)
        near = ((y / length[:, None]) @ (self.rows / self.lengths[:, None]).T).max(1).values
        outside = (length < self.lengths.min()) | (length > self.lengths.max()) | (near < self.near)
        return {"size of each row change": [round(float(a), 4) for a in x.norm(dim=1)], "length of each row": [round(float(a), 2) for a in length], "cosine to the nearest natural row": [round(float(a), 4) for a in near], "rows outside the natural range": int(outside.sum())}
