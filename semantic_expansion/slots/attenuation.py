"""Weaken chosen text keys for image queries only, before the softmax, in every transformer block.

For an image query the weight of key ``j`` becomes ``m_j exp(z_j) / sum_l m_l exp(z_l)`` with ``m = gain`` for the chosen
text rows and 1 elsewhere. Text queries and the text refiner keep their own attention. The bias is a float mask for the
scaled dot product, so it is rounded to the precision of the queries (``effective_gain``).

``Probe`` measures what share of the attention the chosen rows hold before and after the bias, on the device.
"""

from __future__ import annotations

import contextlib
import math
from collections.abc import Sequence

import torch
from diffusers.models.embeddings import apply_rotary_emb

QUANTILES = (0.5, 0.9, 0.99, 1.0)
LIMITS = (0.01, 0.05, 0.1, 0.28, 0.5)


def effective_gain(gain: float, dtype: torch.dtype) -> float:
    return math.exp(float(torch.tensor(math.log(gain), dtype=dtype)))


def bias(mask: torch.Tensor, rows: slice, gain: float, text: int, dtype: torch.dtype) -> torch.Tensor:
    """``mask``: open keys (batch, 1, 1, length), text rows first. Gives (batch, 1, length, length)."""
    if not 0 < gain or not mask[..., rows].all() or rows.stop > text:
        raise ValueError("the gain must be positive and the rows must be open text rows")
    length = mask.shape[-1]
    out = torch.zeros(mask.shape[0], 1, length, length, dtype=dtype, device=mask.device)
    out.masked_fill_(~mask.expand(-1, 1, length, -1), -torch.inf)
    out[:, :, text:, rows] = math.log(gain)
    return out


def projections(attn, hidden: torch.Tensor, rotary) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Queries, keys and values of the attention module as (batch, heads, length, size)."""
    q, k, v = (f(hidden).unflatten(-1, (n, attn.head_dim)) for f, n in ((attn.to_q, attn.num_heads), (attn.to_k, attn.num_kv_heads), (attn.to_v, attn.num_kv_heads)))
    q, k = (apply_rotary_emb(x, rotary, sequence_dim=1) if rotary is not None else x for x in (attn.norm_q(q), attn.norm_k(k)))
    groups = attn.num_heads // attn.num_kv_heads
    return q.transpose(1, 2), k.repeat_interleave(groups, 2).transpose(1, 2), v.repeat_interleave(groups, 2).transpose(1, 2)


def partitioned(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: torch.Tensor, rows: slice, gain: float) -> torch.Tensor:
    """The same operation without a bias: the chosen keys and all others attend apart and are joined by their log masses."""
    logits = q.float() @ k.float().transpose(-1, -2) / math.sqrt(q.shape[-1])
    own = torch.zeros(k.shape[2], dtype=torch.bool, device=k.device)
    own[rows] = True
    parts = []
    for keys, log_gain in ((own, math.log(gain)), (mask & ~own, 0.0)):
        z = logits[..., keys]
        parts.append((z.softmax(-1) @ v[:, :, keys].float(), z.logsumexp(-1) + log_gain))
    weights = torch.stack([m for _, m in parts]).softmax(0)
    return sum(w.unsqueeze(-1) * x for w, (x, _) in zip(weights, parts))


class Probe:
    """Attention shares at chosen blocks and steps, for every ``stride``-th image query and all heads."""

    def __init__(self, blocks: Sequence[int], steps: Sequence[int], stride: int = 5, check: bool = False):
        self.blocks, self.steps, self.stride, self.check = set(blocks), set(steps), stride, check
        self.found: list[tuple[int, int, torch.Tensor]] = []
        self.errors: list[torch.Tensor] = []

    @torch.no_grad()
    def __call__(self, attn, hidden: torch.Tensor, rotary, mask: torch.Tensor, rows: slice, gain: float, text: int, block: int, step: int, dense: torch.Tensor) -> None:
        q, k, v = projections(attn, hidden, rotary)
        q, keys = q[:, :, text :: self.stride], mask[0, 0, 0]
        logits = (q.float() @ k.float().transpose(-1, -2) / math.sqrt(q.shape[-1])).masked_fill_(~keys, -torch.inf)
        inside, words, total = (logits[..., s].logsumexp(-1) for s in (rows, slice(0, text), slice(None)))
        before, share_of_text = (inside - total).exp().flatten(), (inside - words).exp().flatten()
        logits[..., rows] += math.log(gain)
        after = (logits[..., rows].logsumexp(-1) - logits.logsumexp(-1)).exp().flatten()
        formula = gain * before / (1 - before + gain * before)
        at = torch.tensor(QUANTILES, device=q.device)
        values = [*(x for s in (before, after) for x in (s.mean(), *torch.quantile(s, at), *((s > c).float().mean() for c in LIMITS))), (words - total).exp().mean(), share_of_text.mean(), (after - formula).abs().max()]
        self.found.append((step, block, torch.stack(values)))
        if self.check:
            joined = partitioned(q, k, v, keys, rows, gain)
            single = (logits.softmax(-1) @ v.float())
            used = torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=dense[:, :, text :: self.stride]).float()
            far = lambda a, b: (a - b).norm() / b.norm()  # noqa: E731
            self.errors.append(torch.stack([far(single, joined), far(used, joined)]))

    def table(self) -> list[dict]:
        names = [f"{q}" for q in ("mean", "median", "p90", "p99", "max")] + [f"above {c}" for c in LIMITS]
        out = []
        for step, block, values in self.found:
            v = [round(float(x), 5) for x in values.tolist()]
            n = len(names)
            out.append({"step": step, "block": block, "before": dict(zip(names, v[:n])), "after": dict(zip(names, v[n : 2 * n])), "all text": v[-3], "share of the text": v[-2], "against the formula": v[-1]})
        return out

    def worst(self) -> dict | None:
        if not self.errors:
            return None
        single, used = torch.stack(self.errors).max(0).values.tolist()
        return {"dense bias against joined partitions, FP32": single, "attention as used against joined partitions, FP32": used}


@contextlib.contextmanager
def weakened(transformer, rows: slice, gain: float, probe: Probe | None = None):
    """Every transformer block weakens ``rows`` for image queries by the constant ``gain``."""
    made: dict = {}
    calls = [0] * len(transformer.transformer_blocks)
    text = [0]

    def lengths(_module, _args, kwargs):
        text[0] = kwargs["encoder_hidden_states"].shape[1]

    def hook(index: int):
        def change(module, args, kwargs):
            hidden = args[0] if args else kwargs["hidden_states"]
            mask = kwargs["attention_mask"]
            if mask is None or mask.dtype != torch.bool:
                raise ValueError("expected a boolean mask of open keys")
            if made.get("mask") is not mask:
                made.update(mask=mask, dense=bias(mask, rows, gain, text[0], module.to_v.weight.dtype))
            step, calls[index] = calls[index], calls[index] + 1
            if probe and index in probe.blocks and step in probe.steps:
                probe(module, hidden, kwargs.get("image_rotary_emb"), mask, rows, gain, text[0], index, step, made["dense"])
            return args, {**kwargs, "attention_mask": made["dense"]}

        return change

    hooks = [transformer.register_forward_pre_hook(lengths, with_kwargs=True)]
    hooks += [b.attn.register_forward_pre_hook(hook(i), with_kwargs=True) for i, b in enumerate(transformer.transformer_blocks)]
    try:
        yield calls
    finally:
        for h in hooks:
            h.remove()
