"""Measure what image rows take from each group of text rows by attention.

The output of an attention module is linear in the values, so it is an exact sum over groups of key rows. For each block
and step the recorder stores, averaged over the image rows:

* ``weight``: the attention weight on the rows of the group, averaged over the heads. The weights of all groups sum to 1.
* ``contribution``: the length of the group's part of the module output, relative to the length of the whole output.

Contributions do not sum to 1, because parts can cancel. The recorder reads states and changes none.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from contextlib import contextmanager

import torch

from semantic_expansion.interventions.session import Session

HEADS_AT_ONCE = 8


@torch.no_grad()
def split_output(attn, hidden: torch.Tensor, mask, rotary, groups: Mapping[str, Sequence[int]], first_query: int):
    """Return weights ``(batch,)`` and output parts ``(batch, queries, dim)`` for each group of key rows."""
    from diffusers.models.embeddings import apply_rotary_emb

    query = attn.norm_q(attn.to_q(hidden).unflatten(-1, (attn.num_heads, attn.head_dim)))
    key = attn.norm_k(attn.to_k(hidden).unflatten(-1, (attn.num_kv_heads, attn.head_dim)))
    value = attn.to_v(hidden).unflatten(-1, (attn.num_kv_heads, attn.head_dim))
    if rotary is not None:
        query, key = (apply_rotary_emb(x, rotary, sequence_dim=1) for x in (query, key))
    repeat = attn.num_heads // attn.num_kv_heads
    query = query[:, first_query:].transpose(1, 2).float()
    key, value = (x.repeat_interleave(repeat, dim=2).transpose(1, 2).float() for x in (key, value))
    if mask is not None:
        mask = mask[..., first_query:, :] if mask.shape[-2] > 1 else mask
    weights = {name: 0.0 for name in groups}
    parts: dict[str, list[torch.Tensor]] = {name: [] for name in groups}
    for start in range(0, attn.num_heads, HEADS_AT_ONCE):
        heads = slice(start, start + HEADS_AT_ONCE)
        scores = query[:, heads] @ key[:, heads].transpose(-1, -2) / attn.head_dim**0.5
        if mask is not None:
            scores = scores.masked_fill(~mask, float("-inf")) if mask.dtype == torch.bool else scores + mask
        share = scores.softmax(-1)
        for name, rows in groups.items():
            chosen = share[..., rows]
            weights[name] = weights[name] + chosen.sum(-1).mean(-1).sum(1) / attn.num_heads
            parts[name].append(chosen @ value[:, heads][:, :, rows])
    gate = torch.sigmoid(attn.to_gate(hidden[:, first_query:]))
    out = attn.to_out[0]
    joined = {name: torch.cat(p, dim=1).transpose(1, 2).flatten(2).to(hidden.dtype) for name, p in parts.items()}
    return weights, {name: out(x * gate) for name, x in joined.items()}


class AttentionRecorder:
    """Record the attention of image rows in the conditional pass. ``groups`` maps a name to text rows."""

    def __init__(self, groups: Mapping[str, Sequence[int]], blocks: Sequence[int], steps: Sequence[int]):
        self.groups = {name: list(rows) for name, rows in groups.items() if len(rows)}
        self.blocks, self.steps = list(blocks), frozenset(steps)
        self.rows: list[dict] = []

    @contextmanager
    def attached(self, session: Session):
        handles = []
        try:
            for block in self.blocks:
                module = session.transformer.transformer_blocks[block].attn
                handles.append(module.register_forward_pre_hook(self._hook(session, block), with_kwargs=True))
            yield self
        finally:
            for handle in handles:
                handle.remove()

    def _hook(self, session: Session, block: int):
        def hook(attn, args, kwargs):
            # A donor pass inside the run has its own session, so it is not recorded.
            context = session._here()
            if context is None or context.branch != "cond" or context.step not in self.steps:
                return
            hidden = args[0] if args else kwargs["hidden_states"]
            n = context.text_len
            groups = {**self.groups, "image": list(range(n, hidden.shape[1]))}
            weights, parts = split_output(attn, hidden, kwargs.get("attention_mask"), kwargs.get("image_rotary_emb"), groups, n)
            whole = sum(p.float() for p in parts.values()).norm(dim=-1).clamp_min(1e-12)
            for name, part in parts.items():
                ratio = (part.float().norm(dim=-1) / whole).mean(1)
                self.rows += [
                    {"sample": i, "block": block, "step": context.step, "group": name,
                     "weight": float(weights[name][i]), "contribution": float(ratio[i])}
                    for i in range(context.batch)
                ]  # fmt: skip

        return hook
