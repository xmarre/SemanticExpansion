"""Measure what image rows take from each group of text rows by attention.

The output of an attention module is linear in the values, so it is an exact sum over groups of key rows. For each block
and step the recorder stores, averaged over the image rows:

* ``weight``: the attention weight on the rows of the group, averaged over the heads. The weights of all groups sum to 1.
* ``contribution``: the length of the group's part of the module output, relative to the length of the whole output.

Contributions do not sum to 1, because parts can cancel. ``image_change`` is the distance between the image rows after a
block and those of the unchanged run at equal seed, relative to the unchanged ones. It is read at the first step only,
where both runs still have the same latents. The recorder reads states and changes none.

``output_error`` compares the sum of the parts with the output that the module really returns, so it tests projections,
query and key normalization, rotary positions, mask, gate and output projection on the loaded weights. Values are
``verified`` only if every error of the image is at most ``TOLERANCE``. The model runs in bfloat16 and the parts in
float32, so small errors are expected.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from contextlib import contextmanager

import torch

from semantic_expansion.interventions.session import Session

HEADS_AT_ONCE = 8
TOLERANCE = 0.05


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
        self.images: dict[int, torch.Tensor] = {}
        self.errors: dict[tuple[int, int], torch.Tensor] = {}
        self._sum: torch.Tensor | None = None

    @contextmanager
    def attached(self, session: Session):
        handles = []
        try:
            for block in self.blocks:
                module = session.transformer.transformer_blocks[block].attn
                handles.append(module.register_forward_pre_hook(self._hook(session, block), with_kwargs=True))
                handles.append(module.register_forward_hook(self._compare(session, block)))
                handles.append(session.transformer.transformer_blocks[block].register_forward_hook(self._keep(session, block)))
            yield self
        finally:
            for handle in handles:
                handle.remove()

    def _compare(self, session: Session, block: int):
        def hook(_module, _args, output):
            if self._sum is None:
                return
            context, real = session._here(), output[:, output.shape[1] - self._sum.shape[1] :].float()
            error = (self._sum - real).flatten(1).norm(dim=1) / real.flatten(1).norm(dim=1)
            self.errors[block, context.step], self._sum = error.cpu(), None

        return hook

    def _keep(self, session: Session, block: int):
        def hook(_module, _args, output):
            context = session._here()
            if context is not None and context.branch == "cond" and context.step == min(self.steps):
                self.images[block] = output[:, context.text_len :].detach().to("cpu", copy=True)

        return hook

    def report(self, seeds: Sequence[int], unchanged: Mapping[tuple[int, int], torch.Tensor] | None = None) -> list[dict]:
        """Return one record per image. Lists are ordered by block, then by step."""
        steps = sorted(self.steps)
        values = {(r["sample"], r["group"], r["block"], r["step"]): r for r in self.rows}
        result = []
        for i, seed in enumerate(seeds):
            groups = {
                g: {k: [[round(values[i, g, b, s][k], 6) for s in steps] for b in self.blocks] for k in ("weight", "contribution")}
                for g in (*self.groups, "image")
            }
            change = None
            if unchanged is not None:
                pairs = [(self.images[b][i].float(), unchanged[seed, b].float()) for b in self.blocks]
                change = [round(float((new - old).norm() / old.norm()), 6) for new, old in pairs]
            errors = [[round(float(self.errors[b, s][i]), 6) for s in steps] for b in self.blocks]
            result.append({
                "seed": seed, "blocks": self.blocks, "steps": steps, "groups": groups, "image_change": change,
                "output_error": errors, "verified": all(e <= TOLERANCE for row in errors for e in row),
            })  # fmt: skip
        return result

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
            self._sum = sum(p.float() for p in parts.values())
            whole = self._sum.norm(dim=-1).clamp_min(1e-12)
            for name, part in parts.items():
                ratio = (part.float().norm(dim=-1) / whole).mean(1)
                self.rows += [
                    {"sample": i, "block": block, "step": context.step, "group": name,
                     "weight": float(weights[name][i]), "contribution": float(ratio[i])}
                    for i in range(context.batch)
                ]  # fmt: skip

        return hook


class AttentionPlan:
    """Record the attention in every arm of a plan and compare the arms with the unchanged run.

    ``plan`` holds the ``blocks``, the ``steps`` and ``measured_only``: places that run without an image.
    """

    def __init__(self, plan: Mapping):
        self.blocks, self.steps = plan["blocks"], plan["steps"]
        self.unchanged: dict[tuple[int, int], torch.Tensor] = {}
        self.records: list[dict] = []

    def recorder(self, rows) -> AttentionRecorder:
        return AttentionRecorder({g: rows.rows(g) for g in ("category", "name", "suffix")}, self.blocks, self.steps)

    def measure_unchanged(self, sampler, generic: str, seeds: Sequence[int]) -> bool:
        """Measure the unchanged run. Return whether its latents equal those of a run without any recorder or session."""
        from semantic_expansion.backends import krea2 as k2

        recorder, cond = self.recorder(sampler.rows_of(generic, generic)), sampler.text.encode([generic] * len(seeds))
        uncond = sampler.uncond if sampler.config.guidance else None
        noise = k2.initial_noise(seeds, sampler.config, sampler.dtype, sampler.device)
        with torch.no_grad(), Session(sampler.transformer, cond, uncond) as session, recorder.attached(session):
            recorded = k2.denoise(session, noise, sampler.config.sigmas(), sampler.config, cond, uncond)
        with torch.no_grad():
            plain = k2.denoise(sampler.transformer, noise, sampler.config.sigmas(), sampler.config, cond, uncond)
        self.unchanged = {(seed, b): recorder.images[b][i] for i, seed in enumerate(seeds) for b in self.blocks}
        self.keep("unchanged", recorder, seeds)
        return torch.equal(recorded, plain)

    def measure_arm(self, sampler, record: dict, seeds: Sequence[int]) -> None:
        """Run one arm without decoding an image."""
        from semantic_expansion.interventions.compile import denoise_with

        applied: list[dict] = []
        p = record["parameters"]
        recorder = self.for_record(sampler, record)
        denoise_with(
            record, sampler.transformer, sampler.text.encode, sampler.rows_of, [p["recipient_text"]] * len(seeds), seeds,
            sampler.config, sampler.uncond, sampler.dtype, sampler.device, application=applied, recorder=recorder,
        )  # fmt: skip
        self.keep(record["intervention_id"], recorder, seeds, applied)

    def for_record(self, sampler, record: dict) -> AttentionRecorder:
        p = record["parameters"]
        return self.recorder(sampler.rows_of(p.get("donor_context") or p["generic_text"], p["donor_texts"][0]))

    def keep(self, name: str, recorder: AttentionRecorder, seeds: Sequence[int], applied: Sequence[dict] | None = None) -> None:
        rows = recorder.report(seeds, self.unchanged)
        for i, row in enumerate(rows):
            self.records.append({"arm": name, **row, "application": applied[i] if applied else None})
