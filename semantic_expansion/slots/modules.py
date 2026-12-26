"""Modules that turn a generic prompt and a semantic seed into extra conditioning tokens.

``EncoderSlots`` runs learned input vectors through the frozen text encoder, after the prompt. ``DirectSlots`` predicts
the fused state of each token without the encoder. Both return the states that the losses compare: the output of the
fusion projector, ``(seeds, slots, dim)``.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from contextlib import contextmanager

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from semantic_expansion.backends.krea2 import TAP_LAYERS

LORA_TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


def fused(fusion: nn.Module, taps: torch.Tensor) -> torch.Tensor:
    """Apply the part of Krea 2's text fusion that treats every token alone: ``(B, N, taps, dim)`` to ``(B, N, dim)``.

    The image depends on an added token only through this value. A loss here therefore ignores exactly those errors in
    the taps that cannot reach the image.
    """
    state = taps.flatten(0, 1)
    for block in fusion.layerwise_blocks:
        state = block(state.contiguous())
    return fusion.projector(state.transpose(1, 2)).squeeze(-1).unflatten(0, taps.shape[:2])


class LowRank(nn.Module):
    """A frozen linear layer with an additional low-rank part that can be switched off."""

    def __init__(self, base: nn.Linear, rank: int):
        super().__init__()
        self.base, self.active = base, False
        device = base.weight.device
        self.down = nn.Parameter(torch.randn(rank, base.in_features, device=device) / rank**0.5)
        self.up = nn.Parameter(torch.zeros(base.out_features, rank, device=device))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.base(x)
        return y + (x.float() @ self.down.T @ self.up.T).to(y.dtype) if self.active else y


class EncoderSlots(nn.Module):
    """Learned rows after the prompt, computed by the frozen encoder.

    With ``rank=0`` only the input vectors are learned. They depend on the seed and never on the category, so this form
    cannot hold a list for each category. With ``rank>0`` a low-rank adapter also changes how the encoder computes the
    slot rows. The prompt is always read without the adapter, so its own states never change.
    """

    def __init__(self, encoder: nn.Module, slots: int = 4, seed_dim: int = 16, rank: int = 0, width: int = 512):
        super().__init__()
        encoder.requires_grad_(False)
        self.slots, self.seed_dim, self.dim = slots, seed_dim, encoder.config.hidden_size
        table = encoder.embed_tokens.weight
        self.register_buffer("scale", table.float().std(), persistent=True)
        self.base = nn.Parameter(table.float().mean(0).expand(slots, -1).clone())
        self.length = nn.Embedding(slots, width, device=table.device)
        self.net = nn.Sequential(nn.Linear(seed_dim + width, width), nn.SiLU(), nn.Linear(width, slots * self.dim)).to(table.device)
        self.adapters = nn.ModuleList()
        if rank:
            # The last layer is not read by any tap.
            for layer in encoder.layers[: max(TAP_LAYERS)]:
                for parent in (layer.self_attn, layer.mlp):
                    for name in LORA_TARGETS:
                        if hasattr(parent, name):
                            adapter = LowRank(getattr(parent, name), rank)
                            setattr(parent, name, adapter)
                            self.adapters.append(adapter)
        # A plain tuple keeps the frozen encoder out of the parameters and the saved state.
        self._encoder = (encoder,)

    def trainable(self) -> dict[str, nn.Parameter]:
        return {k: p for k, p in self.named_parameters() if p.requires_grad}

    @contextmanager
    def adapted(self) -> Iterator[None]:
        for a in self.adapters:
            a.active = True
        try:
            yield
        finally:
            for a in self.adapters:
                a.active = False

    @torch.no_grad()
    def prompt_cache(self, ids: torch.Tensor) -> list[tuple[torch.Tensor, torch.Tensor]]:
        """Read template, prompt and the comma after it once. ``ids`` is ``(1, L)``."""
        cache = self._encoder[0](input_ids=ids, use_cache=True).past_key_values
        return [(layer.keys, layer.values) for layer in cache.layers]

    def inputs(self, seeds: torch.Tensor, count: int) -> torch.Tensor:
        if not 1 <= count <= self.slots:
            raise ValueError(f"the module has {self.slots} slots, got a request for {count}")
        length = self.length.weight[count - 1].expand(len(seeds), -1)
        moved = self.net(torch.cat([seeds, length], -1)).unflatten(-1, (self.slots, self.dim))
        return (self.base + self.scale * moved)[:, :count]

    def forward(self, prompt: Sequence[tuple[torch.Tensor, torch.Tensor]], seeds: torch.Tensor, count: int) -> torch.Tensor:
        """Return the taps of the slot rows, ``(seeds, count, 12, dim)``."""
        from transformers import DynamicCache

        encoder, k = self._encoder[0], len(seeds)
        cache = DynamicCache()
        for i, (keys, values) in enumerate(prompt):
            cache.update(keys.expand(k, -1, -1, -1), values.expand(k, -1, -1, -1), i)
        rows = self.inputs(seeds, count).to(encoder.embed_tokens.weight.dtype)
        with self.adapted():
            out = encoder(inputs_embeds=rows, past_key_values=cache, use_cache=True, output_hidden_states=True)
        return torch.stack([out.hidden_states[i] for i in TAP_LAYERS], dim=2)


class DirectSlots(nn.Module):
    """A separate generator that reads the fused prompt states. It has no access to the encoder's own knowledge."""

    def __init__(self, dim: int, slots: int = 4, seed_dim: int = 16, width: int = 512, layers: int = 4, heads: int = 8):
        super().__init__()
        self.slots, self.seed_dim = slots, seed_dim
        self.read = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, width))
        self.query = nn.Parameter(torch.randn(slots, width) * 0.02)
        self.length, self.seed = nn.Embedding(slots, width), nn.Linear(seed_dim, width)
        layer = nn.TransformerDecoderLayer(width, heads, 4 * width, dropout=0.0, batch_first=True, norm_first=True)
        self.body = nn.TransformerDecoder(layer, layers)
        self.write = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, dim))

    def forward(self, prompt: torch.Tensor, seeds: torch.Tensor, count: int) -> torch.Tensor:
        """``prompt`` is ``(1, tokens, dim)`` after the projector, standardized. The output has the same units."""
        query = self.query[:count] + (self.seed(seeds) + self.length.weight[count - 1])[:, None]
        return self.write(self.body(query, self.read(prompt).expand(len(seeds), -1, -1)))


def fused_slots(module: EncoderSlots, fusion: nn.Module, prompt, seeds: torch.Tensor, count: int) -> torch.Tensor:
    taps = module(prompt, seeds, count)
    return checkpoint(fused, fusion, taps, use_reentrant=False) if taps.requires_grad else fused(fusion, taps)
