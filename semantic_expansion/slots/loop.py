"""Learned feedback: choose one kind from the encoder's own expectation and feed it back as input rows.

Runtime path for a prompt ``P`` and a semantic seed::

    P + fixed place  -> frozen encoder -> states at the last position            (Place)
    states + seed    -> identity code, one choice for all rows                   (selection.DiscreteSelector)
    code             -> four input rows of the usual word length                 (Constructor)
    P, + rows + end  -> frozen encoder -> 12 taps -> Krea 2 fusion               (SecondPass)

The encoder is never changed. No list, name or token search is used here. Teacher names exist only in the training data.
Architecture and tensor shapes: ``docs/architecture/learned-feedback.md``.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from semantic_expansion.backends.krea2 import TAP_LAYERS
from semantic_expansion.slots import alignment
from semantic_expansion.slots.modules import fused
from semantic_expansion.slots.selection import block, unit
from semantic_expansion.slots.train import Encoder

# The place asks for a kind without naming one. It is the same text for every prompt.
PLACE = ", specifically a"
# Depths that the selector can read, and the state that the output matrix reads.
DEPTHS = (8, 17, 26, 29, 32, 35, "end")
ROWS = 4


class PromptRows:
    """Stored keys and values of one layer. ``update`` returns them before the new rows and stores nothing."""

    def __init__(self, keys: torch.Tensor, values: torch.Tensor):
        self.keys, self.values = keys, values

    def update(self, keys: torch.Tensor, values: torch.Tensor, layer: int, *_, **__) -> tuple[torch.Tensor, torch.Tensor]:
        size = len(keys)
        return torch.cat([self.keys.expand(size, -1, -1, -1), keys], 2), torch.cat([self.values.expand(size, -1, -1, -1), values], 2)


class Recorder(PromptRows):
    """Also keeps the new keys and values. Compiled layers never get this form."""

    def update(self, keys: torch.Tensor, values: torch.Tensor, layer: int, *_, **__) -> tuple[torch.Tensor, torch.Tensor]:
        self.new = keys, values
        return super().update(keys, values, layer)


@dataclass
class Read:
    """Prompts after the shared template, padded on the left: ``(layers, B, heads, tokens, dim)``."""

    keys: torch.Tensor
    values: torch.Tensor
    lengths: torch.Tensor
    seen: torch.Tensor  # (B, tokens)

    def __getitem__(self, index: torch.Tensor) -> Read:
        return Read(self.keys[:, index.to(self.keys.device)], self.values[:, index.to(self.keys.device)], self.lengths[index], self.seen[index])


class SecondPass:
    """The frozen encoder and fusion as one differentiable function of the rows after a prompt.

    The template before the prompt is the same for all prompts and is read once. Different prompts share a batch: they
    are padded on the left, and the padding is masked. Rows are padded on the right. The encoder is causal, so that
    padding cannot reach a real row.
    """

    def __init__(self, encoder: Encoder, mean: torch.Tensor | None = None, std: torch.Tensor | None = None, longest: int | None = None, save_memory: bool = False, prefix: str | None = None, whole: bool = False):
        """``prefix`` replaces the image template. ``whole`` also runs the last layer, which no tap reads."""
        self.encoder, self.model, self.longest, self.save_memory = encoder, encoder.model.requires_grad_(False), longest, save_memory
        table = self.model.embed_tokens.weight
        self.dtype, self.device, self.table = table.dtype, table.device, table.detach()
        self.mean = torch.zeros(table.shape[1], device=self.device) if mean is None else mean.to(self.device)
        self.std = torch.ones(table.shape[1], device=self.device) if std is None else std.to(self.device)
        self.end = self.table[list(encoder.tokenizer(encoder.suffix).input_ids)].float()
        self.plain: Sequence[Callable] = list(self.model.layers if whole else self.model.layers[: max(TAP_LAYERS)])
        self.layers, self.fusion = self.plain, fused
        self.before = encoder.prefix if prefix is None else prefix
        self.start, self._known = list(encoder.tokenizer(self.before).input_ids), {}
        with torch.no_grad():
            found = self.model(input_ids=torch.tensor([self.start], device=self.device), use_cache=True).past_key_values.layers
        self.shared = [(layer.keys, layer.values) for layer in found[: len(self.plain)]]

    def compile(self, mode: str = "default") -> None:
        """Compile each layer. This needs one shape, so ``longest`` must be set and all batches must have one size."""
        if self.longest is None:
            raise ValueError("compilation needs a fixed prompt length")
        self.layers = [torch.compile(layer, mode=mode, fullgraph=True) for layer in self.plain]
        self.fusion = torch.compile(fused, mode=mode, fullgraph=True)

    def own_ids(self, text: str) -> list[int]:
        """Token ids after the template. Prompts repeat often, so results are stored."""
        if text in self._known:
            return self._known[text]
        ids = list(self.encoder.tokenizer(self.before + text).input_ids)
        if ids[: len(self.start)] != self.start or len(ids) == len(self.start):
            raise ValueError(f"{text!r} changes the template or is empty")
        self._known[text] = ids[len(self.start) :]
        return self._known[text]

    @torch.no_grad()
    def read(self, prompts: Sequence[str]) -> Read:
        rows = [self.own_ids(p) for p in prompts]
        lengths = torch.tensor([len(r) for r in rows])
        longest = self.longest or int(lengths.max())
        if longest < int(lengths.max()):
            raise ValueError(f"a prompt has {int(lengths.max())} tokens, more than {longest}")
        ids = torch.tensor([[0] * (longest - len(r)) + r for r in rows], device=self.device)
        seen = torch.arange(longest) >= longest - lengths[:, None]
        mask = seen[:, None] & torch.ones(longest, longest, dtype=torch.bool).tril()
        # A padded row would have nothing to read. It may read itself, and nothing reads it.
        mask = mask | torch.eye(longest, dtype=torch.bool)
        places = (seen.cumsum(1) - 1).clamp_min(0)
        stores = [Recorder(k, v) for k, v in self.shared]
        self._run(self.plain, self.table[ids], stores, mask, places)
        kept = [x.new for x in stores]
        return Read(torch.stack([k for k, _ in kept]), torch.stack([v for _, v in kept]), lengths, seen)

    def _run(self, layers, x, stores, mask, places) -> torch.Tensor:
        """``mask`` covers everything after the template. ``places`` count from the end of the template."""
        size, count = x.shape[:2]
        mask = torch.cat([torch.ones(size, count, len(self.start), dtype=torch.bool), mask], -1)[:, None].to(self.device)
        cos, sin = self.model.rotary_emb(x, (len(self.start) + places).to(self.device)[None].expand(3, -1, -1))
        found = []
        # Entry i of the hidden states is the input of layer i.
        for i, layer in enumerate(layers):
            if i in TAP_LAYERS:
                found.append(x)
            x = layer(x, attention_mask=mask, position_embeddings=(cos, sin), cache=stores[i])
        return torch.stack([*found, x], 2)

    def taps(self, prompts: Sequence[str] | Read, rows: torch.Tensor) -> torch.Tensor:
        """``rows`` ``(B, T, D)`` after each prompt give ``(B, T, 12, D)``, or 13 states with the last layer."""
        read = prompts if isinstance(prompts, Read) else self.read(prompts)
        size, count = rows.shape[:2]
        causal = torch.ones(count, count, dtype=torch.bool).tril().expand(size, -1, -1)
        mask = torch.cat([read.seen[:, None].expand(-1, count, -1), causal], -1)
        stores = [PromptRows(torch.cat([k.expand(size, -1, -1, -1), read.keys[i]], 2), torch.cat([v.expand(size, -1, -1, -1), read.values[i]], 2)) for i, (k, v) in enumerate(self.shared)]
        return self._run(self.layers, rows.to(self.dtype), stores, mask, read.lengths[:, None] + torch.arange(count))

    def fuse(self, taps: torch.Tensor) -> torch.Tensor:
        """Standardized states behind the fusion projector, ``(B, T, D)``."""
        keep = self.save_memory and taps.requires_grad
        state = checkpoint(self.fusion, self.encoder.fusion, taps, use_reentrant=False) if keep else self.fusion(self.encoder.fusion, taps)
        return (state.float() - self.mean) / self.std

    def __call__(self, prompts: Sequence[str] | Read, rows: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """States of the rows and of the closing template tokens after them."""
        full = torch.cat([rows, self.end.expand(len(rows), -1, -1).to(rows)], 1)
        return self.fuse(self.taps(prompts, full)).split([rows.shape[1], len(self.end)], 1)

    @torch.no_grad()
    def names(self, prompts: Sequence[str], names: Sequence[str]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Teacher states of ``<prompt>, <name>``: padded name states, token counts and closing states.

        ``prompts`` already hold the comma. The numbers of tokens differ, so the closing tokens follow each name directly.
        """
        ids = []
        for p, n in zip(prompts, names):
            head, all_ids = self.own_ids(p), self.own_ids(f"{p} {n}")
            if all_ids[: len(head)] != head:
                raise ValueError(f"{n!r} changes the tokens before it")
            ids.append(all_ids[len(head) :])
        counts, tail = torch.tensor([len(x) for x in ids]), len(self.end)
        rows = torch.zeros(len(ids), int(counts.max()) + tail, self.table.shape[1], device=self.device)
        for i, x in enumerate(ids):
            rows[i, : len(x) + tail] = torch.cat([self.table[x].float(), self.end])
        state = self.fuse(self.taps(prompts, rows))
        closing = torch.stack([s[n : n + tail] for s, n in zip(state, counts)])
        real = torch.arange(int(counts.max())) < counts[:, None]
        return state[:, : int(counts.max())] * real[..., None].to(state), counts, closing


class Place:
    """The encoder's expectation at the fixed place after a prompt: one state for each depth."""

    def __init__(self, encoder: Encoder, text: str = PLACE, depths: Sequence[int | str] = DEPTHS):
        self.second, self.text, self.depths = SecondPass(encoder, whole=True), text, tuple(depths)

    @torch.no_grad()
    def __call__(self, prompts: Sequence[str]) -> torch.Tensor:
        """``(prompts, depths, D)``, in half precision on the GPU."""
        s = self.second
        ends = {tuple(s.own_ids(p + self.text)[len(s.own_ids(p)) :]) for p in prompts}
        if len(ends) != 1:
            raise ValueError("the place has other tokens after some prompts")
        taps = s.taps(prompts, s.table[list(*ends)].expand(len(prompts), -1, -1))[:, -1]
        picked = [s.model.norm(taps[:, -1]) if d == "end" else taps[:, TAP_LAYERS.index(d)] for d in self.depths]
        return torch.stack(picked, 1).to(torch.float16 if s.device.type == "cuda" else torch.float32)


def directions(x: torch.Tensor, count: int) -> tuple[torch.Tensor, torch.Tensor]:
    """The main directions of the rows of ``x`` as columns, and their singular values. Works on the smaller side."""
    x = x.double()
    wide = x.shape[1] > x.shape[0]
    value, vector = torch.linalg.eigh(x @ x.T if wide else x.T @ x)
    value, vector = value.flip(0)[:count].clamp_min(0).sqrt(), vector.flip(1)[:, :count]
    keep = value > 1e-6 * value[0]
    value, vector = value[keep], vector[:, keep]
    return (x.T @ vector / value if wide else vector).float(), value.float()


@dataclass
class Relative:
    """States of one place relative to the usual state there, reduced to the main directions of the training prompts.

    The place adds the same large part to every state. The mean over training prompts removes it. No main direction is
    removed. ``floor`` limits how far weak directions are raised.
    """

    mean: torch.Tensor  # (depths, D)
    std: torch.Tensor
    basis: torch.Tensor  # (depths * D, size)

    @classmethod
    def fit(cls, states: torch.Tensor, size: int = 768, floor: float = 0.05) -> Relative:
        x = states.float()
        mean, std = x.mean(0), x.std(0).clamp_min(1e-6)
        z = ((x - mean) / std).flatten(1)
        basis, s = directions(z, size)
        usual = s / len(z) ** 0.5
        return cls(mean, std, basis / usual.clamp_min(floor * float(usual[0])))

    def __call__(self, states: torch.Tensor) -> torch.Tensor:
        return ((states.float() - self.mean) / self.std).flatten(1) @ self.basis


@dataclass
class Codes:
    """Fixed map from the states of a name to its identity code.

    A name of any length gives the mean and the last of its token states. The code keeps the main directions between
    categories and, apart from them, the main directions between the names of one category. A plain reduction would mostly
    keep categories, because they differ more than their members.
    """

    mean: torch.Tensor
    basis: torch.Tensor  # (2 D, size)

    @staticmethod
    def pool(states: torch.Tensor, counts: torch.Tensor) -> torch.Tensor:
        counts = counts.to(states.device)
        real = torch.arange(states.shape[1], device=states.device) < counts[:, None]
        mean = (states.float() * real[..., None]).sum(1) / counts[:, None]
        return torch.cat([mean, states[torch.arange(len(states), device=states.device), counts - 1].float()], 1)

    @classmethod
    def fit(cls, pooled: torch.Tensor, category: torch.Tensor, between: int = 48, within: int = 80) -> Codes:
        total = int(category.max()) + 1
        count = torch.bincount(category, minlength=total).to(pooled).clamp_min(1)
        centre = torch.zeros(total, pooled.shape[1], device=pooled.device).index_add_(0, category, pooled) / count[:, None]
        mean, used = pooled.mean(0), count > 0
        first = directions(centre[used] - mean, between)[0]
        rest = pooled - centre[category]
        rest = rest - rest @ first @ first.T
        second = directions(rest, within)[0]
        return cls(mean, torch.cat([first, second], 1))

    def __call__(self, pooled: torch.Tensor) -> torch.Tensor:
        return unit((pooled.float() - self.mean) @ self.basis)


class Constructor(nn.Module):
    """Write input rows from one identity code.

    ``joint``: all rows come from the same code in one step, so they cannot choose different kinds.
    ``single``: one row. ``recurrent``: a row also reads the second-pass states of the row before it.
    ``context`` optionally adds the predictive state, to test a context-conditioned construction.
    """

    def __init__(self, code: int, dim: int, start: torch.Tensor, length: float, rows: int = ROWS, form: str = "joint", width: int = 1024, context: int = 0, taps: Sequence[int] = (8, 11)):
        super().__init__()
        if form not in ("joint", "single", "recurrent"):
            raise ValueError(f"unknown form {form!r}")
        self.form, self.rows, self.length, self.taps = form, 1 if form == "single" else rows, length, tuple(taps)
        self.body = block(code + context, width, width)
        self.place = nn.Embedding(self.rows, 2 * width)
        self.write = nn.Sequential(nn.SiLU(), nn.LayerNorm(width), nn.Linear(width, width), nn.SiLU(), nn.Linear(width, dim))
        self.before = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, width)) if form == "recurrent" else None
        self.register_buffer("start", start.clone())
        nn.init.normal_(self.place.weight, std=0.02)

    def row(self, hidden: torch.Tensor, place: torch.Tensor) -> torch.Tensor:
        scale, shift = self.place(place).chunk(2, -1)
        moved = self.write(hidden * (1 + scale) + shift)
        # The start is the usual word vector. The usual length keeps rows in the range where the encoder was tested.
        return unit(self.start + self.length * unit(moved)) * self.length

    def forward(self, code: torch.Tensor, context: torch.Tensor | None = None, second: SecondPass | None = None, prompts: Sequence[str] | Read = ()) -> torch.Tensor:
        """``(B, C)`` gives ``(B, rows, D)``."""
        hidden, places = self.body(code if context is None else torch.cat([code, context], -1)), torch.arange(self.rows, device=code.device)
        if self.form != "recurrent":
            return self.row(hidden[:, None], places)
        made = [self.row(hidden, places[0])]
        for k in places[1:]:
            state = second.taps(prompts, torch.stack(made, 1))[:, -1, list(self.taps)].float().mean(1)
            made.append(self.row(hidden + self.before(state), k))
        return torch.stack(made, 1)


def construction_loss(rows: torch.Tensor, closing: torch.Tensor, names: torch.Tensor, counts: torch.Tensor, usual: torch.Tensor, same: torch.Tensor, heat: float = 0.1, weights: tuple[float, float, float] = (1.0, 0.2, 0.5)) -> dict[str, torch.Tensor]:
    """Agreement of generated states ``(B, K, D)`` with the teacher states ``(B, N, D)`` of the intended name.

    ``agree``: cheapest monotone alignment with the intended name, so the numbers of tokens may differ.
    ``specific``: the intended name must be nearer than all other names of the batch. ``same`` ``(B, B)`` marks pairs that
    are the same kind. An average of a category is equally near to all its names and pays the logarithm of their number.
    ``closing``: the template tokens after the rows must read them as they read the name.
    """
    cost = alignment.table(rows, names, counts)
    own = cost.diagonal()
    others = (-cost / heat).masked_fill(same & ~torch.eye(len(cost), dtype=torch.bool, device=cost.device), -torch.inf)
    specific = torch.nn.functional.cross_entropy(others, torch.arange(len(cost), device=cost.device))
    after = (1 - torch.nn.functional.cosine_similarity(closing, usual, dim=-1)).mean()
    return {"agree": weights[0] * own.mean(), "specific": weights[1] * specific, "closing": weights[2] * after}
