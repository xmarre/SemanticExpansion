"""Faster execution of the slot training. ``train.Trainer`` stays the reference, and this module does not change it.

The reference sends every category through the encoder alone, so the GPU receives very many tiny kernels. ``FastTrainer``
draws the same batch with the same random numbers and sends several categories through the encoder together:

* Prompts have different lengths. Their caches are padded on the left and the padding is masked.
* Names have different token counts. Shorter slot rows are padded on the right. The encoder is causal, so these tokens
  cannot reach the rows that the loss reads.
* Every category keeps its own assignment. All cost matrices travel to the CPU in one transfer.
* The loss of one step, its weights and the number of updates are those of the reference.

With the default options the result differs from the reference only by rounding. ``adapter_dtype`` changes the precision.
"""

from __future__ import annotations

from collections.abc import Callable
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass
from functools import partial

import numpy as np
import torch
from torch.utils.checkpoint import checkpoint

from semantic_expansion.backends.krea2 import TAP_LAYERS
from semantic_expansion.slots.modules import LORA_TARGETS, EncoderSlots, LowRank, fused
from semantic_expansion.slots.objective import lowest_cost_columns
from semantic_expansion.slots.train import Encoder, Settings, Trainer, groups


@dataclass(frozen=True)
class Options:
    together: int = 8  # categories in one forward and backward pass
    static: bool = False  # pad every pass to one shape, as compilation needs
    checkpoint: bool = False  # recompute the fusion in the backward pass to save memory
    solver: str = "auto"  # "scipy", "python", or "auto" for SciPy where it is installed
    adapter_dtype: str = "float32"  # "bfloat16" changes the rounding of the adapter
    fused_optimizer: bool = False
    compile: str | None = None  # a mode of torch.compile
    whole: bool = False  # compile the complete path as one graph instead of one graph that all layers share
    attention: str | None = None  # a name of torch.nn.attention.SDPBackend

    def __post_init__(self) -> None:
        if self.together < 1:
            raise ValueError("together must be positive")
        if self.compile and not self.static:
            raise ValueError("compilation needs static shapes")
        if self.solver not in ("auto", "scipy", "python"):
            raise ValueError(f"unknown solver {self.solver!r}")


@dataclass(frozen=True)
class Draw:
    """One category of a batch."""

    wording: str
    count: int
    seeds: torch.Tensor  # (seeds, seed_dim) on the CPU
    pairs: torch.Tensor | None  # targets of the random-pair objective


class PrecisionLowRank(LowRank):
    """``LowRank`` with the same parameters and a chosen compute precision."""

    def __init__(self, source: LowRank, dtype: torch.dtype):
        torch.nn.Module.__init__(self)
        self.base, self.active, self.dtype = source.base, source.active, dtype
        self.down, self.up = source.down, source.up

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.base(x)
        if not self.active:
            return y
        small = torch.nn.functional.linear(x.to(self.dtype), self.down.to(self.dtype))
        return y + torch.nn.functional.linear(small, self.up.to(self.dtype)).to(y.dtype)


def adapted_layers(encoder: torch.nn.Module):
    for layer in encoder.layers:
        for parent in (layer.self_attn, layer.mlp):
            for name in LORA_TARGETS:
                if isinstance(getattr(parent, name, None), LowRank):
                    yield parent, name


def remove_adapters(encoder: torch.nn.Module) -> None:
    """Give the encoder its frozen layers back, so that another trainer can use it."""
    for parent, name in list(adapted_layers(encoder)):
        setattr(parent, name, getattr(parent, name).base)


def solve(cost: np.ndarray, solver: str = "auto") -> np.ndarray:
    """Exact assignment of ``(seeds, targets)`` costs, with the same number of seeds for every target."""
    seeds, targets = cost.shape
    if seeds % targets:
        raise ValueError(f"{seeds} seeds cannot cover {targets} targets equally")
    repeated = np.tile(cost.astype(np.float64), (1, seeds // targets))
    if not np.isfinite(repeated).all():
        raise ValueError("the cost must be finite")
    if solver != "python":
        try:
            from scipy.optimize import linear_sum_assignment

            return linear_sum_assignment(repeated)[1] % targets
        except ImportError:
            if solver == "scipy":
                raise
    return lowest_cost_columns(repeated) % targets


class PromptCache:
    """Read-only prompt keys and values of one layer. ``update`` returns them with the slot rows and stores nothing."""

    def __init__(self, keys: torch.Tensor, values: torch.Tensor):
        self.keys, self.values = keys, values

    def update(self, keys: torch.Tensor, values: torch.Tensor, layer: int, *_, **__) -> tuple[torch.Tensor, torch.Tensor]:
        rows = keys.shape[0] // self.keys.shape[0]
        old_keys, old_values = (x[:, None].expand(-1, rows, -1, -1, -1).flatten(0, 1) for x in (self.keys, self.values))
        return torch.cat([old_keys, keys], 2), torch.cat([old_values, values], 2)


class FastTrainer(Trainer):
    def __init__(self, settings: Settings, encoder: Encoder, rows: dict, options: Options = Options()):
        if settings.form != "encoder":
            raise ValueError("only the encoder form has a fast path")
        super().__init__(settings, encoder, rows)
        self.options = options
        if options.adapter_dtype != "float32":
            self._change_precision(getattr(torch, options.adapter_dtype))
        self.targets: dict[tuple[str, int], torch.Tensor] = {}
        self.names: dict[str, dict[int, dict[str, torch.Tensor]]] = {}
        self.prompts: dict[str, torch.Tensor] = {}
        self.path: Callable = self._path
        self.layers = list(encoder.model.layers[: max(TAP_LAYERS)])
        self.fuse: Callable = fused
        if options.compile:
            compiled = partial(torch.compile, mode=options.compile, fullgraph=True)
            if options.whole:
                self.path = compiled(self._path)
            else:
                self.layers, self.fuse = [compiled(layer) for layer in self.layers], compiled(fused)
        # A benchmark can replace these. ``fixed`` and ``last`` hold one entry for
        # each draw, in the order of ``sample``. A fixed assignment replaces the solution.
        self.stage: Callable[[str], AbstractContextManager] = lambda _: nullcontext()
        self.fixed: list[torch.Tensor] | None = None
        self.last: list[dict] = []

    def _change_precision(self, dtype: torch.dtype) -> None:
        module: EncoderSlots = self.module
        for i, (parent, name) in enumerate(adapted_layers(self.encoder.model)):
            changed = PrecisionLowRank(getattr(parent, name), dtype)
            setattr(parent, name, changed)
            module.adapters[i] = changed

    def optimizer(self) -> torch.optim.Optimizer:
        plain = super().optimizer()
        if not self.options.fused_optimizer:
            return plain
        rates = [{"params": g["params"], "lr": g["lr"]} for g in plain.param_groups]
        return torch.optim.AdamW(rates, weight_decay=plain.defaults["weight_decay"], fused=True)

    def found(self, category: str, wording: str) -> dict[int, dict[str, torch.Tensor]]:
        if wording not in self.names:
            self.names[wording] = groups(self.rows[category], wording, self.settings.slots)
        return self.names[wording]

    def sample(self, choose: torch.Generator) -> list[Draw]:
        """Consume ``choose`` exactly as the reference does."""
        s, draws = self.settings, []
        for _ in range(s.categories):
            category = self.categories[int(torch.randint(len(self.categories), (), generator=choose))]
            prompts = list(self.rows[category]["prompts"])
            wording = prompts[int(torch.randint(len(prompts), (), generator=choose))]
            found = self.found(category, wording)
            if not found:
                continue
            weights = torch.tensor([float(len(g)) for g in found.values()])
            count = list(found)[int(torch.multinomial(weights, 1, generator=choose))]
            names = len(found[count])
            if (wording, count) not in self.targets:
                states = torch.stack(list(found[count].values())).to(self.mean)
                self.targets[wording, count] = torch.nn.functional.normalize((states - self.mean) / self.std, dim=-1)
            seeds = torch.randn(max(s.seeds // names, 1) * names, s.seed_dim, generator=choose)
            pairs = None if s.objective == "assignment" else torch.randint(names, (len(seeds),), generator=choose)
            draws.append(Draw(wording, count, seeds, pairs))
        return draws

    def prompt(self, wording: str) -> torch.Tensor:
        """Keys and values of the prompt in every used layer, ``(2, layers, heads, tokens, dim)``. They never change."""
        if wording not in self.prompts:
            ids = torch.tensor([self.encoder.ids(f"{wording},")], device=self.encoder.device)
            pairs = self.module.prompt_cache(ids)[: max(TAP_LAYERS)]
            self.prompts[wording] = torch.stack([torch.cat([pair[j] for pair in pairs]) for j in (0, 1)])
        return self.prompts[wording]

    def shape(self, draws: list[Draw]) -> tuple[int, int, int, int]:
        """Categories, seeds, slots and prompt tokens of one pass."""
        if not self.options.static:
            longest = max(self.prompt(d.wording).shape[3] for d in draws)
            return len(draws), max(len(d.seeds) for d in draws), max(d.count for d in draws), longest
        if not hasattr(self, "_static"):
            sizes = [len(g) for c in self.categories for w in self.rows[c]["prompts"] for g in self.found(c, w).values()]
            longest = max(len(self.encoder.ids(f"{w},")) for c in self.categories for w in self.rows[c]["prompts"])
            s = self.settings
            self._static = (min(self.options.together, s.categories), max(max(s.seeds // n, 1) * n for n in sizes), s.slots, longest)
        return self._static

    def _inputs(self, seeds: torch.Tensor, counts: torch.Tensor, slots: int) -> torch.Tensor:
        """``EncoderSlots.inputs`` for rows with different token counts."""
        m = self.module
        moved = m.net(torch.cat([seeds, m.length.weight[counts - 1]], -1)).unflatten(-1, (m.slots, m.dim))
        return (m.base + m.scale * moved)[:, :slots]

    def _path(self, rows, keys, values, mask, cos, sin) -> torch.Tensor:
        """From input vectors to standardized fused states. Everything that changes between steps is an argument."""
        taps = []
        # Entry i of the hidden states is the input of layer i, and the last tap is the input of the last layer.
        for i, layer in enumerate(self.layers):
            if i in TAP_LAYERS:
                taps.append(rows)
            rows = layer(rows, attention_mask=mask, position_embeddings=(cos, sin), cache=PromptCache(keys[i], values[i]))
        state = torch.stack([*taps, rows], dim=2)
        fusion = self.encoder.fusion
        state = checkpoint(self.fuse, fusion, state, use_reentrant=False) if self.options.checkpoint else self.fuse(fusion, state)
        return (state.float() - self.mean) / self.std

    def states(self, draws: list[Draw]) -> torch.Tensor:
        """``(categories, seeds, slots, dim)`` with padding after the real categories, seeds and slots."""
        device, encoder = self.encoder.device, self.module._encoder[0]
        size, seeds, slots, longest = self.shape(draws)
        prompts = [self.prompt(d.wording) for d in draws]
        lengths = [p.shape[3] for p in prompts]
        # Unused categories of a static shape repeat the first prompt. The loss gives them no weight.
        order = [*range(len(draws)), *[0] * (size - len(draws))]
        padded = [torch.nn.functional.pad(p, (0, 0, longest - n, 0)) for p, n in zip(prompts, lengths)]
        keys, values = torch.stack([padded[c] for c in order], dim=2)
        noise, counts = torch.zeros(size, seeds, self.settings.seed_dim), torch.ones(size, dtype=torch.long)
        for c, d in enumerate(draws):
            noise[c, : len(d.seeds)], counts[c] = d.seeds, d.count
        start = torch.tensor([lengths[c] for c in order])
        seen = torch.arange(longest) >= longest - start[:, None]
        causal = torch.ones(slots, slots, dtype=torch.bool).tril()
        mask = torch.cat([seen[:, None].expand(-1, slots, -1), causal.expand(size, -1, -1)], -1)
        mask = mask.repeat_interleave(seeds, 0)[:, None].to(device)
        positions = (start[:, None] + torch.arange(slots)).repeat_interleave(seeds, 0).to(device)
        rows = self._inputs(noise.flatten(0, 1).to(device), counts.repeat_interleave(seeds).to(device), slots)
        rows = rows.to(encoder.embed_tokens.weight.dtype)
        cos, sin = encoder.rotary_emb(rows, positions[None].expand(3, -1, -1))
        if self.options.compile:
            torch.compiler.cudagraph_mark_step_begin()
        with self.module.adapted(), self._attention():
            return self.path(rows, keys, values, mask, cos, sin).unflatten(0, (size, seeds))

    def _attention(self) -> AbstractContextManager:
        if not self.options.attention:
            return nullcontext()
        from torch.nn.attention import SDPBackend, sdpa_kernel

        return sdpa_kernel(getattr(SDPBackend, self.options.attention))

    def _costs(self, out: torch.Tensor, draws: list[Draw]) -> torch.Tensor:
        """``cosine_cost`` of every category at once, ``(categories, seeds, targets)``."""
        targets = [self.targets[d.wording, d.count] for d in draws]
        size, _, slots, dim = out.shape
        padded = out.new_zeros(size, max(map(len, targets)), slots, dim)
        for c, t in enumerate(targets):
            # Slots after the token count stay zero here, so they add nothing to the cost.
            padded[c, : len(t), : t.shape[1]] = t
        counts = torch.tensor([d.count for d in draws] + [1] * (size - len(draws))).to(out.device)
        slots = torch.nn.functional.normalize(out, dim=-1)
        return 1 - torch.einsum("cknd,ctnd->ckt", slots, padded) / counts[:, None, None]

    def accumulate(self, choose: torch.Generator) -> float:
        draws, total = self.sample(choose), 0.0
        # Similar token counts share a pass, so less padding is computed. The order of a sum does not matter.
        order = sorted(range(len(draws)), key=lambda i: draws[i].count)
        self.last = [{} for _ in draws]
        for first in range(0, len(draws), self.options.together):
            places = order[first : first + self.options.together]
            part = [draws[i] for i in places]
            with self.stage("forward"):
                cost = self._costs(self.states(part), part)
            with self.stage("assignment"):
                host = cost.detach().cpu()
                chosen, weight = torch.zeros(cost.shape[:2], dtype=torch.long), torch.zeros(cost.shape[:2])
                for c, (place, d) in enumerate(zip(places, part)):
                    k, own = len(d.seeds), host[c, : len(d.seeds), : len(self.targets[d.wording, d.count])]
                    if self.fixed is not None:
                        picked = self.fixed[place]
                    elif d.pairs is not None:
                        picked = d.pairs
                    else:
                        picked = torch.from_numpy(solve(own.numpy(), self.options.solver))
                    chosen[c, :k], weight[c, :k] = picked, 1 / (k * self.settings.categories)
                    total += float(own.gather(1, picked[:, None]).double().mean()) / self.settings.categories
                    self.last[place] = {"cost": own, "chosen": picked}
                chosen, weight = chosen.to(cost.device), weight.to(cost.device)
            with self.stage("backward"):
                (cost.gather(2, chosen[..., None])[..., 0] * weight).sum().backward()
        return total
