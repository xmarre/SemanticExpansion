"""Read and change Krea 2 states during denoising.

``Session`` stands in for the transformer in ``backends.krea2.denoise``. It installs hooks only on the modules that its
edits and captures need, and it removes them on exit. The hooks act only while the session itself runs the model, so a
direct call to the transformer or another session on it is not affected.

A state has the shape ``(batch, tokens, ...)`` at every site. Sites before the projector keep the 12-tap axis:
``(batch, tokens, taps, dim)``.
"""

from __future__ import annotations

import re
import threading
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field

import torch

from semantic_expansion.backends.krea2 import TextConditioning


@dataclass(frozen=True)
class Context:
    """Position of one transformer call in the trajectory."""

    step: int
    branch: str
    batch: int
    text_len: int


@dataclass(frozen=True)
class Site:
    """``order`` is the execution order. ``stream`` selects text or image rows of a transformer block."""

    name: str
    order: int
    stream: str = "text"

    @classmethod
    def parse(cls, name: str) -> Site:
        fixed = {"taps": 0, "fusion.projector": 20, "text_in": 40}
        if name in fixed:
            return cls(name, fixed[name])
        if match := re.fullmatch(r"fusion\.(layerwise|refiner)\.(\d)", name):
            return cls(name, {"layerwise": 10, "refiner": 30}[match[1]] + int(match[2]))
        if match := re.fullmatch(r"block\.(\d\d)\.(text|image)", name):
            return cls(name, 100 + int(match[1]), match[2])
        raise ValueError(f"unknown site {name!r}")

    @property
    def has_taps(self) -> bool:
        return self.order < 20

    @property
    def seed_dependent(self) -> bool:
        """Text states are constant over seeds and steps until text and image tokens share a block."""
        return self.order >= 100

    def module(self, transformer: torch.nn.Module) -> torch.nn.Module:
        fusion = transformer.text_fusion
        if self.order >= 100:
            return transformer.transformer_blocks[self.order - 100]
        if self.order >= 40:
            return transformer.txt_in
        if self.order >= 30:
            return fusion.refiner_blocks[self.order - 30]
        if self.order >= 20:
            return fusion.projector
        return fusion.layerwise_blocks[self.order - 10] if self.order >= 10 else fusion

    def read(self, raw: torch.Tensor, context: Context) -> torch.Tensor:
        if self.order >= 100:
            return raw[:, : context.text_len] if self.stream == "text" else raw[:, context.text_len :]
        if self.order == 20:
            return raw.squeeze(-1)
        if 10 <= self.order < 20:
            return raw.unflatten(0, (context.batch, context.text_len))
        return raw

    def write(self, raw: torch.Tensor, state: torch.Tensor, context: Context) -> torch.Tensor:
        if self.order >= 100:
            text, image = raw[:, : context.text_len], raw[:, context.text_len :]
            return torch.cat([state, image] if self.stream == "text" else [text, state], dim=1)
        if self.order == 20:
            return state.unsqueeze(-1)
        if 10 <= self.order < 20:
            return state.flatten(0, 1)
        return state


@dataclass(frozen=True)
class StateEdit:
    """Replace a state with ``change(state, context)``.

    ``mask`` is a boolean ``(batch, tokens)`` text mask for all modules after the site. Use it when the edit adds or
    removes text tokens. ``change=None`` changes only the mask. ``steps=None`` means all steps.
    """

    site: str
    change: Callable[[torch.Tensor, Context], torch.Tensor] | None
    mask: torch.Tensor | None = None
    steps: frozenset[int] | None = None
    branches: frozenset[str] = frozenset({"cond"})

    def active(self, context: Context) -> bool:
        return context.branch in self.branches and (self.steps is None or context.step in self.steps)


@dataclass(frozen=True)
class AttentionCut:
    """Stop queries of one stream from reading selected keys in the listed transformer blocks.

    ``keys`` is ``"image"`` or a boolean ``(batch, tokens)`` selection of text tokens.
    """

    blocks: tuple[int, ...]
    queries: str
    keys: str | torch.Tensor
    steps: frozenset[int] | None = None
    branches: frozenset[str] = frozenset({"cond"})

    def __post_init__(self) -> None:
        if self.queries not in ("text", "image") or (isinstance(self.keys, str) and self.keys != "image"):
            raise ValueError("queries must be 'text' or 'image'; keys must be 'image' or a text selection")
        if self.queries == "image" and isinstance(self.keys, str):
            raise ValueError("image tokens must keep their image keys")

    active = StateEdit.active


@dataclass(frozen=True)
class Capture:
    """Store the state that leaves ``site``, after any edit there. ``reduce`` runs before storage."""

    site: str
    steps: frozenset[int] | None = None
    branches: frozenset[str] = frozenset({"cond"})
    reduce: Callable[[torch.Tensor], torch.Tensor] | None = None

    active = StateEdit.active


@dataclass
class Session:
    """Use one session for one ``denoise`` call.

    ``cond`` and ``uncond`` must be the objects passed to ``denoise`` and must already be on the model device. The
    session finds the guidance branch from their storage.
    """

    transformer: torch.nn.Module
    cond: TextConditioning
    uncond: TextConditioning | None = None
    edits: Sequence[StateEdit] = ()
    cuts: Sequence[AttentionCut] = ()
    captures: Sequence[Capture] = ()
    states: dict[tuple[str, str, int], torch.Tensor] = field(default_factory=dict, init=False)
    _handles: list = field(default_factory=list, init=False)
    _context: Context | None = field(default=None, init=False)
    _thread: int | None = field(default=None, init=False)
    _step: int = field(default=-1, init=False)
    _time: float = field(default=float("inf"), init=False)
    _open: bool = field(default=False, init=False)

    def __enter__(self) -> Session:
        if self._open or self._step >= 0:
            raise RuntimeError("a session can be used only once")
        blocks = self.transformer.transformer_blocks
        try:
            for name in dict.fromkeys(x.site for x in (*self.edits, *self.captures)):
                site = Site.parse(name)
                module = site.module(self.transformer)
                if name == "taps":
                    self._handles.append(module.register_forward_pre_hook(self._taps_hook(site)))
                else:
                    self._handles.append(module.register_forward_hook(self._output_hook(site)))
            masked = [Site.parse(e.site).order for e in self.edits if e.mask is not None]
            consumers = [
                *((30 + i, m) for i, m in enumerate(self.transformer.text_fusion.refiner_blocks)),
                *((100 + i, m) for i, m in enumerate(blocks)),
            ]
            cut_orders = {100 + b for cut in self.cuts for b in cut.blocks}
            if missing := cut_orders - {order for order, _ in consumers}:
                raise ValueError(f"the model has no transformer blocks {sorted(b - 100 for b in missing)}")
            for order, module in consumers:
                if order in cut_orders or any(m < order for m in masked):
                    self._handles.append(module.register_forward_pre_hook(self._mask_hook(order), with_kwargs=True))
        except BaseException:
            self._remove()
            raise
        self._open = True
        return self

    def __exit__(self, *_) -> None:
        self._remove()

    def _remove(self) -> None:
        while self._handles:
            self._handles.pop().remove()
        self._open = False

    def __call__(self, **kwargs):
        if not self._open:
            raise RuntimeError("use the session inside a with block")
        text = kwargs["encoder_hidden_states"]
        branch = self._branch(text)
        time = float(kwargs["timestep"].flatten()[0])
        if branch == "cond":
            if self._step >= 0 and time > self._time:
                raise RuntimeError("the noise level increased: use a new session for a new trajectory")
            self._step, self._time = self._step + 1, time
        self._context = Context(self._step, branch, text.shape[0], text.shape[1])
        self._thread = threading.get_ident()
        try:
            return self.transformer(**kwargs)
        finally:
            self._context = self._thread = None

    def _branch(self, text: torch.Tensor) -> str:
        address = text.untyped_storage().data_ptr()
        for name, item in (("cond", self.cond), ("uncond", self.uncond)):
            if item is not None and item.embeds.untyped_storage().data_ptr() == address:
                return name
        raise RuntimeError("the text conditioning of this call is neither cond nor uncond of the session")

    def _here(self) -> Context | None:
        return self._context if self._thread == threading.get_ident() else None

    def _process(self, site: Site, raw: torch.Tensor, context: Context) -> torch.Tensor:
        edits = [e for e in self.edits if e.site == site.name and e.change is not None and e.active(context)]
        captures = [c for c in self.captures if c.site == site.name and c.active(context)]
        if not edits and not captures:
            return raw
        state = site.read(raw, context)
        for edit in edits:
            new = edit.change(state, context)
            if new.shape != state.shape or new.dtype != state.dtype or new.device != state.device:
                raise ValueError(
                    f"{site.name}: the edit changed {tuple(state.shape)} {state.dtype} {state.device} "
                    f"to {tuple(new.shape)} {new.dtype} {new.device}"
                )
            state = new
        for capture in captures:
            kept = capture.reduce(state) if capture.reduce else state
            self.states[site.name, context.branch, context.step] = kept.detach().clone()
        return site.write(raw, state, context) if edits else raw

    def _taps_hook(self, site: Site):
        def hook(_module, args):
            context = self._here()
            return None if context is None else (self._process(site, args[0], context), *args[1:])

        return hook

    def _output_hook(self, site: Site):
        def hook(_module, _args, output):
            context = self._here()
            return None if context is None else self._process(site, output, context)

        return hook

    def _mask_hook(self, order: int):
        position = 3 if order >= 100 else 1

        def hook(_module, args, kwargs):
            context = self._here()
            if context is None:
                return None
            upstream = [
                e for e in self.edits if e.mask is not None and e.active(context) and Site.parse(e.site).order < order
            ]
            cuts = [c for c in self.cuts if order - 100 in c.blocks and c.active(context)]
            if not upstream and not cuts:
                return None
            by_position = len(args) > position
            mask = args[position] if by_position else kwargs.get("attention_mask")
            if mask is None:
                raise RuntimeError("the model must run with a text mask")
            if upstream:
                # The edit nearest to this module defines the tokens that exist here.
                text = max(upstream, key=lambda e: Site.parse(e.site).order).mask.to(mask.device)
                mask = torch.cat([text.expand(context.batch, -1)[:, None, None], mask[..., context.text_len :]], dim=-1)
            if cuts:
                mask = self._cut(mask, cuts, context)
            if by_position:
                return (*args[:position], mask, *args[position + 1 :]), kwargs
            return args, {**kwargs, "attention_mask": mask}

        return hook

    @staticmethod
    def _cut(mask: torch.Tensor, cuts: Sequence[AttentionCut], context: Context) -> torch.Tensor:
        n, total = context.text_len, mask.shape[-1]
        mask = mask.expand(-1, -1, total, -1).clone()
        for cut in cuts:
            rows = slice(None, n) if cut.queries == "text" else slice(n, None)
            if isinstance(cut.keys, str):
                mask[:, :, rows, n:] = False
            else:
                blocked = cut.keys.to(mask.device).expand(context.batch, -1)
                mask[:, :, rows, :n] &= ~blocked[:, None, None]
        return mask


def donor_lookup(states: Mapping, site: str, branch: str = "cond") -> Callable[[Context], torch.Tensor]:
    """Look up a captured state. Seed-independent sites use step 0 for every step."""
    fixed = not Site.parse(site).seed_dependent

    def lookup(context: Context) -> torch.Tensor:
        key = (site, branch, 0 if fixed else context.step)
        if key not in states:
            raise KeyError(f"the donor has no state for {key}")
        return states[key]

    return lookup
