"""Pure-Python / CPU-deterministic reference resolver for ``Krea2SemanticTextEncode``.

Implements all validated safeguards from ``krea2-phrase-fresh`` and ``krea2-phrase-isolation``
without modifying production ComfyUI files:
- Exact parity default ``pool_mode="fixed_8"`` (stored prefix, temperature ``2.0``, gate ``0.01``,
  iterative exclusion, ``batch_size=1``, open phrase kept, comma-appended).
- ``O(1)`` arbitrary 64-bit ``semantic_seed`` pools via ``pool_mode="independent_blocks"``
  (``block_draw_seed = hash64(base_draw_seed, seed // pool_size)``).
- Optional sequential zero-repeat ``pool_mode="progressive_anchored"`` capped at ``max_blocks``.
- CPU-only Gumbel noise of the tested method (never ``torch.Generator(device=device)``).
- Guards for multimodal tokens (``<|image_pad|>``) and scheduled CLIP hooks.
- ``<unfinished>`` fallback without poisoning pool caches.
- Opt-in deterministic duplicate rejection (``reject_duplicates=True``) addressing the
  observed ``4/48`` soft-exclusion repeats in ``krea2-phrase-isolation`` (defaults ``False``
  for parity until GPU-validated).
"""

from __future__ import annotations

import hashlib
import struct
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import torch

from semantic_expansion.comfyui_ref.cache import (
    ModelIdentity,
    PoolCache,
    PrefixKVCache,
    pool_cache_key,
    prefix_cache_key,
)
from semantic_expansion.comfyui_ref.marker_syntax import (
    AppliedExpansion,
    apply_expansions,
    parse_markers,
    remap_spans,
)

ALGO_VERSION = "ref-1.0"
POOL_MODES = ("fixed_8", "independent_blocks", "progressive_anchored")
UNFINISHED = "<unfinished>"
DEFAULT_REQUEST = "Picture: {picture} Subject: {phrase}.{out} Which specific kind is it? Answer with the name only."
# The tested wording (experiments/stored-rows.json)
DEFAULT_WISH = "Think of 16 different specific kinds of the subject and choose one of them."
DEFAULT_EXCLUSION = "It is not {}."  # names joined as "A, B or C"


def _norm_words(text: str) -> str:
    return " ".join("".join(ch if ch.isalnum() else " " for ch in text.lower()).split())


def block_draw_seed(base_draw_seed: int, block_id: int) -> int:
    """Deterministic 64-bit block seed from ``(base_draw_seed, block_id)`` via BLAKE2b."""
    if block_id == 0:
        return int(base_draw_seed) & 0xFFFFFFFFFFFFFFFF
    digest = hashlib.blake2b(
        struct.pack("<QQ", int(base_draw_seed) & 0xFFFFFFFFFFFFFFFF, int(block_id) & 0xFFFFFFFFFFFFFFFF),
        digest_size=8,
    ).digest()
    return struct.unpack("<Q", digest)[0]


def block_address(semantic_seed: int, pool_mode: str, pool_size: int, max_blocks: int = 4) -> tuple[int, int]:
    """Return ``(block_id, slot_in_block)`` in ``O(1)`` time for any 64-bit ``semantic_seed``."""
    if pool_mode not in POOL_MODES:
        raise ValueError(f"unsupported pool_mode={pool_mode!r}")
    if pool_size < 1:
        raise ValueError("pool_size must be >= 1")
    seed = int(semantic_seed)
    if seed < 0:
        seed &= 0xFFFFFFFFFFFFFFFF
    if pool_mode == "fixed_8":
        return 0, seed % pool_size
    block_id = seed // pool_size
    slot = seed % pool_size
    if pool_mode == "progressive_anchored":
        if block_id >= max_blocks:
            raise ValueError(
                f"progressive_anchored seed index {seed} exceeds max_blocks={max_blocks} "
                f"(max {max_blocks * pool_size} entries); use pool_mode='independent_blocks' for arbitrary seeds"
            )
    return block_id, slot


def gumbel_cpu(draw_seed: int, seeds: int, vocab_size: int) -> torch.Tensor:
    """The noise of the tested method, ``enumeration.noise``. It comes from the CPU, so no device changes it."""
    rows = [torch.rand(vocab_size, generator=torch.Generator().manual_seed((int(draw_seed) * 1000 + s) & 0x7FFFFFFFFFFFFFFF)) for s in range(seeds)]
    return torch.stack(rows).clamp_(1e-7, 1 - 1e-7).log_().neg_().log_().neg_()


@dataclass(frozen=True)
class ExpandConfig:
    enabled: bool = False
    semantic_seed: int = 0
    pool_mode: str = "fixed_8"
    pool_size: int = 8
    max_blocks: int = 4
    temperature: float = 2.0
    gate: float = 0.01
    answer_tokens: int = 8
    draw_seed: int = 20251249
    seeds: int = 16
    request_template: str = DEFAULT_REQUEST
    wish: str = DEFAULT_WISH
    exclusion_template: str = DEFAULT_EXCLUSION
    max_marked_phrases: int = 4
    on_malformed: str = "warn_passthrough"
    # Opt-in safeguard addressing observed 4/48 soft-exclusion repeats in krea2-phrase-isolation.
    # Defaults False to preserve exact reference parity until GPU-validated.
    reject_duplicates: bool = False
    max_retries: int = 2


@dataclass(frozen=True)
class ExpansionEntry:
    index: int
    phrase: str
    block_id: int
    slot: int
    answer: str
    falls_back: bool
    duplicate_rejected: bool
    attempts: int
    cache_hit: bool
    seconds: float
    phrase_span: tuple[int, int]
    candidate_span: tuple[int, int]


@dataclass(frozen=True)
class ExpansionReport:
    enabled: bool
    bypassed_reason: str | None
    expanded_text: str
    entries: tuple[ExpansionEntry, ...]
    warnings: tuple[str, ...]
    cache_hits: int
    total_candidate_seconds: float
    # Remapped coordinates for Krea2TokenGuidance and inline_weights.
    insertions: tuple[tuple[int, int], ...] = ()
    boundary_map: tuple[int, ...] = ()
    applied: tuple[AppliedExpansion, ...] = ()
    extra_metadata: Mapping[str, Any] = field(default_factory=dict)

    def to_ui_dict(self) -> dict[str, Any]:
        return {
            "algo_version": ALGO_VERSION,
            "enabled": self.enabled,
            "bypassed_reason": self.bypassed_reason,
            "cache_hits": self.cache_hits,
            "total_candidate_seconds": round(self.total_candidate_seconds, 4),
            "warnings": list(self.warnings),
            "entries": [
                {
                    "index": e.index,
                    "phrase": e.phrase,
                    "block_id": e.block_id,
                    "slot": e.slot,
                    "answer": e.answer,
                    "falls_back": e.falls_back,
                    "duplicate_rejected": e.duplicate_rejected,
                    "attempts": e.attempts,
                    "cache_hit": e.cache_hit,
                    "seconds": round(e.seconds, 4),
                    "phrase_span": list(e.phrase_span),
                    "candidate_span": list(e.candidate_span),
                }
                for e in self.entries
            ],
        }


# Backend callback signatures: decouple reference resolver from live ComfyUI imports.
BuildPrefixFn = Callable[[str], Any]
GenerateCandidateFn = Callable[[Any, str, str, list[str], int, int, ExpandConfig], dict[str, Any]]
# Arguments to GenerateCandidateFn: (prefix_kv, picture_text, phrase, excluded_names, slot_idx, draw_seed, cfg)
# Returns dict with keys {"answer": str, "ids": list[int], "unfinished": bool, "seconds": float}.


def _format_exclusion(excluded: Sequence[str], template: str) -> list[str]:
    seen: dict[str, str] = {}
    for name in excluded:
        norm = _norm_words(name)
        if norm and name != UNFINISHED and norm not in seen:
            seen[norm] = name
    return list(seen.values())


def expand_prompt(
    text: str,
    cfg: ExpandConfig,
    identity: ModelIdentity,
    *,
    cond_stage_model: object,
    build_prefix: BuildPrefixFn,
    generate_candidate: GenerateCandidateFn,
    prefix_cache: PrefixKVCache,
    pool_cache: PoolCache,
    protected_spans: Sequence[tuple[int, int]] = (),
    has_multimodal_inputs: bool = False,
    has_scheduled_hooks: bool = False,
) -> ExpansionReport:
    """Resolve all ``[[phrase]]`` markers deterministically with ``batch_size=1``."""
    if not cfg.enabled:
        return ExpansionReport(
            enabled=False,
            bypassed_reason="disabled",
            expanded_text=text,
            entries=(),
            warnings=(),
            cache_hits=0,
            total_candidate_seconds=0.0,
        )
    if has_multimodal_inputs:
        return ExpansionReport(
            enabled=True,
            bypassed_reason="multimodal_inputs_active",
            expanded_text=text,
            entries=(),
            warnings=("semantic expansion bypassed: multimodal image tokens are not supported",),
            cache_hits=0,
            total_candidate_seconds=0.0,
        )
    if has_scheduled_hooks:
        return ExpansionReport(
            enabled=True,
            bypassed_reason="scheduled_clip_hooks_active",
            expanded_text=text,
            entries=(),
            warnings=("semantic expansion bypassed: scheduled CLIP hooks produce time-varying encoder states",),
            cache_hits=0,
            total_candidate_seconds=0.0,
        )

    parsed = parse_markers(
        text,
        protected=protected_spans,
        max_marked_phrases=cfg.max_marked_phrases,
        on_malformed=cfg.on_malformed,
    )
    if not parsed.markers:
        return ExpansionReport(
            enabled=True,
            bypassed_reason="no_markers",
            expanded_text=parsed.clean_text,
            entries=(),
            warnings=parsed.warnings,
            cache_hits=0,
            total_candidate_seconds=0.0,
        )

    block_id, slot = block_address(cfg.semantic_seed, cfg.pool_mode, cfg.pool_size, cfg.max_blocks)
    b_draw_seed = block_draw_seed(cfg.draw_seed, block_id)
    pk_key = prefix_cache_key(cond_stage_model, identity, cfg.wish)
    prefix_kv = prefix_cache.get(pk_key)
    if prefix_kv is None:
        prefix_kv = build_prefix(cfg.wish)
        prefix_cache.put(pk_key, prefix_kv, cond_stage_model=cond_stage_model)

    # Left-to-right sequential expansion: each later marker sees prior accepted candidates.
    current_text = parsed.clean_text
    shift = 0
    chosen_answers: list[str | None] = []
    meta_rows: list[dict[str, Any]] = []
    cache_hits = 0
    total_sec = 0.0

    # Progressive anchored carries excluded names from earlier blocks 0..block_id-1.
    def compute_block(pic: str, ph: str, span: tuple[int, int], bid: int, need_slot: int) -> tuple[list[dict[str, Any]], bool]:
        nonlocal total_sec
        ck = pool_cache_key(
            algo_version=ALGO_VERSION,
            pool_mode=cfg.pool_mode,
            pool_size=cfg.pool_size,
            block_id=bid,
            request_template=cfg.request_template,
            wish=cfg.wish,
            exclusion_template=cfg.exclusion_template,
            temperature=cfg.temperature,
            gate=cfg.gate,
            draw_seed=b_draw_seed if bid == block_id else block_draw_seed(cfg.draw_seed, bid),
            answer_tokens=cfg.answer_tokens,
            reject_duplicates=cfg.reject_duplicates,
            max_retries=cfg.max_retries,
            prompt_text=pic,
            marker_span=span,
            phrase=ph,
            identity=identity,
        )
        cached = pool_cache.get(ck)
        if cached is not None and len(cached) > need_slot:
            return cached, True

        entries: list[dict[str, Any]] = list(cached) if cached is not None else []
        prior_excluded: list[str] = []
        if cfg.pool_mode == "progressive_anchored" and bid > 0:
            prev_entries, _ = compute_block(pic, ph, span, bid - 1, cfg.pool_size - 1)
            prior_excluded = _format_exclusion([e["answer"] for e in prev_entries if not e.get("unfinished")], cfg.exclusion_template)

        seed_for_block = b_draw_seed if bid == block_id else block_draw_seed(cfg.draw_seed, bid)
        has_unfinished = any(e.get("unfinished") for e in entries)
        while len(entries) <= need_slot:
            idx = len(entries)
            excluded = _format_exclusion(
                [*prior_excluded, *(e["answer"] for e in entries if not e.get("unfinished"))],
                cfg.exclusion_template,
            )
            excluded_norms = {_norm_words(x) for x in excluded}
            t0 = time.monotonic()
            attempts = 0
            dup_rejected = False
            got: dict[str, Any] = {}
            max_attempts = 1 + (cfg.max_retries if cfg.reject_duplicates else 0)
            for attempt in range(max_attempts):
                attempts = attempt + 1
                # Deterministic alternate Gumbel slot on retry without perturbing earlier entries.
                try_slot = (idx + attempt * cfg.pool_size) % max(cfg.seeds, idx + 1)
                got = generate_candidate(prefix_kv, pic, ph, excluded, try_slot, seed_for_block, cfg)
                ans = str(got.get("answer", UNFINISHED))
                unfin = bool(got.get("unfinished", ans == UNFINISHED or not got.get("ids")))
                if unfin or not cfg.reject_duplicates:
                    break
                if _norm_words(ans) not in excluded_norms:
                    break
                dup_rejected = True
            elapsed = float(got.get("seconds", time.monotonic() - t0))
            total_sec += elapsed
            ans = str(got.get("answer", UNFINISHED))
            unfin = bool(got.get("unfinished", ans == UNFINISHED or not got.get("ids")))
            if unfin:
                has_unfinished = True
            entries.append(
                {
                    "position": idx,
                    "answer": ans,
                    "ids": list(got.get("ids", ())),
                    "unfinished": unfin,
                    "duplicate_rejected": dup_rejected,
                    "attempts": attempts,
                    "seconds": round(elapsed, 4),
                }
            )
        # Never poison the cache with unfinished/fallback entries.
        pool_cache.put(ck, entries, cacheable=not has_unfinished)
        return entries, False

    for m in parsed.markers:
        span_in_current = (m.start + shift, m.end + shift)
        entries, hit = compute_block(current_text, m.phrase, span_in_current, block_id, slot)
        if hit:
            cache_hits += 1
        pick = entries[slot]
        falls_back = bool(pick["unfinished"] or not pick["ids"])
        chosen = None if falls_back else str(pick["answer"])
        chosen_answers.append(chosen)
        meta_rows.append({"marker": m, "pick": pick, "hit": hit, "falls_back": falls_back})
        if not falls_back:
            assert chosen is not None
            after_head = current_text[span_in_current[1] : span_in_current[1] + 1]
            trailing = "" if after_head in (",", ".", ";", ":", "!", "?") else ","
            inserted = f", {chosen}{trailing}"
            current_text = current_text[: span_in_current[1]] + inserted + current_text[span_in_current[1] :]
            shift += len(inserted)

    final_text, applied, insertions = apply_expansions(parsed.clean_text, parsed.markers, chosen_answers)
    assert final_text == current_text

    report_entries = tuple(
        ExpansionEntry(
            index=row["marker"].index,
            phrase=row["marker"].phrase,
            block_id=block_id,
            slot=slot,
            answer="" if row["falls_back"] else str(row["pick"]["answer"]),
            falls_back=row["falls_back"],
            duplicate_rejected=bool(row["pick"]["duplicate_rejected"]),
            attempts=int(row["pick"]["attempts"]),
            cache_hit=row["hit"],
            seconds=float(row["pick"]["seconds"]),
            phrase_span=app.phrase_span,
            candidate_span=app.candidate_span,
        )
        for row, app in zip(meta_rows, applied)
    )
    return ExpansionReport(
        enabled=True,
        bypassed_reason=None,
        expanded_text=final_text,
        entries=report_entries,
        warnings=parsed.warnings,
        cache_hits=cache_hits,
        total_candidate_seconds=total_sec,
        insertions=insertions,
        boundary_map=parsed.boundary_map,
        applied=applied,
    )


def expand_for_semantic_encode(
    clean_text: str,
    *,
    cfg: ExpandConfig,
    identity: ModelIdentity,
    cond_stage_model: object,
    inline_spans: Sequence[tuple[int, int]] = (),
    wildcard_spans: Sequence[tuple[int, int]] = (),
    build_prefix: BuildPrefixFn,
    generate_candidate: GenerateCandidateFn,
    prefix_cache: PrefixKVCache,
    pool_cache: PoolCache,
    has_multimodal_inputs: bool = False,
    has_scheduled_hooks: bool = False,
) -> tuple[str, list[tuple[int, int]], list[tuple[int, int]], ExpansionReport]:
    """Integration seam called inside ``semantic_nodes.py:encode_semantic`` before ``clip.tokenize``.

    Returns ``(expanded_text, remapped_inline_spans, remapped_wildcard_spans, report)``.
    First maps spans through ``boundary_map`` (accounting for stripped ``[[`` / ``]]`` and
    escapes), then shifts monotonically across inserted ``, <candidate>`` edits. Candidate
    spans are never re-parsed for inline weight syntax, and separate ``phrase_span`` /
    ``candidate_span`` entries are preserved on ``report.entries`` for ``Krea2TokenGuidance``.
    """
    report = expand_prompt(
        clean_text,
        cfg,
        identity,
        cond_stage_model=cond_stage_model,
        build_prefix=build_prefix,
        generate_candidate=generate_candidate,
        prefix_cache=prefix_cache,
        pool_cache=pool_cache,
        protected_spans=wildcard_spans,
        has_multimodal_inputs=has_multimodal_inputs,
        has_scheduled_hooks=has_scheduled_hooks,
    )
    if report.bypassed_reason is not None:
        return report.expanded_text, list(inline_spans), list(wildcard_spans), report
    bmap = report.boundary_map
    mapped_inline = [(bmap[s], bmap[e]) for s, e in inline_spans] if bmap else list(inline_spans)
    mapped_wild = [(bmap[s], bmap[e]) for s, e in wildcard_spans] if bmap else list(wildcard_spans)
    if not report.insertions:
        return report.expanded_text, mapped_inline, mapped_wild, report
    new_inline = remap_spans(mapped_inline, report.insertions, expand_containing=True)
    new_wild = remap_spans(mapped_wild, report.insertions, expand_containing=False)
    return report.expanded_text, new_inline, new_wild, report
