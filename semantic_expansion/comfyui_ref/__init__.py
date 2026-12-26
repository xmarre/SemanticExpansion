"""Isolated ComfyUI integration reference for marked-phrase Krea 2 Turbo semantic expansion.

Targets ``scale-locked-residual-diffusion/semantic_nodes.py:encode_semantic`` directly (between
``wildcard_mapping`` and ``clip.tokenize``) without modifying production ComfyUI files. Keeps
the practical token-selection reference separate from the vocabulary-independent research track.
"""

from semantic_expansion.comfyui_ref.cache import (
    ModelIdentity,
    PoolCache,
    PrefixKVCache,
    patch_stack_digest,
    pool_cache_key,
    prefix_cache_key,
)
from semantic_expansion.comfyui_ref.marker_syntax import (
    AppliedExpansion,
    MarkerParseResult,
    MarkerSpan,
    apply_expansions,
    parse_markers,
    remap_spans,
    splice_candidate,
)
from semantic_expansion.comfyui_ref.resolver import (
    ALGO_VERSION,
    POOL_MODES,
    ExpandConfig,
    ExpansionEntry,
    ExpansionReport,
    block_address,
    block_draw_seed,
    expand_for_semantic_encode,
    expand_prompt,
    gumbel_cpu,
)

__all__ = [
    "ALGO_VERSION",
    "POOL_MODES",
    "AppliedExpansion",
    "ExpandConfig",
    "ExpansionEntry",
    "ExpansionReport",
    "MarkerParseResult",
    "MarkerSpan",
    "ModelIdentity",
    "PoolCache",
    "PrefixKVCache",
    "apply_expansions",
    "block_address",
    "block_draw_seed",
    "expand_for_semantic_encode",
    "expand_prompt",
    "gumbel_cpu",
    "parse_markers",
    "patch_stack_digest",
    "pool_cache_key",
    "prefix_cache_key",
    "remap_spans",
    "splice_candidate",
]
