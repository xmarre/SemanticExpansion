"""Bounded prefix KV cache and disk-safe pool cache with LoRA/tokenizer invalidation.

Design rules grounded in local ComfyUI source review:
- ``CLIP.clone()`` shares ``cond_stage_model`` across clones with different LoRAs, so the
  in-memory prefix KV cache keys on ``(id(cond_stage_model), patches_uuid, execution_dtype,
  tokenizer_options_sha256, wish_sha256)`` — never on ``cond_stage_model`` alone.
- ``ModelPatcher.patches_uuid`` is a per-session random ``uuid4``, so disk-cache keys hash
  actual patch stack names/keys/shapes/strengths/content digests (``patch_stack_digest``),
  plus ``tokenizer_metadata`` and ``tokenizer_options`` (including ``system_prompt`` and
  ``llama_template``).
- Unfinished or fallback entries are never written to the pool cache.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import weakref
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any


def _sha256_json(obj: Any) -> str:
    payload = json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def patch_stack_digest(patches: Sequence[Mapping[str, Any]] | None) -> str:
    """Deterministic digest of active TE LoRA/patch stack (immune to session ``uuid4``).

    Each entry describes one applied patch layer: e.g. ``{"name": ..., "key": ...,
    "strength": ..., "shape": ..., "tensor_sha256": ...}``.
    """
    if not patches:
        return _sha256_json([])
    normalized = []
    for p in patches:
        normalized.append(
            {
                "name": str(p.get("name", "")),
                "key": str(p.get("key", "")),
                "strength": float(p.get("strength", 0.0)),
                "shape": list(p.get("shape", ())),
                "dtype": str(p.get("dtype", "")),
                "tensor_sha256": str(p.get("tensor_sha256", "")),
            }
        )
    # Order-sensitive because sequential patch application can differ in floating point.
    return _sha256_json(normalized)


@dataclass(frozen=True)
class ModelIdentity:
    """Disk-safe identity for a Krea 2 Turbo text encoder state."""

    te_weight_digest: str
    te_precision: str
    execution_dtype: str
    tokenizer_metadata: Mapping[str, Any]
    tokenizer_options: Mapping[str, Any]
    patch_digest: str = ""
    # Session-only UUID used exclusively by the in-memory PrefixKVCache (never disk cache!).
    session_patches_uuid: str = ""

    def disk_key_fields(self) -> dict[str, Any]:
        return {
            "te_weight_digest": self.te_weight_digest,
            "te_precision": self.te_precision,
            "execution_dtype": self.execution_dtype,
            "tokenizer_metadata": dict(self.tokenizer_metadata),
            "tokenizer_options": dict(self.tokenizer_options),
            "patch_digest": self.patch_digest,
        }


def prefix_cache_key(
    cond_stage_model: object,
    identity: ModelIdentity,
    wish: str,
) -> tuple[int, str, str, str, str]:
    """In-memory prefix KV key discriminating shared ``cond_stage_model`` clones by LoRA state."""
    return (
        id(cond_stage_model),
        identity.session_patches_uuid or identity.patch_digest,
        identity.execution_dtype,
        _sha256_json(dict(identity.tokenizer_options)),
        hashlib.sha256(wish.encode("utf-8")).hexdigest(),
    )


def pool_cache_key(
    *,
    algo_version: str,
    pool_mode: str,
    pool_size: int,
    block_id: int,
    request_template: str,
    wish: str,
    exclusion_template: str,
    temperature: float,
    gate: float,
    draw_seed: int,
    answer_tokens: int,
    reject_duplicates: bool,
    max_retries: int,
    prompt_text: str,
    marker_span: tuple[int, int],
    phrase: str,
    identity: ModelIdentity,
) -> str:
    """Disk-safe SHA-256 key independent of session UUIDs, node IDs, and execution order."""
    return _sha256_json(
        {
            "algo_version": algo_version,
            "pool_mode": pool_mode,
            "pool_size": pool_size,
            "block_id": block_id,
            "request_template": request_template,
            "wish": wish,
            "exclusion_template": exclusion_template,
            "temperature": temperature,
            "gate": gate,
            "draw_seed": draw_seed,
            "answer_tokens": answer_tokens,
            "reject_duplicates": reject_duplicates,
            "max_retries": max_retries,
            "prompt_text": prompt_text,
            "marker_span": list(marker_span),
            "phrase": phrase,
            "model": identity.disk_key_fields(),
        }
    )


class PrefixKVCache:
    """Bounded LRU cache for instruction-prefix KV tensors with weakref model cleanup."""

    def __init__(self, max_entries: int = 8):
        if max_entries < 1:
            raise ValueError("max_entries must be >= 1")
        self.max_entries = max_entries
        self._items: OrderedDict[tuple, Any] = OrderedDict()
        self._finalizers: dict[int, weakref.finalize] = {}

    def _evict_model(self, model_id: int) -> None:
        stale = [k for k in self._items if k[0] == model_id]
        for k in stale:
            self._items.pop(k, None)
        self._finalizers.pop(model_id, None)

    def get(self, key: tuple) -> Any | None:
        if key not in self._items:
            return None
        self._items.move_to_end(key)
        return self._items[key]

    def put(self, key: tuple, value: Any, cond_stage_model: object | None = None) -> None:
        if key in self._items:
            self._items.move_to_end(key)
            self._items[key] = value
            return
        while len(self._items) >= self.max_entries:
            self._items.popitem(last=False)
        self._items[key] = value
        if cond_stage_model is not None:
            model_id = id(cond_stage_model)
            if model_id not in self._finalizers:
                try:
                    self._finalizers[model_id] = weakref.finalize(
                        cond_stage_model, self._evict_model, model_id
                    )
                except TypeError:
                    # Non-weakrefable test doubles simply rely on LRU / explicit clear().
                    pass

    def clear(self) -> None:
        """Hook for ComfyUI ``soft_empty_cache()``."""
        self._items.clear()
        self._finalizers.clear()

    def __len__(self) -> int:
        return len(self._items)


class PoolCache:
    """Bounded LRU pool cache with optional atomic JSON disk persistence."""

    DISK_SCHEMA_VERSION = "1.0"

    def __init__(self, max_entries: int = 256, disk_dir: Path | None = None):
        if max_entries < 1:
            raise ValueError("max_entries must be >= 1")
        self.max_entries = max_entries
        self.disk_dir = Path(disk_dir) if disk_dir is not None else None
        self._items: OrderedDict[str, list[dict[str, Any]]] = OrderedDict()

    def _path(self, key: str) -> Path:
        assert self.disk_dir is not None
        return self.disk_dir / f"{key}.json"

    def get(self, key: str) -> list[dict[str, Any]] | None:
        if key in self._items:
            self._items.move_to_end(key)
            return [dict(e) for e in self._items[key]]
        if self.disk_dir is None:
            return None
        path = self._path(key)
        if not path.is_file():
            return None
        try:
            payload = json.loads(path.read_text("utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        if payload.get("schema_version") != self.DISK_SCHEMA_VERSION or payload.get("key") != key:
            return None
        entries = payload.get("entries")
        if not isinstance(entries, list):
            return None
        self._remember(key, entries)
        return [dict(e) for e in entries]

    def _remember(self, key: str, entries: Sequence[Mapping[str, Any]]) -> None:
        copied = [dict(e) for e in entries]
        if key in self._items:
            self._items.move_to_end(key)
            self._items[key] = copied
            return
        while len(self._items) >= self.max_entries:
            self._items.popitem(last=False)
        self._items[key] = copied

    def put(self, key: str, entries: Sequence[Mapping[str, Any]], *, cacheable: bool = True) -> None:
        """Persist ``entries`` only when ``cacheable=True`` (never poison cache with fallbacks)."""
        if not cacheable:
            return
        self._remember(key, entries)
        if self.disk_dir is None:
            return
        self.disk_dir.mkdir(parents=True, exist_ok=True)
        target = self._path(key)
        data = json.dumps(
            {"schema_version": self.DISK_SCHEMA_VERSION, "key": key, "entries": [dict(e) for e in entries]},
            ensure_ascii=False,
            indent=1,
        )
        fd, tmp_name = tempfile.mkstemp(prefix=".pool_", suffix=".tmp", dir=str(self.disk_dir))
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                f.write(data)
            os.replace(tmp_name, target)
        finally:
            if os.path.exists(tmp_name):
                try:
                    os.unlink(tmp_name)
                except OSError:
                    pass

    def clear(self) -> None:
        self._items.clear()

    def __len__(self) -> int:
        return len(self._items)
