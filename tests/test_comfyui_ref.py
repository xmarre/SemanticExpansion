"""Targeted CPU tests for the isolated ComfyUI integration reference package."""

from __future__ import annotations

import gc
import json

import pytest
import torch

from semantic_expansion.slots import enumeration, phrase_isolation, stored_rows
from semantic_expansion.comfyui_ref import (
    ExpandConfig,
    ModelIdentity,
    PoolCache,
    PrefixKVCache,
    block_address,
    block_draw_seed,
    expand_for_semantic_encode,
    expand_prompt,
    gumbel_cpu,
    parse_markers,
    patch_stack_digest,
    pool_cache_key,
    prefix_cache_key,
    splice_candidate,
)


class _DummyTE:
    pass


def _identity(**overrides) -> ModelIdentity:
    base = dict(
        te_weight_digest="te_sha_v1",
        te_precision="fp8_scaled",
        execution_dtype="bf16",
        tokenizer_metadata={"name": "Qwen3VLTokenizer", "vocab": 151936},
        tokenizer_options={"system_prompt": "default", "llama_template": "default"},
        patch_digest=patch_stack_digest([]),
        session_patches_uuid="session-uuid-1",
    )
    base.update(overrides)
    return ModelIdentity(**base)


def test_disabled_mode_is_byte_exact_and_zero_calls():
    calls = []
    text = "On the desk sits [[a hair styling tool]], beside two (blue:1.2) towels."
    out, inl, wild, rep = expand_for_semantic_encode(
        text,
        cfg=ExpandConfig(enabled=False),
        identity=_identity(),
        cond_stage_model=_DummyTE(),
        inline_spans=[(49, 53)],
        wildcard_spans=[],
        build_prefix=lambda w: calls.append(("prefix", w)),
        generate_candidate=lambda *a: calls.append(("gen", a)) or {},
        prefix_cache=PrefixKVCache(),
        pool_cache=PoolCache(),
    )
    assert out == text
    assert inl == [(49, 53)]
    assert wild == []
    assert rep.bypassed_reason == "disabled"
    assert calls == []


def test_marker_escapes_malformed_and_wildcard_protection():
    # Escaped literal brackets pass through cleanly
    esc = parse_markers(r"Keep \[[literal\]] and expand [[a toy]].")
    assert esc.clean_text == "Keep [[literal]] and expand a toy."
    assert len(esc.markers) == 1 and esc.markers[0].phrase == "a toy"
    assert esc.warnings == ()

    # Malformed empty/nested/unbalanced warn and pass through by default
    bad = parse_markers("A [[]] B [[x [[y]]]] C [[open")
    assert len(bad.warnings) >= 2
    with pytest.raises(ValueError):
        parse_markers("A [[]] B", on_malformed="error")

    # Wildcard span returning [[literal]] stays protected data (never expanded)
    txt = "Show [[from_wildcard]] and [[a baby animal]]."
    ws = [(5, 22)]  # covers [[from_wildcard]]
    res = parse_markers(txt, protected=ws)
    assert [m.phrase for m in res.markers] == ["a baby animal"]
    assert res.clean_text == "Show [[from_wildcard]] and a baby animal."
    assert res.warnings == ()
    # Boundary map inside [[a baby animal]] stays character-exact (29 -> 27, 33 -> 31).
    bs, be = txt.index("baby"), txt.index("baby") + 4
    assert res.clean_text[res.boundary_map[bs] : res.boundary_map[be]] == "baby"
    # Overlapping protected span triggers explicit warning and passes through
    ov = parse_markers("Show [[a wild]].", protected=[(10, 14)])
    assert ov.markers == () and len(ov.warnings) == 1


def test_punctuation_splice_and_inline_candidate_protection():
    t1, c1, i1 = splice_candidate("On grass sits ", "a baby animal", "fox (red:1.5)", ", beside a bucket.")
    assert t1 == "On grass sits a baby animal, fox (red:1.5), beside a bucket."
    assert t1[c1[0] : c1[1]] == "fox (red:1.5)"
    assert t1[i1[0] : i1[1]] == ", fox (red:1.5)"

    # Inline span wraps marked phrase; candidate containing "(", ")", ":" stays literal data
    # while remapped inline span and separate phrase_span/candidate_span stay exact.
    clean = "On grass sits [[a baby animal]] beside a bucket."
    bucket_s, bucket_e = clean.index("bucket"), clean.index("bucket") + 6
    calls = []
    out, new_inl, _, rep = expand_for_semantic_encode(
        clean,
        cfg=ExpandConfig(enabled=True, semantic_seed=0),
        identity=_identity(),
        cond_stage_model=_DummyTE(),
        inline_spans=[(14, 31), (bucket_s, bucket_e)],  # wraps [[a baby animal]] + downstream 'bucket'
        wildcard_spans=[],
        build_prefix=lambda w: "KV",
        generate_candidate=lambda kv, pic, ph, excl, slot, seed, cfg: (
            calls.append((pic, ph, slot))
            or {"answer": "fox (kit:1.9)", "ids": [1, 2, 3], "unfinished": False, "seconds": 0.1}
        ),
        prefix_cache=PrefixKVCache(),
        pool_cache=PoolCache(),
    )
    assert out == "On grass sits a baby animal, fox (kit:1.9), beside a bucket."
    e = rep.entries[0]
    assert out[e.phrase_span[0] : e.phrase_span[1]] == "a baby animal"
    assert out[e.candidate_span[0] : e.candidate_span[1]] == "fox (kit:1.9)"
    assert out[new_inl[0][0] : new_inl[0][1]] == "a baby animal, fox (kit:1.9),"
    assert out[new_inl[1][0] : new_inl[1][1]] == "bucket"


def test_multi_phrase_left_to_right_and_cap():
    seen_pics = []
    txt = "[[a toy]] near [[a bird]] near [[a coat]] near [[a hat]] near [[a lamp]]."
    rep = expand_prompt(
        txt,
        ExpandConfig(enabled=True, semantic_seed=1, max_marked_phrases=4),
        _identity(),
        cond_stage_model=_DummyTE(),
        build_prefix=lambda w: "KV",
        generate_candidate=lambda kv, pic, ph, excl, slot, seed, cfg: (
            seen_pics.append((ph, slot, pic))
            or {"answer": f"kind_{ph.split()[-1]}_{slot}", "ids": [10 + slot], "unfinished": False, "seconds": 0.05}
        ),
        prefix_cache=PrefixKVCache(),
        pool_cache=PoolCache(),
    )
    assert len(rep.entries) == 4
    assert any("max_marked_phrases=4" in w for w in rep.warnings)
    # Second phrase sees the already-expanded first phrase in its prompt context.
    bird_call = next(pic for ph, slot, pic in seen_pics if ph == "a bird")
    assert "kind_toy_1" in bird_call
    assert "a lamp" in rep.expanded_text and "kind_lamp" not in rep.expanded_text


def test_prefix_kv_cache_isolates_cloned_lora_patchers_and_weakref():
    shared = _DummyTE()
    cache = PrefixKVCache(max_entries=4)
    k_base = prefix_cache_key(shared, _identity(session_patches_uuid="uuid-base"), "wish")
    k_lora = prefix_cache_key(shared, _identity(session_patches_uuid="uuid-lora"), "wish")
    assert k_base != k_lora
    cache.put(k_base, "KV_BASE", cond_stage_model=shared)
    cache.put(k_lora, "KV_LORA", cond_stage_model=shared)
    assert cache.get(k_base) == "KV_BASE"
    assert cache.get(k_lora) == "KV_LORA"

    del shared
    gc.collect()
    assert len(cache) == 0


def test_pool_cache_disk_key_invalidation_and_uuid_immunity(tmp_path):
    kw = dict(
        algo_version="ref-1.0",
        pool_mode="fixed_8",
        pool_size=8,
        block_id=0,
        request_template="req",
        wish="wish",
        exclusion_template="no {name}",
        temperature=2.0,
        gate=0.01,
        draw_seed=42,
        answer_tokens=8,
        reject_duplicates=False,
        max_retries=2,
        prompt_text="prompt",
        marker_span=(0, 5),
        phrase="a toy",
    )
    # Different random session UUIDs with identical LoRA content produce identical disk key.
    k1 = pool_cache_key(**kw, identity=_identity(session_patches_uuid="rand-1"))
    k2 = pool_cache_key(**kw, identity=_identity(session_patches_uuid="rand-2"))
    assert k1 == k2

    # Changing LoRA stack, precision, system_prompt, or llama_template MUST invalidate disk key.
    k_lora = pool_cache_key(
        **kw,
        identity=_identity(patch_digest=patch_stack_digest([{"name": "loraA", "key": "k", "strength": 0.5, "shape": [4], "dtype": "bf16", "tensor_sha256": "abc"}])),
    )
    k_prec = pool_cache_key(**kw, identity=_identity(te_precision="bf16"))
    k_sys = pool_cache_key(**kw, identity=_identity(tokenizer_options={"system_prompt": "custom", "llama_template": "default"}))
    assert len({k1, k_lora, k_prec, k_sys}) == 4

    # Disk round-trip + LRU bound + corrupt-file resilience.
    disk = PoolCache(max_entries=2, disk_dir=tmp_path)
    disk.put(k1, [{"position": 0, "answer": "yo-yo", "ids": [1], "unfinished": False}], cacheable=True)
    disk.put("k_tmp1", [{"position": 0, "answer": "a", "ids": [2], "unfinished": False}], cacheable=True)
    disk.put("k_tmp2", [{"position": 0, "answer": "b", "ids": [3], "unfinished": False}], cacheable=True)
    assert len(disk) == 2
    assert disk.get(k1)[0]["answer"] == "yo-yo"  # reloaded cleanly from disk
    (tmp_path / f"{k1}.json").write_text("{corrupt", encoding="utf-8")
    disk.clear()
    assert disk.get(k1) is None


def test_o1_arbitrary_64bit_seed_and_cpu_gumbel_determinism():
    huge_seed = (1 << 62) + 7
    bid, slot = block_address(huge_seed, "independent_blocks", 8)
    assert slot == 7 and bid == (1 << 59)
    assert block_draw_seed(20251249, 0) == 20251249
    assert block_draw_seed(20251249, bid) != block_draw_seed(20251249, bid + 1)

    calls = 0

    def gen(kv, pic, ph, excl, sl, dseed, cfg):
        nonlocal calls
        calls += 1
        return {"answer": f"item_{dseed % 1000}_{sl}", "ids": [sl + 1], "unfinished": False, "seconds": 0.01}

    rep = expand_prompt(
        "A [[a baby animal]] sits.",
        ExpandConfig(enabled=True, semantic_seed=huge_seed, pool_mode="independent_blocks"),
        _identity(),
        cond_stage_model=_DummyTE(),
        build_prefix=lambda w: "KV",
        generate_candidate=gen,
        prefix_cache=PrefixKVCache(),
        pool_cache=PoolCache(),
    )
    assert calls == 8  # O(1), bounded by pool_size=8 even for 64-bit random seed!
    assert rep.entries[0].slot == 7 and rep.entries[0].block_id == bid

    with pytest.raises(ValueError):
        block_address(40, "progressive_anchored", 8, max_blocks=4)

    g1 = gumbel_cpu(20251249, 4, 32)
    g2 = gumbel_cpu(20251249, 4, 32)
    assert g1.dtype == torch.float32 and torch.equal(g1, g2)


def test_defaults_are_those_of_the_tested_method():
    words, plan, cfg = json.loads(stored_rows.PLAN.read_text("utf-8")), json.loads(phrase_isolation.PLAN.read_text("utf-8")), ExpandConfig()
    assert (cfg.wish, cfg.exclusion_template, cfg.request_template) == (words["wish"], words["exclusion"], plan["request"])
    assert (cfg.temperature, cfg.gate, cfg.answer_tokens, cfg.draw_seed, cfg.seeds, cfg.pool_size) == tuple(plan[k] for k in ("heat", "gate", "answer_tokens", "draw_seed", "seeds", "pool"))
    assert torch.equal(gumbel_cpu(cfg.draw_seed, 4, 32), enumeration.noise({"seed": plan["draw_seed"], "seeds": 4}, 32))


def test_multimodal_scheduled_hooks_unfinished_and_duplicate_rejection():
    mm = expand_prompt(
        "A [[toy]].",
        ExpandConfig(enabled=True),
        _identity(),
        cond_stage_model=_DummyTE(),
        build_prefix=lambda w: "KV",
        generate_candidate=lambda *a: {},
        prefix_cache=PrefixKVCache(),
        pool_cache=PoolCache(),
        has_multimodal_inputs=True,
    )
    assert mm.bypassed_reason == "multimodal_inputs_active" and mm.expanded_text == "A [[toy]]."

    hk = expand_prompt(
        "A [[toy]].",
        ExpandConfig(enabled=True),
        _identity(),
        cond_stage_model=_DummyTE(),
        build_prefix=lambda w: "KV",
        generate_candidate=lambda *a: {},
        prefix_cache=PrefixKVCache(),
        pool_cache=PoolCache(),
        has_scheduled_hooks=True,
    )
    assert hk.bypassed_reason == "scheduled_clip_hooks_active"

    # Unfinished entry falls back cleanly AND never poisons pool cache.
    pc = PoolCache()
    rep_u = expand_prompt(
        "A [[toy]].",
        ExpandConfig(enabled=True, semantic_seed=0),
        _identity(),
        cond_stage_model=_DummyTE(),
        build_prefix=lambda w: "KV",
        generate_candidate=lambda *a: {"answer": "<unfinished>", "ids": [], "unfinished": True, "seconds": 0.1},
        prefix_cache=PrefixKVCache(),
        pool_cache=pc,
    )
    assert rep_u.entries[0].falls_back is True
    assert rep_u.expanded_text == "A toy."
    assert len(pc) == 0

    # Opt-in duplicate rejection retries deterministically on next slot.
    seq = iter([
        {"answer": "Bulk carrier", "ids": [1], "unfinished": False, "seconds": 0.05},
        {"answer": "Bulk carrier", "ids": [1], "unfinished": False, "seconds": 0.05},  # dup attempt 0
        {"answer": "Tugboat", "ids": [2], "unfinished": False, "seconds": 0.05},       # accepted attempt 1
    ])
    rep_d = expand_prompt(
        "A [[ship]].",
        ExpandConfig(enabled=True, semantic_seed=1, reject_duplicates=True, max_retries=2),
        _identity(),
        cond_stage_model=_DummyTE(),
        build_prefix=lambda w: "KV",
        generate_candidate=lambda *a: next(seq),
        prefix_cache=PrefixKVCache(),
        pool_cache=PoolCache(),
    )
    assert rep_d.entries[0].answer == "Tugboat"
    assert rep_d.entries[0].duplicate_rejected is True
    assert rep_d.entries[0].attempts == 2
