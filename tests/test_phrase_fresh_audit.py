"""Targeted CPU tests auditing phrase_fresh scoring edge cases and sensitivity bounds."""

from __future__ import annotations

import importlib.util
import json
from fractions import Fraction
from pathlib import Path

from semantic_expansion.slots import first_choice as last
from semantic_expansion.slots import phrase_fresh as pf
from semantic_expansion.slots import phrase_images

PLAN = json.loads(pf.PLAN.read_text("utf-8"))
SENS_PATH = Path(__file__).resolve().parents[1] / "results" / "krea2-phrase-fresh" / "sensitivity.py"
_spec = importlib.util.spec_from_file_location("phrase_fresh_sensitivity", SENS_PATH)
sens = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sens)


def _fixture(
    drop: set[str] = frozenset(),
    fallback: set[str] = frozenset(),
    plain_kind=lambda p, i: "base kind",
    pool_kind=lambda p, i: f"kind {PLAN['prompts'][p]['semantic seeds'][i - 1] % 8}",
    pool_cond_ok=lambda p, i: True,
    plain_cond_ok=lambda p, i: True,
    valid_map=None,
    unfinished: set[tuple[int, int]] = frozenset(),
    raw_kind_override=None,
    recognizable_fn=None,
):
    n_prompts = len(PLAN["prompts"])
    choices = {"prompts": {}}
    label = {}
    for p in range(n_prompts):
        pool = []
        for k in range(8):
            ans = last.UNFINISHED if (p, k) in unfinished else f"Kind {k}"
            pool.append({"answer": ans, "ids": [] if ans == last.UNFINISHED else [k + 1], "log chance": -1.0})
        draws = []
        for i, s in enumerate(PLAN["prompts"][p]["semantic seeds"], start=1):
            pid = phrase_images.key_of(p, pf.POOL, i)
            k = s % 8
            is_fb = pid in fallback or (p, k) in unfinished
            draws.append(
                {
                    "semantic seed": s,
                    "position": k,
                    "answer": pool[k]["answer"],
                    "ids": pool[k]["ids"],
                    "log chance": -1.0,
                    "default excluded": k > 0,
                    "falls back to the plain prompt": is_fb,
                }
            )
        choices["prompts"][str(p)] = {
            "prompt": PLAN["prompts"][p]["text"],
            "phrase": PLAN["prompts"][p]["phrase"],
            "pool": pool,
            "draws": draws,
        }
        label[str(p)] = {}
        for k in range(8):
            if (p, k) in unfinished:
                continue
            letter, ident, vk, rare = ("V", f"kind {k}", f"kind {k}", 0)
            if valid_map and (p, k) in valid_map:
                letter, ident, vk, rare = valid_map[(p, k)]
            label[str(p)][last.words(f"Kind {k}")] = (letter, ident, vk, rare)

    key, first, second = {"images": {}}, [], []
    for p, arm, i in pf.jobs_of(PLAN):
        pid = phrase_images.key_of(p, arm, i)
        if pid in drop or (arm == pf.POOL and pid in fallback):
            continue
        img_id = f"img{len(first):03d}"
        key["images"][img_id] = {"prompt_id": pid, "seed": PLAN["evaluation"]["image_seeds"][i - 1]}
        kind = plain_kind(p, i) if arm == pf.PLAIN else pool_kind(p, i)
        if raw_kind_override and pid in raw_kind_override:
            kind = raw_kind_override[pid]
        ok = plain_cond_ok(p, i) if arm == pf.PLAIN else pool_cond_ok(p, i)
        first.append(
            {
                "image_id": img_id,
                "scene": f"s{p}",
                "kind": kind,
                "level": "confirmed",
                "valid": kind is not None,
                "in_category": "yes",
                "hybrid": False,
                "invented": False,
                "morphology": "correct",
                "writing": "",
                "quality": "good",
                "note": "",
                "conditions": {c: ("yes" if ok else "no") for c in PLAN["prompts"][p]["conditions"]},
            }
        )
        for k in range(8):
            if (p, k) in unfinished:
                continue
            rec = (
                recognizable_fn(p, arm, i, k)
                if recognizable_fn
                else (arm == pf.POOL and k == PLAN["prompts"][p]["semantic seeds"][i - 1] % 8)
            )
            second.append(
                {
                    "image_id": img_id,
                    "name": f"Kind {k}",
                    "recognizable": "yes" if rec else "no",
                    "morphology": "correct",
                }
            )
    return first, second, key, choices, label


def test_missing_timeout_vs_fallback_and_lost_inflation():
    # Drop p5.pool3 as a genuine timeout (NOT fallback). All plain keep conditions.
    first, second, key, choices, label = _fixture(drop={"p5.pool3"})
    out = sens.audit_and_score(first, second, key, choices, label, PLAN)

    # Original score silently skips p5.pool3:
    # - plain has 18 kept, pool has 17 kept => original reports lost = 1 (inflated!)
    # - selection denominator drops to 17 instead of 18
    # - prompt 5 compares 2 pool images against 3 plain images
    assert out["original_score_meta"]["incomplete_sample"] is True
    assert out["original_score"]["arms"]["plain"]["images"] == 18
    assert out["original_score"]["arms"]["pool"]["images"] == 17
    assert out["original_score"]["parts"]["end to end"]["images with all conditions kept, lost"] == 1
    assert out["original_score"]["parts"]["selection"]["valid choices"] == 17

    # All-18 selection sees all 18 choices including p5.pool3
    assert out["selection_all_18"]["valid_choices"] == [18, 18]
    assert out["selection_all_18"]["different_valid_kinds_chosen"] == 18
    assert out["selection_all_18"]["verdict"] == "passed"

    # Matched pairs (17 complete pairs) have lost = 0
    assert out["matched_pairs"]["pair_count"] == 17
    assert out["matched_pairs"]["conditions_lost"] == 0
    assert out["matched_pairs"]["plain"]["images"] == 17
    assert out["matched_pairs"]["pool"]["images"] == 17

    # Bounds enumerate exactly 3 feasible assignments for 1 missing pool image
    b = out["bounds_missing_images"]["end_to_end_and_conditions"]
    assert len(b["cases"]) == 3
    assert {c["lost"] for c in b["cases"]} == {0, 1}
    assert {c["sum_more"] for c in b["cases"]} == {11, 12}
    assert b["end_to_end_invariant"] is True
    assert b["end_to_end_verdicts"] == ["works"]

    # Fallback mode reuses p5.plain3 as p5.pool3 in phrase_fresh.score (no missing sample!)
    first_fb, second_fb, key_fb, choices_fb, label_fb = _fixture(fallback={"p5.pool3"})
    out_fb = sens.audit_and_score(first_fb, second_fb, key_fb, choices_fb, label_fb, PLAN)
    assert out_fb["original_score_meta"]["incomplete_sample"] is False
    assert out_fb["original_score_meta"]["fallbacks_used"] == ["p5.pool3"]
    assert out_fb["original_score"]["arms"]["pool"]["images"] == 18
    assert out_fb["original_score"]["parts"]["end to end"]["images with all conditions kept, lost"] == 0


def test_exact_two_thirds_vs_0667_threshold():
    # Make exactly 12 of 18 recognizable = 2/3
    first, second, key, choices, label = _fixture(
        recognizable_fn=lambda p, arm, i, k: (
            arm == pf.POOL and k == PLAN["prompts"][p]["semantic seeds"][i - 1] % 8 and p < 4
        )
    )
    out = sens.audit_and_score(first, second, key, choices, label, PLAN)
    assert out["original_score"]["parts"]["rendering"]["valid choices of a kind that no plain image shows"] == 18
    assert out["original_score"]["parts"]["rendering"]["of them recognizable"] == 12
    # phrase_fresh.score uses 0.667, so 12/18 == 0.666666... returns "unclear"!
    assert out["original_score"]["parts"]["rendering"]["verdict"] == "unclear"
    assert out["bounds_missing_images"]["rendering"]["observed"]["verdict_plan_0667"] == "unclear"
    assert out["bounds_missing_images"]["rendering"]["observed"]["verdict_exact_two_thirds"] == "passed"
    assert sens._rendering_verdict(12, 18, Fraction(2, 3)) == "passed"
    assert sens._rendering_verdict(12, 18, 0.667) == "unclear"


def test_rendering_bounds_depend_on_missing_choice():
    # Case A: missing p5.pool3 has an invalid choice ("G") -> cannot enter rendering denominator
    first, second, key, choices, label = _fixture(
        drop={"p5.pool3"},
        valid_map={(5, PLAN["prompts"][5]["semantic seeds"][2] % 8): ("G", "", "", 0)},
    )
    out = sens.audit_and_score(first, second, key, choices, label, PLAN)
    assert out["bounds_missing_images"]["rendering"]["eligible_missing"] == []
    assert out["bounds_missing_images"]["rendering"]["invariant_exact_two_thirds"] is True

    # Case B: missing p5.pool3 has a valid choice absent from plain images -> 2 cases (0 or +1 recognized)
    first2, second2, key2, choices2, label2 = _fixture(drop={"p5.pool3"})
    out2 = sens.audit_and_score(first2, second2, key2, choices2, label2, PLAN)
    assert len(out2["bounds_missing_images"]["rendering"]["eligible_missing"]) == 1
    assert [(c["recognized"], c["total"]) for c in out2["bounds_missing_images"]["rendering"]["cases"]] == [
        (17, 18),
        (18, 18),
    ]


def test_repeated_identities_unfinished_and_normalization():
    # Two unfinished pool entries + uppercase/whitespace pass-1 kind + empty kind
    first, second, key, choices, label = _fixture(
        unfinished={(0, 0), (0, 1)},
        raw_kind_override={"p0.plain1": " Base Kind ", "p0.plain2": ""},
    )
    out = sens.audit_and_score(first, second, key, choices, label, PLAN)
    # Audit detects raw vs normalized mismatch and empty string kind
    assert len(out["diagnostics"]["raw_vs_norm_kinds"]) == 1
    assert len(out["diagnostics"]["empty_kinds"]) == 1
    # Original phrase_images.score counts "" as a distinct valid kind (since only None is excluded)!
    assert out["original_score"]["prompts"][0]["plain"]["distinct valid kinds"] == 3
    # Sensitivity normalizes "" -> None and " Base Kind " -> "base kind"
    assert out["matched_pairs"]["by_prompt"]["0"]["plain_all_kept_kinds"] == 1
    # phrase_fresh.positions marks the second <unfinished> entry as "same answer as before"
    pos = out["original_score"]["candidates"]["candidates"]
    p0_k1 = next(r for r in pos if r["prompt"] == "0" and r["position"] == 1)
    assert p0_k1["answer"] == last.UNFINISHED
    assert p0_k1["same answer as before"] is True
    assert p0_k1["letter"] == "U"
    # Verify inventory singularization quirk visible in last.words
    assert last.words("The lens") == "len"
    assert last.words("A glass") == "glass"
    assert last.words("species") == "specie"


def test_synonym_collapse_in_selection_and_image_scoring():
    # Two pool entries with different text strings map to the same visual_kind "shared kind"
    valid_map = {
        (0, 1): ("V", "synonym a", "shared kind", 0),
        (0, 2): ("V", "synonym b", "shared kind", 0),
    }
    first, second, key, choices, label = _fixture(valid_map=valid_map)
    out = sens.audit_and_score(first, second, key, choices, label, PLAN)
    # Prompt 0 has 3 draws (positions 1,2,3); 1 and 2 collapse to 1 visual kind => 17 instead of 18
    assert out["selection_all_18"]["valid_choices"] == [18, 18]
    assert out["selection_all_18"]["different_valid_kinds_chosen"] == 17
    assert out["original_score"]["candidates"]["different valid kinds in the pool"]["0"] == 7
