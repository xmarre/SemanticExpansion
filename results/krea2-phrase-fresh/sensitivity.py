"""Independent scoring audit, matched-pair analysis, and missing-image bounds for krea2-phrase-fresh.

Preserves the original ``phrase_fresh.score`` output verbatim alongside:
- all-18 scheduled choice selection scoring,
- matched-pair comparison over complete (prompt, draw) pairs,
- exact feasible bounds for missing non-fallback pool images,
- exact 2/3 vs plan 0.667 threshold check and label-normalization diagnostics.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping, Sequence
from fractions import Fraction
from pathlib import Path

from semantic_expansion import contract
from semantic_expansion.slots import first_choice as last
from semantic_expansion.slots import phrase_fresh as pf
from semantic_expansion.slots.phrase_images import EXPANDED, PLAIN, key_of


def _norm_kind(value: object) -> str | None:
    if value is None:
        return None
    text = str(value).strip().lower()
    return text or None


def _rendering_verdict(recognized: int, total: int, threshold: float | Fraction) -> str:
    if total == 0:
        return "not testable"
    ratio = Fraction(recognized, total)
    cutoff = threshold if isinstance(threshold, Fraction) else Fraction(str(threshold))
    if ratio >= cutoff:
        return "passed"
    if ratio < Fraction(1, 2):
        return "failed"
    return "unclear"


def _e2e_verdict(more: Sequence[int], lost: int, rule: Mapping) -> str:
    works = (
        sum(more) >= rule["more"]
        and sum(x > 0 for x in more) >= rule["prompts"]
        and sum(x < 0 for x in more) <= rule["fewer_prompts"]
        and lost < rule["kept_loss"]
    )
    if works:
        return "works"
    if sum(more) > 0:
        return "partly"
    return "no gain"


def _summarize_image(row: Mapping, conditions: Mapping) -> dict:
    kept = {c: row["conditions"][c] == "yes" for c in conditions}
    valid_kind = (
        row["kind"]
        if row["in_category"] == "yes"
        and row["valid"]
        and row["level"] in ("confirmed", "probable")
        and not row["invented"]
        and not row["hybrid"]
        else None
    )
    return {
        "valid_kind": valid_kind,
        "valid_kind_norm": _norm_kind(valid_kind),
        "all_kept": all(kept.values()),
        "kept_count": sum(kept.values()),
        "conditions": dict(row["conditions"]),
        "in_category": row["in_category"],
        "hybrid": bool(row["hybrid"]),
        "invented": bool(row["invented"]),
        "morphology": row["morphology"],
        "quality": row["quality"],
        "writing": row["writing"],
    }


def _arm_agg(items: Sequence[tuple[int, dict]], conditions: Mapping) -> dict:
    by_p: dict[int, list[dict]] = {}
    for p, x in items:
        by_p.setdefault(p, []).append(x)
    distinct_all_kept = sum(
        len({x["valid_kind_norm"] for x in xs if x["valid_kind_norm"] is not None and x["all_kept"]})
        for xs in by_p.values()
    )
    distinct_any = sum(
        len({x["valid_kind_norm"] for x in xs if x["valid_kind_norm"] is not None})
        for xs in by_p.values()
    )
    return {
        "images": len(items),
        "distinct_valid_kinds_all_conditions_kept": distinct_all_kept,
        "distinct_valid_kinds_conditions_ignored": distinct_any,
        "images_with_all_conditions_kept": sum(x["all_kept"] for _, x in items),
        "images_losing_a_condition": sum(not x["all_kept"] for _, x in items),
        "each_condition_kept": {c: sum(x["conditions"][c] == "yes" for _, x in items) for c in conditions},
        "conditions_kept_total": [sum(x["kept_count"] for _, x in items), len(items) * len(conditions)],
        "quality_good": sum(x["quality"] == "good" for _, x in items),
        "morphology_correct": sum(x["morphology"] == "correct" for _, x in items),
        "hybrid": sum(x["hybrid"] for _, x in items),
        "invented": sum(x["invented"] for _, x in items),
        "writing_count": sum(bool(x["writing"]) for _, x in items),
        "subject_lost_no": sum(x["in_category"] == "no" for _, x in items),
        "subject_partly": sum(x["in_category"] == "partly" for _, x in items),
    }


def audit_and_score(
    first: Sequence[Mapping],
    second: Sequence[Mapping],
    key: Mapping,
    choices: Mapping,
    label: Mapping,
    plan: Mapping,
) -> dict:
    """Compute original score plus complete-sample audit, matched pairs, all-18 selection, and bounds."""
    original = pf.score(first, second, key, choices, label, plan)
    rule = plan["rule"]
    at = {w["prompt_id"]: n for n, w in key["images"].items()}
    alone = {r["image_id"]: r for r in first}
    named = {(r["image_id"], last.words(r["name"])): r for r in second}
    cond_keys = plan["prompts"][0]["conditions"]

    # Normalization diagnostics on pass 1 and pool
    raw_vs_norm = []
    empty_kinds = []
    for r in first:
        k = r.get("kind")
        if k == "":
            empty_kinds.append(r["image_id"])
        elif k is not None and k != k.strip().lower():
            raw_vs_norm.append({"image_id": r["image_id"], "raw": k, "normalized": k.strip().lower()})
    unfinished_pool = {
        p: [i for i, e in enumerate(v["pool"]) if e["answer"] == last.UNFINISHED]
        for p, v in choices["prompts"].items()
    }

    # Resolve scheduled slots
    missing_non_fallback: list[dict] = []
    fallbacks: list[str] = []
    slot_img: dict[tuple[int, str, int], str] = {}
    for p, arm, i in pf.jobs_of(plan):
        pid = key_of(p, arm, i)
        n = at.get(pid)
        draw = choices["prompts"][str(p)]["draws"][i - 1]
        if n is None and arm == pf.POOL and draw["falls back to the plain prompt"]:
            plain_id = at.get(key_of(p, PLAIN, i))
            if plain_id is not None:
                n = plain_id
                fallbacks.append(pid)
        if n is None:
            missing_non_fallback.append({"prompt_id": pid, "prompt": p, "arm": arm, "draw": i})
        else:
            slot_img[(p, arm, i)] = n

    # All 18 scheduled choices evaluated independently of image availability
    sel_rows = []
    for p in range(len(plan["prompts"])):
        for i in range(1, plan["draws"] + 1):
            draw = choices["prompts"][str(p)]["draws"][i - 1]
            info = label[str(p)].get(last.words(draw["answer"]), ("U", "", "", False))
            sel_rows.append(
                {
                    "prompt_id": key_of(p, pf.POOL, i),
                    "prompt": p,
                    "draw": i,
                    "semantic_seed": draw["semantic seed"],
                    "position": draw["position"],
                    "answer": draw["answer"],
                    "normalized": last.words(draw["answer"]),
                    "falls_back": bool(draw["falls back to the plain prompt"]),
                    "image_present": (p, pf.POOL, i) in slot_img,
                    "letter": info[0],
                    "identity": info[1],
                    "visual_kind": info[2],
                    "rare": bool(info[3]) if len(info) > 3 else False,
                }
            )
    sel_valid = sum(r["letter"] == "V" for r in sel_rows)
    sel_diff = sum(
        len({r["visual_kind"] for r in sel_rows if r["prompt"] == p and r["letter"] == "V"})
        for p in range(len(plan["prompts"]))
    )
    sel_verdict = "passed" if sel_valid >= rule["valid"] and sel_diff >= rule["different"] else "failed"

    # Matched-pair analysis over complete (p, i) pairs
    complete_pairs = [
        (p, i)
        for p in range(len(plan["prompts"]))
        for i in range(1, plan["draws"] + 1)
        if (p, PLAIN, i) in slot_img and (p, pf.POOL, i) in slot_img
    ]
    plain_matched = [(p, _summarize_image(alone[slot_img[(p, PLAIN, i)]], cond_keys)) for p, i in complete_pairs]
    pool_matched = [(p, _summarize_image(alone[slot_img[(p, pf.POOL, i)]], cond_keys)) for p, i in complete_pairs]
    plain_agg = _arm_agg(plain_matched, cond_keys)
    pool_agg = _arm_agg(pool_matched, cond_keys)
    by_prompt_matched = {}
    more_matched = []
    for p in range(len(plan["prompts"])):
        pm = [x for pp, x in plain_matched if pp == p]
        om = [x for pp, x in pool_matched if pp == p]
        pk = len({x["valid_kind_norm"] for x in pm if x["valid_kind_norm"] is not None and x["all_kept"]})
        ok = len({x["valid_kind_norm"] for x in om if x["valid_kind_norm"] is not None and x["all_kept"]})
        by_prompt_matched[str(p)] = {
            "pairs": len(pm),
            "plain_all_kept_kinds": pk,
            "pool_all_kept_kinds": ok,
            "diff": ok - pk,
        }
        more_matched.append(ok - pk)
    lost_matched = plain_agg["images_with_all_conditions_kept"] - pool_agg["images_with_all_conditions_kept"]

    # Check exact 2/3 vs 0.667 threshold on observed rendering
    ren_obs = original["parts"]["rendering"]
    n_rec = ren_obs["of them recognizable"]
    n_other = ren_obs["valid choices of a kind that no plain image shows"]

    # Exact feasible bounds over missing non-fallback pool images
    # Plain observed kinds per prompt (all plain images present if missing is pool only)
    plain_all_kinds = {
        p: {
            _norm_kind(_summarize_image(alone[slot_img[(p, PLAIN, i)]], cond_keys)["valid_kind"])
            for i in range(1, plan["draws"] + 1)
            if (p, PLAIN, i) in slot_img
        }
        for p in range(len(plan["prompts"]))
    }
    missing_pool = [m for m in missing_non_fallback if m["arm"] == pf.POOL]
    missing_plain = [m for m in missing_non_fallback if m["arm"] == PLAIN]

    e2e_bounds = None
    ren_bounds = None
    if not missing_plain:
        base_plain_kept = sum(
            _summarize_image(alone[slot_img[(p, PLAIN, i)]], cond_keys)["all_kept"]
            for p in range(len(plan["prompts"]))
            for i in range(1, plan["draws"] + 1)
        )
        base_pool_kept = sum(
            _summarize_image(alone[slot_img[(p, pf.POOL, i)]], cond_keys)["all_kept"]
            for p in range(len(plan["prompts"]))
            for i in range(1, plan["draws"] + 1)
            if (p, pf.POOL, i) in slot_img
        )
        base_more = [
            original["prompts"][p][pf.POOL][pf.MAIN] - original["prompts"][p][PLAIN][pf.MAIN]
            for p in range(len(plan["prompts"]))
        ]
        # Enumerate feasible outcomes for each missing pool image:
        # (delta_kind=0, kept=False), (delta_kind=0, kept=True), (delta_kind=1, kept=True)
        # Note: if delta_kind=1, kept MUST be True (cannot add an all-conditions-kept kind without keeping all conditions).
        from itertools import product

        cases = []
        per_missing_choices = [(0, False), (0, True), (1, True)]
        for combo in product(per_missing_choices, repeat=len(missing_pool)):
            more_c = list(base_more)
            kept_c = base_pool_kept
            for m, (dk, kt) in zip(missing_pool, combo):
                more_c[m["prompt"]] += dk
                kept_c += int(kt)
            lost_c = base_plain_kept - kept_c
            cases.append(
                {
                    "assignment": [
                        {"prompt_id": m["prompt_id"], "adds_new_all_kept_kind": dk, "keeps_all_conditions": kt}
                        for m, (dk, kt) in zip(missing_pool, combo)
                    ],
                    "more_per_prompt": more_c,
                    "sum_more": sum(more_c),
                    "prompts_more": sum(x > 0 for x in more_c),
                    "prompts_fewer": sum(x < 0 for x in more_c),
                    "lost": lost_c,
                    "conditions_verdict": "failed" if lost_c >= rule["kept_loss"] else "passed",
                    "end_to_end_verdict": _e2e_verdict(more_c, lost_c, rule),
                }
            )
        e2e_verdicts = sorted({c["end_to_end_verdict"] for c in cases})
        cond_verdicts = sorted({c["conditions_verdict"] for c in cases})
        e2e_bounds = {
            "missing_pool_images": [m["prompt_id"] for m in missing_pool],
            "cases": cases,
            "end_to_end_verdicts": e2e_verdicts,
            "end_to_end_invariant": len(e2e_verdicts) == 1,
            "conditions_verdicts": cond_verdicts,
            "conditions_invariant": len(cond_verdicts) == 1,
        }

        # Rendering bounds: check which missing pool images have a valid choice absent from plain_all_kinds[p]
        eligible_missing = []
        for m in missing_pool:
            draw = choices["prompts"][str(m["prompt"])]["draws"][m["draw"] - 1]
            info = label[str(m["prompt"])].get(last.words(draw["answer"]), ("U", "", "", False))
            if info[0] == "V" and _norm_kind(info[2]) not in plain_all_kinds[m["prompt"]]:
                eligible_missing.append(
                    {"prompt_id": m["prompt_id"], "answer": draw["answer"], "visual_kind": info[2]}
                )
        ren_cases = []
        for k_add in range(len(eligible_missing) + 1):
            tot = n_other + len(eligible_missing)
            rec = n_rec + k_add
            ren_cases.append(
                {
                    "recognized": rec,
                    "total": tot,
                    "fraction": round(rec / tot, 6) if tot else None,
                    "verdict_plan_0667": _rendering_verdict(rec, tot, rule["recognizable"]),
                    "verdict_exact_two_thirds": _rendering_verdict(rec, tot, Fraction(2, 3)),
                }
            )
        v_plan = sorted({c["verdict_plan_0667"] for c in ren_cases})
        v_exact = sorted({c["verdict_exact_two_thirds"] for c in ren_cases})
        ren_bounds = {
            "observed": {
                "recognized": n_rec,
                "total": n_other,
                "fraction": round(n_rec / n_other, 6) if n_other else None,
                "verdict_plan_0667": _rendering_verdict(n_rec, n_other, rule["recognizable"]),
                "verdict_exact_two_thirds": _rendering_verdict(n_rec, n_other, Fraction(2, 3)),
            },
            "eligible_missing": eligible_missing,
            "cases": ren_cases,
            "invariant_plan_0667": len(v_plan) == 1,
            "invariant_exact_two_thirds": len(v_exact) == 1,
        }

    # Verify pass 2 coverage for all valid scheduled draws that have images
    missing_pass2 = []
    for r in sel_rows:
        if r["letter"] == "V" and r["image_present"]:
            img_id = slot_img[(r["prompt"], pf.POOL, r["draw"])]
            if (img_id, r["normalized"]) not in named:
                missing_pass2.append({"prompt_id": r["prompt_id"], "image_id": img_id, "answer": r["answer"]})

    # Rename key compatibility in original output
    original_note = {
        "incomplete_sample": bool(missing_non_fallback),
        "missing_non_fallback": missing_non_fallback,
        "fallbacks_used": fallbacks,
        "caveats": [],
    }
    if missing_non_fallback:
        original_note["caveats"].append(
            "phrase_fresh.score silently skips missing non-fallback images: "
            "conditions-lost uses plain_kept(all plain) minus pool_kept(observed pool), "
            "inflating lost count by +1 for each missing pool image whose paired plain image kept all conditions; "
            "selection denominator drops missing images; prompt with missing image compares unequal image counts."
        )
    if n_other and Fraction(n_rec, n_other) == Fraction(2, 3):
        original_note["caveats"].append(
            f"Exact 2/3 ({n_rec}/{n_other}) fails >= {rule['recognizable']} in phrase_fresh.score "
            "because experiments/phrase-fresh.json stores 0.667 rather than 2/3."
        )

    # Disclose writing & morphology on observed pairs
    return {
        "original_score_meta": original_note,
        "original_score": original,
        "selection_all_18": {
            "valid_choices": [sel_valid, len(sel_rows)],
            "different_valid_kinds_chosen": sel_diff,
            "verdict": sel_verdict,
            "draws": sel_rows,
        },
        "matched_pairs": {
            "pair_count": len(complete_pairs),
            "plain": plain_agg,
            "pool": pool_agg,
            "by_prompt": by_prompt_matched,
            "pool_minus_plain": more_matched,
            "sum_more": sum(more_matched),
            "conditions_lost": lost_matched,
            "end_to_end_verdict_matched_only": _e2e_verdict(more_matched, lost_matched, rule),
            "conditions_verdict_matched_only": "failed" if lost_matched >= rule["kept_loss"] else "passed",
        },
        "bounds_missing_images": {
            "end_to_end_and_conditions": e2e_bounds,
            "rendering": ren_bounds,
        },
        "diagnostics": {
            "raw_vs_norm_kinds": raw_vs_norm,
            "empty_kinds": empty_kinds,
            "unfinished_pool_positions": unfinished_pool,
            "missing_pass2_entries": missing_pass2,
            "plan_recognizable_threshold": rule["recognizable"],
            "exact_two_thirds": round(2 / 3, 12),
        },
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--rater", required=True)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    load = lambda p: json.loads(p.read_text("utf-8"))
    lines = lambda p: [json.loads(x) for x in p.read_text("utf-8").splitlines() if x.strip()]
    plan = load(pf.PLAN)
    contract.check_files()
    label = last.read_labels(
        lines(args.labels / f"answer-labels-{args.rater}.jsonl"),
        lines(args.labels / "blind-answers.jsonl"),
    )
    first = lines(args.labels / f"rater-{args.rater}-pass-1.jsonl")
    second = lines(args.labels / f"rater-{args.rater}-pass-2.jsonl")
    out = audit_and_score(first, second, load(args.labels / "key.json"), load(args.labels / "choices.json"), label, plan)
    text = json.dumps(out, indent=1, ensure_ascii=False) + "\n"
    if args.out:
        args.out.write_text(text, "utf-8")
    else:
        print(text, end="")
    return 0


if __name__ == "__main__":
    sys.exit(main())
