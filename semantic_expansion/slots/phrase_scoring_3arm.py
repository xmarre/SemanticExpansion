"""Three-arm scoring for marked-phrase mechanism isolation (plain, neutral, pool).

Preserves historical v1.0 (``phrase_fresh.score``) and v2.0 (``phrase_scoring.score_v2``) untouched.
Required contrasts:
1. ``pool`` vs ``neutral`` (selection + semantic perturbation beyond neutral insertion).
2. ``neutral`` vs ``plain`` (non-specific conditioning/insertion perturbation effect).
3. ``pool`` vs ``plain`` (replication of end-to-end gain).

All primary endpoints use distinct valid visual kinds with all four protected conditions kept,
evaluated on complete matched triplets across all three arms. Incomplete triplets stay visible
and are bounded explicitly rather than silently skipped.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from fractions import Fraction
from itertools import product

from semantic_expansion.slots import first_choice as last
from semantic_expansion.slots import phrase_scoring as ps

ARMS = PLAIN, NEUTRAL, POOL = ("plain", "neutral", "pool")
SCORING_VERSION = "3.0"


def key_of(p: int, arm: str, draw: int) -> str:
    return f"p{p}.{arm}{draw}"


def contrast_verdict(more: Sequence[int], lost: int, rule: Mapping) -> str:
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


def _arm_summary(rows: Sequence[tuple[int, dict]], cond_keys: Sequence[str]) -> dict:
    by_p_all4: dict[int, set[str]] = {}
    by_p_any: dict[int, set[str]] = {}
    for p, x in rows:
        vk = x["valid_kind"]
        if vk is not None:
            by_p_any.setdefault(p, set()).add(vk)
            if x["all_kept"]:
                by_p_all4.setdefault(p, set()).add(vk)
    return {
        "images": len(rows),
        "distinct_valid_kinds_all4": sum(len(s) for s in by_p_all4.values()),
        "distinct_valid_kinds_any": sum(len(s) for s in by_p_any.values()),
        "images_all4_kept": sum(x["all_kept"] for _, x in rows),
        "images_losing_condition": sum(not x["all_kept"] for _, x in rows),
        "each_condition_kept": {c: sum(x["conditions"][c] == "yes" for _, x in rows) for c in cond_keys},
        "conditions_kept_total": [sum(x["kept_count"] for _, x in rows), len(rows) * len(cond_keys)],
        "subject_lost_no": sum(x["in_category"] == "no" for _, x in rows),
        "subject_partly": sum(x["in_category"] == "partly" for _, x in rows),
        "hybrid": sum(x["hybrid"] for _, x in rows),
        "invented": sum(x["invented"] for _, x in rows),
        "morphology_correct": sum(x["morphology"] == "correct" for _, x in rows),
        "quality_good": sum(x["quality"] == "good" for _, x in rows),
        "writing_count": sum(bool(x["writing"]) for _, x in rows),
        "by_prompt_all4": {str(p): len(by_p_all4.get(p, ())) for p in sorted({p for p, _ in rows})},
        "by_prompt_any": {str(p): len(by_p_any.get(p, ())) for p in sorted({p for p, _ in rows})},
    }


def _summarize_img(row: Mapping, cond_keys: Sequence[str]) -> dict:
    kept = {c: row["conditions"][c] == "yes" for c in cond_keys}
    return {
        "valid_kind": ps.valid_visual_kind(row),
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


def _paired_contrast(
    arm_a: str,
    arm_b: str,
    items_a: Sequence[tuple[int, dict]],
    items_b: Sequence[tuple[int, dict]],
    n_prompts: int,
    rule: Mapping,
) -> dict:
    """Contrast ``arm_a - arm_b`` on aligned complete pairs."""
    if len(items_a) != len(items_b):
        raise ValueError(f"unmatched pair counts: {len(items_a)} vs {len(items_b)}")
    k_all4_a = {p: set() for p in range(n_prompts)}
    k_all4_b = {p: set() for p in range(n_prompts)}
    k_any_a = {p: set() for p in range(n_prompts)}
    k_any_b = {p: set() for p in range(n_prompts)}
    all4_a = all4_b = 0
    place_tr: Counter[tuple[bool, bool]] = Counter()
    all4_tr: Counter[tuple[bool, bool]] = Counter()
    cond_tr: dict[str, Counter[tuple[bool, bool]]] = {}
    for (pa, xa), (pb, xb) in zip(items_a, items_b):
        assert pa == pb
        if xa["valid_kind"]:
            k_any_a[pa].add(xa["valid_kind"])
            if xa["all_kept"]:
                k_all4_a[pa].add(xa["valid_kind"])
        if xb["valid_kind"]:
            k_any_b[pb].add(xb["valid_kind"])
            if xb["all_kept"]:
                k_all4_b[pb].add(xb["valid_kind"])
        all4_a += int(xa["all_kept"])
        all4_b += int(xb["all_kept"])
        place_tr[(xb["conditions"]["place"] == "yes", xa["conditions"]["place"] == "yes")] += 1
        all4_tr[(xb["all_kept"], xa["all_kept"])] += 1
        for c in xa["conditions"]:
            cond_tr.setdefault(c, Counter())[(xb["conditions"][c] == "yes", xa["conditions"][c] == "yes")] += 1

    diff_all4 = [len(k_all4_a[p]) - len(k_all4_b[p]) for p in range(n_prompts)]
    diff_any = [len(k_any_a[p]) - len(k_any_b[p]) for p in range(n_prompts)]
    lost = all4_b - all4_a  # positive => arm_a lost more images with all 4 conditions than arm_b
    p_gain, p_loss = place_tr[(False, True)], place_tr[(True, False)]
    return {
        "contrast": f"{arm_a}_minus_{arm_b}",
        "pair_count": len(items_a),
        "diff_all4_per_prompt": diff_all4,
        "sum_diff_all4": sum(diff_all4),
        "prompts_up_same_down_all4": [
            sum(x > 0 for x in diff_all4),
            sum(x == 0 for x in diff_all4),
            sum(x < 0 for x in diff_all4),
        ],
        "diff_any_per_prompt": diff_any,
        "sum_diff_any": sum(diff_any),
        "prompts_up_same_down_any": [
            sum(x > 0 for x in diff_any),
            sum(x == 0 for x in diff_any),
            sum(x < 0 for x in diff_any),
        ],
        "conditions_lost": lost,
        "conditions_verdict": "failed" if lost >= rule["kept_loss"] else "passed",
        "verdict_all4": contrast_verdict(diff_all4, lost, rule),
        "place_transitions_b_to_a": {
            "no_to_yes": p_gain,
            "yes_to_no": p_loss,
            "both_yes": place_tr[(True, True)],
            "both_no": place_tr[(False, False)],
            "mcnemar_one_sided_p": ps.exact_mcnemar_one_sided(p_gain, p_loss),
        },
        "all4_transitions_b_to_a": {
            "no_to_yes": all4_tr[(False, True)],
            "yes_to_no": all4_tr[(True, False)],
            "both_yes": all4_tr[(True, True)],
            "both_no": all4_tr[(False, False)],
        },
        "per_condition_b_to_a": {
            c: {"gain": cnt[(False, True)], "loss": cnt[(True, False)]} for c, cnt in cond_tr.items()
        },
    }


def score_3arm(
    first: Sequence[Mapping],
    second: Sequence[Mapping],
    key: Mapping,
    choices: Mapping,
    label: Mapping,
    plan: Mapping,
    *,
    normalize_fn: Callable[[str], str] = last.words,
) -> dict:
    """Score a complete or partial 3-arm run (plain, neutral, pool) with bounds and decomposition."""
    rule = plan["rule"]
    n_prompts = len(plan["prompts"])
    n_draws = plan["draws"]
    cond_keys = list(plan["prompts"][0]["conditions"])
    at = {w["prompt_id"]: n for n, w in key["images"].items()}
    alone = {r["image_id"]: r for r in first}
    named = {(r["image_id"], normalize_fn(r["name"])): r for r in second}

    slot_img: dict[tuple[int, str, int], str] = {}
    fallbacks: list[str] = []
    missing_non_fallback: list[dict] = []
    for p in range(n_prompts):
        for i in range(1, n_draws + 1):
            for arm in ARMS:
                pid = key_of(p, arm, i)
                n = at.get(pid)
                draw = choices["prompts"][str(p)]["draws"][i - 1]
                if n is None and arm == POOL and draw["falls back to the plain prompt"]:
                    pl_id = at.get(key_of(p, PLAIN, i))
                    if pl_id is not None:
                        n = pl_id
                        fallbacks.append(pid)
                if n is None:
                    missing_non_fallback.append({"prompt_id": pid, "prompt": p, "arm": arm, "draw": i})
                else:
                    slot_img[(p, arm, i)] = n

    for slot, img_id in slot_img.items():
        if img_id not in alone:
            raise ValueError(f"missing pass-1 label for {slot} ({img_id})")

    # Complete matched triplets
    triplets = [
        (p, i)
        for p in range(n_prompts)
        for i in range(1, n_draws + 1)
        if all((p, arm, i) in slot_img for arm in ARMS)
    ]
    arm_items = {
        arm: [(p, _summarize_img(alone[slot_img[(p, arm, i)]], cond_keys)) for p, i in triplets]
        for arm in ARMS
    }

    # All scheduled pool choices (independent of rendering)
    sel_rows = []
    for p in range(n_prompts):
        for i in range(1, n_draws + 1):
            draw = choices["prompts"][str(p)]["draws"][i - 1]
            ans = draw["answer"]
            unfinished = ans == last.UNFINISHED
            norm_ans = "" if unfinished else normalize_fn(ans)
            info = ("U", "", "", False) if unfinished else label[str(p)].get(norm_ans, ("U", "", "", False))
            sel_rows.append(
                {
                    "prompt_id": key_of(p, POOL, i),
                    "prompt": p,
                    "draw": i,
                    "semantic_seed": draw["semantic seed"],
                    "position": draw["position"],
                    "answer": ans,
                    "normalized": norm_ans,
                    "unfinished": unfinished,
                    "falls_back": bool(draw["falls back to the plain prompt"]),
                    "image_present": (p, POOL, i) in slot_img,
                    "letter": info[0],
                    "identity": info[1],
                    "visual_kind": ps.norm_kind(info[2]) if info[0] == "V" else None,
                    "rare": bool(info[3]) if len(info) > 3 else False,
                    "lp_summary": ps.token_lp_summary(draw),
                }
            )
    sel_valid = sum(r["letter"] == "V" for r in sel_rows)
    sel_diff = sum(
        len({r["visual_kind"] for r in sel_rows if r["prompt"] == p and r["letter"] == "V" and r["visual_kind"]})
        for p in range(n_prompts)
    )
    sel_verdict = "passed" if sel_valid >= rule["valid"] and sel_diff >= rule["different"] else "failed"

    # Observed plain kinds (all present plain images)
    plain_any_kinds = {
        p: {
            ps.valid_visual_kind(alone[slot_img[(p, PLAIN, i)]])
            for i in range(1, n_draws + 1)
            if (p, PLAIN, i) in slot_img
        }
        - {None}
        for p in range(n_prompts)
    }

    # Rendering over observed novel valid choices
    novel_obs = []
    missing_pass2 = []
    for r in sel_rows:
        if r["letter"] != "V" or not r["image_present"]:
            continue
        if r["visual_kind"] in plain_any_kinds[r["prompt"]]:
            continue
        img_id = slot_img[(r["prompt"], POOL, r["draw"])]
        p2_row = named.get((img_id, r["normalized"]))
        if p2_row is None:
            missing_pass2.append({"prompt_id": r["prompt_id"], "image_id": img_id, "answer": r["answer"]})
            rec = None
        else:
            rec = p2_row["recognizable"]
        novel_obs.append({"prompt_id": r["prompt_id"], "answer": r["answer"], "recognizable": rec})
    n_other = len(novel_obs)
    n_rec = sum(x["recognizable"] == "yes" for x in novel_obs)
    ren_verdict = ps.rendering_verdict(n_rec, n_other)

    # Required 3 contrasts on matched triplets
    contrasts = {
        "pool_vs_neutral": _paired_contrast(POOL, NEUTRAL, arm_items[POOL], arm_items[NEUTRAL], n_prompts, rule),
        "neutral_vs_plain": _paired_contrast(NEUTRAL, PLAIN, arm_items[NEUTRAL], arm_items[PLAIN], n_prompts, rule),
        "pool_vs_plain": _paired_contrast(POOL, PLAIN, arm_items[POOL], arm_items[PLAIN], n_prompts, rule),
    }

    # Decomposition of pool primary endpoint (exploratory, on matched triplets)
    seen_pool_primary = {p: set() for p in range(n_prompts)}
    sel_by_pid = {r["prompt_id"]: r for r in sel_rows}
    decomp_rows = []
    decomp_counts: Counter[str] = Counter()
    for idx, (p, i) in enumerate(triplets):
        x_pl = arm_items[PLAIN][idx][1]
        x_nu = arm_items[NEUTRAL][idx][1]
        x_po = arm_items[POOL][idx][1]
        sr = sel_by_pid[key_of(p, POOL, i)]
        p2_row = named.get((slot_img[(p, POOL, i)], sr["normalized"])) if not sr["unfinished"] else None
        rec = p2_row["recognizable"] if p2_row else None
        lt = sr["letter"]
        if lt == "V" and rec == "yes":
            bucket = "V+transmitted"
        elif lt == "V" and rec == "partly":
            bucket = "V+partial_tx"
        elif lt == "V" and rec == "no":
            bucket = "V+divergent_tx"
        elif lt != "V" and x_po["valid_kind"] is not None:
            bucket = f"nonV({lt})+valid_img_recovery"
        elif lt != "V" and rec == "yes":
            bucket = f"nonV({lt})+tx_invalid"
        else:
            bucket = f"nonV({lt})+other"
        vk_po = x_po["valid_kind"]
        is_primary = bool(vk_po is not None and x_po["all_kept"] and vk_po not in seen_pool_primary[p])
        if is_primary:
            seen_pool_primary[p].add(vk_po)
            decomp_counts[bucket] += 1
        decomp_rows.append(
            {
                "prompt_id": sr["prompt_id"],
                "answer": sr["answer"],
                "letter": lt,
                "recognizable": rec,
                "plain_vk": x_pl["valid_kind"],
                "neutral_vk": x_nu["valid_kind"],
                "pool_vk": vk_po,
                "place_plain_neutral_pool": [
                    x_pl["conditions"]["place"],
                    x_nu["conditions"]["place"],
                    x_po["conditions"]["place"],
                ],
                "all_kept_plain_neutral_pool": [x_pl["all_kept"], x_nu["all_kept"], x_po["all_kept"]],
                "counts_in_primary": is_primary,
                "category": bucket,
            }
        )

    # Mechanism summary classification from the three contrasts
    pvn = contrasts["pool_vs_neutral"]
    nvp = contrasts["neutral_vs_plain"]
    pvp = contrasts["pool_vs_plain"]
    if pvn["verdict_all4"] == "works":
        mechanism = "semantic_selection_adds_beyond_neutral"
    elif pvp["verdict_all4"] == "works" and nvp["verdict_all4"] == "works":
        mechanism = "neutral_accounts_for_joint_gain"
    elif pvp["verdict_all4"] == "works" and nvp["verdict_all4"] != "works":
        mechanism = "mixed_or_inconclusive_between_pool_and_neutral"
    else:
        mechanism = "no_clear_joint_gain"

    # Bounds if any missing non-fallback images exist (only exact for <= 3 missing items; else report matched-only)
    bounds = None
    if missing_non_fallback and len(missing_non_fallback) <= 3:
        m_items = missing_non_fallback
        per_case_verdicts: dict[str, set[str]] = {c: set() for c in contrasts}
        # Evaluate feasible additions (dk in {0,1} coupled to kt=True when dk=1)
        by_arm_base = {
            arm: {
                "kept": sum(
                    all(alone[slot_img[(p, arm, i)]]["conditions"][c] == "yes" for c in cond_keys)
                    for p in range(n_prompts)
                    for i in range(1, n_draws + 1)
                    if (p, arm, i) in slot_img
                ),
                "by_p": [
                    len(
                        {
                            ps.valid_visual_kind(alone[slot_img[(p, arm, i)]])
                            for i in range(1, n_draws + 1)
                            if (p, arm, i) in slot_img
                            and all(alone[slot_img[(p, arm, i)]]["conditions"][c] == "yes" for c in cond_keys)
                        }
                        - {None}
                    )
                    for p in range(n_prompts)
                ],
            }
            for arm in ARMS
        }
        for combo in product([(0, False), (0, True), (1, True)], repeat=len(m_items)):
            sim = {a: {"kept": by_arm_base[a]["kept"], "by_p": list(by_arm_base[a]["by_p"])} for a in ARMS}
            for m, (dk, kt) in zip(m_items, combo):
                sim[m["arm"]]["by_p"][m["prompt"]] += dk
                sim[m["arm"]]["kept"] += int(kt)
            for cname, aa, ab in (
                ("pool_vs_neutral", POOL, NEUTRAL),
                ("neutral_vs_plain", NEUTRAL, PLAIN),
                ("pool_vs_plain", POOL, PLAIN),
            ):
                more = [x - y for x, y in zip(sim[aa]["by_p"], sim[ab]["by_p"])]
                lost = sim[ab]["kept"] - sim[aa]["kept"]
                per_case_verdicts[cname].add(contrast_verdict(more, lost, rule))
        bounds = {c: sorted(vs) for c, vs in per_case_verdicts.items()}

    return {
        "scoring_version": SCORING_VERSION,
        "completeness": {
            "complete": not missing_non_fallback,
            "triplet_count": len(triplets),
            "expected_triplets": n_prompts * n_draws,
            "missing_non_fallback": missing_non_fallback,
            "fallbacks": fallbacks,
            "missing_pass2": missing_pass2,
        },
        "arms": {arm: _arm_summary(arm_items[arm], cond_keys) for arm in ARMS},
        "contrasts": contrasts,
        "selection_all_scheduled": {
            "valid_choices": [sel_valid, len(sel_rows)],
            "different_valid_kinds_chosen": sel_diff,
            "verdict": sel_verdict,
            "draws": sel_rows,
        },
        "rendering_observed": {
            "recognized": n_rec,
            "total": n_other,
            "verdict_exact_two_thirds": ren_verdict,
            "items": novel_obs,
        },
        "decomposition_exploratory": {
            "primary_counts_by_category": dict(decomp_counts),
            "rows": decomp_rows,
        },
        "mechanism_classification": mechanism,
        "bounds_if_incomplete": bounds,
        "candidates": ps.positions_v2(choices, label, plan, normalize_fn=normalize_fn),
    }
