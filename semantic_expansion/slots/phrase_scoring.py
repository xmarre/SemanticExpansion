"""Versioned forward-looking scoring for marked-phrase pool experiments (SCORING_VERSION = "2.0").

Does not alter historical ``phrase_fresh.score`` behavior (v1.0) so past verdicts remain reproducible.
Fixes the defects identified in the krea2-phrase-fresh audit:
- Explicit missing non-fallback tracking (never silently drops missing samples from denominators).
- Matched-pair analysis over complete (prompt, draw) pairs.
- Exact feasible bounds for missing non-fallback pool images.
- Exact rational 2/3 rendering threshold (with optional legacy decimal comparison).
- Normalized ``kind`` strings (``.strip().lower()``, rejecting empty strings).
- ``<unfinished>`` entries never count as duplicate answers in position analysis.
- Exploratory primary-endpoint decomposition (selection+transmission vs recovery vs placement flip).
- Token-level log-probability summary hooks when future runs record per-token scores.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from fractions import Fraction
from itertools import product

from semantic_expansion.slots import first_choice as last
from semantic_expansion.slots import phrase_fresh as pf
from semantic_expansion.slots.phrase_images import PLAIN, key_of

SCORING_VERSION = "2.0"


def norm_kind(value: object) -> str | None:
    if value is None:
        return None
    text = str(value).strip().lower()
    return text or None


def valid_visual_kind(row: Mapping) -> str | None:
    if (
        row.get("in_category") == "yes"
        and row.get("valid")
        and row.get("level") in ("confirmed", "probable")
        and not row.get("invented")
        and not row.get("hybrid")
    ):
        return norm_kind(row.get("kind"))
    return None


def rendering_verdict(
    recognized: int,
    total: int,
    *,
    pass_threshold: Fraction | float = Fraction(2, 3),
    fail_threshold: Fraction | float = Fraction(1, 2),
) -> str:
    if total == 0:
        return "not testable"
    ratio = Fraction(recognized, total)
    hi = pass_threshold if isinstance(pass_threshold, Fraction) else Fraction(str(pass_threshold))
    lo = fail_threshold if isinstance(fail_threshold, Fraction) else Fraction(str(fail_threshold))
    if ratio >= hi:
        return "passed"
    if ratio < lo:
        return "failed"
    return "unclear"


def e2e_verdict(more: Sequence[int], lost: int, rule: Mapping) -> str:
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


def exact_mcnemar_one_sided(n_gain: int, n_loss: int) -> float:
    n = n_gain + n_loss
    if n == 0:
        return 1.0
    k_hi = max(n_gain, n_loss)
    return sum(math.comb(n, j) for j in range(k_hi, n + 1)) / (2 ** n)


def token_lp_summary(entry: Mapping) -> dict[str, float | int | None]:
    """Extract length-safe statistics when ``token_log_probs`` is present, else fall back cleanly."""
    tok_lps = entry.get("token_log_probs")
    ids = entry.get("ids") or []
    sum_lp = entry.get("log chance")
    n_tok = len(tok_lps) if isinstance(tok_lps, Sequence) and tok_lps else (len(ids) or None)
    if isinstance(tok_lps, Sequence) and tok_lps:
        vals = [float(x) for x in tok_lps]
        return {
            "n_tokens": len(vals),
            "sum_lp": sum(vals),
            "mean_lp_per_token": sum(vals) / len(vals),
            "min_token_lp": min(vals),
            "first_token_lp": vals[0],
        }
    return {
        "n_tokens": n_tok,
        "sum_lp": float(sum_lp) if sum_lp is not None else None,
        "mean_lp_per_token": (float(sum_lp) / n_tok) if (sum_lp is not None and n_tok) else None,
        "min_token_lp": None,
        "first_token_lp": None,
    }


def positions_v2(
    choices: Mapping,
    label: Mapping,
    plan: Mapping,
    *,
    normalize_fn: Callable[[str], str] = last.words,
) -> dict:
    """Pool position analysis where ``<unfinished>`` entries are never marked as duplicate answers."""
    rows = []
    for p, v in choices["prompts"].items():
        seen_kinds: set[str] = set()
        seen_finished_answers: set[str] = set()
        for k, e in enumerate(v["pool"]):
            ans = e["answer"]
            unfinished = ans == last.UNFINISHED
            norm_ans = "" if unfinished else normalize_fn(ans)
            if unfinished:
                letter, name, kind = "U", "", ""
                repeated = False
            else:
                letter, name, kind = label[p].get(norm_ans, ("U", "", ""))[:3]
                repeated = norm_ans in seen_finished_answers
                seen_finished_answers.add(norm_ans)
            kind_n = norm_kind(kind) if letter == "V" else None
            same_kind = bool(kind_n is not None and kind_n in seen_kinds)
            new_valid = bool(kind_n is not None and kind_n not in seen_kinds)
            if kind_n is not None:
                seen_kinds.add(kind_n)
            rows.append(
                {
                    "prompt": p,
                    "position": k,
                    "answer": ans,
                    "unfinished": unfinished,
                    "letter": letter,
                    "identity": name,
                    "kind": kind_n or "",
                    "same_answer_as_before": repeated,
                    "same_kind_as_before": same_kind,
                    "new_valid_kind": new_valid,
                    "lp_summary": token_lp_summary(e),
                }
            )
    half = plan["pool"] // 2
    tests = {
        "valid": lambda r: r["letter"] == "V",
        "new_valid_kind": lambda r: r["new_valid_kind"],
        "same_kind_as_before": lambda r: r["same_kind_as_before"],
        "same_answer_as_before": lambda r: r["same_answer_as_before"],
        "unfinished": lambda r: r["unfinished"],
    }
    count = lambda ks, f: sum(f(r) for r in rows if r["position"] in ks)
    by_pos = {name: [count([k], f) for k in range(plan["pool"])] for name, f in tests.items()}
    halves = {name: [count(range(half), f), count(range(half, plan["pool"]), f)] for name, f in tests.items()}
    reading = {
        name: "degrades" if halves[name][0] - halves[name][1] >= plan["rule"]["position"] else "no clear degradation"
        for name in ("valid", "new_valid_kind")
    }
    distinct_pool = {
        p: len({r["kind"] for r in rows if r["prompt"] == p and r["letter"] == "V" and r["kind"]})
        for p in choices["prompts"]
    }
    return {
        "candidates": rows,
        "by_position": by_pos,
        "halves": halves,
        "reading": reading,
        "different_valid_kinds_in_pool": distinct_pool,
    }


def score_v2(
    first: Sequence[Mapping],
    second: Sequence[Mapping],
    key: Mapping,
    choices: Mapping,
    label: Mapping,
    plan: Mapping,
    *,
    normalize_fn: Callable[[str], str] = last.words,
    legacy_pass_threshold: float | None = 0.667,
) -> dict:
    """Compute v2.0 score with explicit completeness, exact 2/3 threshold, bounds, and decomposition."""
    rule = plan["rule"]
    at = {w["prompt_id"]: n for n, w in key["images"].items()}
    alone = {r["image_id"]: r for r in first}
    named = {(r["image_id"], normalize_fn(r["name"])): r for r in second}
    cond_keys = list(plan["prompts"][0]["conditions"])
    n_prompts = len(plan["prompts"])

    # Resolve every scheduled slot explicitly
    slot_img: dict[tuple[int, str, int], str] = {}
    fallbacks: list[str] = []
    missing_non_fallback: list[dict] = []
    for p, arm, i in pf.jobs_of(plan):
        pid = key_of(p, arm, i)
        n = at.get(pid)
        draw = choices["prompts"][str(p)]["draws"][i - 1]
        if n is None and arm == pf.POOL and draw["falls back to the plain prompt"]:
            pl_id = at.get(key_of(p, PLAIN, i))
            if pl_id is not None:
                n = pl_id
                fallbacks.append(pid)
        if n is None:
            missing_non_fallback.append({"prompt_id": pid, "prompt": p, "arm": arm, "draw": i})
        else:
            slot_img[(p, arm, i)] = n

    # Validate pass 1 coverage for present slots
    for slot, img_id in slot_img.items():
        if img_id not in alone:
            raise ValueError(f"missing pass-1 label for {slot} ({img_id})")

    # All scheduled choices (independent of rendering completeness)
    sel_rows = []
    for p in range(n_prompts):
        for i in range(1, plan["draws"] + 1):
            draw = choices["prompts"][str(p)]["draws"][i - 1]
            ans = draw["answer"]
            unfinished = ans == last.UNFINISHED
            norm_ans = "" if unfinished else normalize_fn(ans)
            info = ("U", "", "", False) if unfinished else label[str(p)].get(norm_ans, ("U", "", "", False))
            sel_rows.append(
                {
                    "prompt_id": key_of(p, pf.POOL, i),
                    "prompt": p,
                    "draw": i,
                    "semantic_seed": draw["semantic seed"],
                    "position": draw["position"],
                    "answer": ans,
                    "normalized": norm_ans,
                    "unfinished": unfinished,
                    "falls_back": bool(draw["falls back to the plain prompt"]),
                    "image_present": (p, pf.POOL, i) in slot_img,
                    "letter": info[0],
                    "identity": info[1],
                    "visual_kind": norm_kind(info[2]) if info[0] == "V" else None,
                    "rare": bool(info[3]) if len(info) > 3 else False,
                    "lp_summary": token_lp_summary(draw),
                }
            )
    sel_valid = sum(r["letter"] == "V" for r in sel_rows)
    sel_diff = sum(
        len({r["visual_kind"] for r in sel_rows if r["prompt"] == p and r["letter"] == "V" and r["visual_kind"]})
        for p in range(n_prompts)
    )
    sel_verdict = "passed" if sel_valid >= rule["valid"] and sel_diff >= rule["different"] else "failed"

    # Observed plain kinds (all present plain images per prompt)
    plain_any_kinds = {
        p: {
            valid_visual_kind(alone[slot_img[(p, PLAIN, i)]])
            for i in range(1, plan["draws"] + 1)
            if (p, PLAIN, i) in slot_img
        }
        - {None}
        for p in range(n_prompts)
    }

    # Rendering over observed valid novel choices (with optional missing-slot bounds)
    novel_obs = []
    missing_pass2 = []
    for r in sel_rows:
        if r["letter"] != "V" or not r["image_present"]:
            continue
        if r["visual_kind"] in plain_any_kinds[r["prompt"]]:
            continue
        img_id = slot_img[(r["prompt"], pf.POOL, r["draw"])]
        p2_row = named.get((img_id, r["normalized"]))
        if p2_row is None:
            missing_pass2.append({"prompt_id": r["prompt_id"], "image_id": img_id, "answer": r["answer"]})
            rec = None
        else:
            rec = p2_row["recognizable"]
        novel_obs.append({"prompt_id": r["prompt_id"], "answer": r["answer"], "recognizable": rec})
    n_other = len(novel_obs)
    n_rec = sum(x["recognizable"] == "yes" for x in novel_obs)
    ren_verdict_exact = rendering_verdict(n_rec, n_other)
    ren_verdict_legacy = (
        rendering_verdict(n_rec, n_other, pass_threshold=legacy_pass_threshold)
        if legacy_pass_threshold is not None
        else None
    )

    # Matched-pair analysis + exploratory primary-endpoint decomposition
    complete_pairs = [
        (p, i)
        for p in range(n_prompts)
        for i in range(1, plan["draws"] + 1)
        if (p, PLAIN, i) in slot_img and (p, pf.POOL, i) in slot_img
    ]
    sel_by_pid = {r["prompt_id"]: r for r in sel_rows}
    plain_kept_kinds = {p: set() for p in range(n_prompts)}
    pool_kept_kinds = {p: set() for p in range(n_prompts)}
    plain_any_m = {p: set() for p in range(n_prompts)}
    pool_any_m = {p: set() for p in range(n_prompts)}
    plain_all_kept = 0
    pool_all_kept = 0
    place_trans: Counter[tuple[bool, bool]] = Counter()
    all4_trans: Counter[tuple[bool, bool]] = Counter()
    decomp_rows = []
    decomp_counts: Counter[str] = Counter()

    for p, i in complete_pairs:
        r_pl = alone[slot_img[(p, PLAIN, i)]]
        r_po = alone[slot_img[(p, pf.POOL, i)]]
        vk_pl = valid_visual_kind(r_pl)
        vk_po = valid_visual_kind(r_po)
        ok_pl = all(r_pl["conditions"][c] == "yes" for c in cond_keys)
        ok_po = all(r_po["conditions"][c] == "yes" for c in cond_keys)
        plain_all_kept += int(ok_pl)
        pool_all_kept += int(ok_po)
        if vk_pl:
            plain_any_m[p].add(vk_pl)
            if ok_pl:
                plain_kept_kinds[p].add(vk_pl)
        if vk_po:
            pool_any_m[p].add(vk_po)
        place_pl = r_pl["conditions"]["place"]
        place_po = r_po["conditions"]["place"]
        place_trans[(place_pl == "yes", place_po == "yes")] += 1
        all4_trans[(ok_pl, ok_po)] += 1

        sr = sel_by_pid[key_of(p, pf.POOL, i)]
        p2_row = named.get((slot_img[(p, pf.POOL, i)], sr["normalized"])) if not sr["unfinished"] else None
        rec = p2_row["recognizable"] if p2_row else None
        lt = sr["letter"]
        if lt == "V" and rec == "yes":
            bucket = "V+transmitted"
        elif lt == "V" and rec == "partly":
            bucket = "V+partial_tx"
        elif lt == "V" and rec == "no":
            bucket = "V+divergent_tx"
        elif lt != "V" and vk_po is not None:
            bucket = f"nonV({lt})+valid_img_recovery"
        elif lt != "V" and rec == "yes":
            bucket = f"nonV({lt})+tx_invalid"
        else:
            bucket = f"nonV({lt})+other"

        is_primary = bool(vk_po is not None and ok_po and vk_po not in pool_kept_kinds[p])
        if is_primary:
            pool_kept_kinds[p].add(vk_po)
            decomp_counts[bucket] += 1
        decomp_rows.append(
            {
                "prompt_id": sr["prompt_id"],
                "answer": sr["answer"],
                "letter": lt,
                "recognizable": rec,
                "pool_valid_kind": vk_po,
                "plain_valid_kind": vk_pl,
                "pool_all_kept": ok_po,
                "plain_all_kept": ok_pl,
                "place_transition": f"{place_pl}->{place_po}",
                "in_plain_any": bool(vk_po is not None and vk_po in plain_any_kinds[p]),
                "counts_in_primary": is_primary,
                "category": bucket,
            }
        )

    more_matched = [len(pool_kept_kinds[p]) - len(plain_kept_kinds[p]) for p in range(n_prompts)]
    lost_matched = plain_all_kept - pool_all_kept
    place_gain = place_trans[(False, True)]
    place_loss = place_trans[(True, False)]

    # Exact feasible bounds for missing non-fallback pool images
    missing_pool = [m for m in missing_non_fallback if m["arm"] == pf.POOL]
    missing_plain = [m for m in missing_non_fallback if m["arm"] == PLAIN]
    bounds = None
    if not missing_plain:
        base_plain_kept = sum(
            all(alone[slot_img[(p, PLAIN, i)]]["conditions"][c] == "yes" for c in cond_keys)
            for p in range(n_prompts)
            for i in range(1, plan["draws"] + 1)
        )
        base_pool_kept = sum(
            all(alone[slot_img[(p, pf.POOL, i)]]["conditions"][c] == "yes" for c in cond_keys)
            for p in range(n_prompts)
            for i in range(1, plan["draws"] + 1)
            if (p, pf.POOL, i) in slot_img
        )
        base_plain_kinds = [
            len(
                {
                    valid_visual_kind(alone[slot_img[(p, PLAIN, i)]])
                    for i in range(1, plan["draws"] + 1)
                    if all(alone[slot_img[(p, PLAIN, i)]]["conditions"][c] == "yes" for c in cond_keys)
                }
                - {None}
            )
            for p in range(n_prompts)
        ]
        base_pool_kinds = [len(pool_kept_kinds[p]) for p in range(n_prompts)]
        base_more = [po - pl for po, pl in zip(base_pool_kinds, base_plain_kinds)]
        cases = []
        for combo in product([(0, False), (0, True), (1, True)], repeat=len(missing_pool)):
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
                    "lost": lost_c,
                    "conditions_verdict": "failed" if lost_c >= rule["kept_loss"] else "passed",
                    "end_to_end_verdict": e2e_verdict(more_c, lost_c, rule),
                }
            )
        eligible_missing = [
            m["prompt_id"]
            for m in missing_pool
            if sel_by_pid[m["prompt_id"]]["letter"] == "V"
            and sel_by_pid[m["prompt_id"]]["visual_kind"] not in plain_any_kinds[m["prompt"]]
        ]
        ren_cases = [
            {
                "recognized": n_rec + k_add,
                "total": n_other + len(eligible_missing),
                "verdict_exact": rendering_verdict(n_rec + k_add, n_other + len(eligible_missing)),
            }
            for k_add in range(len(eligible_missing) + 1)
        ]
        e2e_set = sorted({c["end_to_end_verdict"] for c in cases})
        ren_set = sorted({c["verdict_exact"] for c in ren_cases})
        bounds = {
            "missing_pool_images": [m["prompt_id"] for m in missing_pool],
            "e2e_cases": cases,
            "e2e_verdicts": e2e_set,
            "e2e_invariant": len(e2e_set) == 1,
            "rendering_eligible_missing": eligible_missing,
            "rendering_cases": ren_cases,
            "rendering_invariant": len(ren_set) == 1,
        }

    return {
        "scoring_version": SCORING_VERSION,
        "completeness": {
            "complete": not missing_non_fallback,
            "missing_non_fallback": missing_non_fallback,
            "fallbacks": fallbacks,
            "missing_pass2": missing_pass2,
        },
        "selection_all_scheduled": {
            "valid_choices": [sel_valid, len(sel_rows)],
            "different_valid_kinds_chosen": sel_diff,
            "verdict": sel_verdict,
            "draws": sel_rows,
        },
        "rendering_observed": {
            "recognized": n_rec,
            "total": n_other,
            "verdict_exact_two_thirds": ren_verdict_exact,
            "verdict_legacy_threshold": ren_verdict_legacy,
            "items": novel_obs,
        },
        "matched_pairs": {
            "pair_count": len(complete_pairs),
            "plain_distinct_all4": sum(len(v) for v in plain_kept_kinds.values()),
            "pool_distinct_all4": sum(len(v) for v in pool_kept_kinds.values()),
            "plain_distinct_any": sum(len(v) for v in plain_any_m.values()),
            "pool_distinct_any": sum(len(v) for v in pool_any_m.values()),
            "pool_minus_plain_all4": more_matched,
            "sum_more_all4": sum(more_matched),
            "conditions_lost": lost_matched,
            "place_transitions": {
                "plain_no_to_pool_yes": place_gain,
                "plain_yes_to_pool_no": place_loss,
                "both_yes": place_trans[(True, True)],
                "both_no": place_trans[(False, False)],
                "mcnemar_one_sided_p": exact_mcnemar_one_sided(place_gain, place_loss),
            },
            "all4_transitions": {
                "plain_no_to_pool_yes": all4_trans[(False, True)],
                "plain_yes_to_pool_no": all4_trans[(True, False)],
                "both_yes": all4_trans[(True, True)],
                "both_no": all4_trans[(False, False)],
            },
            "end_to_end_verdict_matched_only": e2e_verdict(more_matched, lost_matched, rule),
            "conditions_verdict_matched_only": "failed" if lost_matched >= rule["kept_loss"] else "passed",
        },
        "decomposition_exploratory": {
            "primary_counts_by_category": dict(decomp_counts),
            "primary_in_plain_any": sum(
                r["counts_in_primary"] and r["in_plain_any"] for r in decomp_rows
            ),
            "primary_place_no_to_yes": sum(
                r["counts_in_primary"] and r["place_transition"] == "no->yes" for r in decomp_rows
            ),
            "primary_place_yes_to_yes": sum(
                r["counts_in_primary"] and r["place_transition"] == "yes->yes" for r in decomp_rows
            ),
            "primary_valid_tx_novel": sum(
                r["counts_in_primary"] and r["category"] == "V+transmitted" and not r["in_plain_any"]
                for r in decomp_rows
            ),
            "primary_valid_tx_novel_place_yes_to_yes": sum(
                r["counts_in_primary"]
                and r["category"] == "V+transmitted"
                and not r["in_plain_any"]
                and r["place_transition"] == "yes->yes"
                for r in decomp_rows
            ),
            "rows": decomp_rows,
        },
        "bounds": bounds,
        "candidates": positions_v2(choices, label, plan, normalize_fn=normalize_fn),
    }
