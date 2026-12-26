"""CPU unit tests for forward-looking v2.0 phrase scoring and dual-clock timing."""

from __future__ import annotations

import json
from fractions import Fraction
from pathlib import Path

from semantic_expansion.slots import first_choice as last
from semantic_expansion.slots import phrase_fresh as pf
from semantic_expansion.slots import phrase_scoring as ps
from semantic_expansion.slots.run_clock import DualClock
from tests.test_phrase_fresh_audit import _fixture

PLAN = json.loads(pf.PLAN.read_text("utf-8"))
FRESH_DIR = Path(__file__).resolve().parents[1] / "results" / "krea2-phrase-fresh"


def test_v2_exact_two_thirds_and_legacy_comparison():
    first, second, key, choices, label = _fixture(
        recognizable_fn=lambda p, arm, i, k: (
            arm == pf.POOL and k == PLAN["prompts"][p]["semantic seeds"][i - 1] % 8 and p < 4
        )
    )
    out = ps.score_v2(first, second, key, choices, label, PLAN)
    assert out["scoring_version"] == "2.0"
    assert out["rendering_observed"]["recognized"] == 12
    assert out["rendering_observed"]["total"] == 18
    assert out["rendering_observed"]["verdict_exact_two_thirds"] == "passed"
    assert out["rendering_observed"]["verdict_legacy_threshold"] == "unclear"
    assert ps.rendering_verdict(12, 18, pass_threshold=Fraction(2, 3)) == "passed"


def test_v2_unfinished_not_duplicate_and_kind_normalization():
    first, second, key, choices, label = _fixture(
        unfinished={(0, 0), (0, 1)},
        raw_kind_override={"p0.plain1": " Base Kind ", "p0.plain2": ""},
    )
    out = ps.score_v2(first, second, key, choices, label, PLAN)
    cands = out["candidates"]["candidates"]
    p0_k0 = next(r for r in cands if r["prompt"] == "0" and r["position"] == 0)
    p0_k1 = next(r for r in cands if r["prompt"] == "0" and r["position"] == 1)
    assert p0_k0["unfinished"] and not p0_k0["same_answer_as_before"]
    assert p0_k1["unfinished"] and not p0_k1["same_answer_as_before"]
    assert out["candidates"]["by_position"]["unfinished"][0] == 1
    assert out["candidates"]["by_position"]["unfinished"][1] == 1
    assert out["matched_pairs"]["plain_distinct_any"] == 6  # one normalized 'base kind' per prompt ("" rejected)


def test_v2_token_lp_summary_with_and_without_per_token_scores():
    s_old = ps.token_lp_summary({"ids": [1, 2, 3], "log chance": -6.0})
    assert s_old == {
        "n_tokens": 3,
        "sum_lp": -6.0,
        "mean_lp_per_token": -2.0,
        "min_token_lp": None,
        "first_token_lp": None,
    }
    s_new = ps.token_lp_summary({"ids": [1, 2, 3], "log chance": -6.0, "token_log_probs": [-5.0, -0.5, -0.5]})
    assert s_new["min_token_lp"] == -5.0
    assert s_new["first_token_lp"] == -5.0
    assert s_new["mean_lp_per_token"] == -2.0


def test_v2_real_phrase_fresh_reproduces_decomposition_and_bounds():
    if not (FRESH_DIR / "key.json").exists():
        return
    load = lambda name: json.loads((FRESH_DIR / name).read_text("utf-8"))
    lines = lambda name: [json.loads(x) for x in (FRESH_DIR / name).read_text("utf-8").splitlines() if x.strip()]
    key, choices = load("key.json"), load("choices.json")
    blind = lines("blind-answers.jsonl")

    out_a = ps.score_v2(
        lines("rater-a-pass-1.jsonl"),
        lines("rater-a-pass-2.jsonl"),
        key,
        choices,
        last.read_labels(lines("answer-labels-a.jsonl"), blind),
        PLAN,
    )
    assert out_a["completeness"]["complete"] is False
    assert [m["prompt_id"] for m in out_a["completeness"]["missing_non_fallback"]] == ["p5.pool3"]
    assert out_a["selection_all_scheduled"]["valid_choices"] == [11, 18]
    assert out_a["selection_all_scheduled"]["verdict"] == "failed"
    assert out_a["rendering_observed"]["recognized"] == 8
    assert out_a["rendering_observed"]["total"] == 10
    assert out_a["bounds"]["e2e_verdicts"] == ["works"]
    assert out_a["bounds"]["rendering_invariant"] is True
    assert out_a["decomposition_exploratory"]["primary_counts_by_category"] == {
        "V+transmitted": 4,
        "nonV(G)+valid_img_recovery": 1,
        "nonV(U)+valid_img_recovery": 3,
    }
    assert out_a["decomposition_exploratory"]["primary_valid_tx_novel_place_yes_to_yes"] == 1
    assert out_a["matched_pairs"]["place_transitions"]["plain_no_to_pool_yes"] == 7
    assert out_a["matched_pairs"]["place_transitions"]["plain_yes_to_pool_no"] == 1

    out_b = ps.score_v2(
        lines("rater-b-pass-1.jsonl"),
        lines("rater-b-pass-2.jsonl"),
        key,
        choices,
        last.read_labels(lines("answer-labels-b.jsonl"), blind),
        PLAN,
    )
    assert out_b["selection_all_scheduled"]["valid_choices"] == [12, 18]
    assert out_b["selection_all_scheduled"]["verdict"] == "passed"
    assert out_b["rendering_observed"]["recognized"] == 10
    assert out_b["rendering_observed"]["total"] == 11
    assert out_b["bounds"]["e2e_verdicts"] == ["works"]
    assert out_b["bounds"]["rendering_invariant"] is True
    assert out_b["decomposition_exploratory"]["primary_counts_by_category"] == {
        "V+transmitted": 4,
        "nonV(U)+valid_img_recovery": 2,
    }
    assert out_b["decomposition_exploratory"]["primary_valid_tx_novel_place_yes_to_yes"] == 1


def test_dual_clock_exposes_realtime_jump():
    mono = iter([100.0, 105.5])
    epoch = iter([1000.0, 1008.7])  # 3.2 s external wall-clock jump
    clk = DualClock(monotonic_fn=lambda: next(mono), epoch_fn=lambda: next(epoch))
    snap = clk.snapshot()
    assert snap["monotonic_s"] == 5.5
    assert snap["epoch_s"] == 8.7
    assert snap["clock_gap_s"] == 3.2
