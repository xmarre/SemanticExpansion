"""CPU unit tests for three-arm mechanism-isolation runner and scorer."""

from __future__ import annotations

import json
from types import SimpleNamespace

from semantic_expansion.slots import first_choice as last
from semantic_expansion.slots import phrase_isolation as iso
from semantic_expansion.slots import phrase_scoring_3arm as s3
from semantic_expansion.slots import stored_rows
from tests.test_slot_phrase_images import SMALL as TWO
from tests.test_slot_recurrence_images import Padded
from tests.test_slot_transfer import tiny_sampler
from tests.test_slots import encoder_model

BASE_PLAN = json.loads((iso.contract.ROOT / "experiments" / "phrase-fresh.json").read_text("utf-8"))
SMALL_PLAN = {
    **BASE_PLAN,
    "evaluation": {**BASE_PLAN["evaluation"], "experiment": "krea2-phrase-isolation", "image_seeds": [2120, 2121, 2122]},
    "prompts": [{**p, "semantic seeds": s} for p, s in zip(TWO["prompts"], ([0, 1, 2], [3, 4, 5]))],
    "candidates": 64,
    "text_rows": 40,
    "answer_tokens": 3,
    "limit_seconds": 900,
}


def test_neutral_bank_has_no_specificity_or_diversity_cues():
    forbidden = {
        "specific", "unusual", "rare", "distinct", "unique", "different", "alternative",
        "special", "exotic", "kind", "type", "variety", "form", "style", "example",
        "open", "full", "now", "scene", "present", "too",
    }
    for draw_idx, phrases in iso.NEUTRAL_BANK.items():
        assert len(phrases) >= 8, draw_idx
        for ph in phrases:
            words = set(ph.lower().split())
            assert not (words & forbidden), f"draw {draw_idx}: {ph!r}"
    # Families are disjoint across draws 1, 2, 3
    sets = [set(v) for v in iso.NEUTRAL_BANK.values()]
    assert not (sets[0] & sets[1]) and not (sets[1] & sets[2]) and not (sets[0] & sets[2])


def test_run_pack_and_token_log_probs_cpu(tmp_path, monkeypatch):
    sampler, draw = tiny_sampler(Padded(encoder_model().float())), stored_rows.Rows.draw
    layout = iso.Layout(sampler.text, 40)

    def ended(site, texts, names, gumbel, plan, rows=None, slots=None, heat=None):
        out = draw(site, texts, names, gumbel, plan, rows, slots, *([] if heat is None else [heat]))
        for text, row in zip(texts, out):
            for slot, r in zip(slots, row):
                if slot != 4:
                    r["text"] = f"kind {(sum(text) + slot) % 97}"
                    r["ids"] = layout.ids(r["text"])
                    r["token_log_probs"] = [-0.5, -0.2]
                    r["content_token_log_probs"] = [-0.5]
        return out

    monkeypatch.setattr(stored_rows.Rows, "draw", ended)
    assert iso.run(SimpleNamespace(out=tmp_path, started=None), SMALL_PLAN, sampler) == 0
    run_dir = tmp_path / iso.RUN_ID
    rows = iso.records.load("image", run_dir / "images.jsonl")
    choices = json.loads((run_dir / "choices.json").read_text("utf-8"))
    repeat = json.loads((run_dir / "repeat.json").read_text("utf-8"))
    phases = json.loads((run_dir / "phases.json").read_text("utf-8"))

    # 2 prompts x 3 draws x 3 arms = 18 minus 1 fallback (slot 4 on prompt 1 draw 2) = 17
    assert len(rows) == 17
    assert choices["prompts"]["1"]["draws"][1]["falls back to the plain prompt"] is True
    assert all(len(v["pool"]) == 8 for v in choices["prompts"].values())
    assert choices["prompts"]["0"]["pool"][0]["token_log_probs"] == [-0.5, -0.2]
    assert choices["prompts"]["0"]["draws"][0]["neutral"]["phrase"] in iso.NEUTRAL_BANK[1]
    assert repeat["same candidates in the reverse order of prompts"] == {"1": True, "0": True}
    assert len(phases) == 17 and "denoise_ms" in phases[0] and "monotonic_s" in phases[0]
    assert len(iso.pack(run_dir, tmp_path / "blind.zip", SMALL_PLAN, 16)) == 64


def _make_3arm(kind_fn, place_fn=lambda p, a, i: True, drop=frozenset(), valid_fn=lambda p, k: True):
    n_p = len(BASE_PLAN["prompts"])
    choices = {"prompts": {}}
    label = {}
    for p in range(n_p):
        pool = [{"answer": f"Kind {k}", "ids": [k + 1], "log chance": -1.0, "token_log_probs": [-1.0]} for k in range(8)]
        draws = [
            {
                "semantic seed": s,
                "position": s % 8,
                "answer": f"Kind {s % 8}",
                "ids": [s % 8 + 1],
                "log chance": -1.0,
                "token_log_probs": [-1.0],
                "default excluded": s % 8 > 0,
                "falls back to the plain prompt": False,
            }
            for s in BASE_PLAN["prompts"][p]["semantic seeds"]
        ]
        choices["prompts"][str(p)] = {"pool": pool, "draws": draws}
        label[str(p)] = {
            last.words(f"Kind {k}"): (("V", f"kind {k}", f"kind {k}", 0) if valid_fn(p, k) else ("U", "", "", 0))
            for k in range(8)
        }
    key, first, second = {"images": {}}, [], []
    for p, arm, i in iso.jobs_of(BASE_PLAN):
        pid = s3.key_of(p, arm, i)
        if pid in drop:
            continue
        iid = f"img{len(first):03d}"
        key["images"][iid] = {"prompt_id": pid}
        vk = kind_fn(p, arm, i)
        ok_place = place_fn(p, arm, i)
        conds = {c: ("yes" if (c != "place" or ok_place) else "no") for c in BASE_PLAN["prompts"][p]["conditions"]}
        first.append(
            {
                "image_id": iid,
                "scene": f"s{p}",
                "kind": vk,
                "level": "confirmed",
                "valid": vk is not None,
                "in_category": "yes",
                "hybrid": False,
                "invented": False,
                "morphology": "correct",
                "writing": "",
                "quality": "good",
                "note": "",
                "conditions": conds,
            }
        )
        for k in range(8):
            second.append(
                {
                    "image_id": iid,
                    "name": f"Kind {k}",
                    "recognizable": "yes" if arm == s3.POOL and vk == f"kind {k}" else "no",
                    "morphology": "correct",
                }
            )
    return first, second, key, choices, label


def test_score_3arm_distinguishes_selection_vs_neutral_place_rescue():
    # Case 1: Pool gives unique identities; neutral only fixes place, still shows base kind
    out = s3.score_3arm(
        *_make_3arm(
            kind_fn=lambda p, a, i: f"kind {BASE_PLAN['prompts'][p]['semantic seeds'][i - 1] % 8}" if a == s3.POOL else "base",
            place_fn=lambda p, a, i: a != s3.PLAIN,
        ),
        BASE_PLAN,
    )
    assert out["completeness"]["complete"] is True
    assert out["contrasts"]["pool_vs_neutral"]["verdict_all4"] == "works"
    assert out["contrasts"]["neutral_vs_plain"]["verdict_all4"] == "works"  # place rescue yields +6 over plain!
    assert out["mechanism_classification"] == "semantic_selection_adds_beyond_neutral"
    assert out["contrasts"]["pool_vs_neutral"]["sum_diff_all4"] == 12  # 18 vs 6

    # Case 2: Neutral matches pool's diversity identically -> neutral explains gain
    out2 = s3.score_3arm(
        *_make_3arm(
            kind_fn=lambda p, a, i: "base" if a == s3.PLAIN else f"kind {BASE_PLAN['prompts'][p]['semantic seeds'][i - 1] % 8}",
            place_fn=lambda p, a, i: True,
        ),
        BASE_PLAN,
    )
    assert out2["contrasts"]["pool_vs_neutral"]["verdict_all4"] == "no gain"
    assert out2["contrasts"]["neutral_vs_plain"]["verdict_all4"] == "works"
    assert out2["mechanism_classification"] == "neutral_accounts_for_joint_gain"

    # Case 3: Incomplete sample bounds reported explicitly
    out3 = s3.score_3arm(
        *_make_3arm(
            kind_fn=lambda p, a, i: f"kind {BASE_PLAN['prompts'][p]['semantic seeds'][i - 1] % 8}" if a == s3.POOL else "base",
            drop={"p5.pool3"},
        ),
        BASE_PLAN,
    )
    assert out3["completeness"]["complete"] is False
    assert out3["completeness"]["triplet_count"] == 17
    assert out3["bounds_if_incomplete"]["pool_vs_neutral"] == ["works"]
