"""Saved choices with an open phrase, on tiny random models. The tests say nothing about Krea 2."""

import json
from types import SimpleNamespace

import pytest
import torch

from semantic_expansion import contract, records
from semantic_expansion.slots import first_choice as last
from semantic_expansion.slots import phrase_images, phrase_ladder
from semantic_expansion.slots import phrase_open as m
from tests.test_slot_phrase_images import SMALL
from tests.test_slot_recurrence_images import Padded
from tests.test_slot_transfer import tiny_sampler
from tests.test_slots import encoder_model

PLAN, WORDS = json.loads(m.PLAN.read_text()), json.loads(phrase_images.PLAN.read_text())
OLD, NEW = (json.loads((d / "choices.json").read_text()) for d in (m.FIRST, m.SECOND))


def test_plan_draws_ten_images():
    contract.check_plan(PLAN["evaluation"])
    missing = [u for u in m.units_of(WORDS) if not m.same(OLD, NEW, *u)]
    assert len(missing) == 10 and PLAN["evaluation"]["image_seeds"] == WORDS["evaluation"]["image_seeds"]
    assert {d["answer"] for p in NEW["prompts"].values() for d in p["draws"]} >= set(PLAN["weak names"])
    # The same tokens and the same text around them give the same conditioning
    for u in set(m.units_of(WORDS)) - set(missing):
        a, b = (x["prompts"][str(u[0])]["draws"][u[1] - 1] for x in (OLD, NEW))
        assert a["text"] == b["text"]


def test_run_draws_only_the_missing_images_with_an_open_phrase(tmp_path):
    sampler = tiny_sampler(Padded(encoder_model().float()))
    layout, old, new = m.Layout(sampler.text, 40), {"prompts": {}}, {"prompts": {}}
    for p, a in enumerate(SMALL["prompts"]):
        draws = []
        for i in (1, 2, 3):
            ids = layout.ids(f"kind {p}{i}")
            whole, _ = phrase_images.expanded(layout, a["text"], a["phrase"], ids)
            draws.append({"ids": ids, "answer": f"kind {p}{i}", "falls back to the plain prompt": False, "text": sampler.text.tokenizer.decode(whole), "open rows": [int(layout(whole).mask.sum()), 0]})
        new["prompts"][str(p)] = {"draws": draws}
        old["prompts"][str(p)] = {"draws": [draws[0], {"ids": [1]}, {"ids": [2]}]}
    args = SimpleNamespace(out=tmp_path / "x", started=None)
    assert m.run(args, {**PLAN, "limit_seconds": 5}, SMALL, old, new, sampler) == 1 and not (tmp_path / "x" / m.RUN_ID / "images.jsonl").exists()
    args.out = tmp_path
    assert m.run(args, {**PLAN, "limit_seconds": 900}, SMALL, old, new, sampler) == 0
    rows = records.load("image", tmp_path / m.RUN_ID / "images.jsonl")
    assert [(r["prompt_id"], r["seed"]) for r in rows] == [("p0.open2", 2112), ("p1.open2", 2112), ("p0.open3", 2113), ("p1.open3", 2113)]
    # The conditioning is the one of the first path for the same tokens
    ids, _ = phrase_images.expanded(layout, SMALL["prompts"][0]["text"], SMALL["prompts"][0]["phrase"], new["prompts"]["0"]["draws"][1]["ids"])
    phrase_ladder.draw(sampler, "again", (tmp_path / "again"), [], lambda: 1, print)
    (tmp_path / "again" / "images").mkdir(parents=True)
    phrase_ladder.draw(sampler, "again", tmp_path / "again", [("a", 2112, layout(ids))], lambda: 900, print)
    assert records.load("image", tmp_path / "again" / "images.jsonl")[0]["sha256"] == rows[0]["sha256"] and torch.is_tensor(layout(ids).mask)
    new["prompts"]["0"]["draws"][1]["open rows"] = [1, 0]
    with pytest.raises(ValueError):
        m.run(SimpleNamespace(out=tmp_path / "y", started=None), PLAN, SMALL, old, new, sampler)
    phrase_ladder.pack(tmp_path / m.RUN_ID, tmp_path / "new.zip", PLAN, SMALL, 16)
    key = json.loads((tmp_path / m.RUN_ID / "key.json").read_text())
    m.mix([("new", tmp_path / "new.zip", None), ("first", tmp_path / "new.zip", key)], tmp_path / "mixed" / "images")
    assert sorted(k.partition(":")[0] for k in json.loads((tmp_path / "mixed" / "mixed-key.json").read_text())["images"].values()) == ["new"] * 4 + ["saved"] * 4


def test_score_separates_choice_and_mask():
    mixed, key, first, second, label = {"images": {}}, {"images": {}}, [], [], {str(p): {} for p in range(5)}
    for x in (OLD, NEW):
        for p, v in x["prompts"].items():
            for d in v["draws"]:
                label[p][last.words(d["answer"])] = ("V", d["answer"].lower(), d["answer"].lower(), 0)
    weak = {last.words(w) for w in PLAN["weak names"]}
    for p, i in m.units_of(WORDS):
        for arm, source in m.SOURCE.items():
            if arm == m.OPEN and m.same(OLD, NEW, p, i):
                continue
            answer = (OLD if arm == m.APPENDED else NEW)["prompts"][str(p)]["draws"][i - 1]["answer"]
            n, k, gone = f"img{len(first):03d}", phrase_images.key_of(p, source, i), arm == m.CLOSED and last.words(answer) in weak
            own = "plain kind" if arm == "plain" else None if gone else answer.lower()
            mixed["images"][n] = f"new:{n}" if arm == m.OPEN else f"saved:{k}"
            if arm == m.OPEN:
                key["images"][n] = {"prompt_id": k}
            first.append({"image_id": n, "kind": own, "level": "confirmed", "valid": own is not None, "in_category": "no" if gone else "yes", "hybrid": False, "invented": False, "morphology": "correct", "writing": "", "quality": "good", "note": "", "conditions": {c: "partly" if gone and c == "dependency" else "yes" for c in WORDS["prompts"][p]["conditions"]}})
            second += [{"image_id": n, "name": w, "recognizable": "yes" if own and last.words(w) == last.words(own) else "no", "morphology": "correct"} for w in label[str(p)]]
    got = m.score(first, second, mixed, key, OLD, NEW, label, PLAN, WORDS)
    mask = got["mask: closed to open, same choice and seed"]
    assert mask["weak names"]["pairs"] == len(mask["weak names"]["subject recovered"]) == 4 and mask["other names"]["pairs"] == 11 and not mask["other names"]["subject recovered"] and mask["all"]["conditions gained"] == 4
    assert got["arms"]["open"][m.MAIN] == 15 and got["arms"]["closed"][m.MAIN] == 11 and got["arms"]["plain"][m.MAIN] == 5 and got["against the plain prompt"]["open"]["primary"] == "works"
    assert got["choice: first path to ladder, phrase open"]["same choice in both"] == 5 and got["arms"]["closed"]["no member of the category"] and not got["arms"]["open"]["no member of the category"]
