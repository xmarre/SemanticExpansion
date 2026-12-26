"""A marked phrase in a longer prompt, on tiny random models. The tests say nothing about Krea 2."""

import json
import zipfile
from types import SimpleNamespace

import pytest

from semantic_expansion import contract, records
from semantic_expansion.slots import first_choice as last
from semantic_expansion.slots import phrase_images as images
from semantic_expansion.slots import relations, residual
from tests.test_slot_recurrence_images import Padded
from tests.test_slot_transfer import tiny_sampler
from tests.test_slots import encoder_model

PLAN = json.loads(images.PLAN.read_text())
SMALL = {**PLAN, "prompts": [{**PLAN["prompts"][0], "text": "See a cat, on a mat", "phrase": "a cat"}, {**PLAN["prompts"][1], "text": "See a dog run", "phrase": "a dog"}], "answer_tokens": 3, "candidates": 64, "text_rows": 40}


def test_plan():
    contract.check_plan(PLAN["evaluation"])
    entries = relations.load(relations.ENTRIES)
    assert not {p["category"] for p in PLAN["prompts"]} & residual.reserved(entries) and all(entries[p["category"]]["prompt"] == p["phrase"] and p["text"].count(p["phrase"]) == 1 for p in PLAN["prompts"])
    jobs = images.allocate(PLAN)
    assert len(jobs) == len(set(jobs)) == 30
    seeds = [images.semantic_seed(p, i, PLAN) for p in range(5) for i in (1, 2, 3)]
    assert seeds == list(range(15)) and max(seeds) < PLAN["seeds"] and sum(map(images.excluded, seeds)) == 7
    assert len({tuple(p["conditions"]) for p in PLAN["prompts"]}) == 1


def test_run_and_pack(tmp_path):
    sampler = tiny_sampler(Padded(encoder_model().float()))
    layout = images.Layout(sampler.text, 40)
    ids, (a, b) = images.expanded(layout, "See a cat, on a mat", "a cat", layout.ids("tom"))
    assert ids == layout.ids("See a cat, tom, on a mat") and ids[:a] + ids[b:] == layout.ids("See a cat, on a mat")
    ids, (a, b) = images.expanded(layout, "See a dog run", "a dog", layout.ids("rex"))
    assert ids == layout.ids("See a dog, rex, run") and ids[:a] + ids[b:] == layout.ids("See a dog run")
    with pytest.raises(ValueError):
        images.expanded(layout, "a cat and a cat", "a cat", [1])

    assert images.run(SimpleNamespace(minutes=60, out=tmp_path), SMALL, sampler) == 0
    run = tmp_path / images.RUN_ID
    rows, got = records.load("image", run / "images.jsonl"), json.loads((run / "choices.json").read_text())
    assert len(rows) == 12 and all(r["status"] == "ok" for r in rows) and [r["seed"] for r in rows] == [2111] * 4 + [2112] * 4 + [2113] * 4
    draws = [d for p in got["prompts"].values() for d in p["draws"]]
    assert all(d["same tokens when repeated"] for d in draws) and [d["default excluded"] for d in draws] == [False, True, False, True, False, True]
    usable = [d for d in draws if not d["falls back to the plain prompt"]]
    assert all(d["tokens of the prompt unchanged"] and d["change of the rows before the choice"] < 1e-5 for d in usable)
    # One request alone and all seeds in a batch give the same answers
    for p, v in got["prompts"].items():
        assert [v["all seeds"]["this path"][images.semantic_seed(int(p), i, SMALL)] for i in (1, 2, 3)] == [d["answer"] for d in v["draws"]]
    assert len(json.loads((run / "cost.json").read_text())["diffusion"]) == 12
    images.pack(run, tmp_path / "blind.zip", SMALL, 16)
    with zipfile.ZipFile(tmp_path / "blind.zip") as z:
        assert sum(n.endswith(".png") for n in z.namelist()) == 12 and not any("references" in n for n in z.namelist())


def test_score_counts_only_kinds_with_all_conditions():
    key, first, second, choices, label = {"images": {}}, [], [], {"prompts": {}}, {}
    for p in range(5):
        choices["prompts"][str(p)] = {"draws": [{"answer": f"Kind {i}", "default excluded": False} for i in (1, 2, 3)]}
        label[str(p)] = {last.words(f"Kind {i}"): ("V", f"kind {i}", f"kind {i}", 0) for i in (1, 2, 3)}
    for n, (p, arm, i) in enumerate(images.allocate(PLAN)):
        own = "kind 1" if arm == images.PLAIN else f"kind {i}"
        key["images"][f"i{n}"] = {"prompt_id": images.key_of(p, arm, i)}
        broken = arm == images.EXPANDED and i == 3 and p == 0
        first.append({"image_id": f"i{n}", "kind": own, "level": "confirmed", "valid": True, "in_category": "yes", "hybrid": False, "invented": False, "morphology": "correct", "quality": "good", "note": "", "conditions": {c: "partly" if broken and c == "count" else "yes" for c in PLAN["prompts"][p]["conditions"]}})
        second += [{"image_id": f"i{n}", "name": f"Kind {j}", "recognizable": "yes" if own == f"kind {j}" else "no", "morphology": "correct"} for j in (1, 2, 3)]
    got = images.score(first, second, key, choices, label, PLAN)
    main = "distinct valid kinds, all conditions kept"
    assert [got["arms"][a][main] for a in images.ARMS] == [5, 14] and got["arms"]["expanded"]["distinct valid kinds"] == 15
    assert got["verdict"]["primary"] == "works" and got["choice and transmission"]["valid choices recognizable"] == 15 and got["choice and transmission"]["of them not in the paired plain image"] == [10, 10]
