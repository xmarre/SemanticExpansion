"""Choices in place of a phrase and alone, on tiny random models. The tests say nothing about Krea 2."""

import json
from types import SimpleNamespace

from PIL import Image

from semantic_expansion import contract, records
from semantic_expansion.slots import phrase_control as m
from semantic_expansion.slots import phrase_images as before
from tests.test_slot_phrase_images import SMALL
from tests.test_slot_recurrence_images import Padded
from tests.test_slot_transfer import tiny_sampler
from tests.test_slots import encoder_model

PLAN, WORDS = json.loads(m.PLAN.read_text()), json.loads(before.PLAN.read_text())


def test_plan_uses_the_saved_valid_and_new_choices():
    contract.check_plan(PLAN["evaluation"])
    new = json.loads((m.BEFORE / "limits.json").read_text())["choices, first image rater"]["of them not in the paired plain image"]
    choices = json.loads((m.BEFORE / "choices.json").read_text())["prompts"]
    assert [choices[str(i["prompt"])]["draws"][i["draw"] - 1]["answer"] for i in PLAN["items"]] == new
    for i, name in zip(PLAN["items"], new):
        p = WORDS["prompts"][i["prompt"]]
        assert i["name"].lower() == f"a {name}".lower() and i["replaced"] == p["text"].replace(p["phrase"], i["name"]) and p["phrase"] not in i["replaced"] and i["short"] == f"A photo of {i['name']}."
    assert m.without(["A", "B", "C"], "It is not {}.") == "It is not A, B or C." and m.without(["A"], "It is not {}.") == "It is not A." and not m.without([], "x {}")


def test_run_pack_and_mix(tmp_path):
    sampler = tiny_sampler(Padded(encoder_model().float()))
    assert before.run(SimpleNamespace(minutes=60, out=tmp_path), SMALL, sampler) == 0
    old = tmp_path / before.RUN_ID
    before.pack(old, tmp_path / "old.zip", SMALL, 16)
    items = [{"kind": "tom", "prompt": 0, "draw": 2, "name": "a tom", "replaced": "See a tom, on a mat", "short": "A tom."}, {"kind": "rex", "prompt": 1, "draw": 3, "name": "a rex", "replaced": "See a rex run", "short": "A rex."}]
    plan = {**PLAN, "items": items, "text_rows": 40, "limit_seconds": 900, "depths": 3, "seeds": 4}
    args = SimpleNamespace(out=tmp_path, started=None)
    assert m.run(args, plan, json.loads((old / "choices.json").read_text()), SMALL, sampler) == 0
    run = tmp_path / m.RUN_ID
    rows, text = records.load("image", run / "images.jsonl"), json.loads((run / "answers.json").read_text())
    assert [(r["prompt_id"], r["seed"]) for r in rows] == [("i0.replaced", 2112), ("i1.replaced", 2113), ("i0.short", 2112), ("i1.short", 2113)]
    # The same choices in another order
    assert len(text["same tokens as in the run before, other order"]) == 6 and all(text["same tokens as in the run before, other order"].values()) and all(text["same default as in the run before"].values())
    for v in text["exclusions"].values():
        assert len(v["ladder"]) == 2 and [len(a) for a in v["answers with the ladder"].values()] == [4, 4, 4] and len(v["answers without earlier ones"]) == 4
    m.pack(run, tmp_path / "new.zip", plan, 16)
    m.mix(tmp_path / "new.zip", tmp_path / "old.zip", json.loads((old / "key.json").read_text()), plan, tmp_path / "mixed" / "images")
    mixed, key = (json.loads(p.read_text()) for p in (tmp_path / "mixed" / "mixed-key.json", run / "key.json"))
    assert len(mixed["images"]) == 8 and sum(k.startswith("new:") for k in mixed["images"].values()) == 4
    for n, k in mixed["images"].items():
        source = run / "images" / f"{key['images'][k[4:]]['prompt_id']}.png" if k.startswith("new:") else old / "images" / f"{k[6:]}.png"
        assert Image.open(tmp_path / "mixed" / "images" / f"{n}.png").tobytes() == Image.open(source).convert("RGB").resize((16, 16), Image.LANCZOS).tobytes()


def test_score_reads_each_choice():
    mixed, key, first, second, seen = {"images": {}}, {"images": {}}, [], [], {}
    where = {"plain": 0, "appended": 1, "replaced": 4, "short": 5}
    for i, item in enumerate(PLAN["items"]):
        for arm in m.ARMS:
            if arm in ("replaced", "short"):
                key["images"][f"n{i}{arm}"] = {"prompt_id": f"i{i}.{arm}"}
                source = f"new:n{i}{arm}"
            else:
                source = f"saved:{m.saved_key(item, arm)}"
            n = f"img{len(seen):03d}"
            seen[n] = 1
            mixed["images"][n] = source
            first.append({"image_id": n, "kind": "x", "level": "confirmed", "valid": True, "in_category": "yes", "conditions": {c: "yes" for c in WORDS["prompts"][0]["conditions"]}, "hybrid": False, "invented": False, "morphology": "correct", "writing": "", "quality": "good", "note": ""})
            second.append({"image_id": n, "name": item["kind"], "recognizable": "yes" if i < where[arm] else "no", "morphology": "correct"})
    got = m.score(first, second, mixed, key, PLAN, WORDS)
    assert [got["arms"][a]["recognizable"] for a in m.ARMS] == [0, 1, 4, 5] and got["arms"]["short"]["conditions kept"] == [0, 0] and got["arms"]["replaced"]["conditions kept"] == [30, 30]
    assert [r["reading"] for r in got["items"]] == ["drawn before"] + ["category words compete"] * 3 + ["the scene suppresses the name", "open: name, drawing or knowledge"]
    assert got["verdict"]["replacement"] == "helps" and got["verdict"]["scene"] == "no clear suppression"
