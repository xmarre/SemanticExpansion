"""The ladder of exclusions with a closed phrase, on tiny random models. The tests say nothing about Krea 2."""

import json
from collections import Counter
from types import SimpleNamespace

from semantic_expansion import contract, records
from semantic_expansion.slots import first_choice as last
from semantic_expansion.slots import phrase_images as before
from semantic_expansion.slots import phrase_ladder as m
from semantic_expansion.slots import stored_rows
from tests.test_slot_phrase_images import SMALL
from tests.test_slot_recurrence_images import Padded
from tests.test_slot_transfer import tiny_sampler
from tests.test_slots import encoder_model

PLAN, WORDS = json.loads(m.PLAN.read_text()), json.loads(before.PLAN.read_text())


def test_plan_covers_all_depths():
    contract.check_plan(PLAN["evaluation"])
    seeds = [before.semantic_seed(p, i, WORDS) for p in range(5) for i in (1, 2, 3)]
    assert Counter(s % PLAN["depths"] for s in seeds) == {0: 4, 1: 4, 2: 4, 3: 3} and PLAN["evaluation"]["image_seeds"] == WORDS["evaluation"]["image_seeds"]


def test_run_and_pack(tmp_path, monkeypatch):
    sampler = tiny_sampler(Padded(encoder_model().float()))
    layout = m.Layout(sampler.text, 40)
    # Random weights never end an answer. An answer here is a function of the request and the seed, and seed 4 stays unfinished
    draw = stored_rows.Rows.draw

    def ended(site, texts, names, gumbel, plan, rows=None, slots=None, heat=None):
        out = draw(site, texts, names, gumbel, plan, rows, slots, *([] if heat is None else [heat]))
        for text, row in zip(texts, out):
            for slot, r in zip(slots, row):
                if slot != 4:
                    r["text"] = f"kind {(sum(text) + slot) % 97}"
                    r["ids"] = layout.ids(r["text"])
        return out

    monkeypatch.setattr(stored_rows.Rows, "draw", ended)
    ids, rows = m.closed(layout, "See a dog run", "a dog", layout.ids("rex"))
    assert ids == layout.ids("See a dog, rex, run") and ids[: rows.start] + ids[rows.stop :] == layout.ids("See") + layout.ids("rex, run")
    chooser = m.Chooser(layout.model, sampler.text.tokenizer, SMALL, 4)
    assert "A" in chooser.out(["A", last.UNFINISHED]) and last.UNFINISHED not in chooser.out(["A", last.UNFINISHED]) and chooser.out([last.UNFINISHED]) == ""

    assert m.run(SimpleNamespace(out=tmp_path, started=None), {**PLAN, "limit_seconds": 900}, SMALL, sampler) == 0
    run = tmp_path / m.RUN_ID
    rows, got = records.load("image", run / "images.jsonl"), json.loads((run / "choices.json").read_text())["prompts"]
    draws = {(int(p), i + 1): d for p, v in got.items() for i, d in enumerate(v["draws"])}
    assert [draws[p, i]["depth"] for p in (0, 1) for i in (1, 2, 3)] == [0, 1, 2, 3, 0, 1] and all(len(d["excluded"]) == d["depth"] and d["same tokens in the reverse order"] for d in draws.values())
    usable = {k for k, d in draws.items() if not d["falls back to the plain prompt"]}
    assert {r["prompt_id"] for r in rows} == {before.key_of(p, m.LADDER, i) for p, i in usable} and set(draws) - usable == {(1, 2)}
    assert all(d["open rows"][0] - d["open rows"][1] == d["closed rows"][1] - d["closed rows"][0] for k, d in draws.items() if k in usable)
    # Another set of prompts and another order do not change a choice
    text, phrase = SMALL["prompts"][1]["text"], SMALL["prompts"][1]["phrase"]
    assert chooser(text, phrase, 3)["ids"] == draws[1, 1]["ids"]
    m.pack(run, tmp_path / "blind.zip", PLAN, SMALL, 16)
    assert len(json.loads((run / "key.json").read_text())["images"]) == len(rows)

    # A stopped run, completed with the saved choices, gives the same images
    part = tmp_path / "part"
    part.mkdir()
    (part / "images").symlink_to(run / "images")
    (part / "choices.json").write_text((run / "choices.json").read_text())
    (part / "images.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows[:2]))
    assert m.run(SimpleNamespace(out=tmp_path, started=None, saved=part), {**PLAN, "limit_seconds": 900}, SMALL, sampler) == 0
    rest = records.load("image", tmp_path / m.REST / "images.jsonl")
    assert [(r["prompt_id"], r["seed"], r["sha256"]) for r in rest] == [(r["prompt_id"], r["seed"], r["sha256"]) for r in rows[2:]] and not (tmp_path / m.REST / "choices.json").exists()
    m.pack(tmp_path / m.REST, tmp_path / "both.zip", PLAN, SMALL, 16, part)
    assert {v["prompt_id"] for v in json.loads((tmp_path / m.REST / "key.json").read_text())["images"].values()} == {r["prompt_id"] for r in rows}


def test_score_compares_three_arms():
    mixed, key, first, second, label = {"images": {}}, {"images": {}}, [], [], {}
    choices = {"prompts": {str(p): {"draws": [{"answer": f"Kind {i}", "default excluded": False, "falls back to the plain prompt": p == 4 and i == 3} for i in (1, 2, 3)]} for p in range(5)}}
    for p in range(5):
        label[str(p)] = {last.words(f"Kind {i}"): ("V", f"kind {i}", f"kind {i}", 0) for i in (1, 2, 3)}
        for i in (1, 2, 3):
            for arm in ("plain", "expanded", "ladder"):
                if arm == "ladder" and p == 4 and i == 3:
                    continue
                n, own = f"img{len(first):03d}", f"kind {i}" if arm == "ladder" else "kind 1"
                k = before.key_of(p, arm, i)
                if arm == "ladder":
                    key["images"]["n" + n] = {"prompt_id": k}
                mixed["images"][n] = f"new:n{n}" if arm == "ladder" else f"saved:{k}"
                first.append({"image_id": n, "kind": own, "level": "confirmed", "valid": True, "in_category": "yes", "hybrid": False, "invented": False, "morphology": "correct", "writing": "x" if arm == "expanded" else "", "quality": "good", "note": "", "conditions": {c: "yes" for c in WORDS["prompts"][p]["conditions"]}})
                second += [{"image_id": n, "name": f"Kind {j}", "recognizable": "yes" if own == f"kind {j}" else "no", "morphology": "correct"} for j in (1, 2, 3)]
    got = m.score(first, second, mixed, key, choices, choices, label, PLAN, WORDS)
    main = "distinct valid kinds, all conditions kept"
    assert got["ladder"]["arms"]["ladder"][main] == 14 and got["ladder"]["arms"]["ladder"]["images"] == 15 and got["appended"]["arms"]["appended"][main] == got["ladder"]["arms"]["plain"][main] == 5
    assert got["verdict"]["against the plain prompt"] == "works" and got["verdict"]["against the earlier path"] == "better" and got["verdict"]["ladder minus appended"] == [2, 2, 2, 2, 1]
    assert [len(v) for v in got["images with writing"].values()] == [0, 15, 0]
