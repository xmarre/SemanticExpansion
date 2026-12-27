"""Pool of candidates for fresh prompts, on tiny random models. The tests say nothing about Krea 2."""

import json
from collections import Counter
from types import SimpleNamespace

import pytest

from semantic_expansion import contract, records
from semantic_expansion.slots import first_choice as last
from semantic_expansion.slots import phrase_fresh as m
from semantic_expansion.slots import phrase_images, relations, residual, stored_rows
from tests.test_slot_phrase_images import SMALL as TWO
from tests.test_slot_recurrence_images import Padded
from tests.test_slot_transfer import tiny_sampler
from tests.test_slots import encoder_model

PLAN = json.loads(m.PLAN.read_text())
SMALL = {**PLAN, "prompts": [{**p, "semantic seeds": s} for p, s in zip(TWO["prompts"], ([0, 1, 2], [3, 12, 5]))], "candidates": 64, "text_rows": 40, "answer_tokens": 3, "limit_seconds": 900}


def test_plan():
    contract.check_plan(PLAN["evaluation"])
    entries, seeds = relations.load(relations.ENTRIES), [s for p in PLAN["prompts"] for s in p["semantic seeds"]]
    assert not {p["category"] for p in PLAN["prompts"]} & residual.reserved(entries) and all(entries[p["category"]]["prompt"] == p["phrase"] and p["text"].count(p["phrase"]) == 1 for p in PLAN["prompts"])
    assert sorted(Counter(seeds).values()) == [2] * 6 + [3] * 2 and set(seeds) == set(range(PLAN["pool"])) and PLAN["pool"] <= PLAN["seeds"]
    assert len({p["domain"] for p in PLAN["prompts"]}) == 6 and len(m.jobs_of(PLAN)) == len(set(m.jobs_of(PLAN))) == 36 and len({tuple(p["conditions"]) for p in PLAN["prompts"]}) == 1


def test_run_and_pack(tmp_path, monkeypatch):
    sampler, draw = tiny_sampler(Padded(encoder_model().float())), stored_rows.Rows.draw
    layout = m.Layout(sampler.text, 40)

    def ended(site, texts, names, gumbel, plan, rows=None, slots=None, heat=None):
        """Random weights never end an answer. Here it is a function of the request and the place, and place 4 stays unfinished."""
        out = draw(site, texts, names, gumbel, plan, rows, slots, *([] if heat is None else [heat]))
        for text, row in zip(texts, out):
            for slot, r in zip(slots, row):
                if slot != 4:
                    r["text"] = f"kind {(sum(text) + slot) % 97}"
                    r["ids"] = layout.ids(r["text"])
        return out

    monkeypatch.setattr(stored_rows.Rows, "draw", ended)
    assert m.run(SimpleNamespace(out=tmp_path, started=None), SMALL, sampler) == 0
    run = tmp_path / m.RUN_ID
    rows, got = records.load("image", run / "images.jsonl"), json.loads((run / "choices.json").read_text())
    # Seed 12 takes place 4, which is unfinished: no image of its own
    assert len(rows) == 11 and "p1.pool2" not in {r["prompt_id"] for r in rows} and got["prompts"]["1"]["draws"][1]["falls back to the plain prompt"]
    assert all(len(p["pool"]) == 8 and all(d["ids"] == p["pool"][d["semantic seed"] % 8]["ids"] for d in p["draws"]) for p in got["prompts"].values())
    assert {r["prompt_id"]: r["seed"] for r in rows}["p1.pool3"] == {r["prompt_id"]: r["seed"] for r in rows}["p1.plain3"] == 2113
    assert json.loads((run / "repeat.json").read_text())["same candidates in the reverse order of prompts"] == {"1": True, "0": True}
    # A candidate does not depend on the other prompts or on the first requested place
    text, phrase = SMALL["prompts"][1]["text"], SMALL["prompts"][1]["phrase"]
    alone = m.Pool(layout.model, sampler.text.tokenizer, SMALL)
    assert alone(text, phrase, 14)["ids"] == got["prompts"]["1"]["pool"][6]["ids"]
    with pytest.raises(FileExistsError):
        m.run(SimpleNamespace(out=tmp_path, started=None), SMALL, sampler)
    assert len(m.pack(run, tmp_path / "x.zip", SMALL, 16)) == 64
    shown = m.shown(got, SMALL)
    assert [s["id"] for s in shown] == ["0", "1"] and last.words(last.UNFINISHED) not in shown[1]["answers"]


def labeled(own, recognizable=True, valid=True):
    """``own``: the kind that the image of an arm, prompt and draw shows."""
    n_prompts = len(PLAN["prompts"])
    choices = {"prompts": {str(p): {"pool": [{"answer": f"Kind {k}"} for k in range(8)], "draws": [{"answer": f"Kind {s % 8}", "default excluded": s > 0, "falls back to the plain prompt": False} for s in PLAN["prompts"][p]["semantic seeds"]]} for p in range(n_prompts)}}
    label = {str(p): {last.words(f"Kind {k}"): (("V" if valid else "G"), f"kind {k}", f"kind {k}", 0) for k in range(8)} for p in range(n_prompts)}
    key, first, second = {"images": {}}, [], []
    for p, arm, i in m.jobs_of(PLAN):
        n, kind = f"img{len(first):03d}", own(p, arm, i)
        key["images"][n] = {"prompt_id": phrase_images.key_of(p, arm, i)}
        first.append({"image_id": n, "kind": kind, "level": "confirmed", "valid": True, "in_category": "yes", "hybrid": False, "invented": False, "morphology": "correct", "writing": "", "quality": "good", "note": "", "conditions": {c: "yes" for c in PLAN["prompts"][p]["conditions"]}})
        second += [{"image_id": n, "name": f"Kind {k}", "recognizable": "yes" if recognizable and kind == f"kind {k}" else "no", "morphology": "correct"} for k in range(8)]
    return m.score(first, second, key, choices, label, PLAN)


def test_score_tells_selection_from_rendering():
    chosen = lambda p, i: f"kind {PLAN['prompts'][p]['semantic seeds'][i - 1] % 8}"
    good = labeled(lambda p, arm, i: "other" if arm == "plain" else chosen(p, i))
    assert good["arms"]["pool"][m.MAIN] == 18 and good["arms"]["plain"][m.MAIN] == 6
    assert [good["parts"][k]["verdict"] for k in ("end to end", "selection", "rendering")] == ["works", "passed", "passed"] and good["parts"]["rendering"]["of them recognizable"] == 18
    stuck = labeled(lambda p, arm, i: "other")
    assert [stuck["parts"][k]["verdict"] for k in ("end to end", "selection", "rendering")] == ["no gain", "passed", "failed"]
    general = labeled(lambda p, arm, i: "other", valid=False)
    assert [general["parts"][k]["verdict"] for k in ("end to end", "selection", "rendering")] == ["no gain", "failed", "not testable"]
    assert good["candidates"]["by position"]["new valid kind"] == [6] * 8 and good["candidates"]["reading"]["valid"] == "no clear degradation"
