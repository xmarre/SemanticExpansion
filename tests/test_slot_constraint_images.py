"""A mask on the category words alone, on a tiny random model."""

import json
import zipfile
from types import SimpleNamespace

import pytest

from semantic_expansion import contract, records
from semantic_expansion.slots import constraint_images as images
from semantic_expansion.slots import flow_images, rebuilt
from tests.test_slot_rebuilt import sampler  # noqa: F401

PLAN = json.loads(images.PLAN.read_text())
ABOUT = {"category": "x", "also": [], "prototype": "x", "constraints": {}}
SMALL = {**PLAN, "prompts": {"top hat": {**ABOUT, "parts": ["Two red", " hats", ", specifically top hats, by a door"], "name": " top hats"}, "saw": {**ABOUT, "parts": ["One", " tool", ", specifically a saw"], "name": " saw"}}}


def test_the_plan_follows_the_hash_and_protects_every_condition():
    contract.check_plan(PLAN["evaluation"])
    assert sorted(images.chosen(PLAN)) == sorted(PLAN["prompts"])
    for name, about in PLAN["prompts"].items():
        before, span, after = about["parts"]
        assert tuple(about["constraints"]) == images.KINDS_OF_CONDITIONS and after.startswith(", specifically") and about["name"] in after
        # The span holds the category only. Count and color stand before it, name and relation behind it.
        assert span.strip() in {"column", "columns", "coral", "corals", "dancewear items", "food container", "food containers"}
        assert before.split()[0] in {"One", "Two", "Three"} and len(before.split()) == 2
        assert (before.split()[0] == "One") == (not about["name"].endswith("s")), name
    jobs = images.jobs_of(PLAN, {})
    assert len(jobs) == 16 and [bool(j.get("span")) for j in jobs[:4]] == [False, True, False, True] and jobs[0]["prompt"] == jobs[1]["prompt"]


def test_a_span_must_have_tokens_of_its_own(sampler):  # noqa: F811
    text = sampler.text
    assert rebuilt.span(text, "Two red hats, by a door", "Two red", " hats") == slice(2, 3)
    for before, words in (("Two red", " ha"), ("Two", " blue"), ("Two red", "")):
        with pytest.raises(ValueError):
            rebuilt.span(text, "Two red hats, by a door", before, words)
    cond = text.encode(["Two red hats, by a door"])
    closed = rebuilt.without(cond, slice(2, 3))
    assert closed.embeds is cond.embeds and (closed.mask != cond.mask).nonzero().tolist() == [[0, 2]]
    with pytest.raises(ValueError):
        rebuilt.without(closed, slice(2, 3))


def test_run_needs_no_stored_states_and_packs_pairs(sampler, monkeypatch, tmp_path):  # noqa: F811
    from semantic_expansion import baseline

    sampler.manifest = lambda *a: {}
    monkeypatch.setattr(baseline, "Krea2Sampler", lambda *a, **k: sampler)
    monkeypatch.setattr(records, "validate", lambda _kind, row, *_: row)
    args = SimpleNamespace(minutes=5, weights="", text_encoder="", tokenizer="", vae="", device="cpu", out=tmp_path / "runs")
    assert flow_images.run(args, SMALL, images.RUN_ID, images.jobs_of, {}, images.compare) == 0
    run = tmp_path / "runs" / images.RUN_ID
    found = json.loads((run / "paths.json").read_text())
    one = found["prompts"]["top hat"]
    assert "stop" not in found and one["masked rows"] == [2, 3] and len(one["open tokens before"]) == 2 and one["name rows"] == [5, 7]
    assert one["open rows against the full text"]["encoder"] == one["open rows against the full text"]["projector"] == 0 < one["open rows against the full text"]["refiner"]
    assert one["first velocity"]["noise in the closed rows"] == 0 and one["first velocity"]["closed rows cut out"] < 1e-4 < one["first velocity"]["masked against named"]
    rows = {r["prompt_id"]: r["sha256"] for r in records.load("image", run / "images.jsonl")}
    assert set(rows) == {"top-hat.named", "top-hat.masked", "saw.named", "saw.masked"}
    images.pack(run, tmp_path / "blind.zip", SMALL, 32)
    with zipfile.ZipFile(tmp_path / "blind.zip") as z:
        assert len([n for n in z.namelist() if n.endswith(".png")]) == 4 and "open-last/references.json" not in z.namelist()
        assert set(json.loads(z.read("categories.json")).values()) == {"Two red hats, specifically top hats, by a door", "One tool, specifically a saw"}


def test_a_mask_without_effect_stops_the_run(sampler, monkeypatch):  # noqa: F811
    monkeypatch.setattr(rebuilt, "without", lambda cond, rows: cond)
    assert "stop" in images.compare(sampler, None, {}, SMALL)


def result(named, masked, broken=()):
    key, one, two = {}, [], []
    for j, name in enumerate(PLAN["prompts"]):
        for c, good in (("named", j < named), ("masked", j < masked)):
            image = f"i{len(key)}"
            key[image] = {"prompt_id": f"{images.key_of(name)}.{c}"}
            one.append({"image_id": image, "identity": name if good else None, "level": "confirmed" if good else "absent", "hybrid": False, "invented": False})
            two.append({"image_id": image, "recognizable": "yes" if good else "no", "morphology": "correct", "prototype": "absent", "hybrid": False, "quality": "good", "constraints": {k: "no" if c == "masked" and (j, k) in broken else "yes" for k in images.KINDS_OF_CONDITIONS}})
    return images.score(one, two, {"images": key}, PLAN)


@pytest.mark.parametrize(("named", "masked", "broken", "verdict"), [
    (3, 6, (), "a selective mask improves the kind and keeps the conditions"),
    (3, 6, ((0, "count"), (1, "count"), (2, "scene")), "a selective mask improves the kind and costs conditions"),
    (6, 8, (), "the mask is safe here, a gain could not show"),
    (3, 5, (), "the gain is not repeated, the conditions survive"),
    (7, 4, (), "the gain is not repeated, the conditions survive")])  # fmt: skip
def test_the_fixed_verdicts(named, masked, broken, verdict):
    out = result(named, masked, broken)
    assert out["verdict"] == verdict and out["totals"]["masked"]["joint"] == masked - len({j for j, _ in broken})
    assert out["conditions"]["count"]["broken by masking"] == sum(k == "count" for _, k in broken)
