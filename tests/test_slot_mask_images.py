"""The mask removes the category rows from every reader, on a tiny random model."""

import json
import zipfile
from types import SimpleNamespace

import pytest
import torch

from semantic_expansion import contract, records
from semantic_expansion.slots import control_images, flow_images, mask_images, rebuilt
from tests.test_slot_rebuilt import sampler  # noqa: F401
from tests.test_slot_rebuilt_wide import tiny  # noqa: F401

PLAN = json.loads(mask_images.PLAN.read_text())
SMALL = {**PLAN, "categories": {"2": {"domain": "x", "split": "near", "prompt": "a hat", "exact": ["top hat", "big red cap"]}}}


def test_the_plan_repeats_the_control():
    contract.check_plan(PLAN["evaluation"])
    old = json.loads(control_images.PLAN.read_text())
    assert PLAN["categories"] == old["categories"] and PLAN["evaluation"] == old["evaluation"]
    for c, about in PLAN["categories"].items():
        assert all(set(PLAN["foreign"][n]) <= set(PLAN["parts"][c]) for n in about["exact"])
    jobs = mask_images.jobs_of(PLAN, {})
    assert len(jobs) == 16 and {"prompt": "a military hat, kepi", "seed": 2111, "hidden": "a military hat,", "arms": {"797.masked-0": None}} in jobs
    assert {"prompt": "a kepi", "seed": 2111, "arms": {"797.bare-0": None}} in jobs


def test_only_the_open_start_can_be_hidden(sampler):  # noqa: F811
    cond = sampler.text.encode(["a hat, top hat"])
    closed, count = rebuilt.hidden(sampler.text, cond, "a hat,")
    assert closed.embeds is cond.embeds and not closed.mask[0, :count].any() and torch.equal(closed.mask[0, count:], cond.mask[0, count:]) and cond.mask[0, :count].all()
    with pytest.raises(ValueError):
        rebuilt.hidden(sampler.text, closed, "a hat,")
    with pytest.raises(ValueError):
        rebuilt.hidden(sampler.text, cond, "a hat, top hat and many more words")


def test_run_checks_the_mask_and_packs(sampler, tiny, monkeypatch, tmp_path):  # noqa: F811
    from semantic_expansion import baseline

    _, folder, s = tiny
    sampler.manifest = lambda *a: {}
    monkeypatch.setattr(baseline, "Krea2Sampler", lambda *a, **k: sampler)
    monkeypatch.setattr(records, "validate", lambda _kind, row, *_: row)
    monkeypatch.setattr(mask_images, "EARLIER", {k: tmp_path / "earlier" for k in ("generic", "named")})
    at = {n: i for i, n in enumerate(s.names)}
    torch.save({f"2.stored-{i}": s.states[at[n], : s.counts[at[n]]].float() * s.std + s.mean for i, n in enumerate(("top hat", "big red cap"))}, tmp_path / "placed.pt")
    args = SimpleNamespace(minutes=5, states=tmp_path / "placed.pt", base=folder, weights="", text_encoder="", tokenizer="", vae="", device="cpu", out=tmp_path / "runs")
    known = {f"2.stored-{i}": ("a hat", n) for i, n in enumerate(("top hat", "big red cap"))}
    old = [{"prompt": p, "seed": 2111, "arms": {k: None}} for p, k in (("a hat", "2.generic"), ("a hat, top hat", "2.named-0"), ("a hat, big red cap", "2.named-1"))]
    assert flow_images.run(SimpleNamespace(**{**vars(args), "out": tmp_path}), SMALL, "earlier", lambda *_: old, known) == 0
    assert flow_images.run(args, SMALL, mask_images.RUN_ID, mask_images.jobs_of, known, mask_images.compare) == 0
    run = tmp_path / "runs" / mask_images.RUN_ID
    found = json.loads((run / "paths.json").read_text())
    assert "stop" not in found
    one = found["kinds"]["2.0"]
    check = one["checks, difference of the first velocity"]
    assert check["noise in the closed rows"] == check["sham: the full text again"] == 0 and check["closed rows cut out"] < 1e-4 < check["zeros in open rows are not a mask"]
    assert one["masked against named"]["first velocity"] > 1e-4 and one["masked against named"]["closing rows, projector"] == 0 and one["masked against named"]["name rows, projector"] == 0
    assert one["open text rows"]["named"] - one["open text rows"]["masked"] == one["masked tokens"] and all(one["every consumer has exactly the closed mask"].values())
    images = {r["prompt_id"] for r in records.load("image", run / "images.jsonl")}
    assert images == {"2.masked-0", "2.masked-1", "2.bare-0", "2.bare-1"}
    mask_images.pack(run, {k: tmp_path / "earlier" for k in ("generic", "named")}, tmp_path / "blind.zip", SMALL, 32)
    with zipfile.ZipFile(tmp_path / "blind.zip") as z:
        assert len([n for n in z.namelist() if n.endswith(".png")]) == 7


def test_a_leaking_mask_stops_the_run(sampler, monkeypatch):  # noqa: F811
    real = rebuilt.hidden
    monkeypatch.setattr(rebuilt, "hidden", lambda text, cond, leading: (cond, real(text, cond, leading)[1]))
    assert "stop" in mask_images.compare(sampler, None, {}, SMALL)


@pytest.mark.parametrize(("works", "verdict"), [(("masked", "bare"), "the separate category rows compete with the name"), (("bare",), "the category context limits the kinds, but not shown by its separate rows"), ((), "removing the category is not shown to help")])
def test_the_fixed_verdicts(works, verdict):
    key, one, two, three, four = {}, [], [], [], []
    for c, i, _, name in control_images.pairs(PLAN):
        for p in (*mask_images.PATHS, *(["generic"] if i == 0 else [])):
            image = f"i{len(key)}"
            key[image] = {"prompt_id": f"{c}.generic" if p == "generic" else f"{c}.{p}-{i}"}
            good = p in works or (p == "named" and name == "kepi")
            one.append({"image_id": image, "identity": name if good else None, "level": "probable" if good else "absent", "valid": good, "hybrid": False, "invented": False, "competing": False, "violation": False, "quality": "good"})
            two += [{"image_id": image, "target": n, "recognizable": "yes" if good and n == name else "no", "morphology": "correct" if good and n == name else "none", "partial": False} for n in PLAN["categories"][c]["exact"]]
            three.append({"image_id": image, "parts": {x: "absent" if good else "present" for x in PLAN["parts"][c]}})
            four.append({"image_id": image, "generic_features": "some", "scene": "kept"})
    out = mask_images.score(one, two, three, four, {"images": key}, PLAN)
    assert out["verdict"] == verdict and out["against the full text"]["bare"]["lost"] == ([] if "bare" in works else ["kepi"])
    assert out["paths"]["named"]["foreign generic parts"] == 12 and len(out["against the full text"]["masked"]["foreign parts gone"]) == (12 if "masked" in works else 0)
