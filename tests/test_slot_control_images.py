"""The three paths from a name to an image, on a tiny random model."""

import json
import zipfile
from types import SimpleNamespace

import pytest
import torch

from semantic_expansion import contract, records
from semantic_expansion.slots import clean_images, control_images, flow_images
from tests.test_slot_rebuilt import sampler  # noqa: F401
from tests.test_slot_rebuilt_wide import tiny  # noqa: F401

PLAN = json.loads(control_images.PLAN.read_text())
SMALL = {**PLAN, "categories": {"2": {"domain": "x", "split": "near", "prompt": "a hat", "exact": ["top hat", "big red cap"]}}}


def test_the_plan_repeats_the_earlier_kinds_and_seed():
    contract.check_plan(PLAN["evaluation"])
    assert PLAN["categories"] == json.loads(clean_images.PLAN.read_text())["categories"] and PLAN["evaluation"]["image_seeds"] == [2111]
    jobs = control_images.jobs_of(PLAN, {f"{c}.stored-{i}": 0 for c, i, _, _ in control_images.pairs(PLAN)})
    assert sorted(k for j in jobs for k in j["arms"]) == sorted(f"{c}.{p}-{i}" for c, i, _, _ in control_images.pairs(PLAN) for p in ("named", "stored"))
    assert {"a military hat, kepi", "a military hat"} <= {j["prompt"] for j in jobs}


def test_run_compares_the_paths_and_packs_all_images(sampler, tiny, monkeypatch, tmp_path):  # noqa: F811
    from semantic_expansion import baseline

    _, folder, s = tiny
    sampler.manifest = lambda *a: {}
    monkeypatch.setattr(baseline, "Krea2Sampler", lambda *a, **k: sampler)
    monkeypatch.setattr(records, "validate", lambda _kind, row, *_: row)
    monkeypatch.setattr(control_images, "EARLIER", tmp_path / "earlier")
    at = {n: i for i, n in enumerate(s.names)}
    exact = [s.states[at[n], : s.counts[at[n]]].float() * s.std + s.mean for n in ("top hat", "big red cap")]
    states = {"2.stored-0": exact[0], "2.stored-1": exact[1], "2.exact-0": exact[0].repeat(2, 1), "2.exact-1": exact[1] + 1.0}
    torch.save(states, tmp_path / "placed.pt")
    args = SimpleNamespace(minutes=5, states=tmp_path / "placed.pt", base=folder, weights="", text_encoder="", tokenizer="", vae="", device="cpu", out=tmp_path / "runs")
    old = [{"prompt": "a hat", "seed": 2111, "arms": {f"2.exact-{i}": (states[f"2.exact-{i}"], None) for i in range(2)}}, {"prompt": "a hat", "seed": 2111, "arms": {"2.generic": None}}]
    assert flow_images.run(SimpleNamespace(**{**vars(args), "out": tmp_path}), SMALL, "earlier", lambda *_: old, {"2.stored-0": ("a hat", "top hat")}) == 0
    known = {f"2.stored-{i}": ("a hat", n) for i, n in enumerate(("top hat", "big red cap"))}
    assert flow_images.run(args, SMALL, control_images.RUN_ID, control_images.jobs_of, known, control_images.compare) == 0
    run = tmp_path / "runs" / control_images.RUN_ID
    found = json.loads((run / "paths.json").read_text())["2.0"]
    assert found["tokens"]["the full text starts with the prompt and the comma"] and found["tokens"]["name tokens as stored"] and found["same mask, named and stored"]
    # The encoder is causal: the full text and the placed states differ in the closing rows only.
    for place in ("projector",):
        row = found[f"behind the {place}"]["stored against named"]
        assert row["prompt and comma"] < 1e-5 < row["closing rows"] and found["name rows, stored against named"][place] < 1e-4
    assert found["encoder states, stored against named"]["prompt and comma"] < 1e-5 and found["name rows, reader"]["rows"] == 4 and found["active rows"]["reader"] == found["active rows"]["named"] + 2
    assert min(found["name rows, reader"]["best cosine of each exact row"]) > 0.99
    digest = control_images.pack(run, tmp_path / "earlier", tmp_path / "blind.zip", SMALL, 32)
    with zipfile.ZipFile(tmp_path / "blind.zip") as z:
        assert len([n for n in z.namelist() if n.endswith(".png")]) == 7 and z.read("key.sha256").decode().strip() == digest
        generic = json.loads(z.read("open-last/references.json"))["a hat"]
    assert json.loads((run / "key.json").read_text())["images"][generic]["prompt_id"] == "2.generic"


def rows(shown):
    key, first, second, third = {}, [], [], []
    for c, i, _, name in control_images.pairs(PLAN):
        for p in (*control_images.PATHS, *(["generic"] if i == 0 else [])):
            image = f"i{len(key)}"
            key[image] = {"prompt_id": f"{c}.generic" if p == "generic" else f"{c}.{p}-{i}", "seed": 2111}
            word = "no" if p == "generic" else shown(c, i, p)
            first.append({"image_id": image, "identity": name if word == "yes" else None, "level": "probable" if word == "yes" else "absent", "valid": word == "yes", "hybrid": p == "stored", "invented": False, "competing": False, "violation": False, "quality": "good"})
            second += [{"image_id": image, "target": n, "recognizable": word if n == name else "no", "morphology": "correct" if word == "yes" else "none", "partial": word == "partly"} for n in PLAN["categories"][c]["exact"]]
            if p != "generic":
                third.append({"image_id": image, "generic_features": "some", "scene": "kept"})
    return control_images.score(first, second, third, {"images": key}, PLAN)


@pytest.mark.parametrize(("fails", "verdict"), [((), "no single place of loss, see each kind"), (("reader",), "the reader loses kinds"), (("reader", "stored"), "the placed states lose kinds"), (control_images.PATHS, "the full text mostly fails, so the prompts or kinds limit all paths")])
def test_the_fixed_verdicts(fails, verdict):
    out = rows(lambda c, i, p: "partly" if p in fails else "yes")
    assert out["verdict"] == verdict
    # Recognizable and correct are separate: a hybrid never counts for the strict value.
    assert out["paths"]["stored"]["strict"] == 0 and out["paths"]["named"]["strict"] == (0 if "named" in fails else 8)
    assert out["paths"]["reader"]["partial transfer"] == (8 if "reader" in fails else 0) and out["paths"]["generic"]["recognizable"] == 0
