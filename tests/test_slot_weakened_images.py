"""Saved codes under a weakened category, on a tiny random model and artificial labels."""

import json
import zipfile
from types import SimpleNamespace

import pytest
import torch

from semantic_expansion import records
from semantic_expansion.slots import attenuation, clean_images, flow_images
from semantic_expansion.slots import weakened_images as images
from tests.test_slot_rebuilt import sampler  # noqa: F401
from tests.test_slot_rebuilt_wide import tiny  # noqa: F401

PLAN = json.loads(clean_images.PLAN.read_text())
GEOMETRY = json.loads((images.EARLIER / "geometry.json").read_text())
CODES = ("flow-0", "flow-1", "flow-2", "random-0", "random-1", "random-2", "linear", "exact-0", "exact-1")


def test_the_jobs_are_the_coded_jobs_of_the_earlier_run():
    states = {f"{c}.{k}": 0 for c in PLAN["categories"] for k in CODES}
    old = [r for r in records.load("image", images.EARLIER / "images.jsonl") if ".generic" not in r["prompt_id"]]
    new = [(k, j["seed"], len(j["arms"]), i) for j in images.jobs_of(PLAN, states) for i, k in enumerate(j["arms"])]
    assert sorted(new) == sorted((r["prompt_id"], r["seed"], r["batch_size"], r["batch_index"]) for r in old) and len(new) == 36


def test_run_and_pack(sampler, tiny, monkeypatch, tmp_path):  # noqa: F811
    from semantic_expansion import baseline

    _, folder, s = tiny
    sampler.manifest = lambda *a: {}
    monkeypatch.setattr(baseline, "Krea2Sampler", lambda *a, **k: sampler)
    monkeypatch.setattr(records, "validate", lambda _kind, row, *_: row)
    at = {n: i for i, n in enumerate(s.names)}
    plan = {**PLAN, "categories": {"2": {"domain": "x", "split": "near", "prompt": "a hat", "exact": ["top hat", "big red cap"]}}}
    natural = lambda i: s.states[i, : s.counts[i]].float() * s.std + s.mean  # noqa: E731
    exact = natural(at["top hat"])
    states = {f"2.{k}": exact.repeat(2, 1)[:4] + 0.01 * i for i, k in enumerate(CODES)} | {"2.stored-0": exact, "2.stored-1": natural(at["big red cap"])}
    torch.save(states, tmp_path / "placed.pt")
    args = SimpleNamespace(minutes=5, out=tmp_path / "runs", states=tmp_path / "placed.pt", base=folder, weights="", text_encoder="", tokenizer="", vae="", device="cpu")
    assert flow_images.run(args, plan, images.RUN_ID, images.jobs_of, {"2.stored-0": ("a hat", "top hat")}, images.compare) == 0
    run = tmp_path / "runs" / images.RUN_ID
    one = json.loads((run / "paths.json").read_text())["categories"]["2"]
    assert one["weakened rows"] == [0, 3] and one["code rows"] == [[3, 7]] * 5 and one["code rows arrive as saved"] and one["code rows without a bias"] and one["refiner"] == 0
    rows = records.load("image", run / "images.jsonl")
    assert len(rows) == 9
    # The pack joins both runs. The copies here stand for all 84 images.
    fake = [{**rows[0], "prompt_id": f"{c}.{k}", "seed": seed} for c in PLAN["categories"] for k, seed in [(k, 2111) for k in CODES] + [("generic", 2111 + i) for i in range(3)]]
    fake = [{**r, "seed": 2111 + int(r["prompt_id"][-1])} if "flow" in r["prompt_id"] or "random" in r["prompt_id"] else r for r in fake]
    (run / "images.jsonl").write_text("".join(json.dumps(r) + "\n" for r in fake if "generic" not in r["prompt_id"] and (r["prompt_id"], r["seed"]) not in images.MISSING))
    other = tmp_path / "runs" / f"{images.SOURCE}.turbo" / rows[0]["path"]
    other.parent.mkdir(parents=True)
    other.write_bytes((run / rows[0]["path"]).read_bytes())
    monkeypatch.setattr(images, "EARLIER", tmp_path)
    (tmp_path / "images.jsonl").write_text("".join(json.dumps(r) + "\n" for r in fake))
    images.pack(tmp_path / "runs", tmp_path / "blind.zip", PLAN, GEOMETRY, 16)
    with zipfile.ZipFile(tmp_path / "blind.zip") as z:
        targets = json.loads(z.read("open-last/targets.json"))
        assert len([n for n in z.namelist() if n.endswith(".png")]) == 80 and len(targets) == 68 and list(targets.values()).count("kepi") >= 2


def test_a_wrong_operation_stops_the_run(sampler, monkeypatch):  # noqa: F811
    real = attenuation.bias
    monkeypatch.setattr(attenuation, "bias", lambda mask, rows, _gain, text, dtype: real(mask, rows, 1.0, text, dtype))
    plan = {**PLAN, "categories": {"2": {"prompt": "a hat", "exact": ["x", "y"]}}}
    width = sampler.transformer.config.text_hidden_dim
    assert "stop" in images.compare(sampler, None, {f"2.{k}": torch.randn(4, width) for k in CODES}, plan)


def result(full, weak, exact=(2, 6)):
    """``full`` and ``weak``: the kinds of three draws of flow and random and one of the anchor, the same in every category."""
    key, one, two = {}, [], []
    for n, c in enumerate(PLAN["categories"]):
        for strength, given, good in ((images.FULL, full, exact[0]), (images.WEAK, weak, exact[1])):
            drawn = [(f"{a}-{i}", 2111 + i, given[a][i]) for a in ("flow", "random") for i in range(3)] + [("linear", 2111, given["linear"])]
            drawn += [(f"exact-{i}", 2111, "own" if 2 * n + i < good else None) for i in range(2)]
            drawn += [("generic", 2111 + i, "g") for i in range(3)] if strength == images.FULL else []
            for code, seed, kind in drawn:
                if strength == images.WEAK and (f"{c}.{code}", seed) in images.MISSING:
                    continue
                image = f"i{len(key)}"
                key[image] = {"prompt_id": f"{c}.{code}.s{seed}.{strength}"}
                one.append({"image_id": image, "identity": kind, "level": "confirmed" if kind else "absent", "valid": bool(kind), "hybrid": False, "invented": False, "defect": False, "in_category": "yes", "morphology": "correct", "quality": "good"})
                if code != "generic":
                    two.append({"image_id": image, "recognizable": "yes" if kind == "own" else "no", "morphology": "correct" if kind == "own" else "none"})
    return images.score(one, two, {"images": key}, PLAN, GEOMETRY)


NONE = {"flow": [None] * 3, "random": [None] * 3, "linear": None}


@pytest.mark.parametrize(("weak", "exact", "verdict"), [
    ({"flow": ["a", "b", "c"], "random": ["a", None, None], "linear": "a"}, (2, 6), "the weakening helps the learned direction more"),
    ({"flow": ["a", "b", "c"], "random": ["a", "b", "c"], "linear": "a"}, (2, 6), "both directions add kinds"),
    ({"flow": ["a", None, None], "random": ["a", None, None], "linear": "a"}, (2, 5), "the weakening shows what the linear anchor holds"),
    (NONE, (2, 5), "the exact codes work, the selector codes do not"),
    ({"flow": ["a", "b", "c"], "random": [None] * 3, "linear": "a"}, (2, 4), "the exact control fails"),
    ({"flow": ["a", "b", "c"], "random": [None] * 3, "linear": "a"}, (4, 6), "the exact control fails"),
    ({"flow": ["a", "b", "c"], "random": ["a", "a", None], "linear": "a"}, (2, 6), "undecided, it depends on the missing images")])  # fmt: skip
def test_the_fixed_verdicts(weak, exact, verdict):
    out = result(NONE, weak, exact)
    assert out["verdict"].startswith(verdict) and out["exact control"]["recognizable"] == exact[1]
    assert out["arms"]["flow"]["pairs"] == 10 and len(out["matched seed"]["weak"]["flow"]) == 4
