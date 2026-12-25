"""Transplant of named image rows on a tiny random model. The tests say nothing about Krea 2."""

import json
import zipfile
from types import SimpleNamespace

import pytest
import torch

from semantic_expansion import contract, records
from semantic_expansion.slots import known_images as images
from tests.test_slot_rebuilt import sampler as plain_sampler  # noqa: F401
from tests.test_slot_variation import sampler  # noqa: F401

PLAN = json.loads(images.PLAN.read_text())
SMALL = {
    **PLAN,
    "categories": {n: {**a, "prompt": p} for (n, a), p in zip(PLAN["categories"].items(), ("a red hat", "a wild flower", "big red rose"))},
    "kinds": {n: {**a, "text": f"a small {w} lily"} for (n, a), w in zip(PLAN["kinds"].items(), ("wet", "blue", "red", "big", "wild", "wet blue", "red red", "big blue"))},
    "first_step": 1, "sites": {"a": 0, "b": 1}, "fixed_site": {"earlier": 0, "later": 1, "least_share": 0.5}, "blocks": [0, 1, 2], "subspace": {"components": 8, "sizes": [1, 4, 8]},
}  # fmt: skip


def test_the_plan_names_existing_references_and_kinds_that_the_rules_allow():
    contract.check_plan(PLAN["evaluation"])
    assert len(PLAN["kinds"]) * len(images.ARMS) == 24
    for source, prompt_id, seed, _ in images.references(PLAN).values():
        assert [r for r in records.load("image", images.RESULTS / source / "images.jsonl") if r["prompt_id"] == prompt_id and r["seed"] == seed]
    for a in PLAN["kinds"].values():
        assert a["text"].startswith(PLAN["categories"][a["category"]]["prompt"] + ", ")


def test_named_rows_behind_the_last_block_give_the_named_velocity(sampler):  # noqa: F811
    drawer = images.Drawer(sampler, SMALL)
    generic, named = drawer.text("a red hat"), drawer.text("a red hat small lily")
    with torch.no_grad():
        start = drawer.start(generic, 5)
        plain_v, _, plain = drawer.step(start, 1, generic, [0, 1, 2])
        named_v, _, tap = drawer.step(start, 1, named, [0, 1, 2])
        _, none, early = drawer.step(start, 1, named, [1], last=1)
        made, _, _ = drawer.step(start, 1, generic, [0, 1, 2], 2, images.replaced(tap.rows[2]))
        same, _, _ = drawer.step(start, 1, generic, (), 1, images.replaced(plain.rows[1]))
        middle, _, half = drawer.step(start, 1, generic, [0, 1, 2], 1, images.replaced(tap.rows[1]))
        total, _, _ = drawer.step(start, 1, generic, (), 1, images.added(tap.rows[1].float() - plain.rows[1].float()))
    assert none is None and torch.equal(early.rows[1], tap.rows[1])
    assert torch.equal(made, named_v) and torch.equal(same, plain_v) and torch.equal(total, middle)
    assert torch.equal(half.text[1], plain.text[1]) and torch.equal(half.rows[0], plain.rows[0]) and torch.equal(half.rows[1], tap.rows[1])
    assert not torch.equal(half.text[2], plain.text[2])
    found = images.along(half, plain, tap, (middle, plain_v, named_v), 1)
    assert found["part of the named change"]["block 1"] == pytest.approx(1) and set(found["cosine to the named change"]) == {"block 1", "block 2", "velocity"}
    assert not any(b._forward_hooks for b in sampler.transformer.transformer_blocks) and not sampler.transformer._forward_pre_hooks


def test_measures_of_a_known_difference():
    torch.manual_seed(0)
    states = torch.randn(16, 40)
    space = images.Space(states, "x", {"subspace": {"components": 8, "sizes": [1, 4, 8, 64]}})
    d = torch.randn(16, 1) @ space.v[:, 1:2].T
    share = space.share(d)
    assert share["components"] == [1, 4, 8] and share["own directions"] == pytest.approx([0, 1, 1], abs=1e-4) and share["random directions"][-1] < 0.8
    shape = images.shape_of(d, states, d, -d)
    assert shape["cosine to the first difference"] == pytest.approx(1) and shape["cosine to the previous difference"] == pytest.approx(-1)
    assert shape["effective rank of the varying part"] == pytest.approx(1, abs=1e-3)
    even = images.shape_of(torch.ones(16, 40), states, d, d)
    assert even["share of the spatial mean"] == pytest.approx(1) and even["effective share of the positions"] == pytest.approx(1)


def test_the_site_rule():
    assert images.fixed_site([0.5, 0.6, 0.1], PLAN) == 7 and images.fixed_site([0.4, 0.6, 0.1], PLAN) == 10


def budget(limit):
    return lambda _m, reserve: SimpleNamespace(elapsed=lambda: 0.0, longest=0.0, reserve=reserve, end=limit, started=0.0, note=lambda s: None)


def test_the_run_draws_every_arm_and_the_pack_adds_the_references(sampler, tmp_path, monkeypatch):  # noqa: F811
    monkeypatch.setattr(images.transfer, "Budget", budget(1000.0))
    assert images.run(SimpleNamespace(out=tmp_path, minutes=1.0), SMALL, sampler) == 0
    folder = tmp_path / images.RUN_ID
    rows = records.load("image", folder / "images.jsonl")
    assert len(rows) == 24 and all(r["status"] == "ok" for r in rows)
    checks, measures = (json.loads((folder / f"{n}.json").read_text()) for n in ("checks", "measures"))
    assert checks["fixed difference behind block"] in (0, 1) and all(len(m) == 3 and "difference" in m[2] for m in measures.values())
    assert measures["kepi.a"][1]["part of the named change"]["block 0"] == pytest.approx(1)
    from PIL import Image

    real, made = records.load, tmp_path / "earlier"

    def load(kind, path):
        found = real(kind, path)
        if images.RESULTS in path.parents:
            for r in found:
                f = made / path.parent.name / images.Path(r["path"]).name
                if not f.exists():
                    f.parent.mkdir(parents=True, exist_ok=True)
                    Image.new("RGB", (8, 8), (r["seed"] % 256, 0, 0)).save(f)
                r["sha256"] = images.hashlib.sha256(f.read_bytes()).hexdigest()
        return found

    monkeypatch.setattr(images.records, "load", load)
    images.pack(tmp_path, tmp_path / "blind.zip", SMALL, 32)
    with zipfile.ZipFile(tmp_path / "blind.zip") as z:
        assert sum(n.endswith(".png") for n in z.namelist()) == 24 + 15 and len(json.loads(z.read("open-last/references.json"))) == 3


def test_unmeasured_images_equal_measured_ones(sampler, tmp_path, monkeypatch):  # noqa: F811
    hashes = []
    for k, cost in enumerate((0.0, 1e6)):
        monkeypatch.setattr(images.transfer, "Budget", budget(1000.0))
        monkeypatch.setattr(images, "costs", lambda *_a, c=cost: {arm: (0.0, c) for arm in images.ARMS})
        images.run(SimpleNamespace(out=tmp_path / str(k), minutes=1.0), SMALL, sampler)
        folder = tmp_path / str(k) / images.RUN_ID
        hashes.append([r["sha256"] for r in records.load("image", folder / "images.jsonl")])
        assert ("difference" in json.loads((folder / "measures.json").read_text())["kepi.a"][1]) == (cost == 0)
    assert hashes[0] == hashes[1]


def labels(hits):
    """``hits``: the number of kinds that each path shows."""
    key, told = {"images": {}}, []
    paths = [f"generic.{c}" for c in PLAN["categories"]] + [f"{n}.{p}" for n in PLAN["kinds"] for p in ("named", *images.ARMS)]
    order = list(PLAN["kinds"])
    for i, p in enumerate(paths):
        key["images"][f"img{i:03d}"] = {"prompt_id": p}
        head, _, arm = p.partition(".")
        category = arm if head == "generic" else PLAN["kinds"][head]["category"]
        for n, a in PLAN["kinds"].items():
            if a["category"] == category:
                yes = head == n and order.index(n) < hits.get(arm, 8)
                told.append({"image_id": f"img{i:03d}", "target": a["target"], "recognizable": "yes" if yes else "no", "morphology": "correct", "hybrid": False, "default_present": "no", "quality": "good"})
    return told, key


def test_the_fixed_rule():
    told, key = labels({"a": 2, "b": 5, "c": 3})
    out = images.score(told, [], key, PLAN)
    assert out["verdict"] == {"a": "fails", "b": "works", "c": "partial"} and len(out["eligible"]) == 8
    told, key = labels({"named": 4, "a": 8, "b": 8, "c": 8})
    assert images.score(told, [], key, PLAN)["verdict"]["b"].startswith("undecided")
