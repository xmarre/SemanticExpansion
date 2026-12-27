"""Extra text rows and response directions on a tiny random model. The tests say nothing about Krea 2."""

import json
import math
import zipfile
from types import SimpleNamespace

import pytest
import torch
from diffusers import Krea2Transformer2DModel

from semantic_expansion import contract, records
from semantic_expansion.backends import krea2
from semantic_expansion.slots import response, variation
from semantic_expansion.slots import response_images as images
from tests.test_slot_rebuilt import sampler as plain_sampler  # noqa: F401
from tests.test_slots import FUSION

PLAN = json.loads(images.PLAN.read_text())
WORDS = ("red rose", "blue rose", "wet lily", "small lily", "wild rose", "big lily", "red lily", "blue lily", "wet rose", "small rose", "wild", "big big rose")
SMALL = {
    **PLAN,
    "categories": {n: {**a, "prompt": p, "names": list(WORDS)} for (n, a), p in zip(PLAN["categories"].items(), ("wild flower", "a red hat"))},
    "unrelated": ["old cup", "new cup", "flat pan", "deep pan", "pan"], "category_words": 12, "semantic_seeds": [1, 2], "first_step": 1, "sketch": {"probes": 6, "keep": 3, "step": 0.05},
    "strength": {**PLAN["strength"], "velocity": 0.001, "common": 0.001, "least": 0.0},  # a tiny model hardly reads its text
}  # fmt: skip


@pytest.fixture
def sampler(plain_sampler):  # noqa: F811
    torch.manual_seed(3)
    plain_sampler.transformer = Krea2Transformer2DModel(**{**FUSION, "num_layers": 3}).eval()
    with torch.no_grad():
        for p in plain_sampler.transformer.parameters():
            if p.ndim == 2 and p.shape[0] in (2, 6):  # the modulation tables start at zero, which closes every gate
                p.normal_(std=0.5)
    plain_sampler.config = krea2.SamplingConfig(steps=4, guidance=0.0, mu=1.15, width=64, height=64)
    return plain_sampler


@pytest.fixture
def category(sampler):
    model = response.Model(sampler.transformer, sampler.config, sampler.dtype, sampler.device)
    with torch.no_grad():
        return images.Category(sampler, model, "hat", SMALL)


def test_the_plan_reuses_generic_images_and_fixes_two_arms():
    contract.check_plan(PLAN["evaluation"])
    assert len(PLAN["categories"]) * len(PLAN["semantic_seeds"]) * len(images.ARMS) == 16
    for a in PLAN["categories"].values():
        ref = a["references"]
        found = [r["seed"] for r in records.load("image", images.RESULTS / ref["source"] / "images.jsonl") if r["prompt_id"] == ref["prompt_id"] and r["seed"] in ref["seeds"]]
        assert sorted(found) == ref["seeds"] and a["seed"] in found
        assert len(set(a["names"])) == len(a["names"]) and not set(a["names"]) & set(PLAN["unrelated"])


def test_split_copies_change_nothing_and_plain_copies_do(category):
    c = category
    assert c.copies.count == 3
    checks = c.exactness()
    assert max(checks[k] for k in ("padding removed", "mask of zeros, other attention kernel", "copies with split weight, against the unmodified model")) < 1e-5
    assert checks["copies without the split, against the mask of zeros"] > 1e-4
    assert checks["effective weight of each half"] == pytest.approx(0.5)


def test_the_sketch_finds_the_leading_singular_vectors(category):
    c = category
    r, d = c.copies.count, c.copies.base.shape[1]
    s = response.Sketch(c.model, c.start, c.sigmas[1], c.copies, 12, 3, 0.01, "x")
    full = torch.autograd.functional.jacobian(lambda x: c.model.velocity(c.start, c.sigmas[1], c.copies.rows(x), c.copies.bias()), torch.zeros(r, d)).reshape(-1, r * d)
    _, values, v = torch.linalg.svd(full.float(), full_matrices=False)
    torch.testing.assert_close(s.s[:3], values[:3], rtol=0.05, atol=0)
    assert float((v[:3] @ s.v).square().sum()) / 3 > 0.9
    assert s.report["vector-Jacobian products against finite differences"]["cosine"] > 0.98
    # A copy and its original have the same gradient: to first order the extra row is no new direction.
    assert s.report["copies against originals, largest relative difference of the gradient"] < 1e-3
    again = response.Sketch(c.model, c.start, c.sigmas[1], c.copies, 12, 3, 0.01, "x", checkpoint=True)
    torch.testing.assert_close(again.s, s.s, rtol=1e-3, atol=1e-6)
    assert all(p.grad is None and not p.requires_grad for p in c.sampler.transformer.parameters())


def test_both_arms_share_coefficients_and_row_lengths():
    v = torch.linalg.qr(torch.randn(3 * 40, 4))[0]
    a, b = response.choice(v, 1, 3), response.choice(v, 2, 3)
    r = response.random_like(a, 1, 4, "x")
    assert float(a.norm()) == pytest.approx(1) and not torch.allclose(a, b) and torch.equal(a, response.choice(v, 1, 3))
    torch.testing.assert_close(a.norm(dim=1), r.norm(dim=1))
    assert abs(float((a * r).sum())) < 0.5
    assert not torch.equal(response.coefficients(1, 4), torch.randn(4, generator=torch.Generator().manual_seed(1)))


def test_a_known_direction_is_found_and_scored():
    torch.manual_seed(0)
    r, d = 2, 64
    base = torch.randn(4, d)
    copies = response.Copies(base, slice(1, 3))
    plane = torch.linalg.qr(torch.randn(r * d, 3))[0]
    sketch = SimpleNamespace(v=plane, b=torch.diag(torch.tensor([3.0, 2, 1])) @ plane.T)
    inside = lambda n: {f"{n}{i}": copies.base + copies.scale * (plane @ torch.randn(3)).view(r, d) for i in range(8)}
    outside = {f"o{i}": copies.base + torch.randn(r, d) for i in range(6)}
    others = [torch.randn(2, d) for _ in range(12)]
    found = response.content(sketch, copies, inside("n"), outside, others, "x")
    kinds = found["whole"]["between kinds"]
    assert kinds["response"]["median"] == pytest.approx(1, abs=1e-4) and kinds["random"]["median"] < 0.2 and kinds["the other kinds"]["median"] > 0.99
    assert found["by row"]["between kinds"]["response"]["median"] == pytest.approx(1, abs=1e-4)
    assert found["whole"]["between unrelated objects"]["response"]["median"] < 0.2
    reading = response.reading(found["whole"], PLAN["subspace_limits"])
    assert reading["holds differences between kinds"] and reading["specific to the category"]
    longer = {**inside("m"), "long": torch.randn(3, d), "longer": torch.randn(3, d)}
    assert response.content(sketch, copies, longer, outside, others, "x")["by row"]["between kinds"]["response"]["n"] == 28 + 1
    limits = response.Range(torch.cat(others), copies)
    assert limits.of(torch.zeros(r, d))["cosine to the nearest natural row"][0] < 1 and limits.of(1e3 * plane[:, 0].view(r, d))["rows outside the natural range"] == 2


def test_the_common_strength_is_what_every_direction_reaches():
    gains = {"a": 1.0, "r": 0.05}
    target, found = images.calibrate(lambda k, s: gains[k] * s, gains, PLAN)
    assert target == pytest.approx(0.2) and found["a"]["scale"] == pytest.approx(0.2, rel=1e-3) and found["r"]["scale"] == pytest.approx(4.0)
    target, found = images.calibrate(lambda k, s: {"a": 1.0, "r": 0.01}[k] * s, gains, PLAN)
    assert target == 0.15 and found["a"]["scale"] == pytest.approx(0.15, rel=1e-3) and found["r"]["scale"] == 4.0
    target, found = images.calibrate(lambda k, s: {"a": 1.0, "r": 0.2}[k] * s, gains, PLAN)
    assert target == 0.25 and found["r"]["scale"] == pytest.approx(1.25)


@pytest.mark.parametrize("exact", [True, False])
def test_a_run_draws_all_images_and_packs_blind_copies(sampler, tmp_path, monkeypatch, exact):
    monkeypatch.setattr(images.transfer, "Budget", lambda minutes, reserve: SimpleNamespace(end=300.0, started=0.0, reserve=reserve, elapsed=lambda: 1.0))
    train = [f"a {x} {y}" for x in ("dark", "light", "round", "tall") for y in ("box", "door", "lamp", "chair", "road")]
    monkeypatch.setattr(images.relations, "load", lambda _: [{"prompt": p, "split": "train"} for p in train])
    monkeypatch.setattr(images.residual, "reserved", lambda _: {0})
    plan = SMALL if exact else {**SMALL, "zero": {"velocity": -1.0}}
    args = SimpleNamespace(minutes=5.0, out=tmp_path)
    assert images.run(args, plan, sampler) == 0
    run_dir = tmp_path / images.RUN_ID
    rows = records.load("image", run_dir / "images.jsonl")
    assert len(rows) == (8 if exact else 6) and all(r["status"] == "ok" for r in rows)
    measures = json.loads((run_dir / "measures.json").read_text())
    strength = json.loads((run_dir / "strength.json").read_text())
    for key, m in measures.items():
        name, _, rest = key.partition(".")
        if not rest.startswith("zero"):
            assert m["steps"][0]["velocity change"] == pytest.approx(strength[name]["common velocity change"], rel=0.35)
            assert len([s for s in m["steps"] if "velocity change" in s]) == 3
    held = json.loads((run_dir / "subspaces.json").read_text())
    assert set(held) == set(plan["categories"]) and "reading, by row" in held["hat"]

    monkeypatch.setattr(images.variation_images, "RESULTS", tmp_path / "earlier")
    for name, a in plan["categories"].items():
        ref = a["references"]
        for seed in ref["seeds"]:
            source = tmp_path / images.RUN_ID / rows[0]["path"]
            file = tmp_path / "old" / f"{name}-{seed}.png"
            file.parent.mkdir(exist_ok=True)
            file.write_bytes(source.read_bytes() + bytes(seed % 7 + 1))
            folder = tmp_path / "earlier" / ref["source"]
            folder.mkdir(parents=True, exist_ok=True)
            row = {**rows[0], "image_id": f"{name}.{seed}", "prompt_id": ref["prompt_id"], "seed": seed, "path": f"images/{file.name}", "sha256": images.hashlib.sha256(file.read_bytes()).hexdigest()}
            records.append("image", folder / "images.jsonl", [row])
    images.pack(tmp_path, tmp_path / "blind.zip", plan, 32)
    with zipfile.ZipFile(tmp_path / "blind.zip") as z:
        assert len([n for n in z.namelist() if n.endswith(".png")]) == len(rows) + 7
    assert images.variation_images.RUN_ID != images.RUN_ID


def test_a_run_that_cannot_fit_draws_nothing(sampler, tmp_path, monkeypatch):
    monkeypatch.setattr(images.transfer, "Budget", lambda minutes, reserve: SimpleNamespace(end=5.0, started=0.0, reserve=reserve, elapsed=lambda: 1.0))
    monkeypatch.setattr(images.relations, "load", lambda _: [{"prompt": f"a box {i}", "split": "train"} for i in range(12)])
    monkeypatch.setattr(images.residual, "reserved", lambda _: set())
    assert images.run(SimpleNamespace(minutes=5.0, out=tmp_path), SMALL, sampler) == 1
    assert not (tmp_path / images.RUN_ID / "images.jsonl").exists() and "needs" in (tmp_path / images.RUN_ID / "stop.json").read_text()


def test_the_verdict():
    def label(image, kinds, **more):
        return {"image_id": image, "kinds": [{"name": k, "level": "confirmed", "valid": True} for k in kinds], "in_category": "yes", "hybrid": False, "invented": False, "morphology": "correct", "quality": "good", **more}

    ids, labels = {}, []

    def add(prompt_id, kinds, **more):
        image = f"img{len(ids):03d}"
        ids[image] = {"prompt_id": prompt_id}
        labels.append(label(image, kinds, **more))

    for n, usual in (("plants", "bird of paradise"), ("hat", "peaked cap")):
        for s in PLAN["categories"][n]["references"]["seeds"]:
            add(f"{n}.generic.s{s}", [usual])
        for s in range(1, 5):
            add(f"{n}.a{s}", [["kepi", "beret", "shako", usual][s - 1]])
            add(f"{n}.r{s}", [usual if s > 1 else "beret"])
    out = images.score(labels, [], {"images": ids}, PLAN)
    assert out["verdict"] == "success" and out["new kinds"] == {"a": 6, "r": 2} and out["categories opened"] == {"a": 2, "r": 0}
    assert images.verdict({"a": 1, "r": 0}, {"a": 0, "r": 0}, {"a": 8, "r": 8}, {"a": 8, "r": 8}, 2) == "failure"
    assert images.verdict({"a": 3, "r": 2}, {"a": 1, "r": 0}, {"a": 8, "r": 8}, {"a": 8, "r": 8}, 2) == "partial"
    assert images.verdict({"a": 9, "r": 0}, {"a": 2, "r": 0}, {"a": 4, "r": 4}, {"a": 4, "r": 4}, 2).startswith("undecided")
    assert math.isclose(images.toward([(1.0, 0.1), (2.0, 0.2)], 0.25, 3.0), 2.5)
    assert variation.stream("semantic rows", 1).initial_seed() != variation.stream("semantic", 1).initial_seed()
