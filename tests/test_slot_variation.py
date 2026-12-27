"""Seeded change of image rows on a tiny random model. The tests say nothing about Krea 2."""

import json
import zipfile
from types import SimpleNamespace

import pytest
import torch
from diffusers import Krea2Transformer2DModel

from semantic_expansion import contract, records
from semantic_expansion.backends import krea2
from semantic_expansion.slots import variation
from semantic_expansion.slots import variation_images as images
from tests.test_slot_rebuilt import sampler as plain_sampler  # noqa: F401
from tests.test_slots import FUSION

PLAN = json.loads(images.PLAN.read_text())
SMALL = {**PLAN, "site": {"block": 1, "first_step": 1}, "field": {"components": 4, "exponent": 1.5}, "semantic_seeds": [1, 2]}


@pytest.fixture
def sampler(plain_sampler):  # noqa: F811
    torch.manual_seed(3)
    plain_sampler.transformer = Krea2Transformer2DModel(**{**FUSION, "num_layers": 3}).eval().to(torch.bfloat16)
    plain_sampler.config = krea2.SamplingConfig(steps=4, guidance=0.0, mu=1.15, width=64, height=64)
    plain_sampler.dtype = torch.bfloat16
    encode = plain_sampler.text.encode

    def half(texts):
        c = encode(texts)
        return krea2.TextConditioning(c.embeds.to(torch.bfloat16), c.mask)

    plain_sampler.text = SimpleNamespace(encode=half)
    return plain_sampler


def category(sampler):
    with torch.no_grad():
        return images.Category(sampler, "hat", {**SMALL, "categories": {"hat": {"prompt": "a red hat", "seed": 5}}})


def test_the_plan_reuses_generic_images_at_the_same_noise():
    contract.check_plan(PLAN["evaluation"])
    assert len(PLAN["categories"]) * len(PLAN["semantic_seeds"]) * len(PLAN["arms"]) == 36
    for a in PLAN["categories"].values():
        ref = a["references"]
        found = [r["seed"] for r in records.load("image", images.RESULTS / ref["source"] / "images.jsonl") if r["prompt_id"] == ref["prompt_id"] and r["seed"] in ref["seeds"]]
        assert sorted(found) == ref["seeds"] and a["seed"] in found
    assert PLAN["site"]["first_step"] == 2


def test_the_choice_does_not_depend_on_sign_order_or_rotation():
    torch.manual_seed(0)
    h = torch.randn(16, 40)
    v, s = variation.basis(h, 6)
    torch.testing.assert_close(v.T @ v, torch.eye(6), atol=1e-5, rtol=0)
    torch.testing.assert_close(s, torch.linalg.svdvals(h - h.mean(0))[:6], atol=1e-4, rtol=1e-4)
    d = variation.direction(variation.fields(1, 16, v, s, 1.5), v, 3.0)
    assert float(d.norm()) == pytest.approx(3.0)
    order, sign = torch.randperm(6), torch.tensor([1.0, -1, 1, -1, -1, 1])
    w = (v * sign)[:, order]
    torch.testing.assert_close(variation.direction(variation.fields(1, 16, w, s[order], 1.5), w, 3.0), d, atol=1e-5, rtol=1e-4)
    equal, turn = torch.ones(6), torch.linalg.qr(torch.randn(6, 6))[0]
    a, b = (variation.direction(variation.fields(1, 16, x, equal, 1.5), x, 3.0) for x in (v, v @ turn))
    torch.testing.assert_close(a, b, atol=1e-5, rtol=1e-4)


def test_random_directions_keep_size_rank_and_spatial_spectrum():
    torch.manual_seed(0)
    v, s = variation.basis(torch.randn(16, 40), 6)
    r = variation.random_basis(40, 6, "x")
    w = variation.fields(1, 16, v, s, 1.5)
    own, other = variation.direction(w, v, 1.0), variation.direction(w, r, 1.0)
    torch.testing.assert_close(torch.linalg.svdvals(own), torch.linalg.svdvals(other), atol=1e-5, rtol=1e-4)
    power = lambda d: torch.fft.fft2(d.view(4, 4, -1), dim=(0, 1)).abs().square().sum(-1)
    torch.testing.assert_close(power(own), power(other), atol=1e-5, rtol=1e-4)
    assert torch.equal(variation.random_basis(40, 6, "x"), r) and not torch.allclose(variation.random_basis(40, 6, "y"), r)
    assert not torch.allclose(variation.fields(2, 16, v, s, 1.5), w)


def test_the_low_pass_keeps_the_mean_and_weakens_fine_structure():
    noise = torch.randn(8, 8, 3, generator=torch.Generator().manual_seed(0))
    made = torch.fft.fft2(variation.coherent(noise, 2.0), dim=(0, 1)) / torch.fft.fft2(noise, dim=(0, 1))
    assert made[0, 0].abs().tolist() == pytest.approx([1.0] * 3, abs=1e-4)
    assert made[0, 1].abs().tolist() == pytest.approx([0.25] * 3, abs=1e-4)


def test_only_image_rows_change_and_the_mean_shrinks(sampler):
    c = category(sampler)
    seen = []
    hook = sampler.transformer.transformer_blocks[2].register_forward_pre_hook(lambda _m, a: seen.append(a[0].float().clone()))
    d = c.field(1, "own")
    with torch.no_grad():
        plain, _ = c.step(c.start, c.first)
        zero, _ = c.step(c.start, c.first, variation.Change(d, 0.0, 1.0))
        weak, _ = c.step(c.start, c.first, variation.Change(None, 0.0, 0.5))
        c.step(c.start, c.first, variation.Change(d, 0.5, 1.0))
    hook.remove()
    assert torch.equal(plain, zero) and torch.equal(plain, c.plain) and not torch.equal(weak, plain)
    text = c.cond.mask.shape[1]
    assert all(torch.equal(x[:, :text], seen[0][:, :text]) for x in seen)
    a, b, m = (x[0, text:] for x in (seen[0], seen[2], seen[3]))
    torch.testing.assert_close(b.mean(0), a.mean(0) / 2, atol=0.02, rtol=0.02)
    torch.testing.assert_close(b - b.mean(0), a - a.mean(0), atol=0.03, rtol=0.03)
    torch.testing.assert_close(m - a, 0.5 * d, atol=0.03, rtol=0.03)
    assert not sampler.transformer._forward_pre_hooks and not any(x._forward_hooks for x in sampler.transformer.transformer_blocks)


def test_steps_from_the_shared_state_equal_one_complete_sampling(sampler):
    c = category(sampler)
    with torch.no_grad():
        latents = c.start
        for i in c.steps:
            _, latents = c.step(latents, i, variation.Change(c.field(1, "own"), 0.0, 1.0))
        whole = krea2.denoise(sampler.transformer, krea2.initial_noise([5], sampler.config, sampler.dtype, "cpu"), sampler.config.sigmas(), sampler.config, c.cond)
    assert torch.equal(latents, whole)


def test_match_finds_the_scale():
    x, seen = variation.match(lambda s: 0.8 * s**1.3, 0.25, 0.3, 0.01, 2.0, 3)
    assert 0.8 * x**1.3 == pytest.approx(0.25, rel=0.02) and len(seen) == 3
    assert variation.match(lambda _s: 1e-6, 0.25, 0.3, 0.01, 2.0, 2)[0] == 2.0


def test_the_run_draws_all_arms_and_the_pack_adds_the_earlier_images(sampler, tmp_path, monkeypatch):
    plan = {**SMALL, "categories": {n: {**a, "prompt": p} for (n, a), p in zip(PLAN["categories"].items(), ("a red hat", "a wild flower", "big red rose"))}}
    monkeypatch.setattr(images.transfer, "STARTED", images.time.monotonic())
    monkeypatch.setattr(images.transfer, "Budget", lambda m, reserve: SimpleNamespace(elapsed=lambda: 0.0, longest=0.0, reserve=reserve, end=1000.0, started=0.0, note=lambda s: None))
    assert images.run(SimpleNamespace(out=tmp_path, minutes=1.0), plan, sampler) == 0
    folder = tmp_path / images.RUN_ID
    drawn = records.load("image", folder / "images.jsonl")
    assert len(drawn) == 18 and all(r["status"] == "ok" for r in drawn)
    cal, measures = (json.loads((folder / f"{n}.json").read_text()) for n in ("calibration", "measures"))
    assert set(cal["categories"]) == set(plan["categories"]) and all(x["random directions, factor"] > 0 for x in cal["categories"].values())
    first = measures["hat.b1"]
    assert len(first["steps"]) == 3 and set(first["sigma-weighted direct displacement"]) == {"all", "change", "random"}
    assert "velocity change" in measures["hat.c2"]["steps"][0] and "velocity change" not in measures["hat.c2"]["steps"][1]
    assert len(json.loads((folder / "spread.json").read_text())["hat"]["a, between semantic seeds"]) == 3
    with pytest.raises(FileExistsError):
        images.run(SimpleNamespace(out=tmp_path, minutes=1.0), plan, sampler)
    with pytest.raises(FileNotFoundError):
        images.pack(tmp_path, tmp_path / "x.zip", plan, 32)
    # Stand-ins for the earlier images carry the recorded names and their own hashes.
    from PIL import Image

    real, made = records.load, tmp_path / "earlier"
    made.mkdir()

    def load(kind, path):
        rows = real(kind, path)
        if images.RESULTS in path.parents:
            for r in rows:
                f = made / images.Path(r["path"]).name
                if not f.exists():
                    Image.new("RGB", (8, 8), (r["seed"] % 256, 0, 0)).save(f)
                r["sha256"] = images.hashlib.sha256(f.read_bytes()).hexdigest()
        return rows

    monkeypatch.setattr(images.records, "load", load)
    images.pack(tmp_path, tmp_path / "blind.zip", plan, 32)
    with zipfile.ZipFile(tmp_path / "blind.zip") as z:
        assert sum(n.endswith(".png") for n in z.namelist()) == 18 + 10
        assert len(json.loads(z.read("open-last/references.json"))) == 3


def labelled(kinds):
    """``kinds``: main kinds for each arm of every category, the same in all categories."""
    key, rows = {"images": {}}, []
    for name in PLAN["categories"]:
        for arm in ("generic", "a", "b", "c"):
            for k in range(3 if arm == "generic" and name != "plants" else 4):
                i = f"img{len(rows):03d}"
                key["images"][i] = {"prompt_id": f"{name}.generic.s{k}" if arm == "generic" else f"{name}.{arm}{k + 1}"}
                kind = kinds[arm][k]
                rows.append({"image_id": i, "in_category": "yes" if kind else "no", "kinds": [{"name": kind, "level": "confirmed", "valid": True}] if kind else [], "hybrid": False, "invented": False, "morphology": "correct", "quality": "good"})
    return rows, key


@pytest.mark.parametrize(
    "arms, verdict, attenuation, own",
    [
        ({"a": "xxxx", "b": "xyzw", "c": "xxxx"}, "success", "more", "more"),
        ({"a": "xyzw", "b": "xyzw", "c": "xyzw"}, "success", "not more", "not more"),
        ({"a": "xxxx", "b": "yyyy", "c": "xxxx"}, "failure", "not more", "not more"),
        ({"a": "xxxx", "b": ["x", "y", None, None], "c": "xyyy"}, "failure", "undecided", "not more"),
    ],
)
def test_the_fixed_rule(arms, verdict, attenuation, own):
    rows, key = labelled({"generic": "xxxx", **arms})
    out = images.score(rows, [], key, PLAN)
    assert (out["verdict"], out["attenuation, b against a"], out["own directions, b against c"]) == (verdict, attenuation, own)
    assert out["one kind replaces another, categories"]["b"] == (3 if arms["b"] == "yyyy" else 0)
