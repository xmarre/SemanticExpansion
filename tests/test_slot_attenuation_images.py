"""Weakening chosen text keys for image queries, on a tiny random model."""

import json
import zipfile
from types import SimpleNamespace

import pytest
import torch

from semantic_expansion import contract, records
from semantic_expansion.slots import attenuation, constraint_images, mask_images, rebuilt
from semantic_expansion.slots import attenuation_images as images
from tests.test_slot_rebuilt import sampler  # noqa: F401

PLAN = json.loads(images.PLAN.read_text())
ABOUT = {"seed": 2111, "category": "x", "also": [], "prototype": "x", "parts": [], "constraints": {}, "improvement": None}
SMALL = {**PLAN, "probe": {"blocks": [0], "steps": [0, 1], "stride": 1}, "prompts": {"top hat": {**ABOUT, "prompt": "Two red hats, by a door", "masked": ["Two red", " hats"], "references": {"named": ["one", "a.named"], "masked": ["two", "a.masked"]}}}}
ROWS = slice(2, 3)


def test_the_plan_repeats_the_earlier_prompts_seeds_and_masks():
    contract.check_plan(PLAN["evaluation"])
    earlier = json.loads(mask_images.PLAN.read_text())
    old = {n: (f"{p}, {n}", ["", f"{p},"], earlier["evaluation"]["image_seeds"][0]) for _, _, p, n in mask_images.pairs(earlier)}
    later = json.loads(constraint_images.PLAN.read_text())
    old |= {n: (constraint_images.text_of(a), a["parts"][:2], later["evaluation"]["image_seeds"][0]) for n, a in later["prompts"].items()}
    assert len(PLAN["prompts"]) == 8 and sum(a["improvement"] is not None for a in PLAN["prompts"].values()) == 7
    for name, about in PLAN["prompts"].items():
        assert (about["prompt"], about["masked"], about["seed"]) == old[name]
        for source, key in about["references"].values():
            assert [r["path"] for r in records.load("image", images.RESULTS / source / "images.jsonl") if r["prompt_id"] == key and r["seed"] == about["seed"]]
    assert PLAN["gains"] == {"low": 2**-8, "quarter": 2**-2}


@pytest.mark.parametrize("gain", [2**-8, 0.25, 1.0, 4.0])
def test_the_bias_gives_the_weights_of_the_formula(gain):
    torch.manual_seed(0)
    q, k, v = (torch.randn(1, 2, 9, 8) * 3 for _ in range(3))
    open_ = torch.ones(1, 1, 1, 9, dtype=torch.bool)
    open_[..., 3] = False
    dense = attenuation.bias(open_, slice(1, 3), gain, 5, torch.float32)
    found = torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=dense)
    plain = torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=open_)
    torch.testing.assert_close(found[:, :, :5], plain[:, :, :5])
    torch.testing.assert_close(found[:, :, 5:], attenuation.partitioned(q[:, :, 5:], k, v, open_[0, 0, 0], slice(1, 3), gain))
    if gain == 1:
        torch.testing.assert_close(found, plain)
    with pytest.raises(ValueError):
        attenuation.bias(open_, slice(2, 4), gain, 5, torch.float32)


def velocity(sampler, cond):  # noqa: F811
    k2, out = rebuilt.krea2, []
    noise = k2.initial_noise([5], sampler.config, sampler.dtype, "cpu")
    k2.denoise(sampler.transformer, noise, sampler.config.sigmas()[:2], sampler.config, cond, on_step=lambda _i, _t, v: out.append(v))
    return out[0]


def test_gain_one_changes_nothing_and_hooks_leave(sampler):  # noqa: F811
    cond = sampler.text.encode(["Two red hats, by a door"])
    plain = velocity(sampler, cond)
    probe = attenuation.Probe([0], [0], 1, True)
    with attenuation.weakened(sampler.transformer, ROWS, 1.0, probe) as calls:
        torch.testing.assert_close(velocity(sampler, cond), plain)
    assert set(calls) == {1} and probe.table()[0]["before"] == probe.table()[0]["after"]
    with attenuation.weakened(sampler.transformer, ROWS, 0.25):
        assert not torch.allclose(velocity(sampler, cond), plain, atol=1e-5)
    assert torch.equal(velocity(sampler, cond), plain)
    assert not any(b.attn._forward_pre_hooks for b in sampler.transformer.transformer_blocks) and not sampler.transformer._forward_pre_hooks


def test_half_precision_runs(sampler):  # noqa: F811
    sampler.transformer.to(torch.bfloat16)
    sampler.dtype = torch.bfloat16
    cond = sampler.text.encode(["Two red hats, by a door"])
    cond = rebuilt.krea2.TextConditioning(cond.embeds.to(torch.bfloat16), cond.mask)
    plain, probe = velocity(sampler, cond), attenuation.Probe([0], [0], 1, True)
    with attenuation.weakened(sampler.transformer, ROWS, 1.0):
        torch.testing.assert_close(velocity(sampler, cond), plain, atol=0.05, rtol=0.05)
    with attenuation.weakened(sampler.transformer, ROWS, 2**-8, probe):
        velocity(sampler, cond)
    assert probe.worst()["attention as used against joined partitions, FP32"] < 0.05
    assert attenuation.effective_gain(2**-8, torch.bfloat16) == pytest.approx(1 / 252.4, rel=1e-3)


def test_the_measured_shares_are_those_of_the_softmax(sampler):  # noqa: F811
    cond, seen = sampler.text.encode(["Two red hats, by a door"]), {}
    attn = sampler.transformer.transformer_blocks[0].attn
    hook = attn.register_forward_pre_hook(lambda _m, a, k: seen.update(hidden=a[0] if a else k["hidden_states"], rotary=k["image_rotary_emb"]), with_kwargs=True)
    probe = attenuation.Probe([0], [0], 1, True)
    with attenuation.weakened(sampler.transformer, ROWS, 0.25, probe):
        velocity(sampler, cond)
    hook.remove()
    q, k, _ = attenuation.projections(attn, seen["hidden"], seen["rotary"])
    length = cond.mask.shape[1]
    keys = torch.cat([cond.mask[0], torch.ones(k.shape[2] - length, dtype=torch.bool)])
    weights = (q @ k.transpose(-1, -2) / q.shape[-1] ** 0.5).masked_fill(~keys, -torch.inf).softmax(-1)[:, :, length:, ROWS].sum(-1)
    row = probe.table()[0]
    assert row["before"]["mean"] == pytest.approx(float(weights.mean()), abs=1e-4) and row["before"]["max"] == pytest.approx(float(weights.max()), abs=1e-4)
    assert row["after"]["mean"] < row["before"]["mean"] and row["against the formula"] < 1e-5 and max(probe.worst().values()) < 1e-5


def test_run_and_pack(sampler, monkeypatch, tmp_path):  # noqa: F811
    from semantic_expansion import baseline

    sampler.manifest = lambda *a: {}
    monkeypatch.setattr(baseline, "Krea2Sampler", lambda *a, **k: sampler)
    monkeypatch.setattr(records, "validate", lambda _kind, row, *_: row)
    runs = tmp_path / "runs"
    args = SimpleNamespace(minutes=5, weights="", text_encoder="", tokenizer="", vae="", device="cpu", out=runs)
    assert images.run(args, SMALL) == 0
    run = runs / images.RUN_ID
    found = json.loads((run / "paths.json").read_text())
    one = found["prompts"]["top hat"]
    assert "stop" not in found and one["masked rows"] == [2, 3] and one["untouched"]["low"]["refiner"] == one["untouched"]["low"]["text rows, first attention"] == 0
    assert one["first velocity against the full text"]["low"] > one["first velocity against the full text"]["quarter"] > 0
    shares = json.loads((run / "shares.json").read_text())
    assert set(shares) == {"top-hat.low", "top-hat.quarter"} and [(r["step"], r["block"]) for r in shares["top-hat.low"]] == [(0, 0), (1, 0)]
    rows = {r["prompt_id"]: r for r in records.load("image", run / "images.jsonl")}
    assert set(rows) == set(shares)
    for source, key, like in (("one", "a.named", "top-hat.low"), ("two", "a.masked", "top-hat.quarter")):
        (runs / f"{source}.turbo" / "images").mkdir(parents=True)
        (runs / f"{source}.turbo" / rows[like]["path"]).write_bytes((run / rows[like]["path"]).read_bytes())
        (tmp_path / "results" / source).mkdir(parents=True)
        (tmp_path / "results" / source / "images.jsonl").write_text(json.dumps({**rows[like], "prompt_id": key}) + "\n")
    monkeypatch.setattr(images, "RESULTS", tmp_path / "results")
    images.pack(runs, tmp_path / "blind.zip", SMALL, 32)
    with zipfile.ZipFile(tmp_path / "blind.zip") as z:
        assert len([n for n in z.namelist() if n.endswith(".png")]) == 4 and len(json.loads(z.read("open-last/references.json"))) == 1


def test_a_weakening_without_effect_stops_the_run(sampler, monkeypatch):  # noqa: F811
    real = attenuation.bias
    monkeypatch.setattr(attenuation, "bias", lambda mask, rows, _gain, text, dtype: real(mask, rows, 1.0, text, dtype))
    assert "stop" in images.compare(sampler, None, {}, SMALL)


def result(good: dict, ornaments: dict):
    """``good``: how many of the seven improvements each condition shows."""
    key, one, two = {}, [], []
    seven = [n for n, a in PLAN["prompts"].items() if a["improvement"]]
    for name, about in PLAN["prompts"].items():
        for c in images.CONDITIONS:
            image, ok = f"i{len(key)}", name not in seven or seven.index(name) < good[c]
            key[image] = {"prompt_id": f"{images.key_of(name)}.{c}"}
            one.append({"image_id": image, "identity": name, "level": "confirmed", "hybrid": False, "invented": False, "defect": False, "quality": "good"})
            two.append({"image_id": image, "recognizable": "yes" if ok else "partly", "morphology": "correct", "prototype": "absent", "hybrid": False, "parts": {x: "absent" if ok else "present" for x in about["parts"]}, "ornaments": {x: "present" if i < ornaments[c] else "absent" for i, x in enumerate(about.get("ornaments", []))}, "constraints": {k: "yes" if ok else "no" for k in about["constraints"]}})
    return images.score(one, two, [], {"images": key}, PLAN)


@pytest.mark.parametrize(("masked", "low", "quarter", "kept", "verdicts", "tradeoff"), [
    (7, 6, 5, 2, ("the weakening for image queries reproduces the mask",) * 2, True),
    (7, 5, 5, 1, ("the weakening for image queries reproduces the mask",) * 2, False),
    (6, 4, 2, 3, ("undecided", "the weakening does not reproduce the mask"), False),
    (4, 6, 6, 3, ("undecided, the raters do not see the improvements of the full mask again",) * 2, False)])  # fmt: skip
def test_the_fixed_verdicts(masked, low, quarter, kept, verdicts, tradeoff):
    out = result({"named": 0, "masked": masked, "low": low, "quarter": quarter}, {"named": 3, "masked": 0, "low": 0, "quarter": kept})
    assert tuple(out["verdict"].values()) == verdicts and out["partial strength improves the tradeoff"] is tradeoff
    assert len(out["improvements"]["low"]) == low


def test_stored_checks_are_judged_again():
    found = json.loads((images.RESULTS / "krea2-attenuation-images" / "paths.json").read_text())
    assert set(found["prompts"]) == set(PLAN["prompts"]) and "stop" not in images.judged(found)
    found["prompts"]["kepi"]["untouched"]["low"]["refiner"] = 0.1
    assert "kepi" in images.judged(found)["stop"]
