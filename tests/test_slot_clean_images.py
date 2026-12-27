"""Images from the clean-code flow, a random residual and the point, on an artificial world and a tiny random model."""

import gzip
import json
from types import SimpleNamespace

import pytest
import torch

from semantic_expansion import contract, records
from semantic_expansion.slots import choice, clean, clean_images, learned_feedback, loop, rebuilt_wide, relations, residual
from tests.test_slot_choice import DIM, SMALL, WIDE
from tests.test_slot_clean import prepared
from tests.test_slot_rebuilt import sampler  # noqa: F401
from tests.test_slot_rebuilt_wide import tiny  # noqa: F401

PLAN = json.loads(clean_images.PLAN.read_text())


def test_the_plan_is_what_the_rule_selects():
    contract.check_plan(PLAN["evaluation"])
    with gzip.open(rebuilt_wide.MEASURED, "rt") as file:
        assert clean_images.select(json.load(file), PLAN["domains"]) == PLAN["categories"]
    entries = relations.load(relations.ENTRIES)
    assert not residual.reserved(entries) & {int(c) for c in PLAN["categories"]}
    assert all(entries[int(c)]["prompt"] == a["prompt"] for c, a in PLAN["categories"].items())
    drawn = [(k, j["seed"]) for j in clean_images.jobs_of(PLAN, {f"{c}.{k}": 0 for c in PLAN["categories"] for k in ("flow-0", "flow-1", "flow-2", "random-0", "random-1", "random-2", "linear", "exact-0", "exact-1")}) for k in j["arms"]]
    assert len(drawn) == len(set(drawn)) == 48
    seeds = {arm: sorted(s for k, s in drawn if k.startswith(f"280.{arm}")) for arm in ("generic", "flow", "random")}
    assert seeds["generic"] == seeds["flow"] == seeds["random"] == [2111, 2112, 2113]


def test_prepare_gives_the_judged_codes(tmp_path, monkeypatch):
    s, bank, relative, x, d, refs = prepared()
    learned_feedback.save_states(s, tmp_path / "states.pt")
    torch.save({"mean": relative.mean, "std": relative.std, "basis": relative.basis}, tmp_path / "relative.pt")
    torch.save({"512": x}, tmp_path / "inputs.pt")
    torch.save({"kinds": refs.kinds, "codes": refs.codes}, tmp_path / "references.pt")
    monkeypatch.setattr(choice.widths, "bank_of", lambda *a: bank)
    monkeypatch.setattr(choice, "load_plan", lambda *_: SMALL)
    arms = clean.Arms(d, refs, SMALL, 5)
    arms.step()
    arms.keep(0)
    torch.save({"best": arms.kept[0]}, tmp_path / "flows.pt")
    reader = choice.Reader(WIDE, DIM, SMALL.width)
    torch.save({"B flow": {"reader": reader.state_dict()}}, tmp_path / "arms.pt")
    near = d.of("near", SMALL.judged)
    c = near[1]
    model = arms.model(clean.STORED, arms.kept[0][clean.STORED])
    at = torch.tensor(near)
    codes = clean.to_code(clean.follow(clean.learned(model, d.place[at]), arms.noise(SMALL.seeds), len(at), SMALL.flow_parts), model, arms.place_anchor[at])
    arms.ways = arms.ways_of[clean.STORED]
    other = residual.random_ways(arms, codes, arms.place_anchor[at])
    old = [{"category": c, "source": n, "kind": d.key[k]} for n, v in ((clean.STORED, codes), (f"{clean.RANDOM} as {clean.STORED}", other)) for k in refs.answers(v[1, :3], torch.full((3,), c))["kind"].tolist()]
    plan = {"codes": [0, 1, 2], "categories": {str(c): {"split": "near", "prompt": s.entries[c].prompt, "exact": s.entries[c].names[:2]}}}
    args = SimpleNamespace(base=tmp_path, widths=tmp_path, flow=tmp_path, references=tmp_path / "references.pt", clean_flows=tmp_path / "flows.pt")
    states, about = clean_images.prepare(args, plan, set(), old)
    assert about["earlier answers repeated"] == [6, 6] and len(states) == 11 and set(about["known"]) == {f"{c}.stored-0", f"{c}.stored-1"}
    shapes = about["states"]
    assert all(abs(shapes[f"{c}.flow-{k}"]["angle to the point"] - shapes[f"{c}.random-{k}"]["angle to the point"]) < 0.1 for k in range(3)) and shapes[f"{c}.linear"]["angle to the point"] < 0.1
    with torch.no_grad():
        assert torch.allclose(states[f"{c}.flow-1"], reader(codes[1, 1][None])[0, : loop.ROWS] * s.std + s.mean, atol=1e-3)
    row = (s.category == c).nonzero()[0, 0]
    assert torch.allclose(states[f"{c}.stored-0"], s.states[row, : s.counts[row]] * s.std + s.mean, atol=1e-3)
    with pytest.raises(ValueError, match="reserved"):
        clean_images.prepare(args, plan, {c}, old)


def test_the_run_draws_all_jobs(sampler, tiny, monkeypatch, tmp_path):  # noqa: F811
    from semantic_expansion import baseline
    from semantic_expansion.slots import flow_images

    _, folder, s = tiny
    sampler.manifest = lambda *a: {}
    monkeypatch.setattr(baseline, "Krea2Sampler", lambda *a, **k: sampler)
    monkeypatch.setattr(records, "validate", lambda _kind, row: row)
    at = {n: i for i, n in enumerate(s.names)}
    plan = {**PLAN, "categories": {"2": {"domain": "x", "split": "near", "prompt": "a hat", "exact": ["top hat", "big red cap"]}}}
    natural = lambda i: s.states[i, : s.counts[i]].float() * s.std + s.mean  # noqa: E731
    exact = natural(at["top hat"])
    states = {f"2.{k}": exact.repeat(2, 1)[:4] for k in ("flow-0", "flow-1", "flow-2", "random-0", "random-1", "random-2", "linear", "exact-0", "exact-1")} | {"2.stored-0": exact, "2.stored-1": natural(at["big red cap"])}
    torch.save(states, tmp_path / "placed.pt")
    args = SimpleNamespace(minutes=5, out=tmp_path / "runs", states=tmp_path / "placed.pt", base=folder, weights="", text_encoder="", tokenizer="", vae="", device="cpu")
    assert flow_images.run(args, plan, clean_images.RUN_ID, clean_images.jobs_of, {"2.stored-0": ("a hat", "top hat"), "2.stored-1": ("a hat", "big red cap")}) == 0
    assert len((tmp_path / "runs" / clean_images.RUN_ID / "images.jsonl").read_text().splitlines()) == 12


def scored(flow, random, generic=("x", "x", "x"), exact=True):
    plan = {**PLAN, "categories": {c: {"prompt": f"p{c}", "exact": ["a", "b"]} for c in "1234"}}
    images, labels, shapes = {}, [], {}
    for c in plan["categories"]:
        drawn = [("generic", 2111 + i, k) for i, k in enumerate(generic)] + [(f"flow-{i}", 2111 + i, k) for i, k in enumerate(flow)] + [(f"random-{i}", 2111 + i, k) for i, k in enumerate(random)]
        for code, seed, kind in [*drawn, ("linear", 2111, "x"), ("exact-0", 2111, "a" if exact else "z"), ("exact-1", 2111, "b" if exact else None)]:
            name = f"i{len(images)}"
            images[name], shapes[f"{c}.{code}"] = {"prompt_id": f"{c}.{code}", "seed": seed}, {"nearest kind": "u", "ratio": 0.9, "name": {"exact-0": "a", "exact-1": "b"}.get(code)}
            labels.append({"image_id": name, "identity": kind, "level": "confirmed", "valid": True, "listed": True, "in_category": "yes", "related_wrong": False, "violation": False, "hybrid": False, "invented": False, "morphology": "correct", "quality": "good"})
    return clean_images.score(labels, {"images": images}, plan, {"states": shapes, "trained kinds": ["x"]})


def test_the_fixed_verdicts():
    three, one = ("x", "u", "w"), ("x", "x", "x")
    out = scored(three, one)
    assert out["verdict"] == "the learned direction adds valid kinds" and out["exact kinds shown"] == [8, 8] and out["the point works well"]
    assert out["arms"]["flow"]["valid kinds that no generic image shows"]["1"] == ["u", "w"] and out["arms"]["flow"]["valid kinds outside the training inventory"] == 8
    assert out["codes"]["1.flow-1"]["same kind"] and not out["codes"]["1.flow-0"]["same kind"]
    assert scored(three, three)["verdict"].startswith("both perturbations")
    assert scored(one, three)["verdict"].startswith("only the random")
    assert scored(("x", "u", "u"), ("x", "x", "u"), one)["verdict"].startswith("both perturbations")
    assert scored(one, one)["verdict"].startswith("only exact codes work")
    assert scored(three, one, exact=False)["verdict"].startswith("check the conditioning path")
    # More different kinds do not count as better if many images lose their valid kind.
    assert scored(("u", "w", None), one)["verdict"].startswith("only exact codes work")
