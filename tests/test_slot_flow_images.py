"""Contract tests for the images from saved selector codes, on artificial states and a tiny random model."""

import gzip
import json
from dataclasses import replace

import torch

from semantic_expansion import contract, records
from semantic_expansion.slots import choice, flow_images, learned_feedback, loop, rebuilt_wide
from tests.test_slot_choice import DIM, SMALL, WIDE, world
from tests.test_slot_rebuilt import sampler  # noqa: F401
from tests.test_slot_rebuilt_wide import tiny  # noqa: F401

PLAN = json.loads(flow_images.PLAN.read_text())


def test_the_plan_is_what_the_rule_selects():
    contract.check_plan(PLAN["evaluation"])
    with gzip.open(rebuilt_wide.MEASURED, "rt") as file:
        assert flow_images.select(json.load(file), json.loads(rebuilt_wide.PLAN.read_text())["domains"], PLAN["used"]) == PLAN["categories"]
    assert sorted(a["split"] for a in PLAN["categories"].values()) == ["far", "far", "near", "near"]
    names = [f"{c}.{k}" for c in PLAN["categories"] for k in ("flow-0", "flow-1", "flow-2", "linear", "exact-0", "exact-1")]
    jobs = flow_images.jobs_of(PLAN, dict.fromkeys(names, 0))
    drawn = [(k, j["seed"]) for j in jobs for k in j["arms"]]
    assert len(drawn) == len(set(drawn)) == 60
    assert {s for k, s in drawn if "flow" in k or "linear" in k} == set(PLAN["matched_seeds"]) < {s for k, s in drawn if "generic" in k}


def test_prepare_reads_the_saved_codes(tmp_path, monkeypatch):
    s, bank, relative, codes = world(3.0, 0.2)
    learned_feedback.save_states(s, tmp_path / "states.pt")
    torch.save({"mean": relative.mean, "std": relative.std, "basis": relative.basis}, tmp_path / "relative.pt")
    torch.save({"512": codes}, tmp_path / "inputs.pt")
    monkeypatch.setattr(choice.widths, "bank_of", lambda *a: bank)
    monkeypatch.setattr(choice, "load_plan", lambda *_: replace(SMALL))
    reader = choice.Reader(WIDE, DIM, SMALL.width)
    torch.save({"B flow": {"reader": reader.state_dict()}}, tmp_path / "arms.pt")
    near = torch.tensor([64, 65])
    given = torch.randn(2, 4, WIDE)
    torch.save({("B flow", "near", "own prompt"): (near, given.half())}, tmp_path / "codes.pt")
    plan = {"codes": [0, 1, 2], "categories": {"65": {"split": "near", "prompt": s.entries[65].prompt, "exact": s.entries[65].names[:2]}}}
    states, shapes = flow_images.prepare(tmp_path, tmp_path, tmp_path, plan)
    assert set(states) == {"65.flow-0", "65.flow-1", "65.flow-2", "65.linear", "65.exact-0", "65.exact-1"}
    with torch.no_grad():
        assert torch.allclose(states["65.flow-1"], reader(choice.unit(given[1, 1].half().float()))[: loop.ROWS] * s.std + s.mean, atol=1e-3)
    row = (s.category == 65).nonzero()[0, 0]
    assert torch.allclose(states["65.exact-0"], s.states[row, : s.counts[row]], atol=1e-3) and "code ratio" in shapes["states"]["65.flow-2"]


def test_the_run_draws_all_jobs(sampler, tiny, monkeypatch, tmp_path):  # noqa: F811
    from semantic_expansion import baseline

    _, folder, s = tiny
    sampler.manifest = lambda *a: {}
    monkeypatch.setattr(baseline, "Krea2Sampler", lambda *a, **k: sampler)
    monkeypatch.setattr(records, "validate", lambda _kind, row: row)
    at = {n: i for i, n in enumerate(s.names)}
    plan = {**PLAN, "categories": {"2": {"domain": "x", "split": "near", "prompt": "a hat", "exact": ["top hat", "big red cap"]}}}
    natural = lambda i: s.states[i, : s.counts[i]].float() * s.std + s.mean  # noqa: E731
    exact = natural(at["top hat"])
    states = {f"2.{k}": exact.repeat(2, 1)[:4] for k in ("flow-0", "flow-1", "flow-2", "linear")} | {"2.exact-0": exact, "2.exact-1": natural(at["big red cap"])}
    torch.save(states, tmp_path / "placed.pt")
    args = type("A", (), {"minutes": 5, "out": tmp_path / "runs", "states": tmp_path / "placed.pt", "base": folder, "weights": "", "text_encoder": "", "tokenizer": "", "vae": "", "device": "cpu"})
    assert flow_images.run(args, plan) == 0
    rows = [json.loads(x) for x in (tmp_path / "runs" / flow_images.RUN_ID / "images.jsonl").read_text().splitlines()]
    assert len(rows) == 15 and all(r["run_id"] == flow_images.RUN_ID for r in rows)


def label(kind, **more):
    return {"identity": kind, "level": "confirmed", "valid": True, "listed": True, "in_category": "yes", "hybrid": False, "invented": False, "morphology": "correct", "quality": "good"} | more


def scored(flow, generic=("x",) * 5, linear=("x", "x")):
    plan = {**PLAN, "categories": {c: {"prompt": f"p{c}", "exact": ["a", "b"]} for c in "1234"}}
    images, labels = {}, []
    for c in plan["categories"]:
        for key, seed, kind in [(f"flow-{k}", s, flow(c, k, s)) for k in range(3) for s in (2111, 2112)] + [("linear", s, k) for s, k in zip((2111, 2112), linear)] + [("generic", 2111 + i, k) for i, k in enumerate(generic)]:
            name = f"i{len(images)}"
            images[name] = {"prompt_id": f"{c}.{key}", "seed": seed}
            labels.append({"image_id": name, **label(kind)})
    shapes = {f"{c}.{k}": {} for c in plan["categories"] for k in ("flow-0", "flow-1", "flow-2", "linear")}
    return flow_images.score(labels, {"images": images}, plan, shapes), flow_images.about({"images": images}, plan)


def test_a_kind_that_is_everywhere_is_no_consistency():
    out, about = scored(lambda c, k, s: "x")
    assert out["same code against shuffled codes"] == {"same code, both seeds": 12, "of": 12, "expected with shuffled codes": 12.0, "p, one-sided": 1.0}
    one = out["categories"]["1"]
    assert one["valid kinds of the flow that no generic image shows"] == [] and one["share of the flow with the usual kind"] == 1.0
    assert about["i0"] == {"category": "p1", "beside": "i8"}
    out, _ = scored(lambda c, k, s: f"k{k}")
    found = out["same code against shuffled codes"]
    assert found["same code, both seeds"] == 12 and found["expected with shuffled codes"] == 4.0 and found["p, one-sided"] < 0.001
    one = out["categories"]["2"]
    assert one["distinct valid kinds in three images"] == {"flow": 3, "generic": 1} and one["agreement"]["two codes, same seed"]["same kind"] == 0
    assert {v["outcome"] for k, v in out["codes"].items()} == {"one kind, repeated"}
    out, _ = scored(lambda c, k, s: f"k{s}")
    assert out["same code against shuffled codes"]["same code, both seeds"] == 0 and out["codes"]["1.flow-0"]["outcome"] == "a kind for each image seed"
