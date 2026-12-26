"""Contract tests for the reader control, on artificial states and a tiny random model."""

import json
from dataclasses import replace

import torch

from semantic_expansion import baseline, contract, records
from semantic_expansion.slots import choice, flow_images, learned_feedback, loop, reader_images
from tests.test_slot_choice import DIM, SMALL, WIDE, world
from tests.test_slot_rebuilt import sampler  # noqa: F401
from tests.test_slot_rebuilt_wide import tiny  # noqa: F401

PLAN = json.loads(reader_images.PLAN.read_text())


def test_the_plan_has_eight_reader_controls_and_ten_neighbors():
    contract.check_plan(PLAN["evaluation"])
    first = json.loads(flow_images.PLAN.read_text())["categories"]
    assert {c: a["exact"] for c, a in PLAN["categories"].items()} == {c: a["exact"] for c, a in first.items()}
    names = [f"{c}.{k}-{i}" for c, a in PLAN["categories"].items() for k, n in (("reader", 2), ("near", len(a["neighbors"]))) for i in range(n)]
    arms = [k for j in reader_images.jobs_of(PLAN, dict.fromkeys(names, 0)) for k in j["arms"]]
    assert sorted(arms) == sorted(names) and len(arms) == 18 and sum("near" in k for k in arms) == 10
    assert all(set(a["after the reader"]) == set(a["neighbors"]) for a in PLAN["categories"].values())
    assert sum(PLAN["shown"].values()) == 6


def test_prepare_reads_exact_codes_and_takes_the_nearest_row(tmp_path, monkeypatch):
    s, bank, relative, codes = world(3.0, 0.2)
    learned_feedback.save_states(s, tmp_path / "states.pt")
    torch.save({"mean": relative.mean, "std": relative.std, "basis": relative.basis}, tmp_path / "relative.pt")
    torch.save({"512": codes}, tmp_path / "inputs.pt")
    monkeypatch.setattr(choice.widths, "bank_of", lambda *a: bank)
    monkeypatch.setattr(choice, "load_plan", lambda *_: replace(SMALL))
    reader = choice.Reader(WIDE, DIM, SMALL.width)
    torch.save({"B flow": {"reader": reader.state_dict()}}, tmp_path / "arms.pt")
    torch.save({("B flow", "near", "own prompt"): (torch.tensor([64, 65]), torch.randn(2, 4, WIDE).half())}, tmp_path / "codes.pt")
    entry = s.entries[65]
    other = next(k for k in range(len(s.keys)) if s.used[k] and int(s.category[k]) != 65)
    plan = {"codes": [0, 1, 2], "categories": {"65": {"split": "near", "prompt": entry.prompt, "exact": entry.names[:2], "neighbors": [s.keys[other]], "after the reader": [s.keys[other]] * 3}}}
    states, shapes = reader_images.prepare(tmp_path, tmp_path, tmp_path, plan)
    assert set(states) == {"65.reader-0", "65.reader-1", "65.near-0"} and set(shapes["known"]) == {"65.near-0"}
    row = (s.category == 65).nonzero()[0, 0]
    with torch.no_grad():
        assert torch.allclose(states["65.reader-0"], reader(choice.unit(codes[row][None]))[0] * s.std + s.mean, atol=1e-3)
    prompt, name = shapes["known"]["65.near-0"]
    at = next(k for k in range(len(s.keys)) if s.keys[k] == name and s.entries[int(s.category[k])].prompt == prompt)
    assert prompt != entry.prompt and torch.allclose(states["65.near-0"], s.states[at, : s.counts[at]] * s.std + s.mean, atol=1e-3)


def test_the_run_draws_all_jobs(sampler, tiny, monkeypatch, tmp_path):  # noqa: F811
    _, folder, s = tiny
    sampler.manifest = lambda *a: {}
    monkeypatch.setattr(baseline, "Krea2Sampler", lambda *a, **k: sampler)
    monkeypatch.setattr(records, "validate", lambda _kind, row: row)
    at = s.names.index("top hat")
    exact = s.states[at, : s.counts[at]].float() * s.std + s.mean
    plan = {**PLAN, "categories": {"2": {"prompt": "a tool", "neighbors": ["top hat"]}}}
    torch.save({"2.reader-0": exact.repeat(2, 1)[: loop.ROWS], "2.reader-1": exact, "2.near-0": exact}, tmp_path / "placed.pt")
    args = type("A", (), {"minutes": 4, "out": tmp_path / "runs", "states": tmp_path / "placed.pt", "base": folder, "weights": "", "text_encoder": "", "tokenizer": "", "vae": "", "device": "cpu"})
    assert flow_images.run(args, plan, reader_images.RUN_ID, reader_images.jobs_of, {"2.near-0": ("a hat", "top hat")}) == 0
    rows = [json.loads(x) for x in (tmp_path / "runs" / reader_images.RUN_ID / "images.jsonl").read_text().splitlines()]
    assert len(rows) == 3 and all(r["run_id"] == reader_images.RUN_ID and r["seed"] == 2111 for r in rows)


def test_repeated_neighbors_and_pairs_are_no_extra_evidence():
    own = {c: a["after the reader"] for c, a in PLAN["categories"].items()}
    right = {c: [[n, n] for n in v] for c, v in own.items()}
    best = reader_images.assignment(right, own)
    # 3 * 6 * 3 * 6 different orders.
    assert best["right"] == best["of"] == 24 and best["p, one-sided"] == round(1 / 324, 4)
    same = reader_images.assignment({c: [[v[0]] * 2 for _ in v] for c, v in own.items()}, own)
    assert same["p, one-sided"] == 1.0
    kept = {f"{c}.reader-{i}": {"exact-0": "yes", "exact-1": "yes"} for c in own for i in range(2)}
    out = reader_images.score({"flow": right, "reader": kept}, PLAN)
    assert out["reader"]["kept"] == 6 and out["verdict of the assignment"] == "supported"
    assert out["assignment"]["before the reader"]["codes with a drawn neighbor"] == 7


def test_the_published_answers_give_the_published_score():
    read = lambda run, name: json.loads((contract.ROOT / "results" / run / name).read_text())  # noqa: E731
    own = "krea2-reader-control"
    keys = {"new": read(own, "key.json"), "old": read("krea2-flow-images", "key.json")}
    assert reader_images.score(reader_images.join(read(own, "blind_answers.json"), read(own, "blind_names.json"), keys, PLAN), PLAN) == read(own, "score.json")
