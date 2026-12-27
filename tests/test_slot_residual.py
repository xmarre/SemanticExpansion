"""The matched pair of flows on an artificial world."""

import json
import math
from types import SimpleNamespace

import pytest
import torch

from semantic_expansion.slots import choice, learned_feedback, relations, residual
from tests.test_slot_choice import SMALL, world


def data(meaning=3.0):
    s, bank, relative, codes = world(meaning, 0.2)
    return choice.Data(s, bank, relative, codes, torch.device("cpu"))


def test_both_flows_share_everything_but_the_coordinates():
    d = data()
    pair = residual.Pair(d, SMALL, 30)
    a, b = (pair.trainers[n].model for n in (residual.FLOW, residual.RESIDUAL))
    assert all(torch.equal(p, q) for p, q in zip(a.parameters(), b.parameters()))
    seen = []
    for t in pair.trainers.values():
        plain = t.model.loss
        t.model.loss = lambda c, x, g, plain=plain: (seen.append((c.clone(), x.clone(), g.get_state().clone(), torch.get_rng_state().clone())), plain(c, x, g))[1]
    pair.step()
    (c, x, g, r), (c2, way, g2, r2) = seen
    assert torch.equal(c, c2) and torch.equal(g, g2) and torch.equal(r, r2)
    point = (x - way)[:, 0]
    assert torch.allclose(x - way, point[:, None].expand_as(x), atol=1e-6) and torch.allclose(point.norm(dim=1), torch.ones(len(c)), atol=1e-5)
    assert not all(torch.equal(p, q) for p, q in zip(a.parameters(), b.parameters()))


def test_a_code_after_the_own_category_never_shapes_its_point():
    d = data()
    before = residual.Pair(d, SMALL, 30).anchor
    owner = d.category[torch.stack([r[0] for r in d.rows])]
    c = int(owner[0])
    d.x[d.category == c] = d.x[d.category == c].roll(1, -1)
    after = residual.Pair(d, SMALL, 30).anchor
    assert torch.allclose(before[owner == c], after[owner == c], atol=1e-5) and not torch.allclose(before, after, atol=1e-5)


def test_draws_strength_and_random_ways():
    d = data()
    pair = residual.Pair(d, SMALL, 30)
    pair.step()
    pair.keep(1)
    at = torch.tensor(d.of("far", 0))
    model = pair.trainers[residual.FLOW].average.copy
    assert torch.allclose(pair.codes(residual.FLOW, 1, at, 4), model.draw(d.place[at], pair.noise(4), SMALL.flow_parts), atol=1e-6)
    codes, anchor = pair.codes(residual.RESIDUAL, 1, at, 4), pair.place_anchor[at]
    assert torch.allclose(residual.scaled(codes, anchor, 1.0), codes, atol=1e-6) and torch.allclose(residual.scaled(codes, anchor, 0.0), anchor[:, None].expand_as(codes), atol=1e-6)
    other = residual.random_ways(pair, codes, anchor)
    cos = lambda x: (x * anchor[:, None]).sum(-1)  # noqa: E731
    assert torch.allclose(cos(other), cos(codes), atol=1e-5) and torch.allclose(other.norm(dim=-1), torch.ones(len(at), 4), atol=1e-5) and not torch.allclose(other, codes, atol=1e-2)


def test_reserved_rows_are_out_of_the_inventory():
    d = data()
    c, hidden = d.of("far", 0)[:2]
    inventory = residual.Inventory(d, {hidden})
    near = inventory.near(d.x[:3], torch.tensor([c, c, c]))
    only = {int(k) for k in d.number.unique() if set(d.category[d.number == k].tolist()) <= {hidden, c}}
    assert only and all((near[:, k] == -2).all() for k in only) and (near > -2).any()
    found, rows = residual.measure(d, inventory, [c], d.x[d.category == c][None], residual.Pair(d, SMALL, 30).place_anchor[[c]], 0.75)
    assert len(rows) == 1 and math.isclose(rows[0]["tangential part"] ** 2 + (1 + rows[0]["radial part"]) ** 2, 1, abs_tol=0.02) and found["categories"] == 1
    entries = relations.load(relations.ENTRIES)
    kept = residual.reserved(entries)
    assert len(kept) == 25 and all(entries[x]["split"] in ("near", "far") for x in kept)
    with pytest.raises(ValueError):
        residual.draw([], sorted(kept)[:2], entries, kept)
    pools = relations.load(residual.whole_name.FOLDER / "pools.json")["pools"]
    assert not {p["category"] for p in pools} & kept


def test_a_run_and_its_reading(tmp_path, monkeypatch):
    s, bank, relative, codes = world(3.0, 0.2)
    d = choice.Data(s, bank, relative, codes, torch.device("cpu"))
    learned_feedback.save_states(s, tmp_path / "states.pt")
    torch.save({"mean": relative.mean, "std": relative.std, "basis": relative.basis}, tmp_path / "relative.pt")
    torch.save({"512": codes}, tmp_path / "inputs.pt")
    monkeypatch.setattr(choice.widths, "bank_of", lambda *a: bank)
    hidden = set(d.of("far", 0)[:2])
    args = SimpleNamespace(base=tmp_path, widths=tmp_path, out=tmp_path / "out", minutes=5, reserve=0, device="cpu", hidden=hidden)
    args.out.mkdir()
    assert residual.run(args, SMALL) == 0
    result = json.loads((args.out / "result.json").read_text())
    assert result["stopped"] is None and result["exact kinds"]["passed"] and result["categories"]["far"] == 6 and set(result["best step"]) == {residual.FLOW, residual.RESIDUAL}
    each, answers = (json.loads((args.out / f).read_text()) for f in ("categories.json", "answers.json"))
    assert not {r["category"] for r in each} & hidden and not {r["category"] for r in answers} & hidden
    entries = [{"prompt": e.prompt, "split": e.split, "names": e.names} for e in s.entries]
    places = d.of("near", 0) + [c for c in d.of("far", 0) if c not in hidden]
    rows, lines = residual.draw(answers, places, entries, hidden)
    assert {r["source"] for r in rows} == {*residual.READ, "listed"} and len(lines) == 14 and "flow" not in " ".join(lines)
    label = {(r["category"], r["kind"]): "V" if d.key.index(r["kind"]) in d.listed[r["category"]] else "S" for r in rows}
    found = residual.judge(rows, label)
    assert found["sources"]["all"]["listed"]["valid"][0] == 1 and len(found["categories"][residual.FLOW]) == 14


def test_the_verdicts_exclude_each_other():
    c = residual.conclude
    assert c([0.1, 0.02, 0.2], 0.1, True).startswith("the learned way") and c([0.1, 0.02, 0.2], 0.1, False).startswith("the point")
    assert c([0.1, 0.02, 0.2], -0.1, True) == "more valid answers, but fewer kinds" and c([0.1, 0.0, 0.2], 1, True) == "no difference shown" and c([-0.1, -0.2, -0.01], 1, True).endswith("worse")


def test_exact_codes_are_the_ceiling_of_the_judgment():
    rows = [{"category": 1, "split": "near", "intended": "Oak", "kind": "oak", "listed": True, "ratio": 0.5}, {"category": 1, "split": "near", "intended": "Elm", "kind": "Rose", "listed": False, "ratio": 0.9}, {"category": 2, "split": "far", "intended": "Fir", "kind": "Fir", "listed": True, "ratio": 0.9}]
    key = [{"source": s, "category": c, "kind": "Rose"} for s in (residual.FLOW, residual.RESIDUAL, f"{residual.RESIDUAL}, strength 0.5", residual.POINT) for c in (1, 2)]
    k = residual.teacher.key
    found = residual.exact(rows, {(1, k("oak")): "V", (1, k("Rose")): "S"}, key, {(1, k("Rose")): "S", (2, k("Fir")): "V", (2, k("Rose")): "U"})
    assert found["all"]["valid"][0] == 0.75 and found["all"]["clear"] == [1, 1] and found["all"]["not clear"] == [1, 2]
    assert found["far"][f"exact - {residual.FLOW}"]["valid"][0] == 1 and found["pairs that were read before, same verdict on valid"] == [1, 1]
