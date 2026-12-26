"""Clean-code prediction and its analytical reference on an artificial world."""

import json
from types import SimpleNamespace

import torch

from semantic_expansion.slots import choice, clean, learned_feedback, neutral, relations, residual, teacher
from tests.test_slot_choice import SMALL, world


def prepared():
    s, bank, relative, x = world(3.0, 0.2)
    d = choice.Data(s, bank, relative, x, torch.device("cpu"))
    kinds, names = neutral.eligible(d, set())
    codes = torch.stack([torch.nn.functional.normalize(d.x[d.number == k].mean(0), dim=0) for k in kinds.tolist()])
    return s, bank, relative, x, d, neutral.References(d, kinds, codes)


def test_the_arms_repeat_every_random_number_of_the_saved_flow():
    *_, d, refs = prepared()
    pair, arms, seen = residual.Pair(d, SMALL, 30), clean.Arms(d, refs, SMALL, 30), {}
    model = arms.trainers[clean.STORED].model
    assert all(torch.equal(p, q) for p, q in zip(pair.trainers[residual.RESIDUAL].model.parameters(), model.parameters())) and torch.equal(pair.trainers[residual.RESIDUAL].model.mean, model.mean)
    for name, t in (("old", pair.trainers[residual.RESIDUAL]), ("new", arms.trainers[clean.STORED])):
        plain = t.model.loss
        t.model.loss = lambda c, x, g, plain=plain, name=name: (seen.setdefault(name, []).append((c.clone(), x.clone(), g.get_state().clone(), torch.get_rng_state().clone())), plain(c, x, g))[1]
    for _ in range(3):
        pair.step()
        arms.step()
    assert len(seen["old"]) == 3 and all(torch.equal(a, b) for p, q in zip(seen["old"], seen["new"]) for a, b in zip(p, q))


def test_both_losses_differ_only_by_the_weight_of_the_time():
    *_, d, refs = prepared()
    arms = clean.Arms(d, refs, SMALL, 30)
    model = arms.trainers[clean.STORED].model.eval()
    goal, t = torch.randn(64, model.mean.shape[0]), torch.rand(64, 1) * 0.95
    start, hidden = torch.randn_like(goal), model.read(d.context[:64])
    y = (1 - t) * start + t * goal
    a, b = (model.clean(hidden, y, t) - goal).square().mean(1), (model(hidden, y, t) - (goal - start)).square().mean(1)
    assert torch.allclose(a, (1 - t[:, 0]) ** 2 * b, rtol=1e-3) and clean.checks(arms, d.of("train", 4))["passed"]
    # One integration serves both: the last step ends on the forecast itself.
    at, last = torch.tensor(d.of("train", 4)), []
    predict = clean.learned(model, d.place[at])
    end = clean.follow(predict, arms.noise(3), 4, 32, lambda j, y, e: last.append(e))
    assert torch.allclose(end, last[-1], atol=1e-5)
    assert torch.allclose(clean.to_code(end, model, arms.place_anchor[at]), choice.unit(residual.integrate(model, d.place[at], arms.noise(3), 32) + arms.place_anchor[at][:, None]), atol=1e-4)


def test_the_analytical_reference_is_the_true_posterior():
    targets, real = torch.tensor([[[1.0], [-1.0], [9.0]]]), torch.tensor([[True, True, False]])
    oracle, y, t = clean.Oracle(targets, real), torch.tensor([[[0.3]]]), 0.5
    a, b = (torch.exp(-((torch.tensor(0.3) - t * m) ** 2) / (2 * (1 - t) ** 2)) for m in (1.0, -1.0))
    assert torch.allclose(oracle(y, t), ((a - b) / (a + b)).view(1, 1, 1), atol=1e-6)
    # Two equally likely targets are reached equally often, and the end is a target.
    end = clean.follow(oracle, torch.randn(4000, 1, generator=torch.Generator().manual_seed(0)), 1, 32)
    assert float((end.abs() - 1).abs().max()) < 0.01 and abs(float((end > 0).float().mean()) - 0.5) < 0.03


def test_complete_run(tmp_path, monkeypatch):
    s, bank, relative, x, d, refs = prepared()
    learned_feedback.save_states(s, tmp_path / "states.pt")
    torch.save({"mean": relative.mean, "std": relative.std, "basis": relative.basis}, tmp_path / "relative.pt")
    torch.save({"512": x}, tmp_path / "inputs.pt")
    torch.save({"kinds": refs.kinds, "codes": refs.codes}, tmp_path / "references.pt")
    monkeypatch.setattr(choice.widths, "bank_of", lambda *a: bank)
    pair = residual.Pair(d, SMALL, 5)
    pair.step()
    pair.keep(0)
    torch.save({"best": pair.kept[0], "last": pair.kept[0]}, tmp_path / "saved.pt")
    hidden = set(d.of("far", 0)[:2])
    earlier = []
    for c in (c for split in ("near", "far") for c in d.of(split, 0) if c not in hidden):
        got = refs.answers(pair.codes(residual.RESIDUAL, 0, torch.tensor([c]))[0, :5])["kind"].tolist()
        earlier += [{"source": residual.RESIDUAL, "category": c, "kind": d.key[k]} for k in got]
    (tmp_path / "earlier.json").write_text(json.dumps(earlier))
    args = SimpleNamespace(command="train", base=tmp_path, widths=tmp_path, flows=tmp_path / "saved.pt", references=tmp_path / "references.pt", earlier=tmp_path / "earlier.json", out=tmp_path / "out", minutes=5, reserve=0, device="cpu", hidden=hidden)
    args.out.mkdir()
    assert clean.run(args, SMALL) == 0
    result = json.loads((args.out / "train.json").read_text())
    assert result["stopped"] is None and result["checks"]["passed"] and len(set(result["earlier answers of the saved flow repeated"])) == 1
    best = result["analytical reference"][clean.STORED]
    assert best["32 steps" if SMALL.flow_parts == 32 else f"{SMALL.flow_parts} steps"]["listed"] > 0.95 and set(result["approximation"]) == {clean.SAVED, clean.STORED, clean.NEUTRAL}
    args.command = "evaluate"
    assert clean.run(args, SMALL) == 0 and json.loads((args.out / "evaluate.json").read_text())["gate"] == result["gate"]
    args.command = "probe"
    assert clean.run(args, SMALL) == 0
    found = json.loads((args.out / "probe.json").read_text())["states of real kinds"][clean.STORED]
    assert found["near"]["0.75"]["state itself"]["same kind"] > found["near"]["0.25"]["state itself"]["same kind"] and set(found) == set(choice.SPLITS)
    answers = json.loads((args.out / "answers.json").read_text())
    entries = [{"prompt": e.prompt, "split": e.split, "names": e.names} for e in s.entries]
    places = set(d.of("near", 0) + d.of("far", 0)) - hidden
    assert not {r["category"] for r in answers} & hidden
    rows, lines = clean.draw(answers, places, entries, {}, hidden)
    assert {r["source"] for r in rows} == set(clean.SOURCES) and "clean" not in " ".join(lines)
    found = clean.judge(rows, {(r["category"], teacher.key(r["kind"])): "V" for r in rows})
    assert found["sources"]["all"][clean.POINT]["valid"][0] == 1


def test_verdicts_exclude_each_other():
    c = clean.conclude
    assert len({c(0.4, 0, 1, 0.37), c(0.1, 0.4, 1, 0.37), c(0.1, 0.1, 1, 0.37), c(0.1, 0.1, 0.1, 0.37)}) == 4
    assert len(residual.reserved(relations.load(relations.ENTRIES))) == 25


def test_the_normal_cloud_is_the_linear_forecast():
    x = torch.randn(20000, 3, generator=torch.Generator().manual_seed(0)) * torch.tensor([2.0, 1.0, 0.1])
    y = 0.5 * torch.randn_like(x) + 0.5 * x
    made = clean.gaussian(x)(y, 0.5)
    fitted = torch.linalg.lstsq(y, x).solution
    assert float((made - y @ fitted).square().mean()) < 1e-3
