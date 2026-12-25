"""Restoration of kinds without prompt or category, on an artificial world."""

import inspect
import json
from types import SimpleNamespace

import torch

from semantic_expansion.slots import choice, clean, learned_feedback, relations, residual, restore
from tests.test_slot_choice import SMALL
from tests.test_slot_clean import prepared


def test_related_names_are_found():
    found = restore.related_names(["hot pot", "center punch", "punch bowl", "pointe shoes", "oak"], ["hotpot", "punch", "pointe shoe"])
    assert found == {"hot pot", "center punch", "pointe shoes"}


def test_no_held_kind_can_train():
    *_, d, refs = prepared()
    hidden = set(d.of("far", 0)[:2])
    rows, held, note = restore.permitted(d, refs, hidden, closest=1.0)
    kinds = d.number[rows].unique()
    assert len(kinds) == note["kinds left"] > 0 and not held[kinds].any()
    assert all(d.s.entries[c].split == "train" for c in d.category[rows].unique().tolist())
    for c in (c for s in ("dev", "near", "far") for c in d.of(s, 0) if c not in hidden):
        assert held[d.listed[c]].all()


def test_the_network_sees_a_code_and_nothing_else():
    assert list(inspect.signature(restore.Restorer.restore).parameters) == ["self", "codes", "start", "parts"]
    model = restore.Restorer(8, 16)
    assert not any("context" in n or "refer" in n for n, _ in model.named_buffers())


def test_a_perfect_forecast_reaches_the_kind_and_a_clean_code_stays():
    model, goal = restore.Restorer(8, 16).eval(), choice.unit(torch.randn(5, 8))
    model.forward = lambda y, a: goal
    out = model.restore(choice.unit(torch.randn(5, 8)), 0.3)
    assert torch.allclose(out, goal, atol=1e-5)
    turned = restore.noisy(goal, torch.randn(5, 8), 60)
    assert torch.allclose((turned * goal).sum(1), torch.full((5,), 0.5), atol=1e-5) and torch.allclose(turned.norm(dim=1), torch.ones(5), atol=1e-5)


def test_training_restores_kinds_that_it_saw():
    *_, d, refs = prepared()
    rows, *_ = restore.permitted(d, refs, set(), closest=1.0)
    corrupt, g = restore.Corruption(d, rows), torch.Generator().manual_seed(0)
    y, a, goal = corrupt.batch(64, g, 0.0)
    assert torch.allclose(y.norm(dim=1), torch.ones(64), atol=1e-4)
    trainer = choice.Trainer(restore.Restorer(d.x.shape[1], 64), choice.Settings(), 400, d.device)
    trainer.model.lengths = corrupt.lengths(g)
    trainer.average.copy.lengths = trainer.model.lengths
    for _ in range(400):
        trainer.step(restore.loss_of(trainer.model, *corrupt.batch(128, g)))
    y, _, goal = corrupt.batch(256, g, 0.6)
    model = trainer.model.eval()
    before, after = (choice.unit(y) * goal).sum(1).mean(), (model.restore(choice.unit(y), 0.6) * goal).sum(1).mean()
    assert after > before


def rows_of(better: bool):
    out = []
    for c in range(12):
        for s in restore.SOURCES:
            for t in restore.TREATMENTS:
                for i in range(5):
                    good = t == restore.RESTORED and better
                    out.append({"category": c, "split": "near" if c % 2 else "far", "source": s, "treatment": t, "kind": f"k{i % 2}", "seen": False, "ratio": 0.5 if good else 0.95})
    return out


def test_fixed_criteria():
    label = {(c, k): "V" for c in range(12) for k in ("k0", "k1")}
    good, bad = (restore.judge(rows_of(b), label, 0.8) for b in (True, False))
    assert restore.actual(good["restored minus"]["all"][restore.MAIN[0]])["passed"]
    assert not restore.actual(bad["restored minus"]["all"][restore.MAIN[0]])["passed"]
    gate = lambda p, t=False, n=True: {"passed": p, "trained kinds improve": t, "no damage": n}  # noqa: E731
    yes, no = {"a": {"passed": True}}, {"a": {"passed": False}}
    assert restore.conclude(gate(True), yes) == "restoration improves real selector outputs"
    assert restore.conclude(gate(True), no) == restore.conclude(gate(True, n=False), yes) == "restoration of unseen kinds works on artificial corruption only"
    assert restore.conclude(gate(False, True), no) == "only trained kinds are restored" and restore.conclude(gate(False), no) == "nothing is restored"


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
    saved = {"best": pair.kept[0], "last": pair.kept[0]}
    torch.save(saved, tmp_path / "saved.pt")
    arms = clean.Arms(d, refs, SMALL, 5)
    arms.step()
    arms.keep(0)
    flows = {"best": arms.kept[0], "last": arms.kept[0]}
    torch.save(flows, tmp_path / "clean.pt")
    hidden, earlier = set(d.of("far", 0)[:2]), []
    for split in ("near", "far"):
        chosen = [c for c in d.of(split, 0) if c not in hidden]
        codes = restore.selectors(d, arms, flows, saved, torch.tensor(chosen), SMALL.seeds)[clean.STORED][:, : residual.DRAWS]
        for c, row in zip(chosen, codes):
            earlier += [{"source": clean.STORED, "category": c, "kind": d.key[k]} for k in refs.answers(row)["kind"].tolist()]
    (tmp_path / "earlier.json").write_text(json.dumps(earlier))
    real = restore.permitted
    monkeypatch.setattr(restore, "permitted", lambda d, refs, hidden: real(d, refs, hidden, closest=1.0))
    args = SimpleNamespace(command="train", base=tmp_path, widths=tmp_path, flows=tmp_path / "saved.pt", clean=tmp_path / "clean.pt", references=tmp_path / "references.pt", earlier=tmp_path / "earlier.json", out=tmp_path / "out", minutes=5, reserve=0, device="cpu", hidden=hidden, steps=60, least=1, batch=64, width=32, least_kinds=1)
    args.out.mkdir()
    assert restore.run(args, SMALL) == 0
    result = json.loads((args.out / "train.json").read_text())
    assert result["stopped"] is None and len(set(result["earlier answers of the clean-code flow repeated"])) == 1
    assert set(result["selectors"]) == set(choice.SPLITS) and "passed" in result["synthetic gate"]
    rows = relations.load(args.out / "answers.json")
    args.command = "evaluate"
    assert restore.run(args, SMALL) == 0 and json.loads((args.out / "evaluate.json").read_text())["synthetic gate"] == result["synthetic gate"]
    assert {r["treatment"] for r in rows} == set(restore.TREATMENTS) and not {r["category"] for r in rows} & hidden
    label = {(r["category"], restore.teacher.key(r["kind"])): "V" for r in rows}
    found = restore.judge(rows, label, result["clarity"]["limit"])
    assert found["values"]["all"][clean.STORED][restore.RETRIEVED]["valid"][0] == 1
