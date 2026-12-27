"""The competitive translator on artificial data. The tests say nothing about Krea 2."""

import json
from types import SimpleNamespace

import pytest
import torch

from semantic_expansion.slots import encoder_competition as competition
from semantic_expansion.slots import encoder_decisions as decisions
from semantic_expansion.slots import encoder_translation as before
from semantic_expansion.slots.selection import unit
from tests.test_slot_encoder_decisions import collected, encoder  # noqa: F401

PLAN = json.loads(competition.PLAN.read_text())
SMALL = {**PLAN, "steps": 20, "check_every": 10, "own_categories": 8, "named_categories": 4, "slots": 16, "heads": 2, "width": 8, "warmup": 2, "learning_rates": [0.001, 0.01], "dropouts": [0.0], "runs": 2}


def small_bank():
    category, kind = torch.tensor([0, 0, 1, 1, 2]), torch.tensor([0, 1, 0, 2, 3])
    codes = unit(torch.randn(5, 6, generator=torch.Generator().manual_seed(0)))
    entry = torch.arange(5)
    return {"codes": codes, "category": category, "kind": kind, "entry": entry, "bank": codes, "bank category": category, "bank kind": kind, "bank dev": torch.tensor([False] * 4 + [True])}


def test_exact_codes_have_the_least_loss_and_an_empty_place_or_a_development_answer_does_not_count():
    d = small_bank()
    rows, real = torch.tensor([[0, 1], [2, 4]]), torch.tensor([[True, True], [True, False]])
    y = d["codes"][rows].clone().requires_grad_()
    found = competition.losses(y, rows, real, d, PLAN)
    sum(found.values()).backward()
    assert torch.isfinite(y.grad).all() and y.grad[1, 1].abs().sum() == 0
    assert found["distance"] == 0 and found["change"] < 1e-6
    # The same kind in another category is no rival, a kind of a development category neither
    score = unit(d["codes"][0]) @ d["bank"].T / PLAN["temperature"]
    rivals = -score[[0, 1, 3]].log_softmax(0)[0]
    one = competition.losses(d["codes"][torch.tensor([[0, 0]])], torch.tensor([[0, 0]]), torch.tensor([[True, False]]), d, PLAN)["all kinds"]
    assert torch.isclose(one, rivals)
    worse = competition.losses(d["codes"][torch.tensor([[1, 0], [3, 4]])], rows, real, d, PLAN)
    assert all(worse[k] > found[k] for k in found)


def test_a_draw_gives_different_answers_of_one_category_with_equal_chance():
    category, pair, rows = torch.tensor([0] * 9 + [0, 1]), torch.tensor([5] * 9 + [6, 7]), torch.arange(11)
    g, seen = torch.Generator().manual_seed(0), []
    for _ in range(300):
        at, real = competition.Rows(category, pair, rows, "cpu").draw(1, 1, g)
        seen.append(int(pair[at[0, 0]])) if real[0, 0] else None
    share = [seen.count(k) / len(seen) for k in (5, 6, 7)]
    assert all(abs(v - 1 / 3) < 0.1 for v in share)
    at, real = competition.Rows(category, pair, rows, "cpu").draw(2, 4, g)
    assert real.sum() == 3 and len(set(pair[at[real]].tolist())) == 3


def test_only_the_memory_is_not_linear():
    x, y = torch.randn(3, 6), torch.randn(3, 6)
    for memory in (False, True):
        net = competition.Translator(6, 4, {**SMALL, "sharpness": 50.0}, 0.0, memory).eval()
        bent = (net(x + y) - net(x) - net(y) + net(torch.zeros(3, 6))).abs().max()
        assert (bent > 1e-3) == memory


def test_complete_path(tmp_path, monkeypatch, encoder):  # noqa: F811
    old, run, old_plan, entries, hidden, _ = collected(tmp_path, monkeypatch, encoder)
    args = SimpleNamespace(before=old.out, run=run.out, out=tmp_path / "trained", started=None, seconds=500, reserve=1, device="cpu", old_plan=old_plan)
    args.out.mkdir()
    with pytest.raises(SystemExit):
        competition.train(args, SMALL, entries, {torch.load(run.out / "decisions.pt")["categories"][0]})
    assert competition.train(args, SMALL, entries, hidden) == 0
    note = json.loads((args.out / "run.json").read_text())
    assert note["stopped"] is None and len(note["trainings"]) == 9 and set(note["chosen run"]) == set(competition.ARMS) and set(note["memory"]) == {competition.MEMORY, competition.TOKEN}
    assert len({t["examples"] for t in note["trainings"]}) <= 2 * SMALL["runs"]
    kept = torch.load(args.out / "networks.pt")
    assert len(kept) == 12
    # The saved network and scales repeat the saved codes
    monkeypatch.setattr(before, "FOLDER", old.out)
    monkeypatch.setattr(before, "earlier", dict)
    monkeypatch.setattr(decisions, "FOLDER", run.out)
    for folder in (old.out, run.out):
        (folder / "blind.txt").write_text("")
        (folder / "letters.txt").write_text("")
    lines = competition.blind(args.out, SMALL, entries)
    (args.out / "blind.txt").write_text("\n".join(lines) + "\n")
    (args.out / "letters.txt").write_text("\n".join(f"{x.split(' ', 1)[0]}: " + "; ".join(f"{i}U" for i in range(x.count(" | ") + 1)) for x in lines) + "\n")
    score = competition.judge(args.out, SMALL, entries, old_plan)
    json.dumps(score)
    values = score[before.UNSEEN]["strata"]["values, last number: categories"]
    assert values[competition.EXACT]["exact, all"][0] > 0.9 and values[competition.EXACT]["direction, all"][0] == 1
    assert set(score["verdict"]["exact and clear"]) == set(competition.ARMS)
    # Time runs out before every arm has finished one setting
    late = SimpleNamespace(**{**vars(args), "out": tmp_path / "late", "seconds": 0})
    late.out.mkdir()
    assert competition.train(late, SMALL, entries, hidden) == 1 and json.loads((late.out / "run.json").read_text())["stopped"]
