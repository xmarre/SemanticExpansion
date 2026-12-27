"""Continuous feedback on a tiny random encoder. The tests say nothing about Krea 2."""

import json
from types import SimpleNamespace

import pytest
import torch

from semantic_expansion.slots import encoder_competition as competition
from semantic_expansion.slots import encoder_decisions as decisions
from semantic_expansion.slots import encoder_recurrence as recurrence
from semantic_expansion.slots import encoder_translation as before
from tests.test_slot_encoder_choice import Letters
from tests.test_slot_encoder_decisions import collected, encoder  # noqa: F401

PLAN = json.loads(recurrence.PLAN.read_text())
SMALL = {**PLAN, "rows_in_a_batch": 20, "reading_batch": 16, "check_answers": 8, "subset_categories": 2}


def basis_of(site):
    return recurrence.Basis(site.table, site.ends, 120)


def start(site):
    ids, at = site.place(["a cat", "a dog"])
    g = torch.Generator().manual_seed(0)
    return ids, (11, at, 5 * torch.randn(2, 16, generator=g))


def test_rows_are_weighted_means_without_end_tokens(encoder):  # noqa: F811
    site = recurrence.Loop(encoder.model, encoder.tokenizer)
    basis, logits = basis_of(site), torch.randn(3, len(site.table))
    logits[:, site.ends] = 50
    logits[:, 125] = 50
    p = basis.weights(logits, 1.5)
    assert p[:, site.ends].sum() == 0 and p[:, 120:].sum() == 0 and torch.allclose(p.sum(1), torch.ones(3))
    row = basis.row(p)
    torch.testing.assert_close(row.norm(dim=1), p @ basis.length)
    torch.testing.assert_close(torch.nn.functional.cosine_similarity(row, p @ site.table), torch.ones(3))
    best = p.argmax(1)
    cold = basis.row(basis.weights(logits * 100, 0.25))
    torch.testing.assert_close(cold, site.table[best], atol=1e-4, rtol=1e-4)
    # The scrambled row keeps the strongest weight and the concentration, up to the one weight that had to move
    kept: list = []
    probe = SimpleNamespace(table=basis.table, use=basis.use, length=basis.length, row=lambda q: kept.append(q) or basis.row(q))
    recurrence.scrambled_rest(probe, 1)(p, best)
    torch.testing.assert_close(kept[0].sum(1), torch.ones(3))
    torch.testing.assert_close(kept[0].gather(1, best[:, None]), p.gather(1, best[:, None]))
    assert (kept[0] - p).abs().sum() > 0.1 and kept[0][:, ~basis.use].sum() == 0
    recurrence.without_strongest(probe)(p, best)
    assert kept[1].gather(1, best[:, None]).sum() == 0


def test_strongest_token_loop_is_the_greedy_answer_and_a_cold_loop_follows_it(encoder):  # noqa: F811
    site = recurrence.Loop(encoder.model, encoder.tokenizer)
    basis = recurrence.Basis(site.table, site.ends, len(site.table))
    ids, change = start(site)
    state, store = site.begin(ids, change)
    hard = site.feed(state, store, basis, None, 4)
    again = site.feed(state, store, basis, 0.001, 4)
    plain = site.decide(ids, [32], change, 4)
    assert torch.equal(hard["top"], again["top"])
    torch.testing.assert_close(hard["rows"], again["rows"], atol=1e-3, rtol=1e-3)
    for top, stop, row in zip(hard["top"], hard["stop"], plain["tokens"]):
        want = [t for t in row.tolist() if t >= 0]
        assert top[: int(stop)].tolist() == want[: int(stop)]
    assert not any(m._forward_hooks for m in site.model.layers)
    # No row depends on what the loop did before
    torch.testing.assert_close(site.feed(state, store, basis, 1.5, 4)["rows"], site.feed(state, store, basis, 1.5, 4)["rows"])


def test_complete_path(tmp_path, monkeypatch, encoder):  # noqa: F811
    old, run, old_plan, entries, hidden, _ = collected(tmp_path, monkeypatch, encoder)
    trained = SimpleNamespace(before=old.out, run=run.out, out=tmp_path / "trained", started=None, seconds=500, reserve=1, device="cpu", old_plan=old_plan)
    trained.out.mkdir()
    few = {**json.loads(competition.PLAN.read_text()), "steps": 4, "check_every": 2, "own_categories": 4, "named_categories": 4, "slots": 8, "heads": 2, "width": 8, "warmup": 1, "learning_rates": [0.001], "dropouts": [0.0], "runs": 1}
    assert competition.train(trained, few, entries, hidden) == 0
    args = SimpleNamespace(before=old.out, run=run.out, out=tmp_path / "loop", started=None, seconds=900, device="cpu", old_plan=old_plan, reader=lambda a: encoder, words=lambda a: Letters())
    args.out.mkdir()
    judged = before.groups_of(torch.load(old.out / "prepared.pt"), entries, old_plan)[before.UNSEEN]
    with pytest.raises(SystemExit):
        recurrence.measure(args, SMALL, entries, {judged[0]})
    assert recurrence.measure(args, SMALL, entries, hidden) == 0
    note = json.loads((args.out / "run.json").read_text())
    assert note["stopped"] is None and note["chosen place"] in recurrence.FORMS
    kept = torch.load(args.out / "codes.pt")
    # Soft rows read behind the prompt repeat the code of a separate reading
    assert len([k for k in kept["codes"] if k.endswith(recurrence.OWN)]) == 1 + 2 * len(SMALL["temperatures"])
    recurrence.read(args, SMALL, entries)
    for module, folder in ((before, old.out), (decisions, run.out), (competition, trained.out)):
        monkeypatch.setattr(module, "FOLDER", folder)
        for name in ("blind.txt", "letters.txt"):
            (folder / name).write_text("")
    monkeypatch.setattr(before, "earlier", dict)
    lines = recurrence.blind(args.out, SMALL, entries)
    (args.out / "blind.txt").write_text("\n".join(lines) + "\n")
    (args.out / "letters.txt").write_text("\n".join(f"{x.split(' ', 1)[0]}: " + "; ".join(f"{i}U" for i in range(x.count(" | ") + 1)) for x in lines) + "\n")
    score = recurrence.judge(args.out, SMALL, entries, old_plan)
    json.dumps(score)
    values = score["strata"]["values, last number: categories"]
    assert values[recurrence.EXACT]["direction, all"][0] == 1 and score["all valid answers"][recurrence.EXACT]["all"]["exact"][0] > 0.9
    assert set(score["verdict"]["works"]) == {recurrence.soft(t) for t in SMALL["temperatures"]} and len(score["interventions, subset"]["values"]) >= 1 + 2 * 4 + 7
