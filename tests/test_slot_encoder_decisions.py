"""The complete path from collected answers to values on a tiny random encoder and an artificial world. The tests say nothing about Krea 2."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from semantic_expansion.slots import choice as selectors
from semantic_expansion.slots import encoder_decisions as decisions
from semantic_expansion.slots import encoder_translation as before
from semantic_expansion.slots import learned_feedback, loop, neutral, train
from semantic_expansion.slots.selection import unit
from tests.test_slot_choice import world
from tests.test_slot_encoder_choice import Letters
from tests.test_slot_encoder_translation import SMALL as OLD_PLAN
from tests.test_slots import encoder_model, fusion_model

PLAN = json.loads(decisions.PLAN.read_text())
SMALL = {**PLAN, "seeds": 4, "rows_in_a_batch": 20, "answer_tokens": 5, "check_names": 8, "folds": 2, "ridges": [0.01, 1.0], "directions": 4, "sample": 5}


@pytest.fixture
def encoder():
    text = SimpleNamespace(PREFIX="draw: ", SUFFIX=" end", tokenizer=Letters(), text_encoder=encoder_model().float())
    return train.Encoder(text, fusion_model().float())


def test_final_states_give_the_logits_and_written_tokens_equal_the_greedy_answer(encoder):
    site = decisions.Reader(encoder.model, encoder.tokenizer)
    ids, at = site.place(["a cat", "a dog"])
    zero = torch.zeros(2, 16)
    got = site.decide(ids, [32, 35], (11, at, zero), 4)
    plain = site.last(ids, [32, 35], 4)
    torch.testing.assert_close(got["states"][:, :2].float(), plain["states"].float(), atol=1e-2, rtol=1e-2)
    logits = got["states"][:, 2].float() @ site.table.T
    assert torch.equal(logits.argmax(-1), got["first"]) and torch.equal(got["first"], plain["logits"].argmax(-1))
    for (answer, p), row, log in zip(plain["answers"], got["tokens"], got["log"]):
        assert (answer == "<unfinished>") == bool(log == -torch.inf) and (log == -torch.inf or abs(float(log.exp()) - p) < 1e-3 and site.tokenizer.decode([t for t in row.tolist() if t >= 0]) == answer)
    assert not any(m._forward_hooks for m in (site.model.embed_tokens, *site.model.layers))


def test_target_states_equal_the_stored_way(encoder):
    second = loop.SecondPass(encoder)
    code = SimpleNamespace(turn=torch.zeros(2, 3))
    way = lambda states, counts: torch.zeros(len(states), 3)  # noqa: E731
    way.turn = code.turn
    got = decisions.targets(second, way, ["a cat", "a dog", "a cat"], ["lynx", "pug", "manx cat"], lambda: True, 2)
    states, counts, _ = second.names(["a cat,", "a dog,", "a cat,"], ["lynx", "pug", "manx cat"])
    assert torch.equal(got["counts"], counts) and len(got["taps"]) == int(counts.sum()) == len(got["states"])
    torch.testing.assert_close(got["states"].float(), torch.cat([s[:n] for s, n in zip(states, counts)]).float(), atol=1e-2, rtol=1e-2)
    assert decisions.targets(second, way, ["a cat"], ["lynx"], lambda: False) is None


def test_balanced_weights_and_fits_find_a_rule_and_differences_ignore_the_category():
    category, kind = torch.tensor([0, 0, 0, 0, 1]), torch.tensor([3, 3, 3, 4, 3])
    assert decisions.even(category, kind).tolist() == pytest.approx([1 / 3, 1 / 3, 1 / 3, 1, 1])
    g = torch.Generator().manual_seed(0)
    x, w, a = torch.randn(300, 6, generator=g, dtype=torch.float64), torch.rand(300, generator=g, dtype=torch.float64), torch.randn(6, 3, generator=g, dtype=torch.float64)
    fold = torch.arange(300) % 3
    for center in (True, False):
        y = x @ a + (2.0 if center else 0.0)
        ridge, score, way = decisions.Fit(x, y, w, fold, 3, center).choose((1e-6, 1.0), lambda p, r, y=y: -float((p - y[r]).square().mean()))
        assert ridge == 1e-6 and score > -1e-6 and torch.allclose(way(x), y, atol=1e-3)
    sim = np.array([[0.9, 0.8], [0.9, 0.85]])
    assert decisions.order_kept(sim, {0: 0, 1: 1}, {0: 0, 1: 1}) == [1.0] and before.pairs(sim, {0: 0, 1: 1}, {0: 0, 1: 1}) == [0.0]


def test_answers_take_the_spelling_of_the_lists():
    names = {("saint", "bernard"): "saint bernard"}
    assert decisions.spelled("A Saint Bernard.", names) == "saint bernard" and decisions.spelled("The Blue Thing", names) == "blue thing"


def collected(tmp_path, monkeypatch, encoder):
    """The artificial world with both runs collected and fitted."""
    s, bank, relative, _ = world(3.0, 0.2)
    second = loop.SecondPass(encoder)
    states, counts, closing = second.names([f"{learned_feedback.wordings(s.entries[c].prompt)[0]}," for c in s.category.tolist()], s.names)
    s.mean, s.std = states.flatten(0, 1).mean(0), states.flatten(0, 1).std(0)
    s.states, s.counts = (states - s.mean) / s.std * (torch.arange(states.shape[1]) < counts[:, None])[..., None], counts
    s.closing, s.again = closing, s.states
    pooled = loop.Codes.pool(s.states, s.counts)
    made = loop.Codes.fit(pooled[s.used], s.category[s.used], 8, 8)
    x, bank = made(pooled), learned_feedback.Bank(s, made, torch.device("cpu"))
    d = selectors.Data(s, bank, relative, x, torch.device("cpu"))
    learned_feedback.save_states(s, tmp_path / "states.pt")
    torch.save({"mean": relative.mean, "std": relative.std, "basis": relative.basis}, tmp_path / "relative.pt")
    torch.save({"512": x}, tmp_path / "inputs.pt")
    monkeypatch.setattr(selectors.widths, "bank_of", lambda *a: bank)
    hidden = set(d.of("far", 0)[:2])
    kinds, names = neutral.eligible(d, hidden)
    torch.save({"kinds": kinds, "names": names, "codes": unit(torch.stack([d.x[d.number == k].mean(0) for k in kinds]))}, tmp_path / "references.pt")
    entries = [{"prompt": e.prompt, "split": e.split, "names": list(e.names)} for e in s.entries]
    old_plan = {**OLD_PLAN, "rule": {**OLD_PLAN["rule"], "exact_codes": 0.0}}
    old = SimpleNamespace(base=tmp_path, widths=tmp_path, references=tmp_path / "references.pt", out=tmp_path / "old", started=None, seconds=500, device="cpu", reader=lambda a: before.Reader(encoder.model, encoder.tokenizer))
    old.out.mkdir()
    before.prepare(old, old_plan, entries, hidden)
    assert before.measure(old, old_plan, entries, hidden) == 0
    tokens = torch.load(old.out / "tokens.pt")
    known = before.Known(torch.load(old.out / "prepared.pt"), entries)
    changed = torch.load(old.out / "seeded.pt")
    for c, r in changed.items():
        r["answers"] = [(entries[c]["names"][i % 3], 0.9) for i in range(len(r["answers"]))]
    torch.save(changed, old.out / "seeded.pt")
    for name in ("fit", "judged"):
        part = torch.load(old.out / f"{name}.pt")
        part["first"] = torch.tensor([tokens["spellings"][known.own[r]][0][0] for r in part["rows"]])
        torch.save(part, old.out / f"{name}.pt")
        tokens["tokens"] = torch.cat([tokens["tokens"], part["first"]]).unique()
    tokens["rows"] = encoder.model.embed_tokens.weight[tokens["tokens"]].detach().half()
    torch.save(tokens, old.out / "tokens.pt")
    before.fit(old, old_plan, entries)

    args = SimpleNamespace(base=tmp_path, widths=tmp_path, before=old.out, out=tmp_path / "new", started=None, seconds=500, reserve=1, device="cpu", old_plan=old_plan, reader=lambda a: encoder)
    args.out.mkdir()
    assert decisions.prepare(args, (8, 8))["passed"]
    with pytest.raises(SystemExit):
        decisions.collect(args, SMALL, entries, {0})

    def write(self, logits, cache, steps):
        out = torch.full((len(logits), steps), -1)
        for i in range(len(out)):
            for j, ch in enumerate(f"K{(i * 7) % 60}"):
                out[i, j] = ord(ch)
        return out, torch.where(torch.arange(len(out)) % 9 == 8, -torch.inf, -0.1)

    monkeypatch.setattr(decisions.Reader, "_write", write)
    assert decisions.collect(args, SMALL, entries, hidden) == 0
    run = json.loads((args.out / "run.json").read_text())
    assert run["stopped"] is None and run["stored names read again"]["mean cosine"] > 0.999 and run["evaluation states read again"]["same first token"] == 1 and run["evaluation states read again"]["mean cosine"] > 0.999
    assert (args.out / "taps.pt").exists() and not {c for c, _ in torch.load(args.out / "targets.pt")["pairs"]} & hidden
    found = decisions.fit(args, SMALL, entries)
    assert found["main fit"] in decisions.DIRECT and set(found["fits"]) == {*decisions.DIRECT, *decisions.DIAGNOSIS, decisions.SPLIT, decisions.CHANGE, decisions.CENTERED}

    return old, args, old_plan, entries, hidden, found


def test_complete_path(tmp_path, monkeypatch, encoder):
    old, args, old_plan, entries, _, found = collected(tmp_path, monkeypatch, encoder)
    monkeypatch.setattr(before, "FOLDER", old.out)
    monkeypatch.setattr(before, "earlier", dict)
    (old.out / "blind.txt").write_text("")
    (old.out / "letters.txt").write_text("")
    lines = decisions.blind(args.out, SMALL, entries)
    (args.out / "blind.txt").write_text("\n".join(lines) + "\n")
    (args.out / "letters.txt").write_text("\n".join(f"{x.split(' ', 1)[0]}: " + "; ".join(f"{i}U" for i in range(x.count(" | ") + 1)) for x in lines) + "\n")
    score = decisions.judge(args.out, SMALL, entries, old_plan)
    json.dumps(score)
    part = score[before.UNSEEN]
    assert "?" not in str(score["sample of answers outside the lists of their training category"]) and part["detail"]["values, last number: categories"][found["main fit"]]["direction between two choices"][3] > 0
    assert part["main"]["values, last number: categories"]["unchanged answer"]["two choices, both followed"][0] == 0 and set(score["verdict"]) == {"seeded", "against the map from named requests", "against the first token and the category"}
