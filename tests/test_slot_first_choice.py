"""The first token of the encoder's answer on a tiny random encoder. The tests say nothing about Krea 2."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from semantic_expansion.slots import encoder_translation as before
from semantic_expansion.slots import first_choice as m
from semantic_expansion.slots import relations, residual
from tests.test_slot_encoder_decisions import OLD_PLAN, encoder  # noqa: F401

PLAN = json.loads(m.PLAN.read_text())


def test_lowering_the_default_is_a_larger_change_of_the_logits():
    g = torch.Generator().manual_seed(0)
    plain, pushed, use = 3 * torch.randn(50, 40, generator=g, dtype=torch.float64), 3 * torch.randn(50, 40, generator=g, dtype=torch.float64), torch.ones(40, dtype=torch.bool)
    use[3] = False
    for k in (0.5, 0.75):
        one = m.scores({"push": 1, "lowered": k, "gate": True}, plain, pushed, None, use, 0.01)
        two = m.scores({"push": 1, "gate": True}, plain, plain + (pushed - plain) / (1 - k), None, use, 0.01)
        assert torch.equal(one.argsort(-1), two.argsort(-1)) and (one.argmax(-1) != 3).all()
        assert (plain.gather(1, one.argmax(-1, keepdim=True))[:, 0] >= plain[:, use].amax(-1) + np.log(0.01)).all()
    # Heat is the same operation with other noise
    gumbel = m.noise(1, 50, 40).double()
    hot, lowered = m.scores({"heat": 2.0}, plain, None, gumbel, use, 0.01), m.scores({"push": 1, "lowered": 0.5}, plain, plain + gumbel, None, use, 0.01)
    assert torch.equal(hot.argmax(-1), lowered.argmax(-1))


def test_noise_draws_from_the_distribution():
    logits = torch.tensor([[2.0, 1.0, 0.0, -1.0]]).expand(20000, -1)
    x = m.scores({"heat": 1.5}, logits, None, m.noise(5, 20000, 4), torch.ones(4, dtype=torch.bool), 0.01).argmax(-1)
    torch.testing.assert_close(torch.bincount(x, minlength=4) / 20000, (logits[0] / 1.5).softmax(-1), atol=0.015, rtol=0)


def test_completion_is_the_greedy_answer(encoder):  # noqa: F811
    site = m.Chooser(encoder.model, encoder.tokenizer)
    ids, at = site.place(["a cat", "a dog"])
    change = (11, at, 5 * torch.randn(2, 16, generator=torch.Generator().manual_seed(0)))
    state, store = site.begin(ids, change)
    first = site._logits(state).argmax(-1)
    want = site.decide(ids, [32], change, 7)
    for row, tokens, log in zip(site.complete(first, store, 6), want["tokens"].tolist(), want["log"].tolist()):
        assert (row is None) == (log == -torch.inf) and (row is None or row == [t for t in tokens if t >= 0])


def test_the_draw_leaves_the_reserved_categories_alone():
    entries, notes = relations.load(relations.ENTRIES), json.loads((before.FOLDER / "seeded.json").read_text())
    hidden = residual.reserved(entries)
    parts = m.drawn(notes, PLAN, hidden)
    assert len(parts[m.UNSEEN]) == 132 and len(parts[m.DEVELOPMENT]) == 24 and not (set(parts[m.UNSEEN]) | set(parts[m.DEVELOPMENT])) & hidden
    assert not {entries[c]["prompt"] for c in hidden} & {*PLAN["fixed prompts"], *PLAN["open prompts"]}
    with pytest.raises(SystemExit):
        m.drawn(notes, PLAN, {parts[m.UNSEEN][0]})


def test_values():
    label = {"e": ("V", "a", "x", False), "b": ("V", "b", "x", False), "c": ("V", "c", "y", True), "d": ("G", "", "", False)}
    v = m.values(["E", "b", "c", "D"], "e", label, [0, 1, 3, 0])
    assert v["different valid identities"] == 3 and v["different valid visual kinds"] == 2 and v["valid"] == 0.75 and v["letter G"] == 0.25
    assert v["repeats the default"] == 0.5 and v["two seeds, two different valid visual kinds"] == pytest.approx(2 / 6) and v["rare kinds, share of all seeds"] == 0.25
    assert v["valid visual kinds after 1 seeds"] == pytest.approx(0.75) and v["valid visual kinds after 4 seeds"] == 2
    assert v["different valid visual kinds from first tokens of rank 4 and lower"] == 1 and m.effective(["x", "x"]) == 1 and m.effective(["x", "y"]) == pytest.approx(2)


def test_complete_path(tmp_path, encoder):  # noqa: F811
    entries = [{"prompt": f"a {w}"} for w in ("cat", "dog", "hat", "cup", "tree")]
    notes = [{"category": c, "part": before.UNSEEN if c < 3 else f"seeded, {before.HELD}", "strength": 0.5} for c in range(5)]
    args = SimpleNamespace(out=tmp_path, started=None, seconds=900, device="cpu", old_plan=OLD_PLAN, notes=notes, reader=lambda a: encoder)
    plan = {**PLAN, "seeds": 4, "development_categories": 2, "repeated_categories": 2, "rows_in_a_batch": 8, "answer_tokens": 3, "fixed prompts": ["a pug"], "open prompts": ["a red cup"]}
    assert m.measure(args, plan, entries, set()) == 0
    got, again = (json.loads((tmp_path / n).read_text()) for n in ("answers.json", "again.json"))
    assert len(got) == 7 and len(again) == 2 and set(got["0"]["arms"]) == set(plan["arms"])
    assert all(np.mean([x == y for x, y in zip(got[k]["arms"][a]["first"], again[k]["arms"][a]["first"])]) >= 0.75 for k in again for a in plan["arms"])
    shown = m.blind(got, 0)
    assert len(shown) == 7 and not any("arm" in str(k) for s in shown for k in s)
    label = m.read_labels([{"id": s["id"], "labels": [["VGWU"[i % 4], f"k{i}", f"v{i // 8}", 0] for i in range(len(s["answers"]))]} for s in shown], shown)
    found = m.judge(got, label, again, plan)
    assert set(found["verdict"]) == {"stronger push", "default lowered", "both", "sampling"} and found["against the reference, unseen"]["push x1"]["gain"] in (0, 1)
    with pytest.raises(SystemExit):
        m.measure(args, plan, entries, set())
