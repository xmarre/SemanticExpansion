"""Stored rows before a request on a tiny random model. The tests say nothing about Krea 2."""

import json
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import load_file

from semantic_expansion.slots import first_choice as last
from semantic_expansion.slots import relations, residual
from semantic_expansion.slots import stored_rows as m
from tests.test_slot_encoder_decisions import encoder  # noqa: F401
from tests.test_slot_enumeration import Lines

PLAN = json.loads(m.PLAN.read_text())
SMALL = {**PLAN, "seeds": 4, "answer_tokens": 3, "rows_in_a_batch": 8, "candidates": 64, "heats": [4.0]}


@pytest.fixture
def site(encoder):  # noqa: F811
    return m.Rows(encoder.model, Lines())


def test_stored_rows_equal_the_same_text(site):
    head, tails = site.ids("Think of many. "), [site.ids(t) for t in ("a cat", "a very small dog", "an oak")]
    whole, stored = [head + t for t in tails], site.store(head)
    text, rows = site.logs(whole), site.logs(tails, stored)
    assert torch.allclose(text.exp(), rows.exp(), atol=1e-5) and stored[0][0].shape[2] == len(head)
    # Without the rows, or with rows of another sentence, the request is another one
    assert not torch.allclose(text.exp(), site.logs(tails).exp(), atol=1e-5)
    gumbel = m.shift.enumeration.noise(SMALL, len(site.table))
    a, b = (site.draw(x, ["1", "2", "3"], gumbel, SMALL, f) for x, f in ((whole, None), (tails, stored)))
    assert [[r["ids"] for r in x] for x in a] == [[r["ids"] for r in x] for x in b]


def test_a_pure_temperature_is_recognized():
    p = torch.randn(3, 200).log_softmax(-1) * 3
    p = p.log_softmax(-1)
    other = p[:, torch.randperm(200)].log_softmax(-1)
    for q, low, high in ((((p / 2).log_softmax(-1)), 0.0, 0.01), (other, 0.2, 1.01)):
        for x in m.changes(p, q, 0.01):
            assert low <= x["left after the best temperature"] / x["distance"] <= high
    assert m.changes(p, (p / 2).log_softmax(-1), 0.01)[0]["best temperature"] == pytest.approx(2, rel=0.05)


def test_the_prompts_are_fresh_and_not_reserved():
    entries = relations.load(relations.ENTRIES)
    work, tuned = m.prompts_of(PLAN)
    parts = [sum(r["part"] == p for r in work.values()) for p in m.PARTS]
    own = {int(k.split()[-1]) for k, r in work.items() if r["part"] != m.FIXED}
    assert parts == [100, 30, 20] and len(own) == 130 and not own & residual.reserved(entries) and not own & {int(k) for k in tuned}


def test_complete_path(tmp_path, encoder):  # noqa: F811
    work = {"1": {"part": m.OPEN, "prompt": "a cat"}, "2": {"part": m.OPEN, "prompt": "a tree"}, "constrained 3": {"part": m.CONSTRAINED, "prompt": "a red cat"}, "fixed 0": {"part": m.FIXED, "prompt": "a violin"}}
    args = SimpleNamespace(out=tmp_path, started=None, seconds=900, device="cpu", reader=lambda a: SimpleNamespace(model=encoder.model, tokenizer=Lines()))
    assert m.measure(args, SMALL, work, {"8": "a dog", "9": "a fish"}) == 0
    got, run, histories = (json.loads((tmp_path / n).read_text()) for n in ("answers.json", "run.json", "histories.json"))
    assert not run["skipped"] and run["text against stored rows, answers"]["same tokens, share of all seeds"] == 1 and run["text against stored rows, first token"]["text, stored rows"]["largest"] < 1e-3
    assert {m.PLAIN, m.ROWS, m.NEUTRAL, m.HOT, m.WIDE_HOT, m.NOT, m.ROWS_NOT, m.AFTER, m.BEFORE, m.SECOND} == set(got["1"]["arms"]) and histories
    assert m.ROWS.replace(" ", "_") in load_file(str(tmp_path / m.LOGITS))
    shown = m.ask(got, SMALL)
    label = last.read_labels([{"id": s["id"], "labels": [["VVCU"[i % 4], f"k{i}", f"v{i // 3}", 0] for i in range(len(s["answers"]))]} for s in shown], shown)
    found = m.judge(got, label, histories, run["temperature"]["main heat arm"], SMALL)
    assert found["prompts"]["open"] == 2 and m.ROWS_HALF in found["means"]["open"] and found["verdict"]["open"]["rows against heat"] in ("first is better", "second is better", "inconclusive")
    json.dumps(found)
