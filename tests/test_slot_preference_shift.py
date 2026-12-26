"""Moved changes of one encoder state on a tiny random model. The tests say nothing about Krea 2."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from safetensors.torch import load_file

from semantic_expansion.slots import every_token as single
from semantic_expansion.slots import first_choice as last
from semantic_expansion.slots import preference_shift as m
from semantic_expansion.slots import relations, residual
from tests.test_slot_encoder_decisions import encoder  # noqa: F401
from tests.test_slot_enumeration import Lines

PLAN = json.loads(m.PLAN.read_text())
SMALL = {**PLAN, "seeds": 4, "answer_tokens": 3, "rows_in_a_batch": 8, "points": [1, 2], "candidates": 64}


@pytest.fixture
def site(encoder):  # noqa: F811
    return m.Shifter(encoder.model, Lines())


def test_only_the_last_request_token_changes(site):
    texts, blocks = ["a cat", "a very small dog", "an oak"], len(site.model.layers)
    plain, h = site.look(texts, SMALL, keep=True)
    goal, wanted = site.look(["one owl", "two owls", "no owls"], SMALL, keep=True)
    for p in (1, blocks):
        logs, now = site.look(texts, SMALL, (p, wanted[:, p].float() - h[:, p].float()), keep=True)
        assert torch.allclose(now[:, p], wanted[:, p], atol=1e-4) and torch.equal(now[:, p - 1], h[:, p - 1])
        # At the end nothing reads the request again, so the state decides the first token alone
        assert torch.allclose(logs.exp(), goal.exp(), atol=1e-4) == (p == blocks)
    assert torch.equal(site.look(texts, SMALL, (1, torch.zeros_like(h[:, 1].float())))[0], plain)
    gumbel = m.enumeration.noise(SMALL, len(site.table))
    same = [site.answers(texts, ["1", "2", "3"], gumbel, SMALL, c) for c in (None, (1, torch.zeros_like(h[:, 1].float())))]
    assert same[0] == same[1] and [len(r) for r in same[0]] == [4, 4, 4]


def test_donors_share_no_domain_with_the_evaluation():
    entries = relations.load(relations.ENTRIES)
    hidden, saved = residual.reserved(entries), json.loads((single.FOLDER / "answers.json").read_text())
    used = {int(k) for k, r in saved.items() if k.isdigit() and r["part"] in m.PARTS}
    got = m.donors(entries, used, hidden, PLAN)
    assert not set(got) & (hidden | used)
    domains = {entries[c]["domain"] for c in used}
    assert all((entries[c]["domain"] in domains) == (p == m.RELATED) for c, p in got.items())
    assert sum(p == m.DONOR for p in got.values()) >= 100


def test_requests_differ_only_in_the_added_sentences():
    texts = [m.request(PLAN, "a puppet", c, "Many exist.", "String puppet", "Oak") for c in m.CELLS]
    assert len(set(texts)) == 5 and all(t.endswith("Which specific kind is it? Answer with the name only." + m.knowledge.TURN) for t in texts)
    assert m.request(PLAN, "a puppet", m.PLAIN, "") == m.knowledge.KREA + "Subject: a puppet. Which specific kind is it? Answer with the name only." + m.knowledge.TURN
    assert "String puppet" not in texts[4] and "Oak" not in "".join(texts[:4])


def test_parts_add_up():
    h = torch.randn(3, 5, 7)
    x = m.components(h)
    assert torch.allclose(x["D"] + x["E"] + x["I"], x["C"], atol=1e-5)


def test_complete_path(tmp_path, encoder, monkeypatch):  # noqa: F811
    monkeypatch.setattr(m.Shifter, "strongest", lambda self, texts, plan: [["Fir", "Yew", "Ash"][i % 3] for i in range(len(texts))])
    entries, hidden = [{"domain": f"d{i // 4}", "prompt": f"a cat {i}"} for i in range(40)], {39}
    arms = {single.STRONGEST: [0], "every token, T 2": [0, 1, 1, 0]}
    parts = {**dict.fromkeys(("0", "4"), single.UNSEEN), **dict.fromkeys(("8", "9"), single.DEVELOPMENT), "fixed 0": single.FIXED, "open 0": single.OPEN}
    saved = {k: {"part": p, "prompt": entries[int(k)]["prompt"] if k.isdigit() else k, "arms": arms, "answers": [{"text": "Oak"}, {"text": "Elm"}]} for k, p in parts.items()}
    reader = SimpleNamespace(model=encoder.model, tokenizer=Lines())
    args = SimpleNamespace(out=tmp_path, started=None, seconds=900, device="cpu", saved=saved, reader=lambda a: reader)
    assert m.measure(args, SMALL, entries, hidden) == 0
    got, run, about = (json.loads((tmp_path / n).read_text()) for n in ("answers.json", "run.json", "states.json"))
    assert not run["skipped"] and run["checks"]["zero change, largest difference of a log probability"] == 0 and run["checks"]["own change at the end against the complete request, first token: mean total variation"] < 1e-3
    assert max(run["checks"]["own change against the donor state, relative"].values()) < 1e-3
    h = load_file(str(tmp_path / m.STATES))["states"]
    assert h.shape[:2] == (len(about["rows"]), 5) and "39" not in about["rows"]
    json.dumps(m.analyze(h, about["rows"], got, [1, 2]), allow_nan=True)
    known = {k: {"oak": ("V", "oak", "oak", False), "elm": ("V", "elm", "elm", False)} for k in parts}
    shown = m.ask(got, SMALL, known)
    assert {s["id"] for s in shown} == {"0", "4", "fixed 0", "open 0"} and all(set(s) == {"id", "task", "prompt", "known", "answers"} for s in shown)
    new = last.read_labels([{"id": s["id"], "labels": [["VVCU"[i % 4], f"k{i}", f"v{i // 3}", 0] for i in range(len(s["answers"]))]} for s in shown], shown)
    found = m.judge(got, saved, {k: {**known[k], **new.get(k, {})} for k in known}, {"0": 1.0, "4": 3.0}, SMALL, run["place"]["chosen"])
    assert found["categories"] == {"all": 2, "narrow": 1, "other": 1} and set(found["verdict"]) == {"all", "narrow", "other"}
    json.dumps(found)


def test_values_separate_membership_from_conditions():
    label = {"falcon": ("C", "", "", False), "ostrich": ("V", "ostrich", "ostrich", False), "emu": ("V", "emu", "emu", True), "bird": ("G", "", "", False)}
    rows = [{"text": t, "tokens": 1, "first token, log chance against the ordinary favorite": v, "list mark or line break": False} for t, v in (("Falcon", 0.0), ("Emu", -9.0), ("Emu", -9.0), ("Bird", -1.0))]
    v = m.read(rows, "Ostrich", label, {"ostrich"}, 0.01)
    assert v["valid"] == 0.5 and v["member of the category"] == 0.75 and v["members that keep every condition"] == pytest.approx(2 / 3)
    assert v["another kind dominates"] == 1 and v["valid, first token outside the ordinary gate"] == 0.5 and v["valid kinds never in 48 single answers"] == 1
    assert np.isfinite(list(v.values())).all()
