"""Seeded change of one encoder state, on a tiny random model and on made-up probabilities. The tests say nothing about Krea 2."""

import json
import math

import numpy as np
import pytest
import torch

from semantic_expansion.slots import encoder_choice as choice
from semantic_expansion.slots import relations, residual
from tests.test_slots import encoder_model

PLAN = json.loads(choice.PLAN.read_text())


class Letters:
    """One token per character."""

    def __call__(self, text):
        return type("Tokens", (), {"input_ids": [min(ord(c), 127) for c in text]})

    def decode(self, ids):
        return "".join(chr(i) if i > 31 else "?" for i in ids)


@pytest.fixture
def site():
    return choice.Site(encoder_model().float(), Letters(), 17)


def entries():
    make = lambda split, p, names: {"split": split, "prompt": p, "names": names, "domain": "x"}  # noqa: E731
    return [make("test", "a cat", ["tabby", "lynx", "puma", "manx", "lion", "ocelot", "tiger", "serval"]), make("test", "a dog", ["pug", "boxer", "husky", "corgi", "akita", "beagle", "collie", "setter"]), *(make("train", f"a {w}", [f"{w}{k}" for k in "abcde"]) for w in ("hat", "cup", "pan", "boat")), make("dev", "a tree", ["oak", "elm", "ash"])]


SMALL = {**PLAN, "categories": [0, 1], "rank": 4, "kind_categories": 4, "seeds": 6, "factors": [0.1, 0.5, 2.0], "levels": [0.01], "draws": 2, "plain_draws": 4, "answer_tokens": 4, "answers": 5, "listed": 3, "controls": 2, "layer_categories": 1}


def test_the_plan_leaves_the_reserved_categories_alone():
    found = relations.load(relations.ENTRIES)
    assert len(set(PLAN["categories"])) == 24 and not set(PLAN["categories"]) & residual.reserved(found)
    assert sorted(c for part in PLAN["types"].values() for c in part) == sorted(PLAN["categories"])
    assert sorted(found[c]["split"] for c in PLAN["categories"]) == ["far"] * 12 + ["near"] * 12


def test_cached_scores_equal_complete_passes_with_and_without_a_change(site):
    e = entries()[0]
    for delta in (torch.zeros(1, 16), torch.randn(1, 16) * 3):
        assert choice.exact(site, e, delta)["largest difference of an answer"] < 1e-3
    start = site.begin(site.ask(e["prompt"]))
    assert torch.allclose(site.last(start, 2)[0], site.last(start, 2, torch.zeros(2, 16))[0], atol=1e-5)
    assert not torch.allclose(site.last(start, 1)[0], site.last(start, 1, torch.ones(1, 16) * 3)[0], atol=1e-3)
    assert not site.model.layers[17]._forward_hooks


def test_replacing_a_state_by_itself_changes_nothing(site):
    text = site.ask("a cat")
    own, start = site.states([text, "short"], [17])[:1, 0], site.begin(text)
    assert torch.allclose(site.last(start, 1)[0], site.last(start, 1, replace=own)[0], atol=1e-4)


def test_a_complete_answer_is_never_more_likely_than_its_first_token(site):
    logits, cache = site.last(site.begin(site.ask("a cat")), 1)
    p = logits.softmax(-1)[0]
    single = site.score(logits, cache, [[i] for i in range(128)], [1.0, 2.0])[0].exp()
    assert torch.all(single[:, 0] <= p + 1e-6) and single.shape == (128, 2)


def test_measure_blind_and_judge_run_on_a_tiny_model(site, tmp_path, monkeypatch):
    monkeypatch.setattr(choice, "open_site", lambda args: site)
    monkeypatch.setattr(relations, "load", lambda path, real=relations.load: entries() if path == relations.ENTRIES else real(path))
    monkeypatch.setattr(residual, "reserved", lambda e: set())
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps(SMALL))
    monkeypatch.setattr(choice, "PLAN", plan)
    out = ["--out", str(tmp_path / "run"), "--device", "cpu"]
    assert choice.main(["measure", *out]) == 0
    run = json.loads((tmp_path / "run/run.json").read_text())
    assert run["stopped"] is None and run["check against the plain way"]["passed"]
    assert choice.main(["blind", *out]) == 0
    lines = (tmp_path / "run/blind.txt").read_text().splitlines()
    letters = [f"{x.split(' ', 1)[0]}: " + "; ".join(f"{i}{'VGWU'[i % 4]}" for i in range(len(x.split(": ", 1)[1].split(" | ")))) for x in lines]
    (tmp_path / "run/letters.txt").write_text("\n".join(letters))
    assert choice.main(["judge", *out]) == 0
    level = json.loads((tmp_path / "run/score.json").read_text())["levels"]["0.01"]
    assert level["categories"] == 2
    plain = level["values"][choice.PLAIN]
    assert plain["information"][0] == pytest.approx(0, abs=1e-9) and plain["answer divergence"][0] == 0


def group(rows):
    return np.array(rows, float), [("V", "a"), ("V", "b"), ("U", "x"), ("?", "not scored")]


def test_confident_choices_and_a_flat_distribution_are_told_apart():
    plan = {**PLAN, "seeds": 2}
    sure = choice.described(*group([[0.9, 0.0, 0.0, 0.1], [0.0, 0.9, 0.0, 0.1]]), 0, plan)
    flat = choice.described(*group([[0.45, 0.45, 0.0, 0.1]] * 2), 0, plan)
    wrong = choice.described(*group([[0.9, 0.0, 0.0, 0.1], [0.0, 0.0, 0.9, 0.1]]), 0, plan)
    assert sure["entropy of the mean"] == pytest.approx(flat["entropy of the mean"])
    assert sure["information"] == pytest.approx(0.9) and flat["information"] == pytest.approx(0)
    assert wrong["information"] == pytest.approx(0.9) and wrong["information on valid identities"] == pytest.approx(0.45)
    assert [x["different committed valid answers"] for x in (sure, flat, wrong)] == [2, 0, 1]
    assert [x["committed valid other answer"] for x in (sure, flat, wrong)] == [0.5, 0, 0]


def test_divergence_and_strength():
    p, q = torch.tensor([[1.0, 0.0]]), torch.tensor([[0.0, 1.0]])
    assert float(choice.divergence(p, q)) == pytest.approx(1) and float(choice.divergence(p, p)) == 0
    assert choice.factor_for([0.1, 0.3], [1, 4], 0.2) == pytest.approx(2)
    assert choice.factor_for([0.2, 0.3], [1, 4], 0.1) == pytest.approx(0.5)
    assert math.isclose(choice.held(torch.eye(4), torch.eye(4)[:1]), 0.25)
    r = choice.random_rows(3, 9, 0)
    assert torch.allclose(r @ r.T, torch.eye(3), atol=1e-6)


def table(other, several, valid=0.8, far=0.3, control=0.9):
    values = {a: {"answer divergence": [0.3], "valid share": [0.8]} for a in (*choice.ARMS, choice.PLAIN)}
    values[choice.BROAD] = {"answer divergence": [far], "valid share": [valid], "different committed valid answers": [3]}
    gap = {f"{choice.BROAD} - {choice.RANDOM}": {"committed valid other answer": [0.2, other], "different committed valid answers": [1, several]}}
    return choice.verdict(values, gap, choice.BROAD, PLAN, control)


def test_the_verdict_needs_every_part():
    assert table(0.1, 0.1) == "success"
    assert table(-0.1, 0.1) == "failure" and table(0.1, -0.1) == "partial" and table(0.1, 0.1, valid=0.5) == "partial"
    assert table(0.1, 0.1, far=0.5).startswith("no statement") and table(-0.1, 0.1, far=0.1).startswith("no statement") and table(0.1, 0.1, control=0.2).startswith("no statement")
