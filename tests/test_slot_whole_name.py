"""Whole-name scores on a tiny random encoder, and choices from artificial scores."""

import json

import numpy as np
import torch

from semantic_expansion.slots import choice, relations, whole_name
from tests.test_slot_choice import world
from tests.test_slots import Text, encoder_model


def scorer():
    text = Text(encoder_model())
    return whole_name.Scorer(text.text_encoder, text.tokenizer, text.PREFIX)


def test_the_cached_scores_are_those_of_the_plain_way():
    s = scorer()
    names = [s.tail("a dog", n) for n in ("one", "one two three", "four two", "five six seven one")]
    assert [len(n) for n in names] == [1, 3, 2, 4]
    for batch in (2, 512):
        got, close = s("a dog", names, batch)
        for row, end, name in zip(got, close, names):
            plain = s.slowly("a dog", name)
            assert torch.allclose(row[: len(name)], torch.tensor(plain), atol=1e-4) and not row[len(name) :].any()
            # The end is the next token after the last one.
            assert abs(float(end) - float(torch.tensor([s.slowly("a dog", [*name, e])[-1] for e in s.ends]).logsumexp(0))) < 1e-4
    other, _ = s("a very big cat", names)
    assert not torch.allclose(other, got, atol=1e-3)
    assert whole_name.same_scores([[1.0, 2], [4], [5]], [[1.0, 2.1], [4], [5]])["passed"] and not whole_name.same_scores([[1.0], [4], [5]], [[1.0], [4], [9]])["passed"]


def test_all_sources_get_the_same_width():
    g = np.random.default_rng(0)
    for value in (g.normal(size=300), 30 * g.normal(size=300), 1e-3 * g.normal(size=300)):
        assert abs(whole_name.width(whole_name.matched(value)) - 10) < 0.01
    assert whole_name.width(whole_name.soft(np.zeros(300), 1.0)) > 299
    # Equal probabilities after all prompts carry no information.
    assert np.allclose(whole_name.corrected(np.array([-3.0]), np.full((1, 8), -3.0)), 0)


def artificial(entries, places, size=40):
    """The first eight candidates of each category are its own kinds. Only the whole name knows them."""
    g = np.random.default_rng(1)
    names = [f"n{i}" for i in range(size)]
    pools = [{"category": c, "names": names, "similarity": sorted(g.random(size).tolist(), reverse=True), "listed": [False] * size, "listed trained kinds": 0} for c in places]
    own = np.zeros((len(places), size, 2), np.float32) - 3
    own[:, 32:, 1] = 5
    data = {"own": own, "count": np.full(size, 2, np.int16), "first": np.arange(size), "reference": np.full((size, 4), -6, np.float16), "reference_first": np.full((size, 4), -3, np.float16)}
    return pools, data, {n: i for i, n in enumerate(names)}


def test_a_complete_judgment_and_its_verdict(tmp_path):
    entries = relations.load(relations.ENTRIES)
    places = [c for c, e in enumerate(entries) if e["split"] == "far"][:20]
    pools, data, place = artificial(entries, places)
    rows, lines, shape = whole_name.draw(pools, data, place, entries)
    assert len(rows) == 20 * (8 * 5 + 2) and len(lines) == 20 and "linear" not in " ".join(lines)
    assert abs(shape[whole_name.MAIN]["effective kinds"] - 10) < 0.1
    good = {f"n{i}" for i in range(32, 40)}
    listed = {(r["category"], r["kind"]) for r in rows if r["source"] == "listed"}
    label = {(r["category"], r["kind"]): "V" if r["kind"] in good or (r["category"], r["kind"]) in listed else "S" for r in rows}
    found = whole_name.judge(rows, label)
    assert found["verdict"] == "a usable teacher, better than draws around the linear map" and found["sources"][whole_name.MAIN]["valid"][0] > 0.7
    assert found["sources"]["listed"]["valid"][0] == 1 and found["sources"][whole_name.EVEN]["valid"][0] < 0.4


def test_the_verdicts_exclude_each_other():
    c = whole_name.conclude
    assert c(0.6, True, True, False, True).endswith("not better than draws around the linear map") and c(0.6, True, True, True, False) == "valid, but too narrow"
    assert c(0.4, True, True, True, True) == c(0.6, False, True, True, True) == c(0.4, False, False, True, True) == "no usable teacher"
    assert c(0.6, True, False, True, True).startswith("the restriction") and c(0.4, True, False, True, True).startswith("the restriction")


def test_candidates_are_trained_kinds_near_the_point():
    s, bank, relative, codes = world(3.0, 0.2)
    d = choice.Data(s, bank, relative, codes, torch.device("cpu"))
    c = d.of("far", 0)[0]
    found = whole_name.candidates(d, [c], dict(zip(bank.number.tolist(), s.names)))[0]
    assert found["similarity"] == sorted(found["similarity"], reverse=True) and all(bool(d.known[d.key.index(n)]) for n in found["names"])
    assert sum(found["listed"][:20]) >= 3


def test_the_run_checks_scores_and_saves(tmp_path, monkeypatch):
    entries = relations.load(relations.ENTRIES)
    monkeypatch.setattr(whole_name, "open_scorer", lambda args: scorer())
    monkeypatch.setattr(whole_name, "REFERENCES", 3)
    # The tiny vocabulary has 128 words, so the prompts must be short and few.
    monkeypatch.setattr(whole_name, "reference_prompts", lambda *_: [0, 1, 2])
    monkeypatch.setattr(whole_name.relations, "load", lambda p: [{"prompt": f"p{i}", "split": "train", "names": ["one"]} for i in range(5)] if p == relations.ENTRIES else json.loads(p.read_text()))
    pools = [{"category": c, "names": ["one", "two three", "four", "one five"], "similarity": [0.4, 0.3, 0.2, 0.1], "listed": [True, False, False, False], "listed trained kinds": 1} for c in (3, 4)]
    (tmp_path / "pools.json").write_text(json.dumps({"pools": pools}))
    call = ["score", "--out", str(tmp_path), "--device", "cpu", "--sample", "2"]
    monkeypatch.setattr(whole_name, "same_scores", lambda *a: {"passed": True})
    assert whole_name.main(call) == 0
    run, data = json.loads((tmp_path / "run.json").read_text()), np.load(tmp_path / "scores.npz")
    assert run["reference prompts"] == 3 and run["stopped"] is None and data["own"].shape == (2, 4, 2) and data["reference"].shape == (4, 3) and data["count"].tolist() == [1, 1, 2, 2]
    assert whole_name.main(["draw", "--out", str(tmp_path)]) == 0
    assert len(entries) > 1000 and (tmp_path / "blind.txt").read_text().count("\n") == 2
