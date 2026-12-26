"""Contract tests for the reconstruction on a tiny random model. They say nothing about Qwen3-VL."""

import json
import sys

import pytest
import torch

from semantic_expansion.backends import krea2
from semantic_expansion.slots import feedback, inventory, knowledge, reconstruct, train, transfer
from tests.test_slot_knowledge import Words
from tests.test_slots import fusion_model, tiny_splits


@pytest.fixture
def setting(monkeypatch):
    monkeypatch.setattr(train.Judge, "_margin", lambda self: 0.6)
    monkeypatch.setattr(inventory, "load", lambda: (tiny_splits(), {}))
    monkeypatch.setattr(reconstruct, "vocabulary_words", lambda words: [f"{p}{i}" for p in "ghij" for i in range(6)])
    monkeypatch.setattr(reconstruct, "FEATURES", 32)
    text = Words()
    for c in reconstruct.CONTEXTS.values():
        text.tokenizer(c.head + c.announced + c.close)
    encoder = train.Encoder(text, fusion_model())
    rows = train.encode(encoder, tiny_splits(), log=lambda _: None)
    return text, rows, reconstruct.Source(encoder)


def test_keys_are_held_out_in_every_spelling():
    assert reconstruct.key(" Cobras") == reconstruct.key("cobra") == "cobra"
    data = inventory.load()[0]
    words = [f"{a}{b}ing" for a in "abcdefghijklmnopqrst" for b in "aeiou"] + ["snakes", "cobra", "cobras"]
    s = reconstruct.split_words(words, data, lambda n: [" " + w for w in n.split()] + ["snake"])
    fit, val, test = ({reconstruct.key(w) for w in part} for part in (s.fit, s.val, s.test))
    assert len(val) == len(test) == 10 and not fit & (val | test) and not val & test
    assert not (fit | val | test) & {"snake"} and {"snake"} | val | test <= s.closed
    assert not set(s.fit_names) & set(s.held_names) and len(s.fit_names) + len(s.held_names) == sum(len(c.names) for c in data["train"])
    assert reconstruct.vocabulary_words([" cat", "cat", " Cat", " c", " cat1", " dogs"]) == ["cat", "dogs"]


def test_no_context_names_the_target_where_it_is_judged():
    assert all("{n}" not in c.head and "{n}" in c.announced for c in reconstruct.CONTEXTS.values())
    assert "new" not in reconstruct.FITTED
    prompts = knowledge.groups(inventory.load()[0])["dev"]
    for prompt, own in prompts.items():
        for context, questions in reconstruct.QUESTIONS.items():
            for q in questions.values():
                assert knowledge.find((reconstruct.CONTEXTS[context].head + q).format(p=prompt), own) is None, prompt


def test_states_stand_before_their_token(setting):
    text, _, source = setting
    pairs = source.pairs([("a e", "e1 e2"), ("a f", "f3")], "place")
    assert pairs.item.tolist() == [0, 0, 1] and pairs.place.tolist() == [0, 1, 0]
    head = reconstruct.CONTEXTS["place"].announced.format(p="a e", n="e1 e2")
    assert torch.allclose(pairs.states[0], source.before([source.embed(head)])[0], atol=1e-5)
    assert torch.allclose(pairs.states[1], source.before([source.embed(head + " e1")])[0], atol=1e-5)
    p = source.logits(pairs.states).softmax(-1)
    assert torch.allclose(pairs.p, p[range(3), pairs.tokens], atol=1e-6) and pairs.top.tolist() == p.argmax(-1).tolist()


def test_the_linear_fit_finds_a_linear_rule_and_the_features_a_curved_one(setting):
    source = setting[2]
    g = torch.Generator().manual_seed(0)
    x, w = torch.randn(3000, 4, generator=g) * torch.logspace(0, 1, 4) + 3, torch.randn(4, 16, generator=g)
    curved = torch.nn.functional.one_hot((x[:, -1] > 3).long() + 2 * (x[:, -2] > 3).long(), 16).float()
    for y, better in ((x @ w, "linear"), (curved, "nonlinear")):
        centre, error = y.mean(0), {}
        for name, scale in (("linear", reconstruct.Scale.of(x[:2000], False)), ("nonlinear", None)):
            features = scale or reconstruct.Random(reconstruct.Scale.of(x[:2000], True), "relu", 1.0, 256).fit(x[:2000])
            solution = reconstruct.solve(*reconstruct.moments(features, x[:2000], y[:2000] - centre), [1e-6])[1e-6]
            error[name] = float((features(x[2000:]) @ solution + centre - y[2000:]).square().mean() / (y - centre).square().mean())
        assert error[better] <= min(error.values()) * 1.5 and error[better] < (1e-3 if better == "linear" else 0.7 * error["linear"])
    rule, report = reconstruct.choose(source, x[:50], source.table[torch.arange(50) + 1], (x[50:60], torch.arange(10)), ("standard", ("cos", 1.0)))
    assert report["chosen"] in report["grid"] and torch.allclose(rule(x[:3]).norm(dim=-1), torch.full((3,), rule.length), rtol=1e-4)


def test_a_dose_has_the_asked_cosine():
    g = torch.Generator().manual_seed(0)
    t, noise, centre = torch.randn(5, 16, generator=g), torch.randn(5, 16, generator=g), torch.randn(16, generator=g)
    for c in reconstruct.DOSES:
        v = reconstruct.disturbed(t, noise, centre, c)
        assert torch.allclose(torch.nn.functional.cosine_similarity(v - centre, t - centre), torch.full((5,), c), atol=1e-5)


def test_embedding_rules_need_no_fitted_token_list(setting):
    source = setting[2]
    g = torch.Generator().manual_seed(0)
    # States that raise the score of one entry strongly: the covariance of the input matrix alone maps them back.
    c = source.table[source.usable] - source.table[source.usable].mean(0)
    tokens = source.usable.nonzero()[:, 0]
    x = torch.linalg.solve(c.T @ c, c.T).T + 1e-6 * torch.randn(c.shape, generator=g)
    rules = reconstruct.embedding_rules(source, x[::2], source.table[tokens[::2]])
    right = lambda name: float(reconstruct.score(source, rules[name](x[1::2]), tokens[1::2], source.table.mean(0))["right"].mean())  # noqa: E731
    near = lambda name: float(reconstruct.score(source, rules[name](x[1::2]), tokens[1::2], source.table.mean(0))["centered"].mean())  # noqa: E731
    assert right("uniform gram^1.0") > 0.95 and near("uniform gram^1.0") > max(near("uniform gram^0.5"), near("uniform gram^1.5"))
    assert all(r.weight.shape == (16, 16) for r in rules.values())


def function(setting, names):
    _, rows, source = setting
    bench = feedback.Bench(source, train.Judge(rows, 4), [(c.prompt, n) for c in tiny_splits()["train"] for n in c.names], transfer.positions((26, 29, 32, 35)))
    f = reconstruct.Function(bench, source.table[1:60], {c.prompt: c.names for part in ("train", "dev") for c in tiny_splits()[part]})
    pairs = source.pairs(names, "place")
    return f, f.items(names, "place", pairs, {"linear": lambda s: source.table[1:2].repeat(len(s), 1)}), pairs


def test_forms_are_judged_against_the_tokens_themselves(setting, monkeypatch):
    names = [("a e", f"e{i}") for i in range(4)] + [("a f", f"f{i}") for i in range(4)]
    f, items, pairs = function(setting, names)
    f.controls(items, 0)
    first = items[0]
    assert torch.equal(first.vectors["other"], items[1].vectors["real"]) and torch.equal(first.vectors["wrong_category"], items[4].vectors["real"])
    assert len(first.vectors["empty"]) == 0 and torch.equal(first.vectors["predicted"][0], f.source.table[pairs.top[0]])
    monkeypatch.setattr(f, "ask", lambda jobs, context, question: [x.name if form == "real" else "" for x, form in jobs])
    rows = f.measure(items, "place", "member")
    real = [r for r in rows if r["form"] == "real"]
    assert all(r["rebuilt"] and r["tokens_right"] and r["distance"] < 1e-4 and min(r["taps"]) > 0.999 for r in real) and len(real) == 8
    other = next(r for r in rows if r["form"] == "other")
    assert not other["rebuilt"] and not other["identified"] and other["distance_to_other"] < 1e-4
    without = f.measure(items, "place", None)
    assert without[0]["rebuilt"] is None and without[0]["identified"]


def test_a_question_needs_real_names_and_no_false_target(setting, monkeypatch):
    names = [("a e", f"e{i}") for i in range(4)] + [("a f", f"f{i}") for i in range(4)]
    f, items, _ = function(setting, names)
    items = [reconstruct.Item(x.category, x.name, x.ids, {"real": x.vectors["real"]}) for x in items]
    f.controls(items, 0)

    def answers(guess):
        return lambda jobs, context, question: [x.name if form == "real" or form in guess else "none" for x, form in jobs]

    monkeypatch.setattr(f, "ask", answers(()))
    good = f.calibrate(items, "place")
    assert good["chosen"] == "member" and good["questions"]["member"]["valid_member"]
    monkeypatch.setattr(f, "ask", answers(("random",)))
    assert f.calibrate(items, "place")["chosen"] is None


def row(form, category, named=True, identified=True, right=True):
    return {"form": form, "category": category, "name": "n", "rows": 1, "tokens_right": right, "named": named, "identified": identified,
            "rebuilt": None if named is None else named and identified, "taps": [1.0] * 12,
            **dict.fromkeys(("cosine", "centered", "other_member", "natural_name", "distance", "distance_to_other", "consistency_rank"), 0.5)}  # fmt: skip


def test_the_verdict_needs_the_reader():
    categories = [f"c{i}" for i in range(8)]
    build = lambda named: [r for i, c in enumerate(categories) for r in (row("real", c, named), row("predicted", c, named, right=i < 2), row("random", c, named, False), row("linear", c, named, i < 5), row("nonlinear", c, named))]  # noqa: E731
    found = reconstruct.judge({"reader": {}, "function": {"x": build(True)}})
    assert found["verdict"]["x"] == {"linear": "rebuilt", "nonlinear": "rebuilt"} and found["function"]["x"]["encoder_right"]["names"] == 2
    assert found["function"]["x"]["nonlinear_against_linear"]["more"] == 3 and found["function"]["x"]["against_random"]["nonlinear"]["p_value"] < 0.05
    assert reconstruct.judge({"reader": {}, "function": {"x": build(None)}})["verdict"]["x"]["linear"] == "not readable"


def test_the_commands_run_on_a_tiny_model(setting, monkeypatch, tmp_path):
    text, rows, _ = setting
    monkeypatch.setattr(train, "load_fusion", lambda *a, **k: fusion_model())
    monkeypatch.setattr(krea2.TextEncoder, "load", lambda *a, **k: text)
    monkeypatch.setattr(transfer.Budget, "allows_batch", lambda self: True)
    monkeypatch.setattr(reconstruct, "LIMITS", {**reconstruct.LIMITS, "reads": 0.0, "false_target": 1.0})
    torch.save(rows, tmp_path / "states.pt")
    file = str(tmp_path / "x")

    def call(command, out="out"):
        monkeypatch.setattr(sys, "argv", ["x", command, "--text-encoder", file, "--weights", file, "--tokenizer", file, "--slots", str(tmp_path), "--device", "cpu", "--out", str(tmp_path / out)])
        return reconstruct.main()

    assert call("run") == 0
    read = lambda name: json.loads((tmp_path / "out" / name).read_text())  # noqa: E731
    parts = read("function.json")["function"]
    assert {"names, place", "names, ask", "dose, place", "words, plain"} <= set(parts) and read("run.json")["stopped"] is None
    assert {"real", "linear", "nonlinear", "predicted", "random", "other", "average", "wrong_category"} == {r["form"] for r in parts["names, place"]}
    assert set(read("fit.json")["linear"]["strata"]) == {"unseen words", "seen words", "unseen names of seen tokens", "unseen names of unseen tokens"}
    assert call("offline") == 0
    geometry = read("geometry.json")
    assert geometry["chosen_embedding_rule"] in geometry["embedding"] and set(geometry["samples"]) == {"0.0625", "0.125", "0.25", "0.5", "1"}
    assert "embedding" in read("judged-offline.json")["function"]["names, place"]["forms"]
    assert call("explore") == 0
    explored = read("explored.json")
    assert set(explored["fits"]) == {"all", "place", "ask", "plain", "expected tokens", "own first choice"} and explored["states"]["dose, plain"]["real"]["identified"] == 1
    assert reconstruct.related("injuries", ["injury", "injuring"]) and not reconstruct.related("cat", ["cat", "dog"])
    assert call("judge") == 0
    monkeypatch.setattr(transfer.Budget, "allows_batch", lambda self: False)
    assert call("run", "late") == 0
    assert "before names" in json.loads((tmp_path / "late" / "run.json").read_text())["stopped"]
