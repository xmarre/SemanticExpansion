"""Contract tests for the continuous feedback on a tiny random model. They say nothing about Qwen3-VL."""

import json
import math
import sys

import pytest
import torch

from semantic_expansion.backends import krea2
from semantic_expansion.slots import feedback, inventory, knowledge, train, transfer
from tests.test_slot_knowledge import Words, tiny_prompts
from tests.test_slots import fusion_model, tiny_splits


@pytest.fixture
def setting(monkeypatch):
    monkeypatch.setattr(train.Judge, "_margin", lambda self: 0.6)
    text = Words()
    # Every word that the requests use must exist before the vocabulary is read.
    for r in feedback.REQUESTS.values():
        text.tokenizer(r.head + r.announced + r.close)
    encoder = train.Encoder(text, fusion_model())
    rows = train.encode(encoder, tiny_splits(), log=lambda _: None)
    training = [(c.prompt, list(c.names)) for c in tiny_splits()["train"]]
    reader = feedback.Reader(encoder)
    fitted, report = feedback.fit(reader, training)
    bench = feedback.Bench(reader, train.Judge(rows, 4), [(p, n) for p, names in training for n in names], transfer.positions((26, 29, 32, 35)))
    return text, rows, reader, fitted, report, bench


def test_vectors_and_tokens_give_the_same_states(setting):
    _, _, reader, _, _, _ = setting
    text = "a e, specifically a e1"
    assert len(reader.ids(text)) == 6
    ids = torch.tensor([reader.ids(text)])
    with torch.no_grad():
        direct = reader.model(input_ids=ids, output_hidden_states=True)
    taps = reader.states([reader.embed(text), reader.embed("a b, e2")], [2, 1])
    assert torch.allclose(taps[0], torch.stack([direct.hidden_states[i][0, -2:] for i in krea2.TAP_LAYERS], 1), atol=1e-5)
    assert taps[1].shape == (1, 12, 16)
    assert torch.allclose(reader.before([reader.embed(text)])[0], direct.last_hidden_state[0, -1], atol=1e-5)
    # Sequences with a shared start read it from a cache.
    many = reader.states([reader.embed(text), reader.embed("a e, specifically a f1, a"), reader.embed(text)], [2, 1, 1])
    assert torch.allclose(many[0], taps[0], atol=1e-5) and torch.allclose(many[2], taps[0][-1:], atol=1e-5)


def test_a_shift_at_a_layer_acts_only_on_its_draw(setting):
    _, _, reader, _, _, _ = setting
    rows = [reader.embed("a e,"), reader.embed("a f,"), reader.embed("a e, a")]
    plain, shift = reader.before(rows), torch.zeros(3, 16)
    assert torch.allclose(reader.before(rows, shift, feedback.EARLIER), plain, atol=1e-6)
    shift[2] = 5.0
    moved = reader.before(rows, shift, feedback.EARLIER)
    assert torch.allclose(moved[:2], plain[:2], atol=1e-6) and not torch.allclose(moved[2], plain[2], atol=1e-2)
    assert torch.allclose(reader.before(rows), plain)


def test_answers_agree_with_a_pass_without_cache(setting):
    _, _, reader, _, _, _ = setting
    head = reader.embed("a e, f1")
    (found,) = reader.answers([head], steps=3)
    ids, total = [], 1.0
    for _ in range(3):
        p = reader.logits(reader.before([torch.cat([head, reader.table[ids]])])).softmax(-1)[0]
        ids.append(int(p.argmax()))
        total *= float(p.max())
        if reader.ends[ids[-1]]:
            break
    assert found["text"].startswith(reader.tokenizer.decode(ids)) and found["p"] == pytest.approx(total, rel=1e-3)


def test_ridge_recovers_a_linear_map_and_reports_its_rank():
    g = torch.Generator().manual_seed(0)
    x, w = torch.randn(200, 10, generator=g), torch.randn(10, 6, generator=g)
    x[:, 5:] = 0
    solution, facts = feedback.ridge(x, x @ w, 1e-8)
    assert torch.allclose(x @ solution, x @ w, atol=1e-3)
    assert facts["effective_rank"] == pytest.approx(5, abs=0.01) and facts["condition"] < facts["condition_without_ridge"]


def test_shifts_have_the_covariance_of_the_deviations(setting):
    _, _, _, fitted, _, _ = setting
    d = fitted.deviations["place", feedback.LAST]
    drawn = fitted.shift("place", feedback.LAST, torch.randn(40_000, 8192 // 64, generator=torch.Generator().manual_seed(0)))
    expected = d.T @ d / len(d)
    assert torch.allclose(drawn.T @ drawn / len(drawn), expected, atol=float(expected.abs().max()) * 0.05)
    assert torch.allclose(d.mean(0), torch.zeros(16), atol=1e-4)
    made = fitted.random(torch.randn(8, 100))
    assert torch.allclose(made.norm(dim=-1), torch.full((8,), fitted.length), rtol=1e-4)


def test_equal_seeds_connect_soft_and_hard_choices(setting):
    _, _, reader, fitted, _, _ = setting
    head = reader.embed("a e, specifically a")

    def draw():
        draws = [feedback.Draw(f, s, head) for f in feedback.FORMS for s in range(1 if f in feedback.SINGLE else 5)]
        feedback.feed_back(reader, fitted, "place", draws, 3)
        return {(d.form, d.seed): d for d in draws}

    one, two = draw(), draw()
    assert all(torch.equal(torch.stack(one[k].rows), torch.stack(two[k].rows)) for k in one)
    for s in range(5):
        hard = one["hard", s]
        assert torch.equal(hard.rows[0], reader.table[hard.tokens[0]])
        # The dominant token of a soft choice is the token that the hard choice takes.
        assert all(one[f"soft-{t}", s].tokens[0] == hard.tokens[0] for t in (0.25, 0.5, 1.0))
        assert one["soft-0.25", s].contributing[0] < one["soft-1.0", s].contributing[0]
    assert all(1 <= len(d.rows) <= feedback.ROWS for d in one.values())
    assert not torch.allclose(one["map-last-1.0", 0].rows[0], one["map-last-1.0", 1].rows[0])
    # The map without a shift is a function of the state alone.
    assert torch.allclose(one["map", 0].rows[0], fitted(reader.before([head]))[0], atol=1e-5)


def test_the_map_never_reads_the_vocabulary(setting, monkeypatch):
    _, _, reader, fitted, _, _ = setting
    state = reader.before([reader.embed("a e, specifically a")])
    monkeypatch.setattr(reader, "table", None)
    monkeypatch.setattr(reader, "unit", None)
    shift = fitted.shift("place", feedback.LAST, torch.randn(2, 100))
    assert fitted(state + shift).shape == (2, 16)


def test_answers_are_compared_without_articles_and_requests():
    assert feedback.clean(" A King Cobra.<|im_end|>") == "king cobra" and feedback.clean("None<|im_end|>") == ""
    assert feedback.clean("a snake, specifically a python<|im_end|>") == "python"
    assert feedback.same("pythons", "python") and not feedback.same("", "") and not feedback.same("python", "cobra")


def row(form="hard", answer="e1", carried=True, category="a e", seed=0, **more):
    return {"category": category, "form": form, "seed": seed, "part": "all", "rows": 1, "answers": {"kind": answer, "repeat": answer, "member": answer},
            "agree": bool(answer), "agree_all": bool(answer), "carried": carried, "comparable": True, "matches": carried, "p": 0.9, "entropy": 0.1, "member": 0.9,
            "listed": None, "nearest_cosine": 1.0, "length_rank": 0.5, "consistency_rank": 0.5, "fused_length_rank": 0.5, "tap_length_rank": [0.5] * 12,
            "contributing": 1.0, "twin": {"same_answer": True, "distance": 0.0, "taps": [1.0] * 12, "answer": answer}, **more}  # fmt: skip


def test_the_rule_needs_kinds_variety_and_the_control():
    names = [f"n{i}" for i in range(5)]
    dev = [f"c{i}" for i in range(12)]
    prompts = {p: knowledge.forms_of({n: (n,) for n in names}) for p in dev}

    def read(answers, carried=True):
        rows = [row(f, a if f != "random" else "", carried and f != "random", p, s) for p in dev for f in ("hard", "soft-0.5", "random")
                for s, a in enumerate(answers if f == "soft-0.5" else names)]  # fmt: skip
        found = feedback.judge({"known": {}, "generic": {"place": rows}, "chains": {}}, prompts, {}, dev)["generic"]["place"]["all"]["soft-0.5"]
        return found["verdict"]["verdict"], found["reading"]

    assert read(names) == ("varied kinds", {"reference_valid": True, "communicates_one_kind": True, "acts_like_its_nearest_token": True})
    assert read(["n1"] * 5)[0] == "a kind, without variety"
    # A stable answer outside the category is one kind, but not a valid one.
    outside = read(["chair"] * 5)
    assert outside[0] == "not shown" and outside[1]["communicates_one_kind"]
    assert read(names, carried=False)[0] == "not shown"


def test_the_later_reading_compares_chains_with_single_draws():
    prompts = {"c": knowledge.forms_of({n: (n,) for n in "wxyz"})}
    word = lambda a: {"answers": {"member": a}, "nearest_tokens": [f" {a}"]}  # noqa: E731
    single = [{**row(category="c", seed=s), **word(a)} for s, a in enumerate("wwwx")]
    links = [{**row(category="c"), **word(a), "link": i} for i, a in enumerate("wxyy")]
    known = [{**row(category="c", answer=""), **word(a), "kind": "blend", "name": "w|x", "listed": None} for a in ("x", "z", "")]
    found = feedback.explore({"known": {"place": known}, "generic": {"place": single}, "chains": {"place": links}}, prompts, {}, ["c"])
    # All four single draws together hold two kinds. The chain holds three and repeats one of four.
    assert found["chains"]["place"]["hard"]["selected"] == {"chains": 1, "valid": 1, "different": 3, "single_draws": 2, "repeated": 0.25, "different_by_category": {"c": 3}}
    blend = found["known"]["place"]["blend"]
    assert blend["named"] == blend["other_valid"] == blend["none"] == pytest.approx(1 / 3)
    assert found["generic"]["place"]["hard"]["selected"]["categories"]["c"]["counts"] == {"w": 3, "x": 1}


def test_the_reader_check_needs_acceptance_and_rejection():
    known = lambda bad: [{**row(carried=k in ("real", *bad)), "agree": k in ("real", *bad), "kind": k, "right": k == "real", "right_state": False}  # noqa: E731
                         for k in ("real", "wrong_category", "rebuilt", "average", "blend", "random")]  # fmt: skip
    assert feedback.reader_check(known(()))["questions"]["usable"]
    assert not feedback.reader_check(known(("random",)))["questions"]["usable"]


def test_requests_name_no_kind_and_questions_do_not_either():
    prompts = knowledge.groups(inventory.load()[0])
    for group in ("dev", "target"):
        for prompt, own in prompts[group].items():
            for text in (*(r.head for r in feedback.REQUESTS.values()), *feedback.QUESTIONS.values(), feedback.MEMBER):
                assert knowledge.find(text.format(p=prompt), own) is None, prompt


def test_the_command_runs_stops_in_time_and_accepts_labels(setting, monkeypatch, tmp_path):
    text, rows, *_ = setting
    monkeypatch.setattr(train, "load_fusion", lambda *a, **k: fusion_model())
    monkeypatch.setattr(krea2.TextEncoder, "load", lambda *a, **k: text)
    monkeypatch.setattr(knowledge, "groups", lambda splits: tiny_prompts())
    monkeypatch.setattr(inventory, "load", lambda: (tiny_splits(), {}))
    monkeypatch.setattr(feedback, "SEEDS", 3)
    monkeypatch.setattr(feedback, "CHAIN_SEEDS", 2)
    monkeypatch.setattr(feedback.generic, "__defaults__", (tuple(feedback.FORMS), 3))
    torch.save(rows, tmp_path / "states.pt")

    def call(*command, out="out"):
        monkeypatch.setattr(sys, "argv", ["feedback", *command, "--out", str(tmp_path / out)])
        return feedback.main()

    file = str(tmp_path / "x")
    common = ("run", "--text-encoder", file, "--weights", file, "--tokenizer", file, "--slots", str(tmp_path), "--device", "cpu", "--labels")
    # The clock of the budget starts with the import.
    monkeypatch.setattr(transfer.Budget, "allows_batch", lambda self: True)
    assert call(*common) == 0
    found = json.loads((tmp_path / "out" / "rows.json").read_text())
    assert found["stopped"] is None and {r["form"] for r in found["generic"]["ask"]} == set(feedback.FORMS)
    assert {r["kind"] for r in found["known"]["place"]} == {"real", "wrong_category", "rebuilt", "average", "blend", "random"}
    assert {r["link"] for r in found["chains"]["place"]} == set(range(feedback.LINKS))
    assert not any(isinstance(v, float) and math.isnan(v) for r in found["generic"]["place"] for v in r.values())
    judged = json.loads((tmp_path / "out" / "judged.json").read_text())
    assert set(judged["generic"]["place"]["all"]) == set(feedback.FORMS) and "reading" in judged["generic"]["ask"]["all"]["map"]
    missing = json.loads((tmp_path / "out" / "unlisted.json").read_text())
    labels = tmp_path / "labels.txt"
    labels.write_text("\n".join(f"## {r['category']}\nw: {r['answer']}" for r in {r["category"]: r for r in missing}.values()))
    assert call("judge", "--labels", str(labels)) == 0
    after = json.loads((tmp_path / "out" / "judged.json").read_text())
    assert set(json.loads((tmp_path / "out" / "explored.json").read_text())["chains"]["place"]) == set(feedback.CHAINS)
    assert after["unlabeled_answers"] == len(missing) - len({r["category"] for r in missing})
    with pytest.raises(FileExistsError):
        call(*common)
    monkeypatch.setattr(transfer.Budget, "allows_batch", lambda self: False)
    assert call(*common, out="late") == 0
    assert "before known" in json.loads((tmp_path / "late" / "rows.json").read_text())["stopped"]
