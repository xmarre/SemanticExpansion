"""The teacher, its gate and the two matched selectors on an artificial world."""

import gzip
import json
from collections import defaultdict
from dataclasses import replace

import pytest
import torch

from semantic_expansion.slots import choice, learned_feedback, relation_test, relations, teacher, teacher_selector
from tests.test_slot_choice import SMALL, world


def data(meaning=3.0):
    s, bank, relative, codes = world(meaning, 0.2)
    return choice.Data(s, bank, relative, codes, torch.device("cpu"))


def test_the_weight_is_the_lift_and_is_shared_by_kinds_with_one_first_token():
    own = torch.tensor([[0.5, 0.25, 0.25]]).log()
    reference = torch.tensor([[0.5, 0.05, 0.45]] * 9).log()
    gain = teacher_selector.lift(own, reference)
    assert torch.allclose(gain.exp(), torch.tensor([[1.0, 0.25 / 0.07, 0.25 / 0.43]]))
    token, pool = torch.tensor([0, 1, 1, 1, 2]), torch.tensor([True, True, True, False, True])
    # A frequent token and a token below its average give nothing. A kind outside the pool takes no share.
    gain = torch.tensor([0.0, 1.0, -0.5])
    assert teacher_selector.weights(gain, token, pool).tolist() == [0, 0.5, 0.5, 0, 0]
    gain = torch.tensor([1.0, 1.0, -0.5])
    assert torch.allclose(teacher_selector.weights(gain, token, pool), torch.tensor([0.5, 0.25, 0.25, 0, 0]))
    assert torch.allclose(teacher_selector.weights(gain, token, pool, False)[:3], torch.full((3,), 1 / 3))
    w = teacher_selector.weights(gain, token, pool)
    found = teacher_selector.spread(w, token, pool, 3)
    assert abs(found["effective first tokens"] - 2) < 1e-5 and found["effective kinds"] > 2 and abs(found["share on first tokens of several kinds"] - 0.5) < 1e-6


def test_the_evaluation_prompts_do_not_change_the_teacher_of_others():
    g = torch.Generator().manual_seed(0)
    places = torch.randn(6, 5, generator=g).log_softmax(-1)
    a = teacher_selector.lift(places, places[:4])
    places[5] = torch.randn(5, generator=g).log_softmax(-1)
    assert torch.equal(a[:5], teacher_selector.lift(places, places[:4])[:5])


def cases(d):
    out = []
    for c in d.of("near", 0) + d.of("far", 0):
        # Unlisted kinds of the same area are the related wrong ones.
        area = int(d.key[d.listed[c][0]][1:]) // 20
        out.append((c, set(d.listed[c]), {k for k in range(d.kinds) if int(d.key[k][1:]) // 20 == area} - set(d.listed[c])))
    return out


def test_the_gate_passes_with_a_good_teacher_and_the_judged_pair_can_leave():
    d = data(0.0)
    token = torch.arange(d.kinds)
    gain = torch.full((len(d.s.entries), d.kinds), -1.0)
    for c, k in d.listed.items():
        gain[c, k] = 3.0
    out = teacher_selector.gate(d, cases(d), gain, token)
    assert out["verdict"] == "passed" and out["values"]["teacher"][0] > 0.8 > out["values"]["linear map"][0]
    # Members of one list have no common direction here except their area, so nothing remains without the pair.
    assert out["values"]["teacher, judged pair left out"][0] < 0.7
    assert out["share of the teacher"]["valid kinds"] > 0.99
    blind = torch.randn(gain.shape, generator=torch.Generator().manual_seed(1))
    assert teacher_selector.gate(d, cases(d), blind, token)["verdict"].startswith("failed")


def test_no_code_after_the_judged_prompt_enters_the_mean():
    d = data()
    c = d.of("far", 0)[0]
    before = teacher_selector.clean_means(d, c)
    d.x[d.category == c] = 0
    after = teacher_selector.clean_means(d, c)
    assert torch.equal(before[0], after[0]) and torch.equal(before[1], after[1])
    assert not before[1].all() or len(d.listed[c])


def test_the_outcomes_exclude_each_other():
    d = teacher_selector.decide
    assert d([0.7, 0.6, 0.8], [0.1, 0.01, 0.2]) == "passed" and d([0.65, 0, 1], [0.1, 0.0, 0.2]) == "failed: not better than the linear map"
    assert d([0.64, 0.6, 0.8], [0.1, 0.01, 0.2]) == "failed: below the level" and d([0.6, 0, 1], [0, -1, 1]).endswith("linear map")
    c = teacher_selector.conclude
    assert c([0.1, 0.01, 0.2], 9, 10) == "more valid kinds" and c([0.1, 0.01, 0.2], 8.9, 10) == "more valid answers, but fewer kinds"
    assert c([-0.1, -0.2, -0.01], 9, 10) == "worse" and c([0.1, -0.01, 0.2], 90, 10) == "no difference shown"


def lists(d):
    """A teacher that knows exactly the list of every training prompt."""
    gain = torch.full((len(d.rows), d.kinds), -1.0)
    for i, r in enumerate(d.rows):
        gain[i, d.number[r]] = 1.0
    return gain, torch.arange(d.kinds)


def test_both_arms_share_start_prompts_noise_and_reader():
    d = data()
    gain, token = lists(d)
    table = teacher_selector.cumulative(d, gain, token)
    a, b = choice.Arm(teacher_selector.LISTED, d, SMALL, 30), teacher_selector.TaughtArm(d, SMALL, 30, *table)
    same = lambda x, y: all(torch.equal(p, q) for p, q in zip(x.parameters(), y.parameters()))  # noqa: E731
    assert same(a.choice.model, b.choice.model)
    c = torch.arange(len(d.rows)).repeat(8)
    drawn = b.drawn(c, torch.rand(len(c), 8, generator=torch.Generator().manual_seed(3)))
    for i, r in zip(c.tolist(), drawn.tolist()):
        assert set(d.number[r].tolist()) <= set(d.number[d.rows[i]].tolist())
    assert bool(d.used[drawn].all()) and set(d.number[drawn[0]].tolist()) != {int(d.number[drawn[0, 0]])}
    for _ in range(3):
        a.step()
        b.step()
    assert torch.equal(a.g.get_state(), b.g.get_state()) and same(a.reader.model, b.reader.model) and not same(a.choice.model, b.choice.model)
    found = teacher_selector.taught(d, gain, token, 56 * 3)
    assert found["categories"]["split over shared first tokens"]["share on the kinds of the list"]["median"] == 1 and "narrower requests" in found


def test_a_run_needs_the_gate_and_keeps_both_looks(tmp_path, monkeypatch):
    s, bank, relative, codes = world(3.0, 0.2)
    d = choice.Data(s, bank, relative, codes, torch.device("cpu"))
    learned_feedback.save_states(s, tmp_path / "states.pt")
    torch.save({"mean": relative.mean, "std": relative.std, "basis": relative.basis}, tmp_path / "relative.pt")
    torch.save({"512": codes}, tmp_path / "inputs.pt")
    gain, token = lists(d)
    torch.save({"gain": gain, "token": token}, tmp_path / "teacher.pt")
    monkeypatch.setattr(choice.widths, "bank_of", lambda *a: bank)
    monkeypatch.setattr(choice, "load_plan", lambda *_: replace(SMALL))
    call = ["train", "--base", str(tmp_path), "--widths", str(tmp_path), "--teacher", str(tmp_path / "teacher.pt"), "--gate", str(tmp_path / "gate.json"), "--out", str(tmp_path / "out"), "--device", "cpu", "--reserve", "0", "--go-on"]
    (tmp_path / "gate.json").write_text('{"gate": {"verdict": "failed: below the level"}}')
    with pytest.raises(SystemExit):
        teacher_selector.main(call)
    (tmp_path / "gate.json").write_text('{"gate": {"verdict": "passed"}}')
    assert teacher_selector.main(call) == 0
    result = json.loads((tmp_path / "out" / "result.json").read_text())
    assert result["stopped"] is None and set(result["best"]["answers"]) == {teacher_selector.LISTED, teacher_selector.TAUGHT}
    assert {p.name for p in (tmp_path / "out").iterdir()} >= {"arms-best.pt", "arms-last.pt", "answers-best.json.gz", "answers-last.json.gz", "codes-best.pt"}
    rows = json.load(gzip.open(tmp_path / "out" / "answers-best.json.gz", "rt"))
    entries = [{"prompt": e.prompt, "split": e.split} for e in s.entries]
    chosen = teacher_selector.fresh(entries, {d.of("near", 0)[0]}, ())
    assert len(chosen) == 15
    drawn, lines = teacher_selector.draw(rows, entries, chosen)
    assert not any("flow" in x or "teacher" in x for x in lines) and len(lines) == 15
    label = relations.join(lines, [f"{x.split()[0]} " + " ".join("V" if d.key.index(k) in d.listed[int(x.split()[0])] else "S" for k in x.split(": ")[1].split(" | ")) for x in lines])
    found = teacher_selector.reading(drawn, label)
    assert found["listed, state"]["valid"][0] == 1 and found["verdict"] in {"more valid kinds", "more valid answers, but fewer kinds", "worse", "no difference shown"}


def test_the_read_pairs_are_those_of_the_relation_test():
    d = data()
    c = d.of("near", 0)[0]
    other = next(k for k in range(d.kinds) if k not in d.listed[c])
    read = {(c, d.key[other]): "S", (c, d.key[other + 1]): "U"}
    assert teacher_selector.judged(d, read, {k: {"copy"} for k in read}) == [(c, set(d.listed[c]), {other})]
    assert relation_test.SOURCES[2] == "copy"


def test_the_choices_of_the_teacher_are_read_among_others():
    entries = relations.load(relations.ENTRIES)
    places = teacher_selector.places_of(entries, {r["category"] for r in relations.load(relations.FOLDER / "key.json")})
    assert [len(places[s]) for s in ("near", "far", "train")] == [30, 30, 40] and all(entries[c]["split"] == s for s, v in places.items() for c in v)
    assert set(teacher_selector.chosen_kinds(torch.tensor([0.0, 0.5, 0.5, 0.0]), 3)) <= {1, 2}
    chosen = {str(c): ["zebu", "zebu", "agate"] for v in places.values() for c in v}
    rows, lines = teacher_selector.pairs_of_choices(chosen, relations.load(relations.ANSWERS), entries)
    assert len(rows) == 60 * 8 + 40 * 4 and len(lines) == 100 and not any(x in " ".join(lines) for x in ("teacher", "linear map"))
    spelled = defaultdict(set)
    for r in rows:
        spelled[teacher.key(r["kind"])].add(r["kind"])
    assert all(len(v) == 1 for v in spelled.values())
    label = {(r["category"], r["kind"]): "V" if r["kind"] in ("zebu", "agate") else "S" for r in rows}
    found = teacher_selector.judge_choices(rows, label)
    assert found["teacher, unseen"]["valid"][0] == 1 and found["teacher, unseen"]["pairs"] == 180 and found["verdict"].startswith("the teacher's")
    u = teacher_selector.usable
    assert u(0.4, [0.2, 0.1, 0.3]).startswith("better") and u(0.3, [0.2, 0.1, 0.3]) == u(0.6, [0.1, 0.0, 0.3]) == "the first-token teacher is too noisy as a source of targets"
