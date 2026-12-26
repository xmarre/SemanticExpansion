"""Sampling at every token on a tiny random encoder. The tests say nothing about Krea 2."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from semantic_expansion.slots import encoder_recurrence as recurrence
from semantic_expansion.slots import encoder_translation as before
from semantic_expansion.slots import every_token as m
from semantic_expansion.slots import first_choice as last
from semantic_expansion.slots import knowledge, relations, residual
from tests.test_slot_encoder_decisions import OLD_PLAN, encoder  # noqa: F401

PLAN = json.loads(m.PLAN.read_text())
SMALL = {**PLAN, "seeds": 4, "attempts": 2, "answer_tokens": 3, "block": 4, "repeated_categories": 2, "fixed prompts": ["a pug"], "open prompts": ["a red cup"]}


def made(encoder):  # noqa: F811
    site = m.Sampler(encoder.model, encoder.tokenizer)
    return site, recurrence.Basis(site.table, site.ends, len(site.table)).use, m.noise(SMALL, len(site.table))


def test_tree_equals_drawing_one_row_after_the_other(encoder):  # noqa: F811
    site, use, gumbel = made(encoder)
    prompts, heat = ["a cat", "a dog"], PLAN["arms"]
    got = site.tree(prompts, gumbel, use, SMALL)
    free = use.index_fill(0, site.ends, True)
    for prompt, r in zip(prompts, got):
        for arm, slots in [(m.STRONGEST, [0]), *((a, range(8)) for a in heat)]:
            for s, j in zip(slots, r["arms"][arm]):
                ids, said, end = list(site.ids(site.request(prompt))), [], False
                for k in range(4):
                    with torch.no_grad():
                        logits = site._logits(site.model(input_ids=torch.tensor([ids + said])).last_hidden_state[0, -1])
                    log = logits.masked_fill(~(use if k == 0 else free), -torch.inf).log_softmax(-1)
                    log = log.masked_fill(log < log.max() + np.log(0.01), -torch.inf)
                    h = 0 if arm == m.STRONGEST else heat[arm][min(k, len(heat[arm]) - 1)]
                    t = int((log / h + gumbel[s, k].roll(-m.shift(prompt, len(use))) if h else log).argmax())
                    if t in site.ends.tolist():
                        end = True
                        break
                    said.append(t)
                assert (j >= 0) == end and (j < 0 or r["answers"][j]["tokens"] == said)
        # Equal noise and equal heat give the same first token
        for i, j in zip(r["arms"]["first token, T 2"], r["arms"]["every token, T 2"]):
            assert i < 0 or j < 0 or r["answers"][i]["tokens"][:1] == r["answers"][j]["tokens"][:1]


def test_questions_do_not_depend_on_their_neighbors(encoder):  # noqa: F811
    site, *_ = made(encoder)
    texts = ["Is it a cat?", "Is this a very long question about a dog?", "No?"]
    together, alone = site.yes(texts, 8), [site.yes([t], 8)[0] for t in texts]
    assert together == pytest.approx(alone, abs=1e-3)
    with torch.no_grad():
        log = site._logits(site.model(input_ids=torch.tensor([site.ids(knowledge.KREA + texts[0] + knowledge.TURN)])).last_hidden_state[0, -1])
    y, n = ([site.ids(w)[0] for w in p] for p in (("Yes", "yes"), ("No", "no")))
    assert alone[0] == pytest.approx(float(log[y].logsumexp(0) - log[n].logsumexp(0)), abs=1e-3)


def test_the_order_is_spread_and_leaves_the_reserved_categories_alone():
    entries = relations.load(relations.ENTRIES)
    args = SimpleNamespace(notes=json.loads((before.FOLDER / "seeded.json").read_text()), last_plan=json.loads(last.PLAN.read_text()), last_answers=json.loads((last.FOLDER / "answers.json").read_text()))
    hidden = residual.reserved(entries)
    work = m.work_of(args, PLAN, entries, hidden)
    unseen = [int(k) for k, (p, _) in work.items() if p == m.UNSEEN]
    assert len(unseen) == 89 and not set(unseen) & hidden and not {entries[c]["prompt"] for c in hidden} & {p for _, p in work.values()}
    assert not {str(c) for c in unseen} & set(args.last_answers) and len(work) == 24 + 24 + 40 + 89 and len({p for _, p in work.values()}) == len(work)
    assert len({entries[c]["domain"] for c in unseen[:30]}) >= min(28, len({entries[c]["domain"] for c in unseen}))


def test_policies_and_comparisons():
    r = {"expandable": 1.0, "answers": [{"text": t, "tokens": w, "check": {"whole": v}} for t, w, v in (("Oak", [1], 2.0), ("Oak tree", [1, 2], -1.0), ("Red oak", [3, 1], 0.5))], "arms": {"x": [1, 0, -1, 2, 1, 1]}}
    frozen, plan = {"check": "whole", "accept from": 0.0, "expandable from": 0.0}, {"seeds": 3, "attempts": 2}
    got = m.checked(r, "x", frozen, plan)
    assert [(x["answer"], x["attempts"]) for x in got] == [(2, 2), (0, 1), (None, 2)] and got[2]["why"] == m.FALLBACK
    assert all(x["answer"] is None and x["why"] == m.KEPT for x in m.checked({**r, "expandable": -1.0}, "x", frozen, plan))
    label = {"oak": ("V", "oak", "oak", False), "oak tree": ("G", "", "", False), "red oak": ("V", "red oak", "red oak", True)}
    v = m.read_of(r, label, [0, 2, None, 1], "Oak")
    assert v["valid"] == 0.5 and v["prompt kept"] == 0.25 and v["invalid"] == pytest.approx(0.25) and v["repeats the default"] == 0.25 and v["letter U"] == 0
    assert m.compared([0, 1, 0], [2, 0, 1], r, label) == {"another visual kind": 1, "invalid before, now valid": 1, "valid before, now too general": 1}
    assert m.separation([1, 2], [0, 1]) == 0.875 and m.separation([], [1]) is None


def test_complete_path(tmp_path, encoder, monkeypatch):  # noqa: F811
    words = ("cat", "dog", "hat", "cup", "tree")
    entries = [{"prompt": f"a {w}", "domain": w[0]} for w in words]
    notes = [{"category": c, "part": before.UNSEEN if c < 3 else f"seeded, {before.HELD}", "strength": 0.5, "answers": [[w, 0.5] for w in ("Pug", "Oak", "Pug", "Fir", "Elm")]} for c in range(5)]
    old = {"seed": 0, "development_categories": 2, "fixed prompts": ["a fir"], "open prompts": ["a red hat"]}
    args = SimpleNamespace(out=tmp_path, started=None, seconds=900, device="cpu", old_plan=OLD_PLAN, last_plan=old, last_answers={"0": {"part": last.UNSEEN, "prompt": "a cat"}}, notes=notes, reader=lambda a: encoder)
    assert m.measure(args, SMALL, entries, set()) == 0
    got, again = (json.loads((tmp_path / n).read_text()) for n in ("answers.json", "again.json"))
    assert len(got) == 2 + 2 + 2 + 2 and set(again) == {"1", "2"} and all(set(a["check"]) == set(SMALL["questions"]) for r in got.values() for a in r["answers"])
    # The tiny encoder hardly ever ends an answer, so the judgment gets artificial ones
    g = np.random.default_rng(0)
    for r in got.values():
        r["answers"] = [{"text": w, "tokens": [i // 2, i], "log chance": -1.0, "check": {q: float(g.normal()) for q in SMALL["questions"]}} for i, w in enumerate(("Oak", "Pug", "Elm", "Fir", "Ash", "Yew"))]
        r["arms"] = {a: g.integers(-1, 6, len(v)).tolist() if a != m.STRONGEST else [0] for a, v in r["arms"].items()}
        r["tokens inside the gate, by step"] = [2.0, 3.0]
    by, empty = {n["category"]: n for n in notes}, {k: {} for k in got}

    def labeled(shown):
        return last.read_labels([{"id": s["id"], "labels": [["VVGU"[i % 4], f"k{i}", f"v{i // 4}", 0] for i in range(len(s["answers"]))]} for s in shown], shown)

    first = m.ask(got, SMALL, by, None, empty)
    assert {got[s["id"]]["part"] for s in first} == set(m.TUNED) and not any("arm" in k for s in first for k in s)
    label = labeled(first)
    frozen = m.calibrate(got, label, SMALL)
    assert frozen["arm"] in SMALL["eligible"]
    second = m.ask(got, SMALL, by, frozen, {})
    assert {got[s["id"]]["part"] for s in second} == {m.UNSEEN, m.FIXED, m.OPEN}
    label |= labeled(second)
    found = m.judge(got, label, frozen, by, again, SMALL)
    assert found["categories"] == 2 and sum(found["same first tokens, T 2: sampling behind them"].values()) == pytest.approx(1, abs=1e-3)
    json.dumps(found)
