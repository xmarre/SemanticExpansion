"""Lists of the frozen encoder on a tiny random model. The tests say nothing about Krea 2."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from semantic_expansion.slots import enumeration as m
from semantic_expansion.slots import every_token as single
from semantic_expansion.slots import first_choice as last
from semantic_expansion.slots import residual
from tests.test_slot_encoder_decisions import OLD_PLAN, encoder  # noqa: F401

PLAN = json.loads(m.PLAN.read_text())
SMALL = {**PLAN, "seeds": 4, "items": 3, "list_tokens": 12, "answer_tokens": 3, "lists_in_a_round": 2, "alone": 1, "rows_in_a_batch": 8, "picks": 5, "complete_lists_labeled": {"categories": 1, "lists": 2}}


class Lines:
    """One token per character, and a line break that the random model writes often."""

    def __call__(self, text):
        return SimpleNamespace(input_ids=[min(ord(c), 127) for c in text])

    def decode(self, ids):
        return "".join("\n" if i % 5 == 0 else chr(i) if i > 31 else "?" for i in ids)


@pytest.fixture
def site(encoder):  # noqa: F811
    return m.Writer(encoder.model, Lines())


def test_a_mixed_batch_equals_one_row_after_the_other(site):
    texts, slots, gumbel = ["a cat", "a very small dog"], [0, 2], m.noise(SMALL, len(site.table))
    free = site.use.index_fill(0, site.ends, True)
    for heat in (0, 1.5):
        got = site.write(texts, ["1", "2"], slots, heat, 3, 12, gumbel, SMALL)
        for text, key, rows in zip(texts, "12", got["rows"]):
            for slot, row in zip(slots, rows):
                ids, said, names, line, logs = site.ids(text), [], [], [], 0.0
                for k in range(12):
                    with torch.no_grad():
                        logits = site._logits(site.model(input_ids=torch.tensor([ids + said])).last_hidden_state[0, -1])
                    log = logits.masked_fill(~(site.use if k == 0 else free), -torch.inf).log_softmax(-1)
                    x = log.masked_fill(log < log.max() + np.log(0.01), -torch.inf) / heat + gumbel[slot].roll(-(m.single.shift(key, len(log)) + 7919 * k) % len(log)) if heat else log
                    t = int(x.argmax())
                    said.append(t)
                    logs += float(log[t])
                    if t in site.ends.tolist() or site.breaks[t]:
                        text_ = m.named(site.tokenizer.decode(line))
                        names += [(text_, round(logs, 2))] if text_ else []
                        line, logs = [], 0.0
                        if t in site.ends.tolist() or len(names) == 3:
                            break
                    else:
                        line.append(t)
                assert [a["text"] for a in row["items"]] == [n for n, _ in names] and row["tokens"] == len(said)
                assert [a["log chance"] for a in row["items"]] == pytest.approx([v for _, v in names], abs=0.05)
        assert got["clocks"][0] > 0 and got["cache bytes"] > 0


def test_probability_of_a_name_under_the_ordinary_request(site):
    prompts, names = ["a cat", "a dog"], ["lynx", "pug"]
    got = site.chance(prompts, names, 8)
    for p, n, (total, first) in zip(prompts, names, got):
        ids, tail = site.ids(site.request(p)), site.ids(n)
        with torch.no_grad():
            log = site._logits(site.model(input_ids=torch.tensor([ids + tail])).last_hidden_state[0, len(ids) - 1 :]).log_softmax(-1)
        assert total == pytest.approx(float(sum(log[i, t] for i, t in enumerate(tail)) + log[-1, site.ends].logsumexp(0)), abs=1e-2)
        assert first == pytest.approx(float(log[0, tail[0]] - log[0].max()), abs=1e-2)


def test_names_lose_numbers_and_marks_only():
    assert [m.named(t) for t in ("1. Oak", " 12) Red oak ", "- **Elm**", "737 airliner", "\n")] == ["Oak", "Red oak", "Elm", "737 airliner", ""]


def test_the_prompts_hold_no_reserved_category():
    saved = json.loads((single.FOLDER / "answers.json").read_text())
    entries = m.relations.load(m.relations.ENTRIES)
    hidden = residual.reserved(entries)
    assert not {str(c) for c in hidden} & set(saved) and not {entries[c]["prompt"] for c in hidden} & {r["prompt"] for r in saved.values()}
    assert [sum(r["part"] == p for r in saved.values()) for p in m.PARTS] == [89, 20, 20]


def test_complete_path(tmp_path, encoder):  # noqa: F811
    arms = {single.STRONGEST: [0], **{a: [0, 1, 2, 1, 0, 0] for a in ("first token, T 2", "every token, T 2")}}
    parts = [single.DEVELOPMENT] * 2 + [single.UNSEEN] * 2 + [single.FIXED, single.OPEN]
    saved = {str(i): {"part": p, "prompt": f"a cat {i}", "arms": arms, "answers": [{"text": t} for t in ("Oak", "Elm", "Oak tree")]} for i, p in enumerate(parts)}
    reader = SimpleNamespace(model=encoder.model, tokenizer=Lines())
    args = SimpleNamespace(out=tmp_path, started=None, seconds=900, device="cpu", old_plan=OLD_PLAN, last_plan=json.loads(single.PLAN.read_text()), saved=saved, reader=lambda a: reader)
    assert m.measure(args, SMALL) == 0
    got, run = (json.loads((tmp_path / n).read_text()) for n in ("answers.json", "run.json"))
    assert set(got) == {"2", "3", "4", "5"} and not run["skipped"] and len(run["alone"]) == 1 and run["alone"][0]["same list as in the batch"]
    assert all(len(r["sampled lists"]) == 4 and len(r[m.CONTEXT]) == len(r[m.INSTRUCTION]) == 4 and all("check" in a for a in r["list"]["items"]) for r in got.values())
    known = {k: {"oak": ("V", "oak", "oak", False), "elm": ("V", "elm", "elm", False), "oak tree": ("G", "", "", False)} for k in got}
    shown = m.ask(got, SMALL, known)
    assert all(set(s) == {"id", "task", "prompt", "known", "answers"} for s in shown)
    new = last.read_labels([{"id": s["id"], "labels": [["VVGU"[i % 4], f"k{i}", f"v{i // 3}", 0] for i in range(len(s["answers"]))]} for s in shown], shown)
    notes = {int(k): {"answers": [[w, 0.5] for w in ("Oak", "Elm", "Oak", "Elm", "Fir")]} for k in got}
    found = m.judge(got, saved, {k: {**known[k], **new[k]} for k in got}, notes, {"accept from": 0.0}, SMALL)
    assert found["categories"] == 2 and {m.WHOLE, m.ONCE, m.OWN, m.INSTRUCTION, m.CONTEXT, m.HALF} <= set(found["verdict"])
    json.dumps(found)


def test_choosing_places_and_removing_repeated_texts():
    names = ["oak", "elm", "fir", "yew"]
    label = {t: ("V", t, t, False) for t in names}
    v = m.drawn(names, np.random.default_rng(0), {**SMALL, "seeds": 16, "picks": 200}, "oak", label)
    assert 3.3 < v[last.MAIN] < 3.9 and v["valid"] == 1 and v["repeats the default"] == pytest.approx(0.25, abs=0.03)
    assert [a["text"] for a in m.different([{"text": t} for t in ("Oak", "oak", "", "Elm")])] == ["Oak", "Elm"]
