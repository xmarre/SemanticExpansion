"""The complete path from requests to values on a tiny random encoder and an artificial world. The tests say nothing about Krea 2."""

import json
from collections import Counter
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from semantic_expansion.slots import choice as selectors
from semantic_expansion.slots import encoder_translation as translation
from semantic_expansion.slots import learned_feedback, neutral, relations, residual
from semantic_expansion.slots.selection import unit
from tests.test_slot_encoder_choice import Letters
from tests.test_slot_neutral import prepared
from tests.test_slots import encoder_model

PLAN = json.loads(translation.PLAN.read_text())
SMALL = {**PLAN, "seeds": 5, "calibration_seeds": 2, "factors": [0.1, 1.0], "divergence": 0.01, "answer_tokens": 3, "held_out_categories": 3, "seeded_training_categories": 2, "folds": 2, "ridges": [0.01, 1.0], "features": 64, "widths": [1.0], "committed": 0.0}


@pytest.fixture
def site():
    return translation.Reader(encoder_model().float(), Letters())


def test_the_plan_reads_the_last_two_taps_and_the_draw_leaves_reserved_categories_alone():
    from semantic_expansion.backends import krea2

    entries = relations.load(relations.ENTRIES)
    hidden = residual.reserved(entries)
    open_ = [c for c in range(len(entries)) if c not in hidden]
    parts = translation.groups_of({"category": torch.tensor(open_)}, entries, PLAN)
    assert PLAN["points"] == list(krea2.TAP_LAYERS[-2:]) and not hidden & {c for v in parts.values() for c in v}
    assert not set(parts[translation.HELD]) & set(parts[translation.FITTED]) and len(parts[translation.UNSEEN]) == 132
    assert len(parts[translation.HELD]) + len(parts[translation.FITTED]) == Counter(e["split"] for e in entries)["train"]


def test_groups_of_one_length_give_the_states_and_answers_of_single_requests(site):
    texts = [site.request(p) for p in ("a cat", "lynx, a cat", "a dog", "a boat")]
    got = site.many(texts, [32, 35], 3, SimpleNamespace(left=lambda: 100), 1)
    single = site.read([site.ids(t) for t in texts], [32, 35])
    for i, x in enumerate(single):
        torch.testing.assert_close(got["states"][i].float(), x[:, -1], atol=1e-2, rtol=1e-2)
    assert [a for a, _ in got["answers"]] == [a for a, _ in site.answers(texts, 3)]
    assert site.many(texts, [32], 0, SimpleNamespace(left=lambda: 0), 1) is None


def test_the_unchanged_row_equals_the_generic_request_and_seeds_change_it(site):
    plain = site.many([site.request("a cat"), site.request("a dog")], [32, 35], 3, SimpleNamespace(left=lambda: 100), 1)
    both, alone = translation.seeded(site, ["a cat", "a dog"], SMALL), translation.seeded(site, ["a dog"], SMALL)[0]
    for i in range(2):
        torch.testing.assert_close(both[i]["states"][0], plain["states"][i], atol=1e-2, rtol=1e-2)
        assert both[i]["answers"][0][0] == plain["answers"][i][0] and both[i]["divergence"][0] == 0
        assert (both[i]["states"][1:].float() - both[i]["states"][:1].float()).norm(dim=-1).min() > 1e-3
    torch.testing.assert_close(both[1]["states"], alone["states"], atol=2e-2, rtol=2e-2)
    assert not any(m._forward_hooks for m in (site.model.embed_tokens, *site.model.layers))


def test_a_linear_rule_is_found_and_a_constant_is_not_followed():
    g = torch.Generator().manual_seed(0)
    kinds, way = unit(torch.randn(40, 12, generator=g, dtype=torch.float64)), torch.randn(12, 20, generator=g, dtype=torch.float64)
    own = torch.arange(400) % 40
    x = translation.Scale([kinds[own] @ way])([kinds[own] @ way])
    share, _, turn = translation.fitted(x, kinds[own], own % 4, own, kinds.float(), {"folds": 4, "ridges": [1e-6, 1e-3]})
    assert share > 0.6 and (turn(x) @ kinds.float().T).argmax(1).eq(own).all()
    rows = {i: i % 4 for i in range(20)}
    at, right = {k: k for k in range(4)}, (turn(x[:20] * 0 + x[own[:20] % 4]) @ kinds.float().T).numpy()
    assert np.mean(translation.pairs(right, at, rows)) == 1 and np.mean(translation.pairs(np.repeat(right[:1], 20, 0), at, rows)) == 0
    mixed = [np.mean(translation.pairs(translation.shuffled(right, range(20), np.random.default_rng(s)), at, rows)) for s in range(50)]
    assert 0.05 < np.mean(mixed) < 0.35


def test_names_are_sorted_by_the_tokens_they_share():
    assert translation.stratum([5], [[5, 6]]) == 0 and translation.stratum([5, 7], []) == 1
    assert translation.stratum([5, 7], [[5, 6], [5]]) == 2 and translation.stratum([5, 7, 1], [[5, 7]]) == 3


def test_complete_path(tmp_path, monkeypatch, site):
    s, bank, relative, x = prepared()
    d = selectors.Data(s, bank, relative, x, torch.device("cpu"))
    learned_feedback.save_states(s, tmp_path / "states.pt")
    torch.save({"mean": relative.mean, "std": relative.std, "basis": relative.basis}, tmp_path / "relative.pt")
    torch.save({"512": x}, tmp_path / "inputs.pt")
    monkeypatch.setattr(selectors.widths, "bank_of", lambda *a: bank)
    hidden = set(d.of("far", 0)[:2])
    kinds, names = neutral.eligible(d, hidden)
    codes = unit(torch.stack([d.x[d.number == k].mean(0) for k in kinds]))
    torch.save({"kinds": kinds, "names": names, "codes": codes}, tmp_path / "references.pt")
    entries = [{"prompt": e.prompt, "split": e.split, "names": list(e.names)} for e in s.entries]
    args = SimpleNamespace(base=tmp_path, widths=tmp_path, references=tmp_path / "references.pt", out=tmp_path / "out", started=None, seconds=500, device="cpu", reader=lambda a: site)
    args.out.mkdir()
    assert translation.prepare(args, SMALL, entries, hidden)["passed"]
    with pytest.raises(SystemExit):
        translation.measure(args, SMALL, entries, {entries.index(next(e for e in entries if e["split"] == "train"))})
    assert translation.measure(args, SMALL, entries, hidden) == 0
    run = json.loads((args.out / "run.json").read_text())
    assert run["stopped"] is None
    # A random model never answers with the name, so every row counts as an answer here.
    tokens = torch.load(args.out / "tokens.pt")
    for name in ("fit", "judged"):
        part = torch.load(args.out / f"{name}.pt")
        spelled = translation.Known(torch.load(args.out / "prepared.pt"), entries)
        part["first"] = torch.tensor([tokens["spellings"][spelled.own[r]][0][0] for r in part["rows"]])
        torch.save(part, args.out / f"{name}.pt")
        tokens["tokens"] = torch.cat([tokens["tokens"], part["first"]]).unique()
    changed = torch.load(args.out / "seeded.pt")
    for c, r in changed.items():
        r["answers"] = [(entries[c]["names"][i % 3], 0.9) for i in range(len(r["answers"]))]
    torch.save(changed, args.out / "seeded.pt")
    tokens["rows"] = site.table[tokens["tokens"]].half()
    torch.save(tokens, args.out / "tokens.pt")
    found = translation.fit(args, SMALL, entries)
    assert found["main fit"].startswith(SMALL["main_input"]) and len(found["fits"]) == len(translation.FITS)
    notes = json.loads((args.out / "seeded.json").read_text())
    assert not {r["category"] for r in notes} & hidden and sum(r["part"] == translation.UNSEEN for r in notes) == len(d.of("near", 0) + d.of("far", 0)) - 2
    lines = translation.blind(notes, json.loads((args.out / "kinds.json").read_text()), found["main fit"], entries, {})
    assert lines and not any(w in " ".join(lines) for w in ("layer", "linear"))
    (args.out / "blind.txt").write_text("\n".join(lines) + "\n")
    (args.out / "letters.txt").write_text("\n".join(f"{x.split(' ', 1)[0]}: " + "; ".join(f"{i}U" for i in range(x.count(" | ") + 1)) for x in lines) + "\n")
    monkeypatch.setattr(translation, "earlier", dict)
    score = translation.judge(args.out, SMALL, entries)
    json.dumps(score)
    part = score["seeded"][translation.UNSEEN]
    value = part["values, last number: categories"]
    assert value["unchanged answer"]["two choices, both followed"][0] == 0 == value[translation.ANCHOR]["two choices, both followed"][0]
    assert part["counts"]["confident, another valid kind"] > 0 and score["named"]["part"][translation.UNSEEN]["exact codes"]["exact kind"] > 0.6
    assert set(score["verdict"]) == {"seeded", "named, unseen categories"}
