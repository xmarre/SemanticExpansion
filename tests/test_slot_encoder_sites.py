"""Known rows written into a generic request, on a tiny random model. The tests say nothing about Krea 2."""

import json

import pytest
import torch

from semantic_expansion.slots import encoder_choice as choice
from semantic_expansion.slots import encoder_sites as sites
from semantic_expansion.slots import relations, residual
from tests.test_slot_encoder_choice import Letters, entries
from tests.test_slots import encoder_model

PLAN = json.loads(sites.PLAN.read_text())
SMALL = {**PLAN, "categories": [0, 1], "wording_categories": 1, "kinds": 2, "rank": 4, "direction_categories": 3, "seeds": 3, "draws": 2, "compare_draws": 4, "factors": [0.1, 1.0], "divergence": 0.01, "answer_tokens": 3}


@pytest.fixture
def site():
    return sites.Sites(encoder_model().float(), Letters())


def test_the_plan_keeps_the_categories_and_reads_all_taps():
    from semantic_expansion.backends import krea2

    assert PLAN["categories"] == json.loads(choice.PLAN.read_text())["categories"]
    assert not set(PLAN["categories"]) & residual.reserved(relations.load(relations.ENTRIES))
    assert PLAN["points"] == [0, *krea2.TAP_LAYERS]


def test_spans_hold_the_name_and_the_category(site):
    whole, name, category = site.spans("lynx", "a cat")
    assert site.tokenizer.decode([whole[i] for i in name]) == " lynx" and site.tokenizer.decode([whole[i] for i in category]) == " a cat"
    plain, none, own = site.spans(None, "a cat")
    assert not len(none) and len(whole) - category[-1] == len(plain) - own[-1]


def test_points_are_the_hidden_states_of_the_model(site):
    ids = site.ids(site.request("a cat"))
    states = site.model(input_ids=torch.tensor([ids]), output_hidden_states=True).hidden_states
    mine = site.read([ids, ids[:-3]], [0, 2, 35])
    for q, p in enumerate((0, 2, 35)):
        torch.testing.assert_close(mine[0][q], states[p][0], atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(mine[1][q], states[p][0, :-3], atol=1e-4, rtol=1e-4)


def test_rows_of_other_words_equal_these_words_and_own_rows_change_nothing(site):
    found = sites.exact(site, entries()[0], "lynx", PLAN)
    assert found["passed"] and max(v for k, v in found.items() if k != "passed") < 1e-3
    assert not any(m._forward_hooks for m in (site.model.embed_tokens, *site.model.layers))


def test_all_rows_after_the_name_differ_from_the_donor_only_by_the_missing_name(site):
    e = entries()[0]
    generic = [site.read([site.ids(site.request(p))], PLAN["points"])[0] for p in ("a cat", "a dog")]
    others = torch.stack([g[:, site.spans(None, p)[2][-1]] for g, p in zip(generic, ("a cat", "a dog"))])
    rows, seen = sites.transfer(site, e, ["lynx", "puma"], generic[0], others, 0, {**PLAN, "answer_tokens": 3})
    assert len(rows) == 2 * len(sites.SITES) * 13 + 2 and seen.shape == (2, 6, 13, 13, len(sites.METRICS))
    at = lambda s, p, t, m: seen[0, sites.SITES.index(s), PLAN["points"].index(p), PLAN["points"].index(t), sites.METRICS.index(m)]  # noqa: E731
    # Before the change nothing moved. At the change the row is the donor's.
    assert at(sites.CATEGORY_LAST, 14, 11, "toward the category after the name") == pytest.approx(0, abs=1e-3)
    assert at(sites.CATEGORY_LAST, 14, 14, "toward the category after the name") == pytest.approx(1, abs=1e-3)
    assert at(sites.NAME_LAST, 14, 14, "toward the name") == pytest.approx(1, abs=1e-3)
    assert at(sites.REST, 35, 35, "later rows toward the named request") == pytest.approx(1, abs=1e-3)
    # At the last point the last request token alone fixes the first token, so both sites agree there.
    first = [next(r for r in rows if r["site"] == s and r["point"] == 35 and r["kind"] == "lynx")["answer"][:1] for s in (sites.REQUEST_LAST, sites.REST)]
    assert first[0] == first[1]


def test_answers_with_and_without_a_cache_agree(site):
    texts = [site.request("a cat"), site.request("lynx, a cat")]
    plain = site.answers(texts, 4)
    for t, (answer, p) in zip(texts, plain):
        cached = site.greedy(*site.run(site.ids(t), 1, {}), 4)[0]
        assert cached[0] == answer and cached[1] == pytest.approx(p, abs=1e-3)


def test_a_name_counts_only_as_a_whole():
    assert sites.names_kind("A Labrador Retriever.", "labrador retriever") and sites.names_kind("Ribeye steak", "ribeye")
    assert not sites.names_kind("Labrador", "labrador retriever") and not sites.names_kind("Hound", "bloodhound")


def table(**values):
    row = {"donor correct": 0.0, "gain over generic": [0, 0, 0], "rows changed": 1}
    out = {s: {str(p): dict(row) for p in PLAN["points"]} for s in sites.SITES}
    for k, v in values.items():
        s, p = k.rsplit("_", 1)
        out[getattr(sites, s)][p] |= {"donor correct": v[0], "gain over generic": [v[0], v[0] - 0.1, 1], "rows changed": v[1]}
    return out


def test_the_place_for_seeds_prefers_few_category_rows_and_never_the_words():
    assert sites.pick_site(table(), PLAN) is None and sites.pick_site(table(NAME_0=(0.9, 2)), PLAN) is None
    assert sites.pick_site(table(REQUEST_LAST_35=(1.0, 1), CATEGORY_8=(0.6, 4)), PLAN) == (sites.CATEGORY, 8)
    assert sites.pick_site(table(NAME_8=(1.0, 2), NAME_LAST_14=(0.6, 1), NAME_LAST_17=(0.8, 1)), PLAN) == (sites.NAME_LAST, 17)


@pytest.mark.parametrize("carries", [2.0, -1.0])
def test_both_parts_run_on_a_tiny_model(site, tmp_path, monkeypatch, carries):
    monkeypatch.setattr(sites, "open_site", lambda args: site)
    monkeypatch.setattr(relations, "load", lambda path, real=relations.load: entries() if path == relations.ENTRIES else real(path))
    monkeypatch.setattr(residual, "reserved", lambda e: set())
    monkeypatch.setattr(sites, "PLAN", tmp_path / "plan.json")
    plan = {**SMALL, "rule": {**PLAN["rule"], "carries": carries, "gain": -2}}
    sites.PLAN.write_text(json.dumps(plan))
    long = [{**e, "prompt": e["prompt"] + " of some kind"} for e in entries()]
    monkeypatch.setattr(relations, "load", lambda path, real=json.loads: long if path == relations.ENTRIES else real(path.read_text()))
    out = tmp_path / "run"
    argv = ["--out", str(out), "--device", "cpu", "--seconds", "600"]
    assert sites.main(["measure", *argv]) == 0
    run = json.loads((out / "run.json").read_text())
    assert run["stopped"] is None and run["check"]["passed"] and (out / "seeded.json").exists() == (carries < 0)
    assert sites.main(["blind", *argv]) == 0
    if carries < 0:
        lines = (out / "blind.txt").read_text().splitlines()
        (out / "letters.txt").write_text("\n".join(f"{x.split(' ', 1)[0]}: " + "; ".join(f"{i}{'VGWU'[i % 4]}" for i in range(len(x.split(": ", 1)[1].split(" | ")))) for x in lines))
    assert sites.main(["judge", *argv]) == 0
    score = json.loads((out / "score.json").read_text())
    assert score["donors"]["pairs"] == 4 and ("part 2" in score) == (carries < 0)
