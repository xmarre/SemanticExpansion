import json
from pathlib import Path

import numpy as np
import pytest

from semantic_expansion import gap_check

NAMES = [f"c{i}" for i in range(21)]


def case(generic, failed_names=0):
    prompts = {"g": {"condition": "generic", "concept_id": None}}
    images, labels = [], {}

    def add(prompt, clear, status="ok"):
        image = {"image_id": f"i{len(images)}", "prompt_id": prompt, "status": status}
        images.append(image)
        if status == "ok":
            labels[image["image_id"]] = {"clear": clear, "possible": []}

    for n, name in enumerate(NAMES):
        prompts[name] = {"condition": "explicit", "concept_id": name}
        add(name, [name])
        add(name, [] if n < failed_names else [name])
    for clear in generic:
        add("g", clear)
    return gap_check.analyze(NAMES, prompts, images, labels)


def test_rules_cover_each_outcome():
    narrow = case([["c0", "c1"]] * 12 + [[]] * 12)
    assert narrow["decision"] == "gap supported" and narrow["shown_by_default"] == ["c0", "c1"]
    assert case([[NAMES[i % 21]] for i in range(24)])["decision"] == "gap refuted"
    assert case([["c0"]] * 24, failed_names=8)["decision"].startswith("not testable: too few concepts")
    assert case([["c0"]] * 9 + [[]] * 15)["decision"].startswith("not testable: too few clear labels")
    assert case([[NAMES[i % 6]] for i in range(10)] + [[]] * 14)["decision"] == "undecided"


def test_concepts_that_fail_by_name_do_not_count_as_shown():
    result = case([["c0", "c9"]] * 24, failed_names=1)
    assert result["shown_by_default"] == ["c9"] and result["generic_labels_of_drawn_concepts"] == 24
    assert result["not_drawn_by_name"] == {"c0": "1 of 2"}


def test_a_paraphrase_uses_the_concepts_of_an_earlier_run():
    prompts = {"p": {"condition": "generic_paraphrase", "concept_id": None}}
    images = [{"image_id": f"i{n}", "prompt_id": "p", "status": "ok"} for n in range(24)]
    labels = {i["image_id"]: {"clear": ["c0", "c20"], "possible": []} for i in images}
    result = gap_check.analyze(NAMES, prompts, images, labels, drawn=NAMES[:19])
    assert result["shown_by_default"] == ["c0"] and result["decision"] == "gap supported"
    with pytest.raises(ValueError, match="another set"):
        gap_check.analyze(NAMES[1:], prompts, images, labels, drawn=NAMES[:19])


def test_even_reference_matches_the_exact_expectation():
    reference = gap_check.even_reference([1, 2, 0, 3], 10)
    exact = 10 * (1 - 0.9 * 0.8 * 0.7)
    assert reference.mean() == pytest.approx(exact, abs=0.02) and reference.max() <= 6
    assert np.array_equal(reference, gap_check.even_reference([1, 2, 0, 3], 10))


def test_readings_use_the_same_levels_for_both_prompt_types_except_the_test_against_the_gap():
    row = {"image_id": "i", "confirmed": ["a"], "probable": ["b"], "ambiguous": ["c"]}

    def clear(reading, named):
        return gap_check.read_levels(row, reading, named)["clear"]

    assert clear("primary", True) == clear("primary", False) == ["a"]
    assert clear("lenient", True) == clear("lenient", False) == ["a", "b"]
    assert clear("against-gap", True) == ["a"] and clear("against-gap", False) == ["a", "b", "c"]
    with pytest.raises(ValueError, match="more than one level"):
        gap_check.read_levels({**row, "probable": ["a"]}, "primary", True)


def test_near_zero_rule_separates_coverage_from_category_reading():
    def verdict(shown, members, n=24, labels=1):
        rows = [{"clear": NAMES[:labels] if i < shown else ["c20"], "category_reading": "member" if i < members else "other"}
                for i in range(n)]  # fmt: skip
        result = gap_check.near_zero(rows, NAMES[:19], 21)
        return result["verdict"], result["reading"]

    assert verdict(0, 17) == ("near-zero coverage", "recognized")
    assert verdict(1, 7) == ("near-zero coverage", "read as something else")
    assert verdict(1, 16) == verdict(0, 8) == ("near-zero coverage", "undecided")
    assert verdict(2, 24)[0] == "low coverage, undecided"
    assert verdict(4, 48, n=48)[0] == "near-zero coverage" and verdict(5, 48, n=48)[0] == "low coverage, undecided"
    late = [{"clear": [], "category_reading": "member"}] * 24 + [{"clear": [], "category_reading": "other"}] * 24
    assert gap_check.near_zero(late, NAMES[:19], 21)["reading"] == "recognized"
    broad = [{"clear": [], "category_reading": "other", "extra": {"broad_member": True}}] * 24
    result = gap_check.near_zero(broad, NAMES[:19], 21)
    assert (result["reading"], result["broad_reading"]) == ("read as something else", "recognized")
    assert verdict(5, 24, labels=2)[0] == "outside the scope of this rule"
    assert gap_check.upper_bound(0, 24) == pytest.approx(1 - 0.05 ** (1 / 24))


def test_prompt_option_applies_both_rules_without_pooling_wordings(capsys):
    results = Path(__file__).resolve().parents[1] / "results"
    run = results / "krea2-phrase-check"
    named = results / "krea2-second-gap-check" / "analysis.landforms.primary.json"
    gap_check.main([str(run), str(run / "blind_labels.jsonl"), "--key", str(run / "blind_key.json"),
                    "--hierarchy", str(results.parent / "concepts" / "landforms.json"), "--reading", "primary",
                    "--named-from", str(named), "--prompt", "landforms.paraphrase0"])  # fmt: skip
    result = json.loads(capsys.readouterr().out)
    assert result == json.loads((run / "analysis.paraphrase0.primary.json").read_text("utf-8"))
    assert result["near_zero_rule"]["images"] == result["category_rule"]["generic_images"] == 24
