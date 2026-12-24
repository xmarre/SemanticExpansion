import json
from pathlib import Path

from semantic_expansion import setting_check as sc


ROOT = Path(__file__).parents[1]


def missing(level):
    h = json.loads((ROOT / "concepts" / "tropical-plants.json").read_text("utf-8"))
    return sc.missing_concepts(h, json.loads((ROOT / f"results/krea2-gap-check/analysis_v2.{level}.json").read_text("utf-8")))


def test_there_are_17_missing_plants_at_the_level_confirmed():
    left_out = {f"tropical-plants.{c}" for c in ("monstera", "bird-of-paradise", "philodendron", "coconut-palm")}
    assert len(missing("primary")) == 17 and not missing("primary") & left_out


def test_the_lenient_reading_uses_its_own_missing_plants():
    assert missing("lenient") - missing("primary") == {"tropical-plants.coconut-palm"}
    assert missing("primary") - missing("lenient") == {"tropical-plants.calathea"}
    row = {"context": "beach", "confirmed": [], "probable": ["p.coconut-palm"], "banana_like_plant": False}
    result = sc.analyze([row], {"p.cacao"}, {"p.cacao", "p.coconut-palm"})
    assert result["contexts"]["beach"]["missing_plants_confirmed_or_probable"] == ["p.coconut-palm"]


def test_the_stored_run_keeps_its_verdict_with_the_corrected_sets(tmp_path):
    run = ROOT / "results/krea2-scene-settings"
    sc.main([str(run / "blind_labels.jsonl"), str(run / "blind_key.json"), "--output", str(tmp_path / "a.json")])
    new, old = json.loads((tmp_path / "a.json").read_text("utf-8")), json.loads((run / "analysis.json").read_text("utf-8"))
    assert new["verdict"] == old["verdict"] == "undecided"
    assert new["missing_plants_in_settings"] == old["missing_plants_in_settings"]


def test_verdict_limits():
    four = {"beach": {"a", "b"}, "farm": {"c", "d"}, "neutral": {"a"}}
    assert sc.verdict(four, 32) == "context changes coverage"
    assert sc.verdict({**four, "neutral": {"a", "b"}}, 32) == "undecided"
    assert sc.verdict({"beach": {"a", "b", "c", "d"}, "farm": set(), "neutral": set()}, 32) == "undecided"
    assert sc.verdict({"beach": {"a"}, "farm": set(), "neutral": set()}, 24) == "plant set is fixed"
    assert sc.verdict({"beach": {"a"}, "farm": set(), "neutral": set()}, 23) == "only the scene moves"
    assert sc.verdict({"beach": {"a", "b"}, "farm": set(), "neutral": set()}, 0) == "undecided"


def test_the_control_does_not_count_toward_the_settings():
    def row(context, *confirmed, flag=False):
        return {"context": context, "confirmed": list(confirmed), "probable": [], "banana_like_plant": flag}

    rows = [row("beach", "p.banana"), row("farm", flag=True), row("neutral", "p.cacao", flag=True)]
    result = sc.analyze(rows, {"p.banana", "p.cacao"}, {"p.banana", "p.cacao"})
    assert result["missing_plants_in_settings"] == ["p.banana"]
    assert result["anchor_in_settings"] == {"flag only": 1, "rule": 2, "wide": 2}
