import json
from pathlib import Path

from semantic_expansion import setting_check as sc


def test_there_are_17_missing_plants():
    h = json.loads((Path(__file__).parents[1] / "concepts" / "tropical-plants.json").read_text("utf-8"))
    assert len(sc.missing_concepts(h)) == 17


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
    result = sc.analyze(rows, {"p.banana", "p.cacao"})
    assert result["missing_plants_in_settings"] == ["p.banana"]
    assert result["anchor_in_settings"] == {"flag only": 1, "rule": 2, "wide": 2}
