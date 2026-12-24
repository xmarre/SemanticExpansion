import json
from pathlib import Path

from semantic_expansion.baseline import named_concepts

ROOT = Path(__file__).parents[1]
PLAN = json.loads((ROOT / "experiments/early-composition.json").read_text("utf-8"))
HIERARCHY = json.loads((ROOT / "concepts/tropical-plants.json").read_text("utf-8"))


def test_early_texts_name_no_listed_plant():
    for texts in PLAN["early_texts"].values():
        assert len(texts) == len(set(texts)) == 16
        assert not [t for t in texts if named_concepts(t, HIERARCHY)]


def test_scene_texts_leave_out_the_category():
    assert not [t for t in PLAN["early_texts"]["scenes"] if "plant" in t or "tropical" in t]


def test_concept_ids_exist():
    listed = {c["concept_id"] for c in HIERARCHY["concepts"]}
    assert {*PLAN["usual"], *PLAN["seen"]} <= listed
    assert not set(PLAN["usual"]) & set(PLAN["seen"])


def test_the_late_reading_plan_uses_no_plant_names():
    plan = json.loads((ROOT / "experiments/late-reading.json").read_text("utf-8"))
    assert not [t for t in plan["arms"].values() if named_concepts(t, HIERARCHY)]
    assert {*plan["usual"], *plan["seen"]} <= {c["concept_id"] for c in HIERARCHY["concepts"]}
