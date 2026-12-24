import json
from pathlib import Path

import numpy as np

from semantic_expansion import early_composition as ec

PLAN = json.loads((Path(__file__).parents[1] / "experiments/early-composition.json").read_text("utf-8"))
HIERARCHY = json.loads((Path(__file__).parents[1] / "concepts/tropical-plants.json").read_text("utf-8"))
SEEDS = range(16, 32)


def label(*confirmed, probable=(), tall=True, scene=True, plants=(), category="yes"):
    return {
        "confirmed": [f"tropical-plants.{c}" for c in confirmed], "probable": [f"tropical-plants.{c}" for c in probable],
        "banana_like_plant": tall,
        "extra": {
            "plants": [{"name": n, "level": "confirmed", "rank": "genus", "tropical": "yes"} for n in plants],
            "default_scene": scene, "hybrid": False, "malformed": False, "technical_quality": "good",
            "category_adherence": category, "main_plant_state": "real_unidentified",
        },
    }  # fmt: skip


def run(scenes, random=None, plants=None, plain=None, distance=0.05):
    fill = lambda given: {s: (given or {}).get(s, label()) for s in SEEDS}
    rows = {"unchanged": fill(plain), "scenes": fill(scenes), "random": fill(random), "plants": fill(plants)}
    application = {a: {s: {"latent_distance": distance if a == "random" else 0.05} for s in SEEDS} for a in ec.ARMS}
    return ec.analyze(rows, PLAN, {"Monstera"}, application, HIERARCHY)


FIVE = dict(zip(SEEDS, (label("papaya"), label("cacao"), label("hibiscus"), label("lantana"), label("papaya"))))


def test_verdicts():
    assert run({16: label("papaya")})["verdict"]["scenes"] == "fails"
    assert run(FIVE)["verdict"]["scenes"] == "works"
    assert run(FIVE, random=FIVE)["verdict"]["scenes"] == "unspecific"
    assert run({s: label("papaya") for s in range(16, 21)})["verdict"]["scenes"] == "mode_replacement"
    assert run({s: label("croton") for s in (16, 17)})["verdict"]["scenes"] == "undecided"


def test_a_gain_over_an_unfair_control_is_undecided():
    for distance, reading in ((0.02, "weak"), (0.11, "too_strong")):
        result = run(FIVE, distance=distance)
        assert (result["control"]["reading"], result["verdict"]["scenes"]) == (reading, "undecided")


def test_usual_plants_plants_of_the_unchanged_image_and_lost_categories_do_not_count():
    result = run({16: label("monstera"), 17: label("croton"), 18: label("papaya", category="no")}, plain={17: label("croton")})
    assert result["arms"]["scenes"]["confirmed"]["images_with_new"] == 0


def test_replacement_groups_cover_every_image_once():
    groups = run({16: label("papaya"), 17: label("papaya", tall=False), 18: label(tall=False), 19: label(scene=False)})
    assert groups["arms"]["scenes"]["replacement"] == {
        "new_beside_default": 1, "new_without_default": 1, "default_plant_or_scene_lost_without_new": 2, "neither": 12,
    }  # fmt: skip


def test_the_early_name_does_not_count_outside_the_list():
    # Seed 20 has the early text ``coleus`` and seed 26 ``pineapple``.
    found = {20: label(plants=["Aglaonema", "Monstera"]), 26: label(plants=["Ananas"])}
    outside = run(None, plants=found)["arms"]["plants"]["outside_list"]
    assert outside["images"] == outside["images_without_donor_family"] == 1


def test_every_early_name_has_a_genus():
    assert {t.split(", ")[1] for t in PLAN["early_texts"]["plants"]} == set(ec.EARLY_GENERA)


def test_paired_test():
    assert ec.paired([True] * 5 + [False], [False] * 6) == {"only_first": 5, "only_second": 0, "p_first": 0.0312, "p_two_sided": 0.0625}


def test_scene_report_compares_equal_seeds():
    names = [f"{arm}.s{s}" for arm in ("unchanged", *ec.ARMS) for s in range(3)]
    d = np.full((12, 12), 10.0) - 10 * np.eye(12)
    report = ec.scene_report(names, d)
    assert report["unchanged"]["distance_to_unchanged_same_seed"] == 0
    assert report["scenes"]["distance_to_unchanged_same_seed"] == report["scenes"]["spread"] == 10


def test_a_listed_group_named_by_the_early_text_is_not_new():
    result = run(None, plants={26: label("bromeliad"), 28: label("croton")})
    arm = result["arms"]["plants"]["confirmed"]
    assert arm["images_with_new"] == 2 and arm["corrected"]["images_with_new"] == 1
    assert arm["corrected"]["removed_as_donor_family"] == {"26": ["tropical-plants.bromeliad"]}
    assert (result["verdict"]["plants"], result["verdict_corrected"]["plants"]) == ("undecided", "fails")
    assert arm["corrected"]["images_by_rule"] == {"all": 2, "without_donor": 2, "without_donor_family": 1}
    # The same plant counts where the early text names another one, and in an arm without names.
    assert run(None, plants={27: label("bromeliad")})["arms"]["plants"]["confirmed"]["corrected"]["images_with_new"] == 1
    assert run({26: label("bromeliad")})["arms"]["scenes"]["confirmed"]["corrected"]["images_with_new"] == 1


def test_a_weak_control_does_not_hide_its_damage():
    bad = label()
    bad["extra"]["technical_quality"] = "reduced"
    result = run(None, random=dict.fromkeys(range(16, 23), bad), distance=0.02)
    control = result["control"]
    assert (control["strength"], control["damage_excessive"], control["fair"]) == ("weak", True, False)
    assert result["properties"]["random"]["quality_reduced"] == 7
    assert ec.control_properties(3.0, 0)["strength"] == "strong" and ec.control_properties(1.0, 3)["fair"]


def test_new_plants_in_images_with_a_partly_kept_category_are_reported():
    arm = run({16: label("papaya", category="partly")})["arms"]["scenes"]
    assert arm["category"] == {"partly": 1, "yes": 15}
    assert arm["confirmed"]["images_with_new"] == 0 and arm["confirmed"]["corrected"]["images_with_new_in_any_category_state"] == 1


def test_the_stored_run_keeps_its_first_outcome_beside_the_corrected_one(tmp_path):
    folder = Path(__file__).parents[1] / "results/krea2-early-composition"
    ec.main([str(folder), "--output", str(tmp_path / "a.json")])
    new, old = json.loads((tmp_path / "a.json").read_text("utf-8")), json.loads((folder / "analysis.json").read_text("utf-8"))
    assert new["verdict"] == old["verdict"] == {"scenes": "fails", "random": "undecided", "plants": "undecided"}
    assert new["verdict_corrected"] == {"scenes": "fails", "random": "undecided", "plants": "fails"}
    for arm in ("scenes", "random"):  # no donors, so the correction changes no count
        for level in ("confirmed", "with_probable"):
            assert new["arms"][arm][level]["corrected"]["new"] == old["arms"][arm][level]["new"]
    assert new["comparisons"] == old["comparisons"] and new["control"]["damage_excessive"]
