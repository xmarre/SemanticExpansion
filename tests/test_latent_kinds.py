import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pytest

from semantic_expansion import latent_kinds as lk

SHOWN, ABSENT = range(14), range(14, 23)
KINDS = ("monstera", "cacao", "papaya", "lantana", *lk.NON_MEMBERS)


def measured(monstera, other=lambda s: (s * 7) % 23, cosine=0.9, replay=True):
    rows = {k: {str(s): {"mean": float(f(s)), "top": float(f(s))} for s in range(23)} for k, f in
            {**dict.fromkeys(KINDS, other), "monstera": monstera}.items()}  # fmt: skip
    direction = {k: {"split_cosine": cosine, "named_change": 2.0} for k in KINDS}
    return {"replay": {"0": replay}, "directions": {"10": {"2": direction}}, "components": {"10": {"2": rows}}}


def test_rank_test_matches_enumeration():
    a, b = [3.0, 5.0, 5.0], [1.0, 5.0, 2.0, 4.0]
    values = a + b
    rank = [sum(v < x for v in values) + (sum(v == x for v in values) + 1) / 2 for x in values]
    sums = [sum(c) for c in combinations(rank, 3)]
    assert lk.rank_test(a, b)["p"] == pytest.approx(sum(s >= sum(rank[:3]) for s in sums) / len(sums), abs=1e-4)
    assert lk.rank_test([2, 3], [0, 1])["area"] == 1


def test_a_clear_separation_only_permits_the_next_stage():
    assert lk.analyze(measured(lambda s: -s), SHOWN, ABSENT)["reading"] == "permits_stage_2"


@pytest.mark.parametrize(("change", "stop"), [
    ({"monstera": lambda s: s}, "not_separated"),
    ({"monstera": lambda s: -s, "cosine": 0.4}, "direction_unstable"),
    ({"monstera": lambda s: -s, "other": lambda s: -s}, "control_as_good"),
])  # fmt: skip
def test_each_stop_rule(change, stop):
    result = lk.analyze(measured(**change), SHOWN, ABSENT)
    assert result["reading"] == "not_detectable" and result["stops"][stop]


def test_controls_that_separate_in_the_opposite_direction_do_not_stop():
    assert lk.analyze(measured(lambda s: -s, other=lambda s: s), SHOWN, ABSENT)["reading"] == "permits_stage_2"


def test_no_measurement_without_an_exact_replay():
    assert lk.analyze(measured(lambda s: -s, replay=False), SHOWN, ABSENT) == {"reading": "no_measurement"}


def test_effect_sizes_choose_the_best_control_in_every_draw():
    rng = np.random.default_rng(1)
    values = {k: dict(enumerate(rng.normal(size=23))) for k in KINDS}
    out = lk.effect_sizes(values, SHOWN, ABSENT, draws=300)
    low, high = out["best_control"]["interval"]
    single = [out[k]["monstera_minus_this"]["interval"][1] for k in KINDS if k != "monstera"]
    assert low < high and high <= max(single)


def test_scene_that_explains_everything_leaves_no_separation_within_groups():
    group = {s: "wall" if s % 2 else "forest" for s in range(23)}
    values = {s: float(group[s] == "wall") for s in range(23)}
    assert lk.within_groups(values, SHOWN, ABSENT, group, draws=200)["area"] == 0.5


def test_region_and_contrast():
    assert lk.region_mask([[0, 0.5, 0.5, 1]], 4).nonzero()[0].tolist() == [2, 2, 3, 3]
    maps = np.zeros((4, 4, 4))
    maps[0, 2:, :2] = 1
    maps += np.arange(16).reshape(4, 4)  # equal in every image
    out = lk.contrast({"monstera": maps}, [0, 1, 2, 3], {0: [[0, 0.5, 0.5, 1]], 1: [[0, 0.5, 0.5, 1]]})
    assert out["monstera"]["positive"] == 1 and out["monstera"]["images"] == 2


def test_detectable_area_for_the_group_sizes():
    assert 0.75 < lk.detectable_area(14, 9) < 0.9


def test_the_command_reads_the_real_regions_and_scene_distances(tmp_path):
    root = Path(__file__).parents[1] / "results"
    seeds, rng = list(range(16, 40)), np.random.default_rng(0)
    values = rng.normal(size=(1, 1, len(KINDS), 24, 64)).astype("f4")
    np.savez(tmp_path / "p.npz", projection=values, block=[10], step=[2], kind=list(KINDS), seed=seeds)
    rows = {k: {str(s): {"mean": float(values[0, 0, i, j].mean()), "top": 0.0} for j, s in enumerate(seeds)} for i, k in enumerate(KINDS)}
    direction = {k: {"split_cosine": 0.9, "named_change": 1.0} for k in KINDS}
    data = {"replay": {str(s): True for s in seeds}, "directions": {"10": {"2": direction}}, "components": {"10": {"2": rows}}}
    (tmp_path / "m.json").write_text(json.dumps(data))
    lk.main([str(tmp_path / "m.json"), str(root / "krea2-latent-kinds/monstera_labels.json"), "--regions", str(root / "krea2-latent-kinds/regions.jsonl"),
             "--positions", str(tmp_path / "p.npz"), "--scenes", str(root / "krea2-scene-repetition"), "--output", str(tmp_path / "o.json")])  # fmt: skip
    out = json.loads((tmp_path / "o.json").read_text())["secondary_analysis"]
    assert out["monstera_region"]["monstera"]["images"] == 15
    assert set(out["within_scene"]["monstera"]["shown_absent"]) == {"wall", "forest", "sky"}


def test_from_report_keeps_kinds_and_seeds_apart():
    report = {
        "measured": True, "replay": [{"seed": 16, "equal": True}], "axes": {"kinds": ["monstera", "pine"], "measured_seeds": [16, 17]},
        "cells": [{"block": 10, "step": 2, "components": [[1, 2], [3, 4]], "highest": [[5, 6], [7, 8]],
                   "directions": {"half_cosine": [0.9, 0.8], "mean_change_along_other_half": [1.5, 2.5], "length": [1, 1]}}],
    }  # fmt: skip
    out = lk.from_report(report)
    assert out["components"]["10"]["2"]["pine"]["17"] == {"mean": 4, "top": 8}
    assert out["directions"]["10"]["2"]["pine"]["named_change"] == 2.5
    assert lk.analyze(lk.from_report({"measured": False, "replay": [{"seed": 16, "equal": True}]}), [16], [17])["reading"] == "no_measurement"


def test_both_ratios_of_the_natural_spread_are_given():
    data = measured(lambda s: -s)
    for d in data["directions"]["10"]["2"].values():
        d["length"] = 4.0
    out = lk.analyze(data, SHOWN, ABSENT)
    assert out["spread_over_named_change"]["monstera"] == pytest.approx(2 * out["spread_over_contrasted_change"]["monstera"], abs=2e-3)


def test_coupling_shows_one_shared_quantity():
    rng = np.random.default_rng(0)
    shared = rng.normal(size=(24, 1))
    rows = shared * [1, -1, 1] + 0.1 * rng.normal(size=(24, 3))
    out = lk.coupling(rows, np.eye(3))
    assert out["first_axis_share"] > 0.95 and out["correlation_with_calibration"][1] < -0.95
    assert out["pairs_more_correlated_than_their_directions"] == [3, 3]


def test_the_best_of_many_values_is_judged_as_the_best():
    rng = np.random.default_rng(3)
    values = {str(i): dict(enumerate(rng.normal(size=23))) for i in range(18)}
    best = max(values, key=lambda k: lk.rank_test([values[k][s] for s in SHOWN], [values[k][s] for s in ABSENT])["area"])
    out = lk.best_of_many(values, SHOWN, ABSENT, draws=2_000)
    single = lk.rank_test([values[best][s] for s in SHOWN], [values[best][s] for s in ABSENT])
    assert out["best"] == best and out["area"] == single["area"] and out["p_one_sided"] > 3 * single["p"]


def test_a_border_that_is_high_in_every_image_is_found():
    rng = np.random.default_rng(0)
    maps = rng.normal(size=(23, 16, 16))
    maps[:, 0] += 10
    out = lk.highest_positions({"monstera": maps}, range(23), SHOWN, ABSENT)["monstera"]
    assert out["raw"]["border_share"] == 1 and out["centered"]["border_share"] < 0.5


def test_the_stored_measurement_keeps_its_stop(tmp_path):
    root = Path(__file__).parents[1] / "results"
    folder = root / "krea2-latent-kinds"
    lk.main([str(folder / "components.turbo.json"), str(folder / "monstera_labels.json"), "--regions", str(folder / "regions.jsonl"),
             "--positions", str(folder / "positions.block10-step2.npz"), "--scenes", str(root / "krea2-scene-repetition"), "--output", str(tmp_path / "o.json")])  # fmt: skip
    new, old = json.loads((tmp_path / "o.json").read_text()), json.loads((folder / "analysis.json").read_text())
    assert {k: new[k] for k in ("reading", "stops", "primary", "secondary", "spread_over_named_change")} == {
        k: old[k] for k in ("reading", "stops", "primary", "secondary", "spread_over_named_change")
    }  # fmt: skip
    assert new["secondary_analysis"]["images_in_correlations"] == 23
