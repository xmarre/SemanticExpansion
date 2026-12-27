import json

import pytest

from semantic_expansion import contract as c

H = c.load_hierarchies()
PLANTS = H["tropical-plants"]


def label(confirmed=(), probable=(), plants=()):
    named = [{"name": n, "level": level} for n, level in plants]
    return {"confirmed": [f"tropical-plants.{x}" for x in confirmed], "probable": [f"tropical-plants.{x}" for x in probable], "extra": {"plants": named}}


def plan(**changes):
    base = {"contract": c.VERSION, "experiment": "krea2-stage-0", "purpose": "confirmatory", "hierarchies": ["tropical-plants"], "image_seeds": list(range(2000, 2016))}
    return {**base, **changes}


def test_shared_files_match_the_manifest():
    c.check_files()


def test_changed_shared_file_is_found(tmp_path):
    folder = tmp_path / "semantic_expansion" / "contracts"
    folder.mkdir(parents=True)
    (folder / "manifest.json").write_bytes((c.DATA / "manifest.json").read_bytes())
    with pytest.raises(c.ContractError, match="visual-labeling"):
        c.check_files(tmp_path)


def test_every_listed_plant_has_a_family():
    assert c.families(PLANTS)["concepts"].keys() == {x["concept_id"] for x in PLANTS["concepts"]}


def test_ranges_do_not_overlap_and_committed_seeds_are_registered():
    ranges = sorted((a["first"], a["last"]) for a in c.allocations())
    assert all(a <= b for a, b in ranges) and all(x[1] < y[0] for x, y in zip(ranges, ranges[1:]))
    assert c.unregistered_seeds(c.ROOT) == {}


def test_reserved_seeds_may_appear_in_the_plan_of_their_experiment_only(tmp_path):
    def write(where, content):
        path = tmp_path / where
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(content), "utf-8")

    block = plan(experiment="krea2-semantic-slots", purpose="development", image_seeds=[2119])
    write("experiments/slots.json", {"evaluation": block})
    assert c.unregistered_seeds(tmp_path) == {}
    write("experiments/other.json", {"evaluation": {**block, "experiment": "krea2-other"}})
    write("experiments/old.json", {"image_seeds": [2119, 2500]})
    write("results/slots/run.json", {"evaluation": block})
    assert c.unregistered_seeds(tmp_path) == {2119: ["experiments/old.json", "experiments/other.json", "results/slots/run.json"], 2500: ["experiments/old.json"]}


@pytest.mark.parametrize("donor, seen, name", [("pineapple", "bromeliad", "Ananas"), ("tropical-plants.monstera", "philodendron", "Philodendron")])
def test_donor_family_does_not_count(donor, seen, name):
    found = c.new_concepts(label([seen, "croton"], plants=[(name, "confirmed"), ("Codiaeum", "confirmed")]), [donor], PLANTS)["confirmed"]
    assert found["without_donor"] == ["tropical-plants." + x for x in sorted([seen, "croton"])]
    assert found["without_donor_family"] == ["tropical-plants.croton"]
    assert found["unlisted_without_donor_family"] == ["Codiaeum"]


def test_exclusion_is_per_image_and_both_readings_are_counted():
    labels = [label(["bromeliad"]), label(["bromeliad"], ["cacao"]), label((), ["cacao"])]
    counts = c.count_new(labels, [["pineapple"], ["mango"], []], PLANTS, [(), ("tropical-plants.cacao",), ()])
    assert counts["confirmed"]["without_donor_family"] == {"images": 1, "of": 3, "kinds": {"tropical-plants.bromeliad": 1}}
    assert counts["confirmed_or_probable"]["without_donor_family"]["images"] == 2


def test_unknown_donor_and_unknown_label_name_stop():
    with pytest.raises(c.ContractError, match="no family"):
        c.new_concepts(label(), ["ylang-ylang"], PLANTS)
    with pytest.raises(c.ContractError, match="label names"):
        c.new_concepts(label(plants=[("Ixora", "confirmed")]), [], PLANTS)


def test_other_hierarchies_use_the_concept_group():
    a, b = [x for x in H["landforms"]["concepts"] if x["group"] == H["landforms"]["concepts"][0]["group"]][:2]
    row = {"confirmed": [b["concept_id"]], "probable": []}
    assert c.new_concepts(row, [a["concept_id"]], H["landforms"])["confirmed"]["without_donor_family"] == []


def test_frozen_stage_0_plan_passes():
    c.check_plan(plan(donors={"tropical-plants": ["tropical-plants.cacao", "pineapple"]}, fit_names=["mango"]))
    c.check_plan(plan(image_seeds=list(range(2016, 2048)), name_free_texts=["a quiet library", "a fanciful garden"]))
    c.check_plan(plan(purpose="calibration", image_seeds=[2100, 2101, 2102, 2103]))
    c.check_plan(plan(experiment="new-test", purpose="development", image_seeds=[16, 17], paired_with=["krea2-gap-check"]))


@pytest.mark.parametrize("changes, reason", [
    ({"contract": "1.0"}, "needs contract"),
    ({"contract": "3.0"}, "needs contract"),
    ({"contract": "2.99"}, "needs contract"),
    ({"contract": None}, "needs contract"),
    ({"image_seeds": [40]}, "seed 40"),
    ({"image_seeds": [16], "paired_with": ["krea2-gap-check"]}, "seed 16"),
    ({"image_seeds": [2100]}, "reserved for calibration"),
    ({"image_seeds": [9000]}, "not in the registry"),
    ({"experiment": "another"}, "reserved for confirmatory"),
    ({"image_seeds": [2000, 2000]}, "distinct"),
    ({"purpose": "development", "experiment": "new-test", "image_seeds": [16]}, "seed 16"),
    ({"hierarchies": ["desert-plants"]}, "held out"),
    ({"donors": {"tropical-plants": ["ylang-ylang"]}}, "no family"),
    ({"name_free_texts": ["a quiet library", "tropical plants, pineapple"]}, "pineapple"),
    ({"name_free_texts": ["several cacao trees"]}, "cacao"),
    ({"fit_names": ["saguaro"]}, "saguaro"),
    ({"fit_names": ["eagle"]}, "eagle"),
    ({"seeds": [1]}, "unknown fields"),
])  # fmt: skip
def test_plan_that_breaks_the_contract_stops(changes, reason):
    with pytest.raises(c.ContractError, match=reason):
        c.check_plan(plan(**changes))


def test_minor_versions_add_and_slots_have_their_seeds():
    slots = plan(contract="2.1", experiment="krea2-semantic-slots", purpose="development", image_seeds=list(range(2104, 2120)))
    c.check_plan(slots)
    with pytest.raises(c.ContractError, match="no experiment yet"):
        c.check_plan({**slots, "image_seeds": [2125]})


def test_draw_seeds_are_no_image_seeds_and_hide_none(tmp_path):
    def write(where, content):
        path = tmp_path / where
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(content), "utf-8")

    plan_file, run_file = "experiments/encoder-competition.json", "results/krea2-encoder-competition/run.json"
    write(plan_file, {"seed": 20251238, "steps": 10})
    write(run_file, {"trainings": [{"arm": "a", "seed": 20251238}]})
    write("experiments/new.json", {"draw_seed": 7000, "draw_seeds": [7001, 7002]})
    assert c.used_seeds(tmp_path) == {}
    write("results/node/key.json", [{"diff_seed": 7003}, {"diffusion_seed": 7004, "semantic_seed": 7005}])
    assert c.unregistered_seeds(tmp_path) == {7003: ["results/node/key.json"], 7004: ["results/node/key.json"]}
    (tmp_path / "results/node/key.json").unlink()
    # The exception holds for one value in one file, and not for image records or other fields.
    write(plan_file, {"seed": 20251238, "image_seeds": [2500], "prompts": {"a": {"seed": 2501}}})
    write(run_file, {"trainings": [{"seed": 2502}], "images": [{"prompt_id": "a", "seed": 20251238}]})
    write("experiments/other.json", {"seed": 20251238})
    assert c.unregistered_seeds(tmp_path) == {2500: [plan_file], 2501: [plan_file], 2502: [run_file], 20251238: ["experiments/other.json", run_file]}


def test_draw_seeds_lie_outside_the_image_ranges():
    draws = c._read(c.DATA / "seeds.json")["draw_seeds"]
    assert len({d["seed"] for d in draws}) == len(draws) and not [d for d in draws if c.allocation(d["seed"])]
