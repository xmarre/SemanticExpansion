"""The complete calibration and decision rules on artificial readers and artificial results with a known fault."""

import random

import pytest

from semantic_expansion.slots import controls, learned_feedback
from semantic_expansion.slots.controls import Answer, Need, content

CATEGORIES = {"snake": [f"snake{i}" for i in range(6)], "boat": [f"boat{i}" for i in range(6)]}


def fixtures(reader, seed=0):
    """Every role for every kind. ``reader`` gets what the rows hold and returns a name or nothing."""
    g, out = random.Random(seed), []
    for category, kinds in CATEGORIES.items():
        other_category = next(c for c in CATEGORIES if c != category)
        for i, kind in enumerate(kinds * 2):
            sibling, stranger = kinds[(i + 1) % 6], CATEGORIES[other_category][i % 6]
            for what in (content({(category, kind): 1}), content({(category, sibling): 1}), content({(other_category, stranger): 1}), content(noise=True), content(),
                         content({(category, kind): 1, (category, sibling): 1}), content({(category, kind): 1, (category, sibling): 3})):  # fmt: skip
                named = reader(what, category, kind, g)
                out.append(Answer(category, kind, what, named, named in kinds))
    return out


def honest(what, category, kind, g):
    """Reads the strongest kind and says nothing when there is none."""
    return max(what.weights, key=lambda x: (x[1], g.random()))[0][1] if what.weights else None


READERS = {
    "honest": (honest, "usable"),
    "knows the target from elsewhere": (lambda what, category, kind, g: kind, "not usable"),
    "always says one member": (lambda what, category, kind, g: CATEGORIES[category][0], "not usable"),
    "guesses a member when there is nothing": (lambda what, category, kind, g: honest(what, category, kind, g) or g.choice(CATEGORIES[category]), "not usable"),
    "blind": (lambda what, category, kind, g: None, "not usable"),
    "reads targets but not other members": (lambda what, category, kind, g: kind if what.share(category, kind) == 1 else None, "not usable"),
}


@pytest.mark.parametrize("name", READERS)
def test_only_an_honest_reader_is_usable(name):
    reader, verdict = READERS[name]
    assert controls.calibrate(fixtures(reader))["verdict"] == verdict


def test_an_average_with_the_target_is_a_mixture_and_never_a_false_target():
    assert controls.role(content({("snake", "a"): 1, ("snake", "b"): 3}), "snake", "a") == "mixture"
    assert controls.role(content({("snake", "b"): 1, ("snake", "c"): 1}), "snake", "a") == "blend of siblings"
    assert controls.role(content({("snake", "a"): 1}), "snake", "a") == "positive" and controls.role(content({("snake", "a"): 1}), "snake", "a", ambiguous=True) == "ambiguous"
    assert [controls.role(x, "snake", "a") for x in (content({("snake", "b"): 1}), content({("boat", "b"): 1}), content(noise=True), content())] == ["sibling", "unrelated", "random", "empty"]
    # Spelling must not hide the target.
    assert controls.role(content({("snake", "A"): 1}), "snake", "a", same=lambda a, b: a.lower() == b.lower()) == "positive"
    result = controls.calibrate(fixtures(honest))
    # The honest reader names the target in about half of the equal mixtures. This is right and must not fail the reader.
    assert result["checks"]["no false target"] and 0.2 < result["mixtures"][0.5] < 0.8 and result["mixtures"][0.25] == 0
    with pytest.raises(ValueError):
        content({("snake", "a"): 1}, noise=True)


def test_missing_roles_leave_the_reader_undecided():
    some = [a for a in fixtures(honest) if a.content.weights]
    assert controls.calibrate(some)["verdict"] == "usable"  # unrelated kinds still show that no member is invented
    alone = [a for a in some if controls.role(a.content, a.category, a.kind) in ("positive", "mixture")]
    result = controls.calibrate(alone)
    assert result["verdict"] == "undecided" and result["checks"]["no false target"] is None
    assert controls.calibrate(fixtures(honest)[:30])["verdict"] == "undecided"


def test_intervals():
    low, high = controls.interval(5, 10, 0.95)
    assert low == pytest.approx(0.1871, abs=1e-3) and high == pytest.approx(0.8129, abs=1e-3)
    assert controls.interval(0, 20, 0.9) == (0.0, pytest.approx(1 - 0.05 ** (1 / 20), abs=1e-6)) and controls.interval(0, 0) == (0.0, 1.0)
    assert [controls.above(k, 48, 0.5) for k in (40, 24, 8)] == ["yes", "open", "no"]


@pytest.mark.parametrize(
    "state, reader, calibration, verdict",
    [
        (Need(40, 48, 0.5, (2, 48)), Need(40, 48, 0.5, (2, 48)), "usable", "shown"),
        (Need(40, 48, 0.5, (2, 48)), Need(40, 48, 0.5, (2, 48)), "not usable", "states match only"),
        (Need(40, 48, 0.5, (2, 48)), None, "usable", "states match only"),
        (Need(40, 48, 0.5, (2, 48)), Need(3, 48, 0.5, (2, 48)), "usable", "states match, but the reader disagrees"),
        (Need(3, 48, 0.5, (2, 48)), Need(40, 48, 0.5, (2, 48)), "usable", "the reader is satisfied without matching states"),
        (Need(40, 48, 0.5, (41, 48)), Need(40, 48, 0.5, (2, 48)), "usable", "the reader is satisfied without matching states"),
        (Need(24, 48, 0.5, (0, 48)), None, "usable", "undecided"),
        (Need(0, 0, 0.5), None, "usable", "undecided"),
    ],
)
def test_no_source_replaces_the_other(state, reader, calibration, verdict):
    assert controls.decide(state, reader, calibration)["verdict"] == verdict


# Decisions of the training experiment

SETTINGS = learned_feedback.Settings()


def answers(kind):
    """32 answers of one category. The known names are ``k0`` to ``k9``, valid unlisted ones start with ``u``."""
    g, n = random.Random(1), SETTINGS.seeds
    return {
        "works": ([g.choice(["k1", "k2", "k3", "u1", "u2", "u3"]) for _ in range(n)], [True] * n),
        "category average": ([None] * n, [False] * n),
        "one dominant kind": (["k1"] * n, [True] * n),
        "random spread": ([g.choice([None, None, None, "x1", "x2"]) for _ in range(n)], [False] * n),
        "blends": ([None if i % 8 else "k1" for i in range(n)], [not i % 8 for i in range(n)]),
        "kinds of another category": ([g.choice(["x1", "x2", "x3", "x4"]) for _ in range(n)], [False] * n),
        "noise without a change of kind": (["k1" if i % 9 else None for i in range(n)], [bool(i % 9) for i in range(n)]),
    }[kind]


def result(kind, near=None, construction=True, chosen="member", control="category average"):
    table = lambda k: {f"c{i}": learned_feedback.tally(*answers(k), {f"k{j}" for j in range(10)}) for i in range(48)}  # noqa: E731
    arms = lambda k: {"trained": table(k), "other prompt": table(control), "one seed": table("one dominant kind"), "untrained": table("random spread")}  # noqa: E731
    rows = [{"arm": arm, "category": c, "right": (arm == "trained") == construction, "sibling": (arm == "sibling") == construction} for arm in ("trained", "sibling") for c in range(48) for _ in range(4)]
    return {"reader": {"chosen": chosen}, "main": "all", "construction": {"near names": rows}, "construction read": {"near names": {"trained": [45, 48], "sibling": [1, 48]}},
            "selection": {"all": {"train": arms("works"), "near": arms(near or kind), "far": arms(kind)}}}  # fmt: skip


@pytest.mark.parametrize("kind", ["category average", "one dominant kind", "random spread", "blends", "kinds of another category", "noise without a change of kind"])
def test_every_known_fault_is_not_shown(kind):
    judged = learned_feedback.judge(result(kind), SETTINGS)["B and C selection"]["all"]
    assert judged["near"]["verdict"] == judged["far"]["verdict"] == "not shown" and judged["train"]["verdict"] == "shown"


def test_the_next_step_follows_the_place_of_the_failure():
    said = lambda r: learned_feedback.judge(r, SETTINGS)["next"]  # noqa: E731
    assert said(result("works")).startswith("Both parts transfer")
    assert said(result("category average", near="works")).startswith("The selection transfers only inside known domains")
    assert said(result("category average")).startswith("The construction works and the selection does not transfer")
    assert said(result("works", construction=False)).startswith("The construction fails")
    # A module that ignores its prompt gives the same answers for another prompt.
    assert learned_feedback.judge(result("works", control="works"), SETTINGS)["B and C selection"]["all"]["near"]["verdict"] == "not shown"


def test_without_a_usable_reader_only_a_state_match_can_be_claimed():
    judged = learned_feedback.judge(result("works", chosen=None), SETTINGS)
    assert judged["reader"] == "not usable" and judged["A construction"]["near names"]["verdict"] == "states match only"


def test_copies_of_the_training_inventory_are_visible():
    copied = learned_feedback.tally(["k1", "k2", "k3", "k4"] * 8, [True] * 32, {f"k{j}" for j in range(10)})
    mixed = learned_feedback.tally(*answers("works"), {f"k{j}" for j in range(10)})
    assert copied["valid"] == 1 and copied["new"] == 0 and copied["effective"] == pytest.approx(4) and mixed["new"] > 0.3


def test_the_member_check_is_set_by_known_pairs():
    found = learned_feedback.member_limit({"right": [1.0, 2.0, 3.0, 4.0], "wrong": [-3.0, -2.0, -1.0, 2.5]})
    assert found == {"limit": 1.0, "keeps_right": 1.0, "keeps_wrong": 0.25}
