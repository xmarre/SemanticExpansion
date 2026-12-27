from semantic_expansion import contract
from semantic_expansion.slots import agreement, flow_images


def test_validity_and_kind_are_separate():
    a, b = {"kind": "x", "in_category": "yes", "level": "confirmed", "look": "l"}, {"kind": None, "in_category": "yes", "level": "ambiguous", "look": "m"}
    # One code always gives the usual kind, two never give a kind: the fixed statistic sees agreement, the kinds alone do not.
    out = agreement.readings({c: [(a, a), (b, b), (b, b)] for c in "1234"})
    assert out["fixed statistic: same valid kind"]["p, one-sided"] < 0.05
    assert out["kind, codes that are valid under both seeds"] == {"same": 4, "of": 4, "expected": 4.0, "p, one-sided": 1.0}


def test_the_fixed_statistic_is_the_published_one():
    own = agreement.pictures(contract.ROOT / "results" / "krea2-flow-images")
    rows = [{"category": c, "seed": s, "code": k, "kind": p[s]["kind"]} for c, v in own.items() for k, p in enumerate(v) for s in (0, 1)]
    first, second = agreement.readings(own)["fixed statistic: same valid kind"], flow_images.stable(rows)
    assert first["p, one-sided"] == second["p, one-sided"] == 0.0123 and first["same"] == second["same code, both seeds"] == 6
