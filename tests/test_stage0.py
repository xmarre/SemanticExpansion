"""Checks of the fixed Stage 0 scoring rules on made-up labels."""

import math

import pytest

from semantic_expansion import records, stage0


def label(image_id, confirmed=(), probable=(), plants=(), blind=True, **extra):
    extra = {"category_adherence": "yes", "technical_quality": "good", "malformed": False, **extra}
    extra["plants"] = [{"name": n, "level": level, "rank": rank} for n, level, rank in plants]
    full = [[f"tropical-plants.{c}" for c in names] for names in (confirmed, probable)]
    return {"image_id": image_id, "hierarchy_id": "tropical-plants", "blind": blind, "confirmed": full[0], "probable": full[1], "extra": extra}


def test_open_and_listed_names_are_one_kind():
    x = label("a", ["monstera", "papaya"], ["bird-of-paradise"], [("Carica", "confirmed", "genus"), ("Araceae", "confirmed", "family"),
              ("Aglaonema", "probable", "genus"), ("Dieffenbachia", "probable", "genus")])  # fmt: skip
    assert stage0.kinds(x, "confirmed") == {"monstera", "papaya"}
    assert stage0.additional(x, "confirmed") == {"papaya"}
    assert stage0.additional(x, "confirmed_or_probable") == {"papaya", "Aglaonema"}
    assert stage0.additional(label("a", ["bird-of-paradise"]), "confirmed_or_probable") == {"bird-of-paradise"}


@pytest.mark.parametrize("harm", [{"malformed": True}, {"technical_quality": "bad"}, {"category_adherence": "no"}])
def test_harmed_images_give_no_new_kind(harm):
    assert stage0.additional(label("a", ["papaya"], **harm), "confirmed") == set()


def test_statistics():
    assert stage0.mcnemar(5, 0) == pytest.approx(1 / 32) and stage0.mcnemar(0, 0) == 1
    assert stage0.holm({"a": 0.01, "b": 0.04, "c": 0.03}) == {"a": 0.03, "c": 0.06, "b": 0.06}
    # Exact coverage of the paired interval for independent shares of 0.3 and 0.05 in 16 pairs.
    p, q, n = 0.3, 0.05, 16
    cells, covered = (p * q, p * (1 - q), q * (1 - p), (1 - p) * (1 - q)), 0.0
    for e in range(n + 1):
        for f in range(n + 1 - e):
            for g in range(n + 1 - e - f):
                counts = (e, f, g, n - e - f - g)
                weight = math.factorial(n) / math.prod(map(math.factorial, counts)) * math.prod(c**k for c, k in zip(cells, counts))
                low, high = stage0.paired_interval(*counts)
                covered += weight * (low <= p - q <= high)
    assert covered > 0.93
    low, high = stage0.paired_interval(0, 0, 0, 16)
    assert low == -high and 0.1 < high < 0.25
    assert stage0.distinct_test([{"a"}, {"b"}, {"c"}, {"d"}, {"e"}, {"f"}], [set()] * 6) < 0.05
    assert stage0.distinct_test([set()], [set()]) == 1


def run(arm_kinds, stage, n):
    labels, key = [], {}
    for arm, names in {"turbo-native": [], **arm_kinds}.items():
        for seed in range(n):
            i = f"{arm}{seed}"
            labels.append(label(i, names[seed : seed + 1]))
            key[i] = {"arm": arm, "seed": seed}
    return stage0.analyze(labels, key, stage)["readings"]["confirmed"]["against_baseline"], labels, key


def test_one_repeated_kind_is_not_coverage():
    names = ["papaya", "cacao", "lantana", "hibiscus", "papaya", "cacao"]
    result, _, _ = run({"turbo-sda": ["papaya"] * 12, "raw-then-turbo-2": names}, "confirm", 32)
    assert result["turbo-sda"]["more_images"] and not result["turbo-sda"]["coverage_gain"]
    assert result["raw-then-turbo-2"]["coverage_gain"] and result["raw-then-turbo-2"]["p_holm"] == round(1 / 64, 5)
    screen, _, _ = run({"turbo-sda": names[:3], "raw-native": names[:2]}, "screen", 16)
    assert screen["turbo-sda"]["advances"] and not screen["raw-native"]["advances"]


def test_unusable_inputs_stop():
    _, labels, key = run({"turbo-sda": []}, "screen", 4)
    with pytest.raises(records.RecordError, match="blinding"):
        stage0.analyze([{**labels[0], "blind": False}, *labels[1:]], key, "screen")
    with pytest.raises(records.RecordError, match="same image ids"):
        stage0.analyze(labels[1:], key, "screen")
    with pytest.raises(records.RecordError, match="different seeds"):
        stage0.analyze(labels[:-1], {k: v for k, v in key.items() if k != labels[-1]["image_id"]}, "screen")
