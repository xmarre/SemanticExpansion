"""The relation test on an artificial world in which the expectation holds the region of a category, or nothing."""

import torch

from semantic_expansion.slots import choice, relation_test
from tests.test_slot_choice import world


def judged(meaning):
    s, bank, relative, codes = world(meaning, 0.2)
    d = choice.Data(s, bank, relative, codes, torch.device("cpu"))
    read, sources = {}, {}
    for c in d.of("near", 0) + d.of("far", 0):
        # Wrong kinds of other areas stand in for siblings and associated things.
        own = set(d.listed[c])
        other = [k for k in range(d.kinds) if k not in own and int(d.key[k][1:]) // 20 != c % 20][c :: 97][:3]
        for k, letter in zip(other, "SXA"):
            read[c, d.key[k]], sources[c, d.key[k]] = letter, {"copy"}
        own_kind = d.key[d.listed[c][0]]
        read[c, own_kind], sources[c, own_kind] = "V", {"linear, code"}
    return relation_test.test(d, read, sources)


def test_it_finds_a_relation_that_is_there_and_none_that_is_not():
    out = judged(3.0)
    main = out["read pairs"]["related, all"]
    assert out["verdict"] == "the expectation holds the relation" and main["mean of the other valid kinds"][0] > 0.9
    assert abs(main["linear map, other categories"][0] - 0.5) < 0.2 and main["linear map"][0] > main["linear map, other categories"][0]
    assert judged(0.0)["read pairs"]["related, all"]["linear map"][0] < 0.75


def test_the_verdicts_exclude_each_other():
    v = relation_test.verdict
    assert v([0.8, 0.7, 0.9], 0.8).startswith("no test") and v([0.8, 0.7, 0.9], 0.9) == "the expectation holds the relation"
    assert v([0.8, 0.6, 0.9], 0.9) == v([0.7, 0.68, 0.72], 0.9) == "partly" and v([0.6, 0.5, 0.7], 0.9) == "the expectation does not hold the relation"


def test_the_own_output_is_read_against_the_average_category():
    s, bank, relative, codes = world(3.0, 0.2)
    d = choice.Data(s, bank, relative, codes, torch.device("cpu"))
    first = {k: k for k in range(d.kinds)}
    cats = d.of("near", 0) + d.of("far", 0)
    read, sources = {}, {}
    for c in cats:
        wrong = next(k for k in range(c, d.kinds) if k not in d.listed[c])
        read |= {(c, d.key[wrong]): "S", (c, d.key[d.listed[c][0]]): "V"}
        sources |= {(c, d.key[wrong]): {"copy"}, (c, d.key[d.listed[c][0]]): {"flow, code"}}
    logits = torch.zeros(len(s.entries), d.kinds)
    # One kind is likely everywhere and must not win for that reason.
    logits[:, 0] = 5
    assert relation_test.token_test(d, read, sources, relation_test.own_output(logits, torch.eye(d.kinds)), first)["read pairs"]["related, all"]["valid kinds"]["mean and interval"] == [0.5, 0.5, 0.5]
    for c in cats:
        logits[c, d.listed[c]] += 2
    out = relation_test.token_test(d, read, sources, relation_test.own_output(logits, torch.eye(d.kinds)), first)
    assert out["verdict"] == "the expectation holds the relation" and out["read pairs"]["sibling"]["valid kinds of the same source"]["mean and interval"][0] > 0.9
    assert relation_test.token_verdict([0.8, 0.7, 0.9], 0.9, [0.6, 0.4, 0.8]) == "partly"
    both = relation_test.paired(d, read, sources, relation_test.own_output(logits, torch.eye(d.kinds)), first)
    assert both["near, against the four nearest lists"]["own output"][0] > 0.9 and both["read pairs, related, all"]["categories"] > 0
