"""The builder of the replacement training text: its rules, and the text that is stored."""

import hashlib
import json

import pytest

from semantic_expansion.slots import amendment, diagnosis, replacement, replacement_report, supervision, teacher

NAMES = "stiletto/a, kris/bc, tanto/b, dirk/ac, kirpan/bc, poignard/a, jambiya/bc, pugio/c"


def built(line, **more):
    entries, rejected = replacement.build(replacement.parse(["## blades", line]), set(), **more)
    return entries, rejected


def requests(entry):
    return {r["request"]: r["answers"] for r in entry.requests}


def test_answers_are_members_and_properties_are_joined():
    (entry,), _ = built(f"a dagger :: {NAMES} :: aP used by duelists; bO from Asia; cC worn at ceremonies")
    found = requests(entry)
    assert found["a dagger from Asia"] == ["kris", "tanto", "kirpan", "jambiya"]
    assert found["a dagger from Asia and worn at ceremonies"] == ["kris", "kirpan", "jambiya"]
    assert all(set(names) < set(entry.names) and len(names) >= 2 for names in found.values())


def test_two_requests_with_the_same_first_word_give_one_of_both():
    names = f"{NAMES}, baselard, cinquedea"
    (entry,), _ = built(f"a dagger :: {names} :: aO from Europe; bO from Asia; cC worn at ceremonies")
    joined = [r for r in entry.requests if "/" in r["types"]]
    assert [(r["request"], len(r["answers"])) for r in joined] == [("a dagger from Europe or from Asia", 7)]


def test_an_answer_that_the_request_repeats_leaves_the_request_and_not_the_inventory():
    (entry,), rejected = built(f"a dagger :: {NAMES} :: aF used in stilted duels")
    assert requests(entry) == {"a dagger used in stilted duels": ["dirk", "poignard"]} and "stiletto" in entry.names
    assert [r["names"] for r in rejected if r["kind"] == "answer"] == [["stiletto"]]


def test_a_request_needs_two_answers_and_not_nearly_all():
    (entry,), rejected = built("a dagger :: stiletto/ab, kris/b, tanto/b, dirk/b, kirpan/b, poignard/b, jambiya/b, pugio :: aP of duelists; bO from the old world")
    assert not entry.requests and {r["reason"] for r in rejected} == {"fewer than two answers", "too many answers"}


def test_withdrawn_and_second_names_leave_with_a_reason():
    (entry,), rejected = built(f"a dagger :: {NAMES}, main gauche, poniard :: ", out_again={("dagger", "main gauche"): "a test"}, same={"poniard": "poignard"})
    assert len(entry.names) == 8 and [(r["name"], r["reason"]) for r in rejected] == [("main gauche", "withdrawn: a test"), ("poignard", "written twice")]
    with pytest.raises(ValueError, match="no inventory holds"):
        built(f"a dagger :: {NAMES} :: ", out_again={("dagger", "sabre"): "a test"})


@pytest.mark.parametrize("line", ["a dagger :: kris", "a dagger :: kris/a :: a from Asia"])
def test_a_line_with_another_form_is_an_error(line):
    with pytest.raises(ValueError):
        built(line)


# The stored text


@pytest.fixture(scope="module")
def stored():
    return json.loads((replacement.BUILT / "inventories.json").read_text())


def test_every_stored_answer_belongs_to_an_inventory_that_the_sources_hold(stored):
    written = {s.category: {teacher.key(n) for n in s.names} for s in replacement.sources()}
    same, back = replacement.one_name(), {}
    for other, kept in same.items():
        back.setdefault(teacher.key(kept), set()).add(other)
    for b in stored:
        assert teacher.LEAST <= len(b["names"]) <= teacher.MOST and len({teacher.key(n) for n in b["names"]}) == len(b["names"])
        for n in b["names"]:
            assert ({teacher.key(n)} | back.get(teacher.key(n), set())) & written[b["category"]], n
        for r in b["requests"]:
            assert set(r["answers"]) <= set(b["names"]) and 2 <= len(r["answers"]) <= replacement.MOST_ANSWERS * len(b["names"])
            said = replacement.starts(r["request"]) - replacement.starts(b["category"])
            assert not any(said & replacement.starts(n) - replacement.starts(b["category"]) for n in r["answers"]), r


def test_the_stored_tables_are_the_same_text(stored):
    choices = json.loads((replacement.BUILT / "choices.json").read_text())
    assert choices == {b["category"]: {r["request"]: r["answers"] for r in b["requests"]} for b in stored}
    raw = json.loads((replacement.BUILT / "raw.json").read_text())
    assert {c: n for by in raw.values() for c, n in by.items()} == {b["category"]: b["names"] for b in stored}


def test_no_stored_name_was_withdrawn(stored):
    out = replacement.withdrawn()
    assert not [(b["category"], n) for b in stored for n in b["names"] if (teacher.key(b["category"]), teacher.key(n)) in out]


# Checks and review files


@pytest.mark.parametrize(
    ("suffix", "names", "synonyms", "found"),
    [("worn by sailors", ["sailor cap"], (), "a word"), ("made from corn", ["popcorn"], (), "a part of a word"), ("for scent", ["perfume bottle"], ["perfume"], "a synonym"), ("from Asia", ["kris"], ["orient"], None), ("with a hat", ["sun hat"], (), None)],
)
def test_forms_of_an_echo(suffix, names, synonyms, found):
    assert replacement.echoes(suffix, "a hat", names, synonyms) == found


def entries_of(count):
    return [teacher.Entry("x", f"a thing{i}", [f"kind{i}{c}" for c in "abcdefgh"], "train" if i % 10 else "near", requests=[(f"a thing{i} from Asia", [f"kind{i}a", f"kind{i}b"])]) for i in range(count)]


def test_the_blind_files_hold_no_class_score_or_split(tmp_path):
    entries = entries_of(400)
    evidence = {(e.prompt, n): "written" for e in entries for n in e.names}
    belongs = {k: -7.125 for k in evidence}
    size = replacement_report.review(entries, evidence, belongs, 0.0, tmp_path)
    assert size["relations"] == 150 and size["inventories"] == 60 and size["for a person"] == 30 and size["selected relations"]["the encoder rejects the name"] == 25
    for file in (tmp_path / "blind").iterdir():
        text = file.read_text()
        assert not any(w in text for w in ("written", "-7.125", "near", "train", "encoder", "score")), file
    rows = json.loads((tmp_path / "blind/relations.json").read_text())
    assert {r["id"] for r in json.loads((tmp_path / "blind/relations-for-a-person.json").read_text())} < {r["id"] for r in rows}
    key = json.loads((tmp_path / "key/key.json").read_text())
    assert [r["id"] for r in key["relations"]] == [r["id"] for r in rows] and {r["split"] for r in key["relations"]} == {"train"}


def test_a_name_has_one_source_and_the_encoder_lists_count_first():
    entries = entries_of(2)
    belongs = {(e.prompt, n): float(n.endswith(("a", "b"))) for e in entries for n in e.names}
    found = replacement_report.sources_of(entries, belongs, 0.5, {"x": {"a thing": ["kind1a", "other"]}}, set())
    assert found["names"]["kind1a"] == "enumerated" and found["names"]["kind1b"] == "recognized" and found["names"]["kind1c"] == "only external"
    assert found["kinds of the encoder's lists that this text leaves out"] == 1


def test_a_training_request_needs_two_answers_that_may_train():
    raw = {"x": {f"a thing{c}": [f"{c}{i}q".translate(str.maketrans("0123456789", "abcdefghij")) for i in range(12)] for c in "klmnopqrstu"}}
    choices = {p: {f"{p} from Asia": [n for n in names if teacher.withheld(n)][:1] + [n for n in names if not teacher.withheld(n)][:1]} for p, names in raw["x"].items()}
    strict = teacher.audit(raw, {}, [], lambda p, n: 1, limit=float("-inf"), choices=choices, answers=2)[0]
    free = teacher.audit(raw, {}, [], lambda p, n: 1, limit=float("-inf"), choices=choices)[0]
    assert sum(len(e.requests) for e in free if e.split == "train") > 0 == sum(len(e.requests) for e in strict if e.split == "train")


# The frozen text


def test_the_frozen_files_are_unchanged():
    manifest = json.loads((replacement.SOURCES / "frozen" / "manifest.json").read_text())
    root = replacement.inventory.ROOT
    changed = [name for name, value in manifest["sha256"].items() if hashlib.sha256((root / name).read_bytes()).hexdigest() != value]
    assert manifest["sha256"] and not changed


def test_training_reads_only_built_relations_and_no_withheld_name(stored):
    built = {b["category"]: b for b in stored}
    entries = teacher.load(json.loads((replacement.SOURCES / "frozen" / "entries.json").read_text()))
    train = [e for e in entries if e.split == "train"]
    assert len(train) >= 1000 and all(sum(e.split == s for e in entries) >= 48 for s in ("near", "far"))
    lower = lambda names: {n.lower() for n in names}  # noqa: E731
    for e in entries:
        requests = {r["request"]: r["answers"] for r in built[e.prompt]["requests"]}
        assert lower(e.names) <= lower(built[e.prompt]["names"]) and not e.drawn
        for text, names in e.requests:
            assert lower(names) <= lower(requests[text])
            assert e.split != "train" or sum(n not in e.withheld for n in names) >= 2
    hidden = {teacher.key(n) for e in entries for n in e.names} - teacher.trained(entries)
    phrases = {teacher.key(e.prompt) for e in entries if e.split in ("near", "far")}
    for e in train:
        for text, _ in e.requests:
            parts = supervision.grams(teacher.key(text)) - supervision.grams(teacher.key(e.prompt))
            assert not parts & (hidden | phrases), text


# The amendment


def test_the_amendment_removes_only_listed_training_relations():
    folder = replacement.SOURCES / "amendment-1"
    frozen = teacher.load(json.loads((replacement.SOURCES / "frozen" / "entries.json").read_text("utf-8")))
    changes = json.loads((folder / "changes.json").read_text("utf-8"))["changes"]
    entries, gone = amendment.apply(frozen, changes)
    assert json.loads(json.dumps(teacher.dump(entries))) == json.loads((folder / "entries.json").read_text("utf-8"))
    changed = {c["category"] for c in changes}
    for old, new in zip(frozen, entries, strict=True):
        assert (old.prompt, old.split, old.domain) == (new.prompt, new.split, new.domain) and (old == new) == (old.prompt not in changed)
        assert set(new.names) <= set(old.names) and set(new.withheld) <= set(old.withheld) and {t for t, _ in new.requests} <= {t for t, _ in old.requests}
        assert old.split == "train" or old == new
        assert old == new or len(new.names) >= teacher.LEAST
    assert teacher.trained(entries) < teacher.trained(frozen) and gone
    with pytest.raises(ValueError, match="only training"):
        amendment.apply(frozen, [{"category": next(e.prompt for e in frozen if e.split == "near"), "remove": []}])


def test_the_density_of_the_text_is_counted_by_kind():
    entries = teacher.load(json.loads((replacement.SOURCES / "frozen" / "entries.json").read_text("utf-8")))
    found = diagnosis.text(entries)
    assert (found["trained kinds"], found["narrower requests"], found["relations of a kind and a narrower request"]) == (10074, 4328, 14746)
    assert [found["kinds by narrower requests"][k] for k in ("0", "1")] == [1936, 4275]
    assert [found["checkpoint selection"][k] for k in ("with a trained kind", "with at least 4 trained kinds", "relations")] == [28, 11, 100]
    assert [found["test categories"][s]["last word of a training category"] for s in ("near", "far")] == [31, 26]
