import pytest

from semantic_expansion.slots import relations


def test_committed_reading_can_be_repeated():
    entries = relations.load(relations.ENTRIES)
    rows, lines = relations.draw(relations.load(relations.ANSWERS), entries, 20251225)
    assert lines == (relations.FOLDER / "blind.txt").read_text("utf-8").splitlines()
    assert rows == relations.load(relations.FOLDER / "key.json")
    label = relations.join(lines, (relations.FOLDER / "letters.txt").read_text("utf-8").splitlines())
    result = relations.score(rows, label, entries, relations.load(relations.SCORES)) | {"training text": relations.material(entries)}
    assert result == relations.load(relations.FOLDER / "score.json")


def test_letters_must_fit_the_pairs():
    lines = ["3 a cat: lion | leash"]
    assert relations.join(lines, ["3 V A"]) == {(3, "lion"): "V", (3, "leash"): "A"}
    for wrong in ("4 V A", "3 V", "3 V Q"):
        with pytest.raises(ValueError):
            relations.join(lines, [wrong])
