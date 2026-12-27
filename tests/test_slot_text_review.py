import json

from semantic_expansion.slots import supervision, teacher, text_review


def test_an_answer_that_repeats_its_request_is_found():
    assert text_review.echo("green handled axe", "an axe", "an axe with a green-painted handle")
    assert text_review.echo("spruce tree", "a spruce tree", "a spruce tree in a garden")  # nothing new at all
    assert not text_review.echo("angle grinder", "a metalworking grinder", "a metalworking grinder with a black body")


def test_review_reads_the_saved_text(tmp_path):
    entry = teacher.Entry("d", "a dog", ["poodle", "blue dog"], "train", ["collie"], [("a dog that herds sheep", ["collie"]), ("a white dog", ["white dog"])])
    files = {"raw.json": {"d": {"a dog": ["poodle", "blue dog"], "a pet": ["poodle"]}}, "choices.json": {"a dog": {"a curly dog": ["poodle"]}},
             "belongs.json": [["a dog", "poodle", 2.0], ["a dog", "blue dog", 1.0]], "entries.json": teacher.dump([entry])}  # fmt: skip
    for name, data in files.items():
        (tmp_path / name).write_text(json.dumps(data))
    (tmp_path / "sample.txt").write_text("train | a dog | poodle, blue dog\n")
    (tmp_path / "wrong-names.txt").write_text("a dog: blue dog\n")
    found = text_review.review(tmp_path, tmp_path)
    assert found["names"] == 2 and found["wrong"] == 1 and not found["read but not found"]
    assert all(s["all"]["right above wrong"] == 1 for s in found["signals"].values())
    assert found["answers"]["all"] == 2 and found["answers"]["repeat their request"] == 0.5


def test_the_published_reading_does_not_pass():
    read, rows = (json.loads((text_review.READING / n).read_text()) for n in ("read.json", "sample.json"))
    found = supervision.accept(rows, read["relations"], read["lists"])
    assert not found["passed"] and [k for k, v in found["questions"].items() if not v["ok"]] == ["leaks", "real"] and not found["lists"]["ok"]
