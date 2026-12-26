"""Contract tests for the choice of a kind on artificial states. They say nothing about the real encoder."""

import gzip
import json
from dataclasses import replace

import pytest
import torch

from semantic_expansion.slots import choice, learned_feedback, loop, teacher
from semantic_expansion.slots.selection import unit

SMALL = choice.Settings(reader_steps=40, score_steps=150, score_seeds=2, score_batch=64, steps=30, least_steps=1, batch=16, names=16, width=64, seeds=4, judged=4, flow_parts=4, dropout=0.0)
WIDE, DIM = 24, 32


def world(meaning: float, trace: float, seed: int = 0):
    """Kinds with a code, categories of neighboring kinds, and a trace of the prompt in every stored code.

    ``meaning``: how much the expectation tells about the kinds. ``trace``: how much of the prompt the codes keep."""
    g = torch.Generator().manual_seed(seed)
    rand = lambda *s: torch.randn(*s, generator=g)  # noqa: E731
    areas = unit(rand(20, WIDE))
    kinds = unit(areas.repeat_interleave(20, 0) + 0.6 * unit(rand(400, WIDE)))
    entries, category, names, codes, place = [], [], [], [], []
    signs = unit(rand(80, WIDE))
    for c in range(80):
        split = "train" if c < 56 else ("dev", "near", "far")[(c - 56) // 8]
        own = [int(k) + 20 * (c % 20) for k in torch.randperm(20, generator=g)[:8]]
        # Every tenth kind never trains.
        kept = [f"k{k}" for k in own]
        entries.append(teacher.Entry("x", f"a c{c}", kept, split, withheld=[f"k{k}" for k in own if k % 10 == 0] if split == "train" else []))
        for k in own:
            category.append(c)
            names.append(f"k{k}")
            codes.append(unit(kinds[k] + trace * signs[c]))
        place.append(meaning * kinds[own].mean(0) + signs[c])
    category, codes = torch.tensor(category), torch.stack(codes)
    used = torch.tensor([entries[c].split == "train" and n not in entries[c].withheld for c, n in zip(category.tolist(), names)])
    keys = [teacher.key(n) for n in names]
    known = {k for k, u in zip(keys, used.tolist()) if u}
    counts = torch.tensor([1 + int(k.removeprefix("k")) % 3 for k in keys])
    maps = rand(3, WIDE, DIM)
    states = torch.einsum("nd,rde->nre", codes, maps) * (torch.arange(3) < counts[:, None])[..., None]
    states = torch.nn.functional.pad(states, (0, 0, 0, 1))
    expected = (torch.stack(place) @ rand(WIDE, 40))[:, None, None].expand(-1, 3, 1, -1).clone()
    expected = expected + 0.01 * rand(*expected.shape)
    s = learned_feedback.States(entries, category, names, keys, used, states, counts, states[:, :1], states, torch.arange(len(names)), expected, expected[:0, 0], [], torch.zeros(0, dtype=torch.long), torch.zeros(DIM), torch.ones(DIM))
    pooled = loop.Codes.pool(states, counts)
    bank = learned_feedback.Bank(s, loop.Codes.fit(pooled[used], category[used], 16, 16), torch.device("cpu"))
    relative = loop.Relative.fit(expected[:56].flatten(0, 1), 32)
    assert known
    return s, bank, relative, codes


def data(*a, **k):
    s, bank, relative, codes = world(*a, **k)
    return choice.Data(s, bank, relative, codes, torch.device("cpu"))


def test_a_clean_code_holds_no_row_after_the_tested_prompt():
    d = data(1.0, 0.5)
    kinds = choice.Kinds(d)
    for c in d.of("near", 0):
        own, clean, traced = kinds.clean(c)
        for k, a, b in zip(own.tolist(), clean, traced):
            rows = [i for i, n in enumerate(d.number.tolist()) if n == k]
            here = [i for i in rows if d.category[i] == c]
            rest = [i for i in rows if (d.used[i] if d.known[k] else d.category[i] != c)]
            assert rest and not set(rest) & set(here)
            assert torch.allclose(a, unit(d.x[rest].sum(0)), atol=1e-5) and torch.allclose(b, d.x[here[0]], atol=1e-6)


def test_a_trace_of_the_prompt_is_no_success():
    """With an expectation without meaning, only the traced value may be high."""
    quiet = lambda *_: None  # noqa: E731
    blind = choice.rank_test(data(0.0, 1.5), SMALL, quiet, quiet)["summary"]
    assert not blind["passed"]
    near = blind["splits"]["near"]["trained kinds"]
    assert near["recall with the trace of the own prompt"] >= near["recall"]["score"]
    told = choice.rank_test(data(3.0, 0.2), SMALL, quiet, quiet)["summary"]
    assert told["better than another category"]
    assert told["splits"]["near"]["trained kinds"]["recall"]["score"] > near["recall"]["score"] + 0.2


def test_nearest_kinds_skip_the_rows_of_a_prompt():
    d = data(1.0, 0.2)
    rows = (d.category == d.of("near", 0)[0]).nonzero()[:, 0]
    found = choice.identify(d, d.states[rows], d.counts[rows])
    assert (found["kind"] == d.number[rows]).all() and float(found["ratio"].max()) < 0.01
    assert torch.allclose(found["lean"], torch.ones(len(rows)), atol=1e-3)
    clean = choice.identify(d, d.states[rows], d.counts[rows], without=d.category[rows])
    assert (clean["distance"] > found["distance"]).all()
    # A slow and simple search gives the same answer.
    from semantic_expansion.slots import alignment

    for i, r in enumerate(rows.tolist()):
        n = int(d.counts[r])
        cost = alignment.aligned_cost(d.states[r, :n][None].expand(len(d.x), -1, -1), d.states, d.counts)
        cost[d.category == d.category[r]] = torch.inf
        assert float(clean["distance"][i]) == pytest.approx(float(cost.min()), abs=1e-4)
    only = choice.identify(d, d.states[rows], d.counts[rows], only=d.known)
    assert d.known[only["kind"]].all()


def test_the_rule_equals_the_earlier_rule_and_needs_no_length():
    from semantic_expansion.slots import widths

    d = data(1.0, 0.2)
    rule, rows = choice.Rule(d, d.x, 0.1), list(range(0, 200, 7))
    made, _ = rule(d.x[rows], d.counts[rows])
    for a, b, i in zip(made, widths._closed(d.s, d.x, 0.1)(d.x[rows], rows), rows):
        assert torch.allclose(a[: d.counts[i]], b, atol=1e-3)
    states, counts = rule(d.x[rows])
    assert states.shape[:2] == (len(rows), int(d.counts.max())) and set(counts.tolist()) <= set(d.counts.tolist())


@pytest.mark.parametrize("name", list(choice.ARMS | choice.EXTRA))
def test_every_arm_learns_and_a_seed_is_repeatable(name, monkeypatch):
    monkeypatch.setattr(choice, "ARMS", {"A 2x128": (2, 16), "A 6x64": (6, 8), "B flow": None})
    monkeypatch.setattr(choice, "EXTRA", {"A 6x64" + choice.MAPPED: (6, 8)})
    d = data(3.0, 0.2)
    arm = choice.Arm(name, d, SMALL, 200)
    first = []
    for step in range(200):
        arm.step()
        if step in (19, 199):
            first.append((arm.choice.mean(), arm.reader.mean()))
    assert first[1][0] < first[0][0] and first[1][1] < first[0][1]
    x = torch.tensor(d.of("near", 0))
    a, b = arm.codes(x, 4), arm.codes(x, 4)
    assert torch.equal(a, b) and a.shape == (8, 4, WIDE) and not torch.allclose(a[:, 0], a[:, 1])
    assert arm.read(a.flatten(0, 1)).shape == (32, loop.ROWS, DIM)


def test_a_verdict_needs_every_part():
    row = lambda clean, kinds: {"clean valid": clean, "effective valid kinds, median category": kinds}  # noqa: E731
    good = {s: {"own prompt": row(0.1, 3.0), "other prompt": row(0.02, 1.0)} for s in ("near", "far")}
    best = {s: row(0.3, 8.0) for s in ("near", "far")}
    settings = choice.load_plan()
    assert choice.verdict(good, best, settings)["passed"]
    for change in ({"own prompt": row(0.07, 3.0)}, {"other prompt": row(0.06, 1.0)}, {"own prompt": row(0.1, 1.5)}):
        assert not choice.verdict(good | {"far": good["far"] | change}, best, settings)["passed"]


def test_the_linear_map_never_saw_the_category_that_it_forecasts():
    d = data(3.0, 0.2)
    context, place = choice.mapped(d)
    before = context.clone(), place.clone()
    owner = d.category[torch.stack([r[0] for r in d.rows])]
    c = int(owner[0])
    # Other kinds in the list of one category must not change what this category gets.
    i = int((owner == c).nonzero()[0])
    d.rows[i] = torch.tensor([int((d.category == c).nonzero()[0])])
    after = choice.mapped(d)
    assert torch.allclose(after[0][owner == c], before[0][owner == c], atol=1e-4) and torch.allclose(after[1][c], before[1][c], atol=1e-4)
    assert not torch.allclose(after[0], before[0], atol=1e-4)


def test_an_outcome_is_passed_failed_or_undecided():
    settings = choice.load_plan()
    row = lambda c, good: {"category": c, "clean listed": good, "clean ratio": 0.1}  # noqa: E731

    def parts(own: float, other: float, copy: float, spread: float = 0.0) -> dict:
        out = {}
        for split in ("near", "far"):
            for name, value in ((("arm", "r", split, "own prompt"), own), (("arm", "r", split, "other prompt"), other), (("copy", "stored states", split, "own prompt"), copy), (("perfect choice", "exact states", split, "own prompt"), 0.8)):
                out[name] = [row(c, k < 100 * (value + (spread if c % 2 else -spread) * (name[0] == "arm" and name[3] == "own prompt"))) for c in range(20) for k in range(100)]
        return out

    found = lambda *a: (x := choice.outcome(parts(*a), ("arm", "r"), settings))["choice"] + ", " + x["against a copy"]  # noqa: E731
    assert found(0.5, 0.1, 0.2) == "passed, better" and found(0.1, 0.0, 0.2) == "failed, worse"
    assert found(0.21, 0.0, 0.2, 0.2) == "undecided, undecided"


def test_an_arm_that_cannot_return_a_kind_does_not_train(monkeypatch):
    monkeypatch.setattr(choice, "ARMS", {"A 2x128": (1, 2), "B flow": None})
    d, rows = data(3.0, 0.2), []
    # The artificial codes hardly tell the number of tokens, so the limits are lower than for real states.
    settings = replace(SMALL, check={"trained": 0.3, "dev": 0.3, "even mixtures": 1.0})
    found = choice.complete_path(d, settings, list(choice.ARMS), choice.Rule(d, d.x, 0.1), lambda: None, rows.append)
    # Two entries cannot hold hundreds of kinds. The code of the flow is exact.
    assert not found["A 2x128"]["passed"] and found["B flow"]["passed"]
    assert {r["part"] for r in rows} == {"complete path"}


def test_a_released_comparison_skips_the_rank_test(tmp_path, monkeypatch):
    s, bank, relative, codes = world(3.0, 0.2)
    learned_feedback.save_states(s, tmp_path / "states.pt")
    torch.save({"mean": relative.mean, "std": relative.std, "basis": relative.basis}, tmp_path / "relative.pt")
    torch.save({"512": codes}, tmp_path / "inputs.pt")
    monkeypatch.setattr(choice.widths, "bank_of", lambda *a: bank)
    monkeypatch.setattr(choice, "present", lambda *a: [])
    monkeypatch.setattr(choice, "ARMS", {"A 6x64": (6, 8)})
    monkeypatch.setattr(choice, "EXTRA", {"A 6x64" + choice.MAPPED: (6, 8)})
    monkeypatch.setattr(choice, "load_plan", lambda *_: replace(SMALL, check={"trained": 0.0, "dev": 0.0, "even mixtures": 1.0}))
    out, gate = tmp_path / "out", tmp_path / "gate.json"
    gate.write_text(json.dumps({"verdict": {"rank test": "not better than the nearest contexts"}, "commit": "x"}))
    assert choice.main(["compare", "--base", str(tmp_path), "--widths", str(tmp_path), "--out", str(out), "--device", "cpu", "--reserve", "0", "--gate", str(gate)]) == 0
    result = json.loads((out / "result.json").read_text())
    assert result["stopped"] is None and "rank test" not in result and len(result["looks"]) == 2 and all(v["passed"] for v in result["complete path"].values())
    assert result["original verdict"] and set(result["category found"]["near"]) == {"linear map", "A 6x64", "A 6x64" + choice.MAPPED}
    assert result["category found"]["near"]["linear map"]["first"] >= 0.5
    looks = [json.loads(x) for x in (out / "curve.jsonl").read_text().splitlines()]
    assert all("clear" in x["trained categories"] for x in looks if x["part"] == "look at the selector")
    saved = torch.load(out / "arms.pt", weights_only=True)["A 6x64"]
    assert saved["last"]["step"] == 30 and set(saved["last"]["selector"]) == set(saved["selector"])
    with gzip.open(out / "answers.json.gz", "rt") as f:
        assert all("code ratio" in r and "held by the 4 nearest contexts" in r for r in json.load(f))
    with pytest.raises(SystemExit):
        choice.main(["compare", "--base", str(tmp_path), "--widths", str(tmp_path), "--out", str(out), "--device", "cpu", "--gate", str(gate)])
    assert {v["choice"] for v in result["selection"]["outcomes"].values()} <= {"passed", "failed", "undecided"}


def test_a_complete_run_stops_or_judges(tmp_path, monkeypatch):
    s, bank, relative, codes = world(3.0, 0.2)
    base, wide = tmp_path / "base", tmp_path / "wide"
    base.mkdir()
    wide.mkdir()
    learned_feedback.save_states(s, base / "states.pt")
    torch.save({"mean": relative.mean, "std": relative.std, "basis": relative.basis}, base / "relative.pt")
    torch.save({"512": codes}, wide / "inputs.pt")
    monkeypatch.setattr(choice.widths, "bank_of", lambda *a: bank)
    monkeypatch.setattr(choice, "present", lambda *a: [])
    monkeypatch.setattr(choice, "ARMS", {"A 2x128": (2, 16), "A 6x64": (6, 8), "B flow": None})
    call = lambda out, settings, *more: (monkeypatch.setattr(choice, "load_plan", lambda *_: settings), choice.main(["run", "--base", str(base), "--widths", str(wide), "--out", str(tmp_path / out), "--device", "cpu", "--reserve", "0", *more]))[1]  # noqa: E731
    assert choice.main(["check", "--base", str(base), "--widths", str(wide), "--out", str(tmp_path / "check"), "--device", "cpu"]) == 0
    impossible = replace(SMALL, check={"trained": 1.1, "dev": 0.0, "even mixtures": 1.0})
    assert call("stopped", impossible) == 0
    result = json.loads((tmp_path / "stopped" / "result.json").read_text())
    assert result["stopped"] == "a perfect answer does not pass the limits" and "rank test" not in result
    assert call("whole", SMALL, "--go-on") == 0
    result = json.loads((tmp_path / "whole" / "result.json").read_text())
    assert result["stopped"] is None and set(result["looks"]) == set(choice.ARMS) and result["timing of the arms"]["steps of each arm"] == 30
    assert set(result["verdict"]) == {f"{a} | {r}" for a in choice.ARMS for r in ("trained reader", "closed-form rule")} | {"copy | stored states"}
    best = result["selection"]["perfect choice"]["near"]
    assert best["valid"] > 0.95 and best["clean valid"] <= best["valid"]
    with gzip.open(tmp_path / "whole" / "answers.json.gz", "rt") as f:
        rows = json.load(f)
    assert len(rows) == 4 * (4 + 8 * 3) * (1 + 2 + 3 * 2 * 2)
    assert set(result["memory"]["exact codes"]) >= {"rule, exact code", "reader, B flow", "pure memory: state of the nearest trained code"}
