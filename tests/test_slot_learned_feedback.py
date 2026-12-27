"""Contract tests for learned feedback on tiny random models and synthetic states. They say nothing about Krea 2."""

import json
import math

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from semantic_expansion.slots import alignment, controls, density, diagnosis, inventory, learned_feedback, loop, selection, supervision, teacher, train, widths
from tests.test_slot_knowledge import Words
from tests.test_slots import fusion_model

SMALL = learned_feedback.Settings(steps=6, categories=2, names=3, sizes=(3,), select_steps=30, select_batch=4, entries=8, levels=(2,), width=32, answers=2, requests=2, seeds=4, judged=3, kinds=2)


@pytest.fixture(scope="module")
def encoder():
    return train.Encoder(Words(), fusion_model())


# Second pass


PROMPTS = ["a snake,", "a photo of a fish in water,", "a dog,"]
NAMES = ["king cobra", "guppy", "great big dog"]


def test_prompts_of_different_lengths_share_a_batch_without_a_change(encoder):
    second = loop.SecondPass(encoder)
    states, counts, closing = second.names(PROMPTS, NAMES)
    assert counts.tolist() == [2, 1, 3]
    tail = len(second.end)
    for i, (p, n) in enumerate(zip(PROMPTS, NAMES)):
        alone = encoder.states(f"{p} {n}" + encoder.suffix)[-tail - counts[i] :]
        assert torch.allclose(torch.cat([states[i, : counts[i]], closing[i]]), alone, atol=1e-5)
        assert not states[i, counts[i] :].any()
    assert not torch.allclose(states[0, 0], states[1, 0], atol=1e-2)
    # A fixed length for compilation adds padding and changes nothing.
    wide = loop.SecondPass(encoder, longest=20).names(PROMPTS, NAMES)
    assert torch.allclose(wide[0], states, atol=1e-5)
    with pytest.raises(ValueError, match="more than 2"):
        loop.SecondPass(encoder, longest=2).read(PROMPTS)


def test_the_place_is_the_last_position_after_the_prompt(encoder):
    place = loop.Place(encoder)
    together, alone = place(PROMPTS), torch.cat([place([p]) for p in PROMPTS])
    assert together.shape == (3, len(loop.DEPTHS), 16) and torch.allclose(together, alone, atol=1e-5)
    out = encoder.model(input_ids=torch.tensor([encoder.ids(PROMPTS[0] + loop.PLACE)]))
    assert torch.allclose(together[0, -1], out.last_hidden_state[0, -1], atol=1e-5)


@pytest.mark.parametrize("form", ["joint", "single", "recurrent"])
def test_only_the_constructor_learns_and_rows_have_the_usual_length(encoder, form):
    second = loop.SecondPass(encoder)
    module = loop.Constructor(8, 16, second.table.float().mean(0), 2.5, form=form, width=32, taps=(8, 11))
    code = selection.unit(torch.randn(3, 8, generator=torch.Generator().manual_seed(0)))
    rows = module(code, second=second, prompts=PROMPTS)
    assert rows.shape == (3, 1 if form == "single" else 4, 16) and torch.allclose(rows.norm(dim=-1), torch.full(rows.shape[:2], 2.5))
    states, closing = second(PROMPTS, rows)
    names, counts, usual = second.names(PROMPTS, NAMES)
    parts = loop.construction_loss(states, closing, names, counts, usual, torch.eye(3, dtype=torch.bool))
    sum(parts.values()).backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in module.parameters()) and all(p.grad is None for p in encoder.model.parameters())


def test_the_last_row_reaches_only_later_states(encoder):
    second = loop.SecondPass(encoder)
    rows = torch.randn(3, 4, 16, generator=torch.Generator().manual_seed(0))
    changed = rows.clone()
    changed[:, -1] += 1
    (a, end_a), (b, end_b) = second(PROMPTS, rows), second(PROMPTS, changed)
    assert torch.allclose(a[:, :3], b[:, :3], atol=1e-6) and not torch.allclose(a[:, 3], b[:, 3], atol=1e-3) and not torch.allclose(end_a, end_b, atol=1e-3)


# Names of any length


def brute(cost):
    k, n = cost.shape
    best = math.inf

    def walk(i, j, total, count):
        nonlocal best
        total, count = total + float(cost[i, j]), count + 1
        if (i, j) == (k - 1, n - 1):
            best = min(best, (total, count)) if best is not math.inf else (total, count)
            return
        for a, b in ((1, 1), (1, 0), (0, 1)):
            if i + a < k and j + b < n:
                walk(i + a, j + b, total, count)

    walk(0, 0, 0.0, 0)
    return best[0] / best[1]


def test_alignment_is_the_cheapest_monotone_path():
    g = torch.Generator().manual_seed(0)
    cost = torch.rand(6, 4, 3, generator=g)
    lengths = torch.tensor([3, 2, 1, 3, 2, 1])
    weight = alignment.path(cost, lengths)
    assert torch.allclose(weight.sum((1, 2)), torch.ones(6)) and all(not w[:, n:].any() for w, n in zip(weight, lengths))
    for c, w, n in zip(cost, weight, lengths):
        assert float((c * w).sum()) == pytest.approx(brute(c[:, :n]), abs=1e-6)


@pytest.mark.parametrize("shape", [(4, 6), (1, 5), (6, 6)])
def test_listed_paths_equal_the_step_by_step_search(monkeypatch, shape):
    g = torch.Generator().manual_seed(1)
    cost, lengths = torch.rand(300, *shape, generator=g), torch.randint(1, shape[1] + 1, (300,), generator=g)
    fast = alignment.path(cost, lengths)
    monkeypatch.setattr(alignment, "LISTED", (0, 0))
    assert torch.allclose(fast, alignment.path(cost, lengths), atol=1e-6)


def test_fixed_rows_can_hold_shorter_names_and_a_blend_is_specific_to_none():
    g = torch.Generator().manual_seed(0)
    names = [torch.randn(n, 64, generator=g) for n in (1, 2, 3, 4)]
    padded, counts = alignment.pad(names)
    stretched = torch.stack([s[[0, 0, 0, 0]] if len(s) == 1 else s[[0, 0, 1, 1]] if len(s) == 2 else s[[0, 1, 2, 2]] if len(s) == 3 else s for s in names])
    table = alignment.table(stretched, padded, counts)
    assert table.diagonal().abs().max() < 1e-6 and table.fill_diagonal_(1).min() > 0.5
    closing, same = torch.randn(4, 2, 64, generator=g), torch.eye(4, dtype=torch.bool)
    good = loop.construction_loss(stretched, closing, padded, counts, closing, same)
    average = loop.construction_loss(stretched.mean(0).expand(4, -1, -1), closing.mean(0).expand(4, -1, -1), padded, counts, closing, same)
    assert all(good[k] < average[k] for k in good) and good["specific"] < 0.01
    # An average pays the logarithm of the number of names, whatever its distance is.
    assert float(average["specific"]) / 0.2 >= math.log(4) - 0.5


# Codes and context


def test_codes_keep_kinds_and_not_only_categories():
    g = torch.Generator().manual_seed(0)
    category = torch.arange(20).repeat_interleave(8)
    pooled = 10 * torch.randn(20, 64, generator=g)[category] + torch.randn(160, 64, generator=g)
    codes = loop.Codes.fit(pooled, category, between=8, within=24)
    a, b = codes(pooled), codes(pooled + 0.1 * torch.randn(160, 64, generator=g))
    assert ((b @ a.T).argmax(1) == torch.arange(160)).float().mean() > 0.95
    states, counts = alignment.pad([torch.ones(1, 4), torch.tensor([[1.0] * 4, [3.0] * 4])])
    assert loop.Codes.pool(states, counts).tolist() == [[1.0] * 8, [2.0] * 4 + [3.0] * 4]


def test_relative_states_remove_the_part_that_the_place_adds():
    g = torch.Generator().manual_seed(0)
    own, shared = torch.randn(40, 2, 8, generator=g), 50 * torch.randn(1, 2, 8, generator=g)
    a, b = loop.Relative.fit(own + shared, 12), loop.Relative.fit(own, 12)
    assert torch.allclose(a(own + shared).abs(), b(own).abs(), atol=2e-2) and a(own + shared).shape == (40, 12)


# Choice


def test_a_code_combination_reads_back_and_one_seed_gives_one_kind():
    g = torch.Generator().manual_seed(0)
    kinds = selection.unit(torch.randn(6, 5, 16, generator=g))
    middle = kinds.mean(1, keepdim=True)
    book = selection.Codebook(16, 3, 16).fit((kinds - middle).flatten(0, 1), g)
    read = book.read(book.write(kinds - middle)) + middle
    assert torch.nn.functional.cosine_similarity(read, kinds, dim=-1).min() > 0.9
    torch.manual_seed(0)
    model, context, mask = selection.DiscreteSelector(6, book, 64, 0.0), torch.eye(6), torch.ones(6, 5, dtype=torch.bool)
    mask[0, 3:] = False
    optimizer = torch.optim.Adam(model.parameters(), 3e-3)
    for _ in range(300):
        optimizer.zero_grad()
        model.loss(context, kinds, mask).backward()
        optimizer.step()
    model.eval()
    seeds = torch.rand(1, 200, 3, generator=g).expand(6, -1, -1)
    with torch.no_grad():
        drawn = model(context, seeds)
        assert torch.equal(drawn, model(context, seeds))
    distance = selection.gap(drawn, kinds)
    found = distance.argmin(-1)
    share = torch.stack([torch.bincount(f, minlength=5) / 200 for f in found])
    # Every listed kind is drawn, no masked kind, and no average between them.
    assert distance.amin(-1).median() < 0.5 and share[1:].min() > 0.1 and share[0, 3:].max() < 0.05


def test_a_critic_sees_blends_that_a_distance_accepts():
    g = torch.Generator().manual_seed(0)
    torch.manual_seed(0)
    kinds = selection.unit(selection.unit(torch.randn(48, 1, 16, generator=g)) + selection.unit(torch.randn(5, 16, generator=g))[torch.stack([torch.randperm(5, generator=g) for _ in range(48)])])
    mask = torch.ones(48, 5, dtype=torch.bool)
    critic, context = selection.Critic(16, 16, 64), kinds.mean(1)
    optimizer = torch.optim.Adam(critic.parameters(), 2e-3)
    for _ in range(400):
        c = torch.randperm(40, generator=g)[:16]
        optimizer.zero_grad()
        selection.critic_loss(critic, context[c], kinds[c], mask[c], g).backward()
        optimizer.step()
    test = kinds[40:]

    def rank(x):
        blends = selection.unit(x + x.roll(1, 1))
        with torch.no_grad():
            return float((critic.real(x).flatten()[:, None] > critic.real(blends).flatten()[None]).float().mean())

    # New categories are harder than those of the fit. The critic is therefore no proof of validity by itself.
    assert rank(kinds[:40]) > 0.9 and rank(test) > 0.65
    # The estimate is unbiased, so equal sets give a value below zero.
    assert selection.energy(test, test.clone()).max() < 0 < selection.energy(test.mean(1, keepdim=True).expand(-1, 5, -1), test).min()


# Teacher data


def raw_lists():
    where = teacher.domains()
    train_domains, far = [d for d, s in where.items() if s == "train"], [d for d, s in where.items() if s == "far"]
    letter = lambda i: chr(97 + i // 26) + chr(97 + i % 26)  # noqa: E731
    raw = {d: {f"a {letter(i)}thing": [f"{letter(i)}kind{letter(j)}" for j in range(12)]} for i, d in enumerate(train_domains[:80])}
    raw |= {d: {f"a {letter(200 + i)}thing": [f"{letter(200 + i)}kind{letter(j)}" for j in range(12)]} for i, d in enumerate(far[:5])}
    return raw


def test_the_audit_removes_bad_names_and_keeps_test_data_apart():
    hierarchies = [json.loads(p.read_text("utf-8")) for p in sorted((inventory.ROOT / "concepts").glob("*.json"))]
    raw = raw_lists()
    first, second, *_ = raw
    good = next(iter(raw[first].values()))
    prompt = next(iter(raw[first]))
    good += ["Monstera", "aakindAA", prompt[2:], "x9", "one two three four five", "stranger"]
    raw[second]["a copy"] = list(good[:11]) + ["another"]
    scores = {(p, n): 0.0 if n == "stranger" else 1.0 for by in raw.values() for p, names in by.items() for n in names}
    entries, report = teacher.audit(raw, scores, hierarchies, lambda p, n: len(n.split()), limit=0.5)
    removed = report["removed"]["name"]
    assert removed["protected"] >= 1 and removed["not a member"] >= 1 and removed["written twice"] >= 1 and removed["same as the category"] == 1 and removed["too long"] == 1
    assert report["removed"]["category"]["same members as another"] == 1 and "a copy" not in [e.prompt for e in entries]
    known = teacher.trained(entries)
    assert not known & {teacher.key(n) for e in entries for n in e.withheld} and any(e.withheld for e in entries)
    assert {e.split for e in entries} == {"train", "dev", "near", "far"}
    assert not known & {teacher.key(n) for e in entries if e.split in ("near", "far") for n in e.names}
    assert teacher.load(json.loads(json.dumps(teacher.dump(entries)))) == entries
    # A category that an earlier experiment tested cannot be a near test category again.
    near = next(e.prompt for e in entries if e.split == "near")
    again, _ = teacher.audit(raw, scores, hierarchies, lambda p, n: 1, read_before=[near], limit=0.5)
    assert next(e.split for e in again if e.prompt == near) == "train"


def test_requests_vary_the_context_and_never_name_a_kind():
    assert teacher.request("A small dog with long hair", "a dog", ["poodle"]) == "a small dog with long hair"
    assert teacher.request("a small poodle with hair", "a dog", ["poodle"]) is None and teacher.request("a dog", "a dog", []) is None
    # A word of the category itself is no kind.
    assert teacher.request("a small wild cat", "a cat", ["cat"]) is not None
    raw = raw_lists()
    domain, prompt, names = next((d, p, n) for d, by in raw.items() for p, n in by.items() if teacher.share(teacher.key(p)) > 0.09)
    choices = {prompt: {"a big round thing": [names[0], names[0].upper(), "newkind", "Monstera", "wrongkind"], f"a big {names[1]}": [names[2]]}}
    scores = {(p, n): 1.0 for by in raw.values() for p, found in by.items() for n in found} | {(prompt, "newkind"): 1.0, (prompt, names[0].upper()): 1.0}
    hierarchies = [json.loads(p.read_text("utf-8")) for p in sorted((inventory.ROOT / "concepts").glob("*.json"))]
    entries, report = teacher.audit(raw, scores, hierarchies, lambda p, n: 1, limit=0.5, choices=choices)
    entry = next(e for e in entries if e.prompt == prompt)
    assert entry.requests == [("a big round thing", [names[0], "newkind"])] and entry.drawn == ["newkind"]
    assert report["removed"]["request"] == {"names a kind or is no short phrase": 1} and report["removed"]["name of a request"] == {"protected": 1, "not a member": 1}


def test_overlap_with_a_test_category_removes_the_training_category():
    raw = raw_lists()
    far = next(d for d in raw if teacher.domains()[d] == "far")
    own = next(iter(raw[far].values()))
    victim = next(d for d in raw if teacher.domains()[d] == "train" and teacher.share(teacher.key(next(iter(raw[d])))) > 0.09)
    prompt = next(iter(raw[victim]))
    raw[victim][prompt] = own[:4] + raw[victim][prompt][:8]
    scores = {(p, n): 1.0 for by in raw.values() for p, names in by.items() for n in names}
    entries, report = teacher.audit(raw, scores, [], lambda p, n: 1)
    assert prompt not in [e.prompt for e in entries] and report["removed"]["category"]["shares members with a test category"] == 1


def test_written_lists_and_exposures():
    assert teacher.lines("1. King Cobra (large)\n- **python**\n* boa: a snake\npyth") == ["King Cobra", "python", "boa"]
    assert teacher.lines("one\ntwo<|im_end|>") == ["one", "two"]
    assert teacher.phrase("A musical instrument") == "a musical instrument" and teacher.phrase("dogs") is None and teacher.phrase("a kind of thing that is very long") is None
    entries = [teacher.Entry("x", f"a {i}", [f"n{i}-{j}" for j in range(10)], "train") for i in range(100)]
    assert teacher.exposures(entries, 2000, 8, 8) == {"categories": 100, "different_names": 1000, "steps": 2000, "draws_per_category": 160.0, "draws_per_name": 128.0}
    sets = teacher.nested(entries, (10, 50, 500))
    assert list(sets) == [10, 50] and sets[50][:10] == sets[10]


# Command


def test_the_plan_follows_the_contract():
    settings, plan = learned_feedback.load_plan()
    assert settings.rows == loop.ROWS and settings.sizes == (512,) and set(teacher.domains().values()) == {"train", "far"}
    # Images are a later stage. Its seeds are reserved here and no command of this module draws one.
    assert min(plan["evaluation"]["image_seeds"]) >= 2108


def tiny_entries():
    make = lambda p, split, n=6: teacher.Entry("x", f"a {p}", [f"{p}{i}" if i % 2 else f"{p}{i} big" for i in range(n)], split, withheld=[f"{p}1", f"{p}3"] if split == "train" else [],
                                                       drawn=[f"{p}9"], requests=[(f"a small {p}", [f"{p}9", f"{p}1"]), (f"a {p} in water", [f"{p}0 big"])])  # noqa: E731
    # The dev category shares kinds with training categories, because only such kinds can judge the steps of the selector.
    dev = teacher.Entry("x", "a j", ["a0 big", "b2 big", "c4 big", "j1", "j2", "j3"], "dev", requests=[("a small j", ["a0 big", "j9"]), ("a j in water", ["j1"])])
    return [make(p, "train") for p in "abcde"] + [dev] + [make(p, "near") for p in "fg"] + [make(p, "far") for p in "hi"]


@pytest.fixture
def command(monkeypatch, tmp_path):
    # The tiny tokenizer numbers new words in the order of their use, so all commands share one.
    words = Words()
    monkeypatch.setattr(learned_feedback.krea2.TextEncoder, "load", lambda *a, **k: words)
    monkeypatch.setattr(learned_feedback.train, "load_fusion", lambda *a, **k: fusion_model())
    monkeypatch.setattr(learned_feedback, "load_plan", lambda path: (SMALL, {}))
    (tmp_path / "entries.json").write_text(json.dumps(teacher.dump(tiny_entries())))
    (tmp_path / "audit.json").write_text(json.dumps({"member check": {"limit": 0.0}, "ready": {"far categories": True}}))
    (tmp_path / "accepted.json").write_text(json.dumps({"passed": True}))
    file = str(tmp_path / "x")
    return lambda name, *more: learned_feedback.main([name, "--text-encoder", file, "--weights", file, "--tokenizer", file, "--device", "cpu", "--out", str(tmp_path), "--code-limit", "0", "--reserve", "0", *more])


def test_a_stopped_run_continues_to_the_same_result(command, tmp_path, monkeypatch):
    assert command("run") == 0
    whole = torch.load(tmp_path / "constructor.pt", weights_only=True)
    result = json.loads((tmp_path / "result.json").read_text())
    assert set(result["selection"]) == {"3 categories", "3 categories, equal exposure", "5 categories", "lists only", "no prompt"} and result["main"] == "5 categories"
    assert set(result["selection"]["5 categories"]["near"]) == set(learned_feedback.ARMS) and set(result["encoder words"]) == {"near", "far"}
    assert {r["arm"] for r in result["construction"]["near names"]} == {"trained", "sibling", "random code", "untrained"}
    assert result["temperature"]["chosen"] in SMALL.temperatures and result["main"] in result["selection"]
    assert all(r["valid"] <= r["near"] for split in result["selection"][result["main"]].values() for arm in split.values() for r in arm.values())
    training = result["selection training"][result["main"]]
    assert training["taken"] == min(training["loss on dev"], key=lambda x: x[1])[0]
    assert command("judge") == 0
    judged = json.loads((tmp_path / "judged.json").read_text())
    assert set(judged["B and C selection in codes"]["5 categories"]) == {"train", "near", "far"} and set(result["selection in codes"]["5 categories"]["near"]) == {"trained", "other prompt", "one seed"}
    assert command("report") == 0
    report = json.loads((tmp_path / "report.json").read_text())
    main = report["selection"]["states | 5 categories | near | wording 0"]["trained"]
    assert main["answers"] == 2 * SMALL.seeds and main["domains"] == {"x": [main["categories_passing"], 2]} and set(report["construction"]["near names"]["by_exposure"]) <= {"related", "absent"}
    assert training["updates in total"] >= training["steps"] and training["different kinds"] >= training["effective kinds"] - 0.1
    # The supporting measurements read the saved files alone and repeat the choices of the run.
    assert diagnosis.main(["draws", "--out", str(tmp_path)]) == 0 and diagnosis.main(["read", "--out", str(tmp_path)]) == 0
    stored = [r for r in json.loads((tmp_path / "answers.json").read_text()) if r["space"] == "codes" and r["split"] == "near" and r["arm"] == "trained"]
    again = {(r["model"], r["category"], r["seed"]): r for r in json.loads((tmp_path / "all-draws.json").read_text())}
    assert all((again[r["model"], r["category"], r["seed"]]["kind"], again[r["model"], r["category"], r["seed"]]["listed"]) == (r["kind"], r["listed"]) for r in stored)
    found = json.loads((tmp_path / "diagnosis.json").read_text())
    strict = found["strict and wide"]["states | 5 categories | near | trained | wording 0"]
    assert strict["passing with listed kinds alone"] <= strict["passing with the member check"] == main["categories_passing"] and strict["accepted kinds that no list holds"] == 0
    assert all("arm" not in r and "model" not in r for r in json.loads((tmp_path / "disputed.json").read_text()))
    assert diagnosis.main(["read", "--out", str(tmp_path), "--margin", "1.0"]) == 0
    loose = json.loads((tmp_path / "diagnosis-margin-1.0.json").read_text())["strict and wide"]["states | 5 categories | near | trained | wording 0"]
    assert loose["right answers with the member check"] == main["nearest_kind_belongs"] and loose["right answers with listed kinds alone"] >= strict["right answers with listed kinds alone"]
    bound = diagnosis.ceiling(tmp_path, sizes=(8,))
    assert set(bound) == {"all", "8"} and all(0 <= x["nearest is right"] <= 1 and x["ratio"][0] <= x["ratio"][2] for v in bound.values() for x in v.values() if isinstance(x, dict))
    assert len(training["course"]) == len(training["loss on dev"]) and set(torch.load(tmp_path / "selectors-of-every-training.pt", weights_only=True)) == set(result["selection training"])
    assert judged["next"] and set(judged["B and C selection"]["5 categories"]) == {"train", "near", "far"}
    (tmp_path / "constructor.pt").unlink()
    calls = iter([1.0] + [-1.0] * 100)
    left = learned_feedback.Clock.left
    monkeypatch.setattr(learned_feedback.Clock, "left", lambda self, reserve=None: next(calls) if reserve is not None else left(self))
    monkeypatch.setattr(learned_feedback, "CHECK_EVERY", 3)
    command("run")
    assert torch.load(tmp_path / "constructor.pt", weights_only=True)["step"] == 3
    monkeypatch.setattr(learned_feedback.Clock, "left", left)
    command("run")
    again = torch.load(tmp_path / "constructor.pt", weights_only=True)
    assert again["step"] == 6 and all(torch.allclose(again["module"][k], v, atol=1e-6) for k, v in whole["module"].items())


def test_lists_and_audit_run_on_text_of_the_encoder(command, tmp_path, monkeypatch):
    calls = iter(["A dog\nA cat\nA bird", "\n".join(f"{chr(97 + i)}kind" for i in range(12)), "a small akind\nA small dog with hair\na fast one", "zkind"])
    answer = lambda rows, steps, **k: [next(calls) + "<|im_end|>"] * (len(rows) * k.get("copies", 1))  # noqa: E731
    monkeypatch.setattr(learned_feedback.Writer, "__call__", lambda self, rows, steps, **k: answer(rows, steps, **k))
    command("lists", "--categories", "30")
    raw = json.loads((tmp_path / "raw.json").read_text())
    assert sum(map(len, raw.values())) == 3 and len(json.loads((tmp_path / "belongs.json").read_text())) == 39 and len(json.loads((tmp_path / "controls.json").read_text())) == len({(p.category, p.name) for p in (*supervision.pairs(), *supervision.groups())})
    choices = json.loads((tmp_path / "choices.json").read_text())
    # A request that names a kind is not used. Every other request keeps its own answers.
    assert set(choices) == {"a dog", "a cat", "a bird"} and choices["a dog"] == {"a small dog with hair": ["zkind"], "a fast one": ["zkind"]}
    with pytest.raises(FileExistsError):
        command("lists")
    monkeypatch.setattr("transformers.AutoTokenizer.from_pretrained", lambda *a, **k: Words().tokenizer)
    assert command("audit") == 0
    # Three categories are too few, and the run refuses them before it loads a model.
    assert not any(json.loads((tmp_path / "audit.json").read_text())["ready"][k] for k in ("training categories", "near categories", "far categories"))
    with pytest.raises(ValueError, match="the audit did not pass"):
        command("run")


def test_prepared_text_is_only_scored_and_no_name_leaves(command, tmp_path, monkeypatch):
    def write(self, rows, steps, **k):
        raise AssertionError("the encoder must not write text")

    names = [f"{chr(97 + i)}kind" for i in range(12)]
    for name, data in {"raw.json": {"dogs and cats": {"a dog": names}}, "categories.json": {"dogs and cats": ["a dog"]}, "choices.json": {"a dog": {"a dog with hair": names[:3]}}, "inventories.json": []}.items():
        (tmp_path / name).write_text(json.dumps(data))
    empty = learned_feedback.Writer.__call__
    monkeypatch.setattr(learned_feedback.Writer, "__call__", lambda self, rows, steps, **k: write(self, rows, steps, **k) if len(rows) else empty(self, rows, steps, **k))
    command("lists")
    assert len(json.loads((tmp_path / "fits.json").read_text())) == 3
    scores = [[p, n, -9.0] for p, n, _ in json.loads((tmp_path / "belongs.json").read_text())]
    (tmp_path / "belongs.json").write_text(json.dumps(scores))
    monkeypatch.setattr("transformers.AutoTokenizer.from_pretrained", lambda *a, **k: Words().tokenizer)
    command("audit")
    report = json.loads((tmp_path / "audit.json").read_text())
    assert [len(e["names"]) for e in json.loads((tmp_path / "entries.json").read_text())] == [12] and report["the encoder removed names"] is False
    assert set(report["member check"]["harder groups"]["test"]) == set(supervision.KINDS_OF_GROUPS)


def test_batched_text_equals_single_text(encoder):
    writer = learned_feedback.Writer(encoder)
    rows = [writer.embed(t) for t in ("a snake", "a photo of a fish in water", "a dog")]
    assert writer(rows, 5) == [writer([r], 5)[0] for r in rows]
    member = learned_feedback.Member(encoder)
    pairs = [("a snake", "king cobra"), ("a fish", "guppy"), ("a snake", "python")]
    together = member(pairs)
    assert all(together[p] == pytest.approx(member([p])[p], abs=1e-4) for p in pairs)
    head = learned_feedback.CHECK_HEAD + " a snake\nName: king cobra" + teacher.TURN
    out = encoder.model(input_ids=torch.tensor([list(encoder.tokenizer(head).input_ids)])).last_hidden_state[0, -1].float() @ writer.table.float().T
    expected = out[member.yes].logsumexp(-1) - out[member.no].logsumexp(-1)
    assert together["a snake", "king cobra"] == pytest.approx(float(expected), abs=1e-4)
    assert writer(rows, 3, copies=2) == [t for t in writer(rows, 3) for _ in range(2)]
    drawn = writer(rows[:1], 1, heat=1.0, copies=400)
    assert 10 < len(set(drawn)) <= 128


class Sizes(TorchDispatchMode):
    """Sizes of all memory blocks that hold values for many tokens."""

    def __init__(self, least):
        super().__init__()
        self.least, self.known, self.found = least, set(), set()

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        for x in out if isinstance(out, (tuple, list)) else [out]:
            if isinstance(x, torch.Tensor) and x.untyped_storage().nbytes() >= self.least:
                self.found.add(x.untyped_storage().nbytes())
        return out


def test_long_text_is_right_and_needs_few_sizes_of_memory(encoder):
    writer, steps = learned_feedback.Writer(encoder), 3 * learned_feedback.BLOCK
    rows = [writer.embed(t) for t in ("a snake", "a photo of a fish in water", "a dog")]
    # The end token is one that the model does not choose, so every row runs to the last step.
    encoded = [list(encoder.tokenizer(t).input_ids) for t in ("a snake", "a photo of a fish in water", "a dog")]
    expected = []
    for ids in encoded:
        ids, start = list(ids), len(ids)
        for _ in range(steps):
            ids.append(int((encoder.model(input_ids=torch.tensor([ids])).last_hidden_state[0, -1].float() @ writer.table.float().T).argmax()))
        expected.append(ids[start:])
    end = next(w for w, i in list(encoder.tokenizer.words.items()) if not any(i in x for x in expected))
    assert writer(rows, steps, end=end) == [encoder.tokenizer.decode(x) for x in expected]

    def sizes(n):
        # The token mask holds one integer for each token. It grows, but it is small.
        with Sizes(least=len(rows) * (steps + 10) * 8) as mode:
            writer(rows, n, end=end)
        return mode.found

    assert len(sizes(steps)) <= 12


def test_compiled_layers_give_the_same_states_and_gradients(encoder):
    second = loop.SecondPass(encoder, longest=8)
    rows = torch.randn(3, 4, 16, generator=torch.Generator().manual_seed(0), requires_grad=True)
    read = second.read(PROMPTS)
    plain = second(read, rows)[0]
    first = torch.autograd.grad(plain.square().sum(), rows)[0]
    # The tracing is the same as on the GPU. Only the code generation differs.
    second.layers = [torch.compile(layer, backend="aot_eager", fullgraph=True) for layer in second.plain[:3]] + list(second.plain[3:])
    traced = second(read, rows)[0]
    assert torch.allclose(traced, plain, atol=1e-5) and torch.allclose(torch.autograd.grad(traced.square().sum(), rows)[0], first, atol=1e-4)


def test_steps_are_judged_by_kinds_that_training_knows():
    entries = tiny_entries()
    pairs = [(i, n) for i, e in enumerate(entries) for n in e.names]
    where = {x: k for k, x in enumerate(pairs)}
    used = torch.tensor([entries[i].split == "train" and n not in entries[i].withheld for i, n in pairs])
    empty = torch.zeros(0)
    dev = next(i for i, e in enumerate(entries) if e.split == "dev")
    asked = [[where[dev, "a0 big"], where[dev, "j1"]], [where[dev, "j1"]]]
    s = learned_feedback.States(entries, torch.tensor([i for i, _ in pairs]), [n for _, n in pairs], [teacher.key(n) for _, n in pairs], used, empty, empty, empty, empty, empty,
                                torch.zeros(len(entries), 3, 2, 4), torch.ones(2, 2, 4), asked, torch.tensor([dev, dev]), empty, empty)  # fmt: skip
    states, rows = learned_feedback.contexts_of(s, [dev], True)
    # Three wordings with the known kinds of the list, and the only request that has a known kind.
    assert len(states) == len(rows) == 4 and [pairs[i][1] for i in rows[0].tolist()] == ["a0 big", "b2 big", "c4 big"]
    assert states[-1].eq(1).all() and rows[-1].tolist() == [where[dev, "a0 big"]]


def test_best_weights_come_back():
    model = torch.nn.Linear(1, 1, bias=False)
    best = selection.Best(model, lambda m: (m.weight - 2).square().sum())
    for step, value in enumerate((0.0, 1.5, 4.0), 1):
        model.weight.data.fill_(value)
        best.look(step)
    best.restore()
    assert best.step == 2 and model.weight.item() == 1.5 and model.training


# Leakage, supervision and time


def named(prompt, split_wanted, taken=set()):
    """A category phrase whose hash gives this split."""
    for i in range(500):
        p = f"{prompt} {chr(97 + i // 26)}{chr(97 + i % 26)}x"
        if p not in taken and teacher.split_of(teacher.Entry("", p, []), "train") == split_wanted:
            return p


def test_names_that_only_requests_bring_count_for_the_overlap():
    where = [d for d, s in teacher.domains().items() if s == "train"]
    near, train_one, other = named("a thing", "near"), named("a thing", "train"), named("a stuff", "train")
    test_names = [f"tk{chr(97 + j)}" for j in range(12)]
    raw = {where[0]: {near: test_names}, where[1]: {train_one: [f"ak{chr(97 + j)}" for j in range(12)], other: [f"bk{chr(97 + j)}" for j in range(12)]}}
    choices = {train_one: {"a red thing": test_names[:4], "a small thing": ["aka"]}, other: {"a red stuff": ["bkc"], f"a stuff like {test_names[0]}": ["bkd"], f"a round {near[2:]}": ["bke"]}}
    every = [(p, n) for by in raw.values() for p, names in by.items() for n in (*names, *test_names)]
    scores = {x: 1.0 for x in every}
    entries, report = teacher.audit(raw, scores, [], lambda p, n: 1, choices=choices)
    assert train_one not in [e.prompt for e in entries] and report["removed"]["category"] == {"shares members with a test category, only through drawn names": 1}
    kept = next(e for e in entries if e.prompt == other)
    assert [t for t, _ in kept.requests] == ["a red stuff"]
    assert report["removed"]["request"] == {"holds a withheld name or a name of a test category": 1, "holds the phrase of a test category": 1}
    assert report["splits"]["near"]["listed names by exposure"] == {"absent": 12}
    # An answer can belong to the category and still not fit the request.
    fits = {("a red stuff", "bkc"): -1.0}
    strict, removed = teacher.audit(raw, scores, [], lambda p, n: 1, choices=choices, fits=fits)
    assert next(e for e in strict if e.prompt == other).requests == [] and removed["removed"]["name of a request"]["does not fit the request"] >= 1


def test_exposure_sees_other_spellings_and_wider_names():
    seen = supervision.Exposure({"king cobra", "sea lion", "lemon"}, ["small red tin toy"])
    assert [seen.level(k) for k in ("king cobra", "sealion", "cobra", "tin toy", "spitting cobra", "melon")] == ["seen", "related", "related", "related", "absent", "absent"]


def test_exposure_sees_second_names_and_whole_words_at_the_start():
    seen = supervision.Exposure({"puma", "mango"}, second={"cougar": ["puma"]})
    assert [seen.level(k) for k in ("cougar", "mango tree", "mangosteen", "lynx")] == ["related", "related", "absent", "absent"]


def test_harder_groups_never_set_the_limit():
    rows = supervision.groups()
    assert {p.kind for p in rows} == set(supervision.KINDS_OF_GROUPS) and not {p.category for p in rows if p.half == "set"} & {p.category for p in rows if p.half == "test"}
    found = supervision.group_check({(p.category, p.name): float(p.kind == "invented") for p in rows}, 0.5)
    assert found["test"]["invented"]["accepted"] == found["test"]["invented"]["pairs"] and found["set"]["close"]["accepted"] == 0


def test_the_member_limit_is_judged_on_other_categories():
    known = supervision.pairs()
    first, second = ({(p.category, p.name) for p in known if p.half == h} for h in ("set", "test"))
    assert not {c for c, _ in first} & {c for c, _ in second} and not {n for _, n in first} & {n for _, n in second}
    good = supervision.member_check({(p.category, p.name): 1.0 if p.kind == "right" else -1.0 for p in known}, known)
    assert good["passed"] and good["test"]["keeps_right"] == 1 and good["test"]["accepts_wrong"] == 0
    # A check that only sees the domain accepts related pairs. It passes on unrelated ones and fails in total.
    weak = supervision.member_check({(p.category, p.name): -1.0 if p.kind == "unrelated" else 1.0 for p in known}, known)
    assert not weak["passed"] and weak["test"]["accepts_wrong"] == 0.5
    # The limit fits one half only: the other half shows it.
    split = supervision.member_check({(p.category, p.name): (1.0 if p.kind == "right" else 0.0) + (5.0 if p.half == "test" else 0.0) for p in known}, known)
    assert split["set"]["accepts_wrong"] == 0 and split["test"]["accepts_wrong"] == 1 and not split["passed"]


def test_the_sample_is_accepted_by_fixed_limits():
    entries = [teacher.Entry("x", f"a thing{i}", ["a", "b"], "train", requests=[("a red thing", ["a", "b"])]) for i in range(200)]
    rows = supervision.sample(entries, teacher.share)
    assert len(rows) == supervision.SAMPLE and rows == supervision.sample(entries[::-1], teacher.share) and len({r["category"] for r in rows}) == len(rows)
    fine = {"names": 100, "wrong": 5}
    good = [{"id": r["id"], "member": True, "fits": True, "narrows": True, "leaks": False, "real": True, "visual": True, "redundant": 0} for r in rows]
    assert supervision.accept(rows, good, fine)["passed"] and not supervision.accept(rows, good, {"names": 10, "wrong": 3})["passed"]
    # Correct members that do not fit the request are not accepted.
    assert not supervision.accept(rows, [{**r, "fits": r["id"] % 2 == 0} for r in good], fine)["passed"]
    with pytest.raises(ValueError):
        supervision.accept(rows, good[1:], fine)


def test_the_limit_counts_earlier_processes_and_keeps_complete_parts(command, tmp_path):
    (tmp_path / "time.json").write_text(json.dumps({"run": 1799.0, "lists": 3.0}))
    assert command("run") == 0
    timing = json.loads((tmp_path / "run.json").read_text())
    assert timing["stopped"] == "the time limit" and json.loads((tmp_path / "time.json").read_text())["run"] >= 1799 and not (tmp_path / "constructor.pt").exists()
    clock = learned_feedback.Clock(tmp_path / "time.json", "lists", 1, 0)
    assert 50 > clock.left() and clock.earlier == 3
    (tmp_path / "accepted.json").unlink()
    with pytest.raises(ValueError, match="sample that a reader accepted"):
        command("run")


def test_a_kind_of_many_categories_does_not_hide_its_neighbor():
    # 90 rows of one kind are nearer than the only row of the next kind.
    states = torch.cat([torch.tensor([[1.0, 0.0, 0.0]]).expand(90, -1), torch.tensor([[0.9, 0.4, 0.0], [0.0, 0.0, 1.0]])])[:, None]
    count = len(states)
    s = learned_feedback.States([], torch.zeros(count, dtype=torch.long), ["a"] * 90 + ["b", "c"], ["a"] * 90 + ["b", "c"], torch.ones(count, dtype=torch.bool), states, torch.ones(count, dtype=torch.long), *[torch.zeros(0)] * 5, [], *[torch.zeros(0)] * 3)
    bank = learned_feedback.Bank(s, loop.Codes(torch.zeros(6), torch.eye(6)), torch.device("cpu"))
    found = bank.read(torch.tensor([[[1.0, 0.05, 0.0]]]))
    assert found["other"].isfinite().all() and s.keys[int(found["kind"])] == "a" and bank.read_codes(bank.table[:1])["other"].isfinite().all()


def test_density_separates_crowded_and_free_kinds():
    g = torch.Generator().manual_seed(0)
    centres = selection.unit(torch.randn(40, 24, generator=g))
    number, category = torch.arange(400), torch.arange(40).repeat_interleave(10)
    out = []
    for spread in (0.2, 1.0):
        table = selection.unit(centres[category] + spread * selection.unit(torch.randn(400, 24, generator=g)))
        again = selection.unit(table + 0.1 * selection.unit(torch.randn(400, 24, generator=g)))
        out.append(density.report(table, number, category, again, number, torch.ones(400, dtype=torch.long)))
    assert out[0]["crowding"] < out[1]["crowding"] and out[0]["another_kind_is_nearer"] >= out[1]["another_kind_is_nearer"]
    assert out[1]["by_tokens"]["1"]["same_name"] > 0.95 and out[1]["by_crowding"][0]["nearest_other"] < out[1]["by_crowding"][-1]["nearest_other"]
    assert density.dimensions(torch.randn(4000, 8, generator=g)) > 7.5


def test_a_description_of_dev_kinds_does_not_change_the_training(command, tmp_path):
    assert command("run") == 0
    s, codes = learned_feedback.load_states(tmp_path / "states.pt"), torch.load(tmp_path / "bank.pt", weights_only=True)["codes"].float()
    relative = loop.Relative(**torch.load(tmp_path / "relative.pt", weights_only=True))
    dev, known = s.of("dev") or s.of("near"), {k for k, u in zip(s.keys, s.used.tolist()) if u}
    groups = learned_feedback.watch(s, dev)
    assert all(s.keys[i] not in known for name in groups if name != "trained kinds" for r in groups[name].rows for i in r.tolist())
    a, first = learned_feedback.select(SMALL, s, codes, relative, s.of("train"), dev, 30, 0)
    b, second = learned_feedback.select(SMALL, s, codes, relative, s.of("train"), dev, 30, 0, watched=groups, keep=(kept := {}))
    assert all(torch.equal(x, y) for x, y in zip(a.state_dict().values(), b.state_dict().values())) and first.get("loss on dev") == second.get("loss on dev")
    assert kept and set(groups) <= set(second["course"][-1])


def test_the_arm_without_a_prompt_ignores_the_prompt_in_the_evaluation(command, tmp_path):
    assert command("run") == 0
    kinds = {}
    for r in json.loads((tmp_path / "answers.json").read_text()):
        if r["space"] == "codes" and r["model"] == "no prompt" and r["arm"] == "trained":
            kinds.setdefault(r["seed"], set()).add(r["kind"])
    assert kinds and all(len(x) == 1 for x in kinds.values())


# Other widths of the constructor input


def test_other_inputs_get_the_same_batches_and_the_same_start(command, tmp_path, monkeypatch):
    assert command("run") == 0
    rows, batch = [], learned_feedback.batch_of
    monkeypatch.setattr(learned_feedback, "batch_of", lambda *a: rows.append(batch(*a)) or rows[-1])
    out, file = tmp_path / "widths", str(tmp_path / "x")
    shared = ["--base", str(tmp_path), "--out", str(out)]
    monkeypatch.setattr(widths, "limits", lambda s, bank: {"limits": {k: {"limit": 0.3} for k in ("ratio", "distance", "code ratio")}})
    assert widths.main(["limits", *shared]) == 0 and widths.main(["losses", *shared]) == 0
    assert widths.main(["run", *shared, "--text-encoder", file, "--weights", file, "--tokenizer", file, "--device", "cpu", "--reserve", "0"]) == 0
    timing = json.loads((out / "run.json").read_text())
    assert timing["stopped"] is None and [timing["arms"][w]["steps"] for w in widths.WIDTHS] == [SMALL.steps] * 2 and timing["bank difference"] < 1e-3
    # The first training again, for its batches.
    (tmp_path / "constructor.pt").unlink()
    assert command("run") == 0
    assert len(rows) == 3 * SMALL.steps and all(torch.equal(a, b) and torch.equal(a, c) for a, b, c in zip(rows[: SMALL.steps], rows[SMALL.steps : 2 * SMALL.steps], rows[2 * SMALL.steps :]))
    answers = json.loads((out / "answers.json").read_text())
    assert {(r["width"], r["input"]) for r in answers} == {(w, c) for w in ("128", "512", "all") for c in ("own", "sibling", "random")} | {("128", "written code"), ("words", "own")}
    # The stored constructor gives the stored answers of the first evaluation.
    old = {(r["category"], r["name"]): r for r in json.loads((tmp_path / "result.json").read_text())["construction"]["near names"] if r["arm"] == "trained"}
    again = {(r["category"], r["name"]): r for r in answers if r["part"] == "near names" and r["width"] == "128" and r["input"] == "own"}
    assert old and all(again[k]["nearest"] == v["nearest"] and abs(again[k]["ratio"] - v["ratio"]) < 1e-3 for k, v in old.items())
    assert widths.main(["read", *shared]) == 0
    found = json.loads((out / "summary.json").read_text())
    assert set(found["against 128"]) == {f"{p} | {w}" for p in {r["part"] for r in answers} for w in widths.WIDTHS}
    assert found["all"]["near names | 128 | own"]["names"] == len(again)
    assert widths.main(["closed", *shared]) == 0
    assert set(json.loads((out / "closed-summary.json").read_text())) == {"all", "by tokens"} and widths.main(["read", *shared]) == 0


def test_a_wide_constructor_starts_with_the_other_weights_of_the_narrow_one(encoder):
    s = learned_feedback.read_states(encoder, tiny_entries(), lambda _: None)
    second = loop.SecondPass(encoder, s.mean, s.std)
    codes = loop.Codes.fit(loop.Codes.pool(s.states.float(), s.counts)[s.used], s.category[s.used])
    narrow, wide = (learned_feedback.start_constructor(SMALL, second, codes, s, size).state_dict() for size in (None, 77))
    assert wide["body.0.weight"].shape[1] == 77 and all(torch.equal(v, wide[k]) for k, v in narrow.items() if not k.startswith("body.0."))


def test_the_bank_takes_the_directions_of_the_first_training(encoder, tmp_path):
    s = learned_feedback.read_states(encoder, tiny_entries(), lambda _: None)
    pooled = loop.Codes.pool(s.states.float(), s.counts)
    codes = loop.Codes.fit(pooled[s.used], s.category[s.used])
    flip = torch.where(torch.arange(codes.basis.shape[1]) % 3 == 0, -1.0, 1.0)
    old = loop.Codes(codes.mean, codes.basis * flip)(pooled)
    torch.save({"codes": old.half(), "keys": s.keys}, tmp_path / "bank.pt")
    assert torch.allclose(widths.bank_of(s, torch.device("cpu"), tmp_path / "bank.pt").table, old, atol=2e-3)
    torch.save({"codes": old.roll(1, 1).half(), "keys": s.keys}, tmp_path / "bank.pt")
    with pytest.raises(ValueError, match="differ from those of the first training"):
        widths.bank_of(s, torch.device("cpu"), tmp_path / "bank.pt")
