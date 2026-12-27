"""Does a wider input let the constructor write names that training never saw?

``limits``  sets the diagnostic limits of a rebuilt state on dev names and their mixtures, and stores the inputs. CPU, first.
``losses``  measures what each step from an exact code to a selected code loses. CPU, stored data only.
``run``     trains the constructor with 512 values and with the complete pooled states, and judges all three widths. GPU.
``closed``  measures the closed-form rule on the same names as the trainings. CPU.
``read``    summarizes the stored answers by width, token count and category. CPU.

Folder ``--base`` holds the first training and stays unchanged. Rules: ``docs/experiments/krea2-constructor-widths.md``.
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
import time
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

import torch

from semantic_expansion import contract, generate
from semantic_expansion.slots import alignment, controls, diagnosis, learned_feedback, loop, selection, teacher, train

WIDTHS = ("512", "all")  # the two trainings, in this order
LEVELS = (1, 2, 3, 6, 12, 24)
MIXED = 0.65  # share of the first name in the negative control
PASSED = 0.05  # largest share of mixtures that a limit may accept
KEPT = 0.95  # least share of real names after another wording that it must accept
FIRST = 6  # names of a category that the first evaluation read


def inputs_of(s: learned_feedback.States) -> dict[str, torch.Tensor]:
    """The three inputs, one unit vector for each name. All maps are fitted on trained names only."""
    pooled = loop.Codes.pool(s.states.float(), s.counts)
    fit = lambda *sizes: loop.Codes.fit(pooled[s.used], s.category[s.used], *sizes)(pooled)  # noqa: E731
    return {"128": fit(), "512": fit(192, 320), "all": selection.unit(pooled - pooled[s.used].mean(0))}


def judged(s: learned_feedback.States) -> dict[str, list[tuple[int, bool]]]:
    """Every name of the judged categories. The mark tells the names that the first evaluation also read."""
    known, members = {k for k, u in zip(s.keys, s.used.tolist()) if u}, defaultdict(list)
    for i, c in enumerate(s.category.tolist()):
        members[c].append(i)
    out = {}
    for part, split, ok in (("dev names", "dev", lambda i: s.keys[i] not in known), ("near names", "near", lambda i: s.keys[i] not in known), ("far names", "far", lambda i: s.keys[i] not in known),
                            ("withheld names", "train", lambda i: not s.used[i]), ("seen names", "train", lambda i: bool(s.used[i]))):  # fmt: skip
        rows = [[i for i in members[c] if ok(i)] for c in learned_feedback.pick(s, split, 48)]
        out[part] = [(i, n < FIRST) for own in rows for n, i in enumerate(own)]
    return out


def sibling(s: learned_feedback.States, rows: Sequence[int]) -> list[int]:
    """Another name of the same category for every name."""
    members = defaultdict(list)
    for i, c in enumerate(s.category.tolist()):
        members[c].append(i)
    out = []
    for i in rows:
        own = members[int(s.category[i])]
        at = own.index(i)
        out.append(next(j for j in own[at + 1 :] + own[:at] if s.keys[j] != s.keys[i]))
    return out


def bank_of(s: learned_feedback.States, device, stored: Path) -> learned_feedback.Bank:
    """The bank of the first training. ``stored`` is its file.

    A direction and its opposite fit equally well, and another device can return the other one. The stored selectors and
    the stored constructor know only the directions of their own training, so the signs are taken from its codes.
    """
    pooled, saved = loop.Codes.pool(s.states.float(), s.counts), torch.load(stored, weights_only=True, map_location="cpu")
    fitted = loop.Codes.fit(pooled[s.used].to(device), s.category[s.used].to(device))
    codes = loop.Codes(fitted.mean.cpu(), fitted.basis.cpu())
    codes.basis = codes.basis * (codes(pooled) * saved["codes"].float()).sum(0).sign()
    bank = learned_feedback.Bank(s, codes, device)
    off = float((bank.table.cpu() - saved["codes"].float()).abs().max())
    if saved["keys"] != s.keys or off > 0.01:
        raise ValueError(f"the codes differ from those of the first training by up to {off:.3f}")
    return bank


# Limits, on dev names only


def limits(s: learned_feedback.States, bank: learned_feedback.Bank) -> dict:
    """A limit accepts at most 5% of the mixtures of two dev names, and it is usable if it keeps 95% of the real dev names.

    A real name after another wording is the positive control. The mixture holds 65% of the intended name, so its nearest
    kind is mostly right and only its position is wrong. No test name and no rebuilt state has a part in the limit.
    """
    dev = set(s.of("dev"))
    again = [k for k, i in enumerate(s.again_rows.tolist()) if int(s.category[i]) in dev]
    rows = s.again_rows[again]
    alike = defaultdict(list)
    for i in rows.tolist():
        alike[int(s.category[i]), int(s.counts[i])].append(i)
    pairs = [(a, b) for group in alike.values() for a, b in zip(group, group[1:] + group[:1]) if s.keys[a] != s.keys[b]]
    first, second = torch.tensor(pairs).T
    mixed = lambda share: share * s.states[first].float() + (1 - share) * s.states[second].float()  # noqa: E731

    def measure(states: torch.Tensor, own: torch.Tensor) -> dict[str, torch.Tensor]:
        found = bank.read(states, s.counts[own])
        cost = alignment.token_cost(states, s.states[own].float())
        real = torch.arange(cost.shape[1]) < s.counts[own][:, None]
        away = (cost.diagonal(dim1=1, dim2=2) * real).sum(1) / s.counts[own]
        code = bank.read_codes(bank.codes(loop.Codes.pool(states, s.counts[own])))
        same = lambda f: bank.number[f["kind"]] == bank.number[own]  # noqa: E731
        return {"ratio": (found["distance"] / found["other"]).cpu(), "distance": away, "code ratio": (code["distance"] / code["other"]).cpu(), "right": same(found).cpu(), "code right": same(code).cpu()}

    real, shares = measure(s.again[again].float(), rows), {str(x): measure(mixed(x), first) for x in (0.5, MIXED, 0.8)}
    out: dict = {"dev names": len(rows), "mixtures": len(pairs), "limits": {}}
    for name, right in (("ratio", "right"), ("distance", "right"), ("code ratio", "code right")):
        limit = float(shares[str(MIXED)][name].quantile(PASSED))
        kept = float(((real[name] <= limit) & real[right]).float().mean())
        out["limits"][name] = {"limit": round(limit, 4), "real names": round(kept, 4), "mixtures": {k: round(float((v[name] <= limit).float().mean()), 4) for k, v in shares.items()}, "usable": kept >= KEPT}
    return out


# What does each step lose?


def _closed(s: learned_feedback.States, x: torch.Tensor, ridge: float = 1e-3) -> Callable[[torch.Tensor, Sequence[int]], list[torch.Tensor]]:
    """The linear rule from a code to the states of its name, fitted on trained names with the same number of tokens."""
    fitted = {}
    for n in s.counts.unique().tolist():
        own = (s.used & (s.counts == n)).nonzero()[:, 0]
        if len(own) >= 8:
            target = s.states[own, :n].float().flatten(1)
            k = x[own] @ x[own].T + 1
            fitted[n] = own, torch.linalg.solve(k + ridge * k.diagonal().mean() * torch.eye(len(own)), target - target.mean(0)), target.mean(0)

    def predict(codes: torch.Tensor, rows: Sequence[int]) -> list[torch.Tensor | None]:
        out: list = [None] * len(rows)
        for n, (own, weight, mean) in fitted.items():
            if mine := [k for k, i in enumerate(rows) if s.counts[i] == n]:
                for k, made in zip(mine, ((codes[mine] @ x[own].T + 1) @ weight + mean).unflatten(1, (n, -1))):
                    out[k] = made
        return out

    return predict


def _spread(x: torch.Tensor) -> list[float]:
    return [round(v, 4) for v in x.float().quantile(torch.tensor([0.1, 0.5, 0.9])).tolist()]


def losses(base: Path, limit: Mapping[str, Mapping], out_dir: Path) -> dict:
    s = learned_feedback.load_states(base / "states.pt")
    bank, result = bank_of(s, torch.device("cpu"), base / "bank.pt"), json.loads((base / "result.json").read_text())
    weights = torch.load(base / "selectors.pt", weights_only=True, map_location="cpu")
    models = {k: diagnosis.rebuild(v) for k, v in weights.items()}
    main = models[result["main"]]
    relative = loop.Relative(**torch.load(base / "relative.pt", weights_only=True, map_location="cpu"))
    predict, groups = _closed(s, bank.table), {k: [i for i, _ in v] for k, v in judged(s).items()}
    out: dict = {"steps": {}, "levels": {}, "selected": {}, "loss by level": {}}

    def write(codes: torch.Tensor, levels: int) -> torch.Tensor:
        entries = main.codebook.write(codes - main.centre)
        return selection.unit(sum(main.codebook.table[k][entries[:, k]] for k in range(levels)) + main.centre)

    def codes_of(x: torch.Tensor, rows: Sequence[int]) -> dict:
        found, own = bank.read_codes(x), bank.number[rows]
        ratio, right = found["distance"] / found["other"], bank.number[found["kind"]] == own
        return {"nearest is right": round(float(right.float().mean()), 4), "distance to the exact code": _spread(selection.gap(x[:, None], bank.table[rows][:, None])[:, 0, 0]), "ratio": _spread(ratio),
                "right and inside the first limit": round(float((right & (ratio <= result["bank"]["code_margin"])).float().mean()), 4), "right and inside the dev limit": round(float((right & (ratio <= limit["code ratio"]["limit"])).float().mean()), 4)}  # fmt: skip

    def states_of(x: torch.Tensor, rows: Sequence[int]) -> dict:
        ratio, away, right = [], [], []
        for i, made in zip(rows, predict(x, rows)):
            if made is not None:
                found = bank.read(made[None])
                ratio.append(float(found["distance"] / found["other"]))
                right.append(bool(bank.number[found["kind"][0]] == bank.number[i]))
                away.append(float(alignment.token_cost(made, s.states[i, : len(made)].float()).diagonal().mean()))
        return {"nearest is right": round(statistics.mean(right), 4), "ratio": _spread(torch.tensor(ratio)), "distance": _spread(torch.tensor(away))}

    place = {i: k for k, i in enumerate(s.again_rows.tolist())}
    for name, rows in groups.items():
        rows = rows[:300]
        exact, short = bank.table[rows], write(bank.table[rows], main.levels)
        out["steps"][name] = {"names": len(rows), "exact code": codes_of(exact, rows), "code written with all levels": codes_of(short, rows), "states from the exact code, closed form": states_of(exact, rows), "states from the written code, closed form": states_of(short, rows)}
        if all(i in place for i in rows):
            at = [place[i] for i in rows]
            out["steps"][name]["code after another wording"] = codes_of(bank.codes(loop.Codes.pool(s.again[at].float(), s.counts[rows])), rows)
        out["levels"][name] = {str(k): {"nearest is right": (r := codes_of(write(exact, k), rows))["nearest is right"], "distance": r["distance to the exact code"][1], "ratio": r["ratio"][1], "bits": 6 * k} for k in LEVELS if k <= main.levels}

    # A selected code has no single right answer. It is compared with all real codes, as a written real code is.
    heat = result["temperature"]["chosen"]
    centre_of = lambda rows: selection.unit(bank.table[rows].mean(0))  # noqa: E731
    for split in ("train", "dev", "near", "far"):
        chosen = learned_feedback.pick(s, split, 48)
        codes = learned_feedback.draw(main, relative(s.place[chosen][:, 0]), train.FIRST_EVALUATION_SEED, 32, False, heat)
        rows = [(s.category == c).nonzero()[:, 0] for c in chosen]
        real = torch.cat([bank.table[r] for r in rows])
        away = lambda x, c: selection.gap(x, centre_of(c)[None])[:, 0]  # noqa: E731
        found = {"selected": bank.read_codes(codes.flatten(0, 1)), "written real codes": bank.read_codes(write(real, main.levels))}
        out["selected"][split] = {
            **{k: {"distance to the nearest kind": _spread(f["distance"]), "ratio": _spread(f["distance"] / f["other"])} for k, f in found.items()},
            "distance of real codes to the middle of their category": _spread(torch.cat([away(bank.table[r], r) for r in rows])),
            "distance of selected codes to the middle of the category": _spread(torch.cat([away(x, r) for x, r in zip(codes, rows)])),
            "distance of two real codes of a category": _spread(torch.cat([selection.gap(bank.table[r], bank.table[r])[~torch.eye(len(r), dtype=torch.bool)] for r in rows])),
            "distance of two selected codes of a category": _spread(torch.cat([selection.gap(x, x)[~torch.eye(len(x), dtype=torch.bool)] for x in codes])),
        }  # fmt: skip

    # Which part of the loss of the selector can a new context predict at all?
    dev, train_rows = s.of("dev"), s.of("train")[:200]
    sets = {"trained contexts": learned_feedback.contexts_of(s, train_rows, True)}
    sets |= {k: (w.states, w.rows) for k, w in learned_feedback.watch(s, dev).items()}
    for name, (contexts, rows) in sets.items():
        g = torch.Generator().manual_seed(4)
        targets = torch.stack([r[torch.randint(len(r), (8,), generator=g)] for r in rows])
        x = relative(contexts)
        out["loss by level"][name] = {k: by_level(m, x, bank.table[targets]) for k, m in models.items()}
    # States written in closed form, without rows and without the encoder, for every new name of the near and far
    # categories. The exact states are stored next to them.
    known = {k for k, u in zip(s.keys, s.used.tolist()) if u}
    some = [i for i, c in enumerate(s.category.tolist()) if s.entries[c].split in ("near", "far") and s.keys[i] not in known]
    # Back to the scale of the image model, float16.
    natural = lambda m: None if m is None else (m * s.std + s.mean).half().clone()  # noqa: E731
    predictions = {"exact": [natural(s.states[i, : s.counts[i]].float()) for i in some]}
    for width, x in torch.load(out_dir / "inputs.pt", weights_only=True).items():
        x = selection.unit(x.float())
        predictions[width] = [natural(m) for m in _closed(s, x)(x[some], some)]
    torch.save({"names": [s.keys[i] for i in some], "prompts": [s.entries[int(s.category[i])].prompt for i in some], "states": predictions}, out_dir / "closed-form-states.pt")
    return out


def closed(base: Path, ridges: Mapping[str, float], out_dir: Path) -> list[dict]:
    """The closed-form states of the judged names, measured like the answers of the trained constructors.

    The rule gets the true number of tokens and maps token to token. The constructor gets neither, and its four rows are
    aligned freely. The comparison therefore favors the rule.
    """
    s = learned_feedback.load_states(base / "states.pt")
    bank, out = bank_of(s, torch.device("cpu"), base / "bank.pt"), []
    for width, x in torch.load(out_dir / "inputs.pt", weights_only=True).items():
        x = selection.unit(x.float())
        predict = _closed(s, x, ridges[width])
        for part, listed in judged(s).items():
            rows = [i for i, _ in listed]
            made = predict(x[rows], rows)
            by = defaultdict(list)
            for k, m in enumerate(made):
                if m is not None:
                    by[len(m)].append(k)
            for n, own in by.items():
                mine = [rows[k] for k in own]
                states, target = torch.stack([made[k] for k in own]), s.states[mine, :n].float()
                found = bank.read(states)
                raw, right = states * s.std + s.mean, target * s.std + s.mean
                values = {
                    "distance": alignment.token_cost(states, target).diagonal(dim1=1, dim2=2).mean(1), "ratio": found["distance"] / found["other"], "conditioning cosine": torch.nn.functional.cosine_similarity(raw, right, dim=-1).mean(1),
                    "conditioning error": ((raw - right).square().sum((1, 2)) / right.square().sum((1, 2))).sqrt(),
                }  # fmt: skip
                lists = {name: [round(v, 5) for v in y.tolist()] for name, y in values.items()}
                near = [s.keys[i] for i in found["kind"].tolist()]
                out += [{"part": part, "category": int(s.category[i]), "prompt": s.entries[int(s.category[i])].prompt, "name": s.keys[i], "tokens": n, "in the first evaluation": listed[k][1], "width": width, "input": "own", "nearest": near[j], **{name: y[j] for name, y in lists.items()}} for j, (k, i) in enumerate(zip(own, mine))]
    return out


@torch.no_grad()
def by_level(model: selection.DiscreteSelector, context: torch.Tensor, codes: torch.Tensor) -> list[float]:
    """Mean negative log likelihood of the right entry of each level. A uniform guess gives ``log(entries)``."""
    entries = model.codebook.write((codes - model.centre).flatten(0, 1)).view(*codes.shape[:2], -1)
    hidden, so_far, out = model.hidden(context), torch.zeros_like(codes), []
    for level in range(model.levels):
        logits = model.steps((hidden[:, None] + model.before(so_far)).flatten(0, 1)[None], level)[0]
        out.append(round(float(torch.nn.functional.cross_entropy(logits, entries[..., level].flatten())), 4))
        so_far = so_far + model.codebook.table[level][entries[..., level]]
    return out


# Training and answers of the three widths


@torch.no_grad()
def answers(second: loop.SecondPass, bank: learned_feedback.Bank, module: loop.Constructor, given: torch.Tensor, rows: Sequence[int], batch: int = 256) -> tuple[list[dict], torch.Tensor]:
    """Rebuild one name from each input vector, and compare the states with the states of the name ``rows`` intends."""
    s, out, written = bank.s, [], []
    prompt = [f"{s.entries[int(c)].prompt}," for c in s.category[list(rows)]]
    for k in range(0, len(rows), batch):
        mine = list(rows[k : k + batch])
        read = second.read(prompt[k : k + batch])
        made_rows = module(given[k : k + batch].to(second.device), second=second, prompts=read)
        made, after = second(read, made_rows)
        own, counts = s.states[mine].to(second.device).float(), s.counts[mine]
        weight = alignment.path(alignment.token_cost(made, own), counts)
        mean = lambda x: (x * weight).sum((1, 2))  # noqa: B023, E731
        raw, target = made * second.std + second.mean, own * second.std + second.mean
        size = lambda x: x.square().sum(-1)  # noqa: E731
        off = (size(raw)[:, :, None] + size(target)[:, None] - 2 * raw @ target.transpose(1, 2)).clamp_min(0)
        found = bank.read(made)
        values = {
            "distance": mean(alignment.token_cost(made, own)), "ratio": found["distance"] / found["other"], "conditioning cosine": 1 - mean(alignment.token_cost(raw, target)),
            "conditioning error": (mean(off) / mean(size(target)[:, None].expand_as(off))).sqrt(), "closing": torch.nn.functional.cosine_similarity(after, s.closing[mine].to(second.device).float(), dim=-1).mean(1),
        }  # fmt: skip
        lists = {name: [round(v, 5) for v in x.tolist()] for name, x in values.items()}
        near = [s.keys[i] for i in found["kind"].tolist()]
        out += [{"nearest": near[j], **{name: x[j] for name, x in lists.items()}} for j in range(len(mine))]
        written.append(made_rows)
    return out, torch.cat(written)


def run(args, settings: learned_feedback.Settings) -> None:
    clock = learned_feedback.Clock(args.out / "time.json", "widths", args.minutes, args.reserve)
    commit, changed = generate.code_state(contract.ROOT)
    fixed = json.loads((args.out / "limits.json").read_text())
    before = json.loads((args.base / "result.json").read_text())
    timing: dict = {"commit": commit, "uncommitted_changes": changed, "settings": learned_feedback.asdict(settings), "limit_minutes": args.minutes, "limits": fixed["limits"], "stopped": None, "phases": {}, "arms": {}}

    def log(text: str) -> None:
        timing["phases"][text] = round(clock.elapsed(), 1)
        if torch.cuda.is_available():
            timing["peak_reserved_gb"] = round(torch.cuda.max_memory_reserved() / 1e9, 2)
        (args.out / "run.json").write_text(json.dumps(timing, indent=1))
        (args.out / "progress.txt").write_text(f"{clock.elapsed():.0f} s: {text}\n")
        clock.write()
        print(f"{clock.elapsed():.0f} s: {text}", flush=True)

    def record(row: dict) -> None:
        with (args.out / "curve.jsonl").open("a") as f:
            f.write(json.dumps(row) + "\n")

    try:
        _run(args, settings, clock, before, timing, log, record)
    except learned_feedback.OutOfTime:
        timing["stopped"] = "the time limit"
    log("end")


def _run(args, settings, clock, before: Mapping, timing: dict, log: Callable[[str], None], record: Callable[[dict], None]) -> None:
    encoder = learned_feedback.load_encoder(args)
    s = learned_feedback.load_states(args.base / "states.pt")
    longest = max(len(train.Encoder.ids(encoder, f"{w},")) for e in s.entries for w in learned_feedback.wordings(e.prompt)) - encoder.template
    second = loop.SecondPass(encoder, s.mean, s.std, longest=longest)
    timing["runtime"] = learned_feedback.runtime(encoder, second)
    bank, parts = bank_of(s, second.device, args.base / "bank.pt"), judged(s)
    given = {k: selection.unit(v.float()) for k, v in torch.load(args.out / "inputs.pt", weights_only=True).items()}
    codes = bank.codes
    timing["bank difference"] = float((bank.table.half().cpu() - torch.load(args.base / "bank.pt", weights_only=True, map_location="cpu")["codes"]).abs().max())
    given["128"] = bank.table.cpu()
    log("loaded")

    # Fixed names for the learning curves: dev names, and trained names of the judged training categories.
    some = {"dev names": [i for i, _ in parts["dev names"]][:192], "seen names": [i for i, _ in parts["seen names"]][:192]}

    @torch.no_grad()
    def curve(name: str, module: loop.Constructor, step: int) -> None:
        for part, rows in some.items():
            got = defaultdict(list)
            for k in range(0, len(rows), 64):
                mine = rows[k : k + 64]
                read = second.read([f"{s.entries[int(c)].prompt}," for c in s.category[mine]])
                made, after = second(read, module(given[name][mine].to(second.device), second=second, prompts=read))
                same = bank.number[mine][:, None] == bank.number[mine]
                for key, v in loop.construction_loss(made, after, s.states[mine].to(second.device).float(), s.counts[mine], s.closing[mine].to(second.device).float(), same).items():
                    got[key].append(float(v))
            record({"width": name, "curve": part, "step": step, **{k: round(statistics.mean(v), 5) for k, v in got.items()}})

    modules = {"128": learned_feedback.start_constructor(settings, second, codes, s)}
    modules["128"].load_state_dict(torch.load(args.base / "constructor.pt", weights_only=True, map_location=second.device)["module"])
    curve("128", modules["128"].eval(), settings.steps)
    for left, name in zip((2, 1), WIDTHS):
        began = time.monotonic()
        # Both trainings share the time that is left, so neither gets fewer steps than the other for its place in the order.
        modules[name] = learned_feedback.construct(settings, second, codes, s, args.out / f"constructor-{name}.pt", lambda n=left: clock.left(clock.reserve) / n, log, lambda row, name=name: record({"width": name, **row}), given[name], lambda m, step, name=name: curve(name, m, step))
        timing["arms"][name] = {"seconds": round(time.monotonic() - began, 1), "steps": torch.load(args.out / f"constructor-{name}.pt", weights_only=True, map_location="cpu")["step"]}
        log(f"constructor trained: {name}")
    for name, m in modules.items():
        first = sum(p.numel() for n, p in m.named_parameters() if n.startswith("body.0."))
        timing["arms"].setdefault(name, {}).update({"input values": given[name].shape[1], "trained values": sum(p.numel() for p in m.parameters()), "of these in the first layer": first})

    # Evaluation. Geometry first, the reader second, because the reader needs the most time.
    g, book = torch.Generator().manual_seed(9), diagnosis.rebuild(torch.load(args.base / "selectors.pt", weights_only=True, map_location="cpu")[before["main"]])
    short = selection.unit(book.codebook.read(book.codebook.write(given["128"] - book.centre)) + book.centre)
    question = learned_feedback.QUESTIONS[before["reader"]["chosen"] or next(iter(learned_feedback.QUESTIONS))]
    stored: list[dict] = []
    writer = learned_feedback.Writer(encoder, clock.need)
    save = lambda: (args.out / "answers.json").write_text(json.dumps(stored))  # noqa: E731
    pending = []
    for part, listed in parts.items():
        rows = [i for i, _ in listed]
        other = sibling(s, rows)
        about = [{"part": part, "category": int(s.category[i]), "name": s.keys[i], "tokens": int(s.counts[i]), "in the first evaluation": old} for i, old in listed]
        cases = [(w, "own", given[w][rows]) for w in modules] + [(w, "sibling", given[w][other]) for w in modules] + [("128", "written code", short[rows])]
        cases += [(w, "random", selection.unit(torch.randn(len(rows), given[w].shape[1], generator=g))) for w in modules]
        for width, case, x in cases:
            clock.need()
            found, written = answers(second, bank, modules[width], x, rows)
            block = [{**a, "width": width, "input": case, "sibling": s.keys[j], **f} for a, j, f in zip(about, other, found)]
            stored += block
            if case != "random":
                pending.append((block, [(int(s.category[i]), v) for i, v in zip(rows, written.cpu())]))
        # The own words of the name are the positive control of the reader.
        exact = [second.table[second.own_ids(f"{s.entries[int(s.category[i])].prompt}, {s.names[i]}")[len(second.own_ids(f"{s.entries[int(s.category[i])].prompt},")) :]].float().cpu() for i in rows]
        block = [{**a, "width": "words", "input": "own", "sibling": s.keys[j]} for a, j in zip(about, other)]
        stored += block
        pending.append((block, [(int(s.category[i]), v) for i, v in zip(rows, exact)]))
    save()
    log("states judged")
    order = {"own": 0, "written code": 1, "sibling": 2}
    for block, items in sorted(pending, key=lambda x: (order[x[0][0]["input"]], x[0][0]["part"] not in ("near names", "far names"))):
        for row, said in zip(block, learned_feedback.ask(writer, s, items, question)):
            row["read"], row["read right"] = said, teacher.key(said) == row["name"]
            row["read sibling"] = teacher.key(said) == row["sibling"]
        save()
    log("reader asked")


# Summary


def _interval(values: Mapping[int, Sequence[float]], seed: int = 0, rounds: int = 2000) -> list[float]:
    """90% interval of the mean over categories. Categories are drawn again, because names of one category are alike."""
    each, rnd = [statistics.mean(v) for v in values.values()], random.Random(seed)
    means = sorted(statistics.mean(rnd.choices(each, k=len(each))) for _ in range(rounds))
    return [round(means[int(0.05 * rounds)], 4), round(means[int(0.95 * rounds) - 1], 4)]


def summary(rows: Sequence[Mapping], limit: Mapping[str, Mapping]) -> dict:
    """One group of names with one input."""
    middle = lambda key: round(statistics.median(r[key] for r in rows), 4)  # noqa: E731
    out: dict = {"names": len(rows), "categories": len({r["category"] for r in rows})}
    if "ratio" in rows[0]:
        right = [r["nearest"] == r["name"] for r in rows]
        out |= {"nearest is right": round(statistics.mean(right), 4), "right and inside the ratio limit": round(statistics.mean(ok and r["ratio"] <= limit["ratio"]["limit"] for ok, r in zip(right, rows)), 4),
                "inside the distance limit": round(statistics.mean(r["distance"] <= limit["distance"]["limit"] for r in rows), 4), **{k: middle(k) for k in ("ratio", "distance", "conditioning cosine", "conditioning error", "closing") if k in rows[0]}}  # fmt: skip
    if "read right" in rows[0]:
        by = defaultdict(list)
        for r in rows:
            by[r["category"]].append(r["read right"])
        votes = sum(statistics.mean(v) > 0.5 for v in by.values())
        out |= {"read right": round(statistics.mean(r["read right"] for r in rows), 4), "read as the sibling": round(statistics.mean(r["read sibling"] for r in rows), 4), "categories with more than half read": [votes, len(by)], "interval": controls.interval(votes, len(by))}
    return out


def tokens_of(r: Mapping) -> str:
    return str(r["tokens"]) if r["tokens"] < 5 else "5 or 6"


def read(rows: Sequence[Mapping], limit: Mapping[str, Mapping]) -> dict:
    groups = defaultdict(list)
    for r in rows:
        groups[r["part"], r["width"], r["input"]].append(r)
    out: dict = {"all": {}, "by tokens": {}, "names of the first evaluation": {}, "against 128": {}, "by category": {}}
    for (part, width, case), own in groups.items():
        name = f"{part} | {width} | {case}"
        out["all"][name] = summary(own, limit)
        if case in ("own", "written code"):
            split = defaultdict(list)
            for r in own:
                split[tokens_of(r)].append(r)
                if r["tokens"] >= 3:
                    split["3 or more"].append(r)
            out["by tokens"][name] = {k: summary(split[k], limit) for k in sorted(split)}
            out["names of the first evaluation"][name] = summary([r for r in own if r["in the first evaluation"]], limit)
            cats = defaultdict(list)
            for r in own:
                cats[r["category"]].append(r)
            out["by category"][name] = {str(c): summary(v, limit) for c, v in cats.items()}
        if case == "own" and width in WIDTHS:
            old, compared = {(r["category"], r["name"]): r for r in groups[part, "128", "own"]}, {}
            for label, keep in (("all", lambda r: True), ("1 or 2 tokens", lambda r: r["tokens"] < 3), ("3 or more tokens", lambda r: r["tokens"] > 2)):
                chosen = [r for r in own if keep(r)]
                for key in ("read right", "nearest right", "ratio", "distance", "conditioning cosine", "conditioning error"):
                    if key != "nearest right" and key not in own[0]:
                        continue
                    value = (lambda r: float(r["nearest"] == r["name"])) if key == "nearest right" else (lambda r: float(r[key]))  # noqa: B023
                    change = defaultdict(list)
                    for r in chosen:
                        change[r["category"]].append(value(r) - value(old[r["category"], r["name"]]))
                    if change:
                        compared[f"{label}: {key}"] = {"mean over categories": round(statistics.mean(statistics.mean(v) for v in change.values()), 4), "interval": _interval(change), "categories": len(change)}
            out["against 128"][f"{part} | {width}"] = compared
    return out


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("limits", "losses", "run", "read", "closed"))
    for name in ("text-encoder", "tokenizer", "weights"):
        parser.add_argument(f"--{name}", type=Path)
    parser.add_argument("--plan", type=Path, default=learned_feedback.PLAN)
    parser.add_argument("--base", type=Path, help="folder of the first training, only read")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--minutes", type=float, default=25)
    parser.add_argument("--reserve", type=float, default=300, help="seconds that both trainings leave for the evaluation")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    load = lambda name: json.loads((args.out / name).read_text())  # noqa: E731
    write = lambda name, value: (args.out / name).write_text(json.dumps(value, indent=1, ensure_ascii=False), "utf-8")  # noqa: E731
    if args.command == "limits":
        s = learned_feedback.load_states(args.base / "states.pt")
        write("limits.json", limits(s, bank_of(s, torch.device("cpu"), args.base / "bank.pt")))
        torch.save({k: v.half() for k, v in inputs_of(s).items()}, args.out / "inputs.pt")
    elif args.command == "losses":
        write("losses.json", losses(args.base, load("limits.json")["limits"], args.out))
    elif args.command == "closed":
        # Withheld names chose these values in the first check of the rule.
        rows = closed(args.base, {"128": 1e-3, "512": 0.1, "all": 0.01}, args.out)
        write("closed.json", rows)
        found = read(rows, load("limits.json")["limits"])
        write("closed-summary.json", {k: found[k] for k in ("all", "by tokens")})
    elif args.command == "run":
        if None in (args.text_encoder, args.tokenizer, args.weights):
            parser.error("run needs the local model files")
        run(args, learned_feedback.load_plan(args.plan)[0])
    else:
        write("summary.json", read(load("answers.json"), load("limits.json")["limits"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
