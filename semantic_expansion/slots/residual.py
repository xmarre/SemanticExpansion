"""A flow that learns the way from the linear map's point to one kind, matched against the present flow. Stored states only.

``train``: both flows in one loop, with the same prompts, kinds, noise, network and one common reader.
``draw`` and ``judge``: a reading of the answers without the arm. The reserved categories never enter any step.
Protocol: ``docs/experiments/krea2-residual-selector.md``.
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
import time
from collections import Counter, defaultdict
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

import torch

from semantic_expansion import contract, generate
from semantic_expansion.slots import choice, learned_feedback, loop, relations, teacher, teacher_selector, train, whole_name
from semantic_expansion.slots.selection import unit

FOLDER = relations.FOLDER.parent / "krea2-residual-selector"
FLOW, RESIDUAL = "present flow", "residual flow"
RANDOM, SIMILAR, POINT = "random residual of the same angle", "similarity to the linear map, width 10", "linear map alone"
LOOKS = (250, 500, 1000, 2000, 4000, 8000, 12000, 16000)
STRENGTHS = (0.5, 1.0, 1.5)
DRAWS, SEEDS = 5, 32


def reserved(entries: Sequence[Mapping]) -> set[int]:
    """Unseen categories that stay unread for a later evaluation."""
    read = {r["category"] for r in relations.load(relations.FOLDER / "key.json")} | {json.loads(x)["category"] for x in (FOLDER.parent / "krea2-reader-control" / "relations.jsonl").read_text("utf-8").splitlines()}
    return set(teacher_selector.fresh(entries, read, {c for c, e in enumerate(entries) if e["prompt"] in teacher_selector.PICTURED}))


# Selectors


def integrate(model: choice.Flow, context: torch.Tensor, noise: torch.Tensor, parts: int) -> torch.Tensor:
    """``(C, S, D)`` before any change of length. ``choice.Flow.draw`` is the direction of this value."""
    y, hidden = noise.expand(len(context), -1, -1), model.read(context)[:, None].expand(-1, len(noise), -1)
    for j in range(parts):
        y = y + model(hidden, y, torch.full((*y.shape[:-1], 1), j / parts, device=y.device)) / parts
    return y * model.std + model.mean


class Pair:
    """Both flows. They see the same prompts, kinds and noise in every step. Only the coordinates of the target differ."""

    def __init__(self, d: choice.Data, settings: choice.Settings, steps: int, seed: int = 0):
        self.d, self.settings = d, settings
        context, place = choice.mapped(d)
        # A training prompt gets the point of a map that did not see any prompt of its category.
        self.anchor, self.place_anchor = unit(context), unit(place)
        known = d.x[torch.cat(d.rows).unique().to(d.device)]
        owner = torch.repeat_interleave(torch.arange(len(d.rows), device=d.device), d.choice_count)
        way = d.x[torch.cat(d.rows).to(d.device)] - self.anchor[owner]
        size, self.trainers = d.x.shape[1], {}
        for name, x in ((FLOW, known), (RESIDUAL, way)):
            torch.manual_seed(seed)
            model = choice.Flow(d.context.shape[1], x.mean(0), x.std(0).clamp_min(1e-4), settings.width, settings.dropout)
            self.trainers[name] = choice.Trainer(model.to(d.device), settings, steps, d.device)
        self.g = torch.Generator(d.device).manual_seed(seed)
        self.seed, self.size = seed, size
        self.kept: dict[int, dict[str, dict]] = {}
        self.ways = way  # of training kinds, for the control with random residuals

    def step(self) -> None:
        d, z = self.d, self.settings
        c = torch.randint(len(d.rows), (z.batch,), generator=self.g, device=d.device)
        rows = d.choices[c].gather(1, (torch.rand(z.batch, z.targets, generator=self.g, device=d.device) * d.choice_count[c][:, None]).long())
        state, drop = self.g.get_state(), int(torch.randint(2**62, (1,), generator=self.g, device=d.device))
        for name, t in self.trainers.items():
            self.g.set_state(state)
            torch.manual_seed(drop)
            goal = d.x[rows] - self.anchor[c][:, None] if name == RESIDUAL else d.x[rows]
            t.step(t.model.loss(d.context[c], goal, self.g))

    def keep(self, step: int) -> None:
        self.kept[step] = {n: {k: v.clone() for k, v in t.average.copy.state_dict().items()} for n, t in self.trainers.items()}

    def noise(self, seeds: int) -> torch.Tensor:
        return torch.stack([torch.randn(self.size, generator=torch.Generator().manual_seed(train.FIRST_EVALUATION_SEED + i)) for i in range(seeds)]).to(self.d.device)

    @torch.no_grad()
    def codes(self, name: str, step: int, where: torch.Tensor, seeds: int = SEEDS) -> torch.Tensor:
        model = self.trainers[name].average.copy
        model.load_state_dict(self.kept[step][name])
        found = integrate(model, self.d.place[where], self.noise(seeds), self.settings.flow_parts)
        return unit(found + self.place_anchor[where][:, None] if name == RESIDUAL else found)


def scaled(codes: torch.Tensor, anchor: torch.Tensor, strength: float) -> torch.Tensor:
    """``codes`` ``(C, S, D)`` moved on the straight way from the point. 0 is the point, 1 the code. The same for all arms."""
    return unit(anchor[:, None] + strength * (codes - anchor[:, None]))


def tangent(codes: torch.Tensor, anchor: torch.Tensor) -> torch.Tensor:
    """The part of a code at a right angle to the point."""
    return codes - (codes * anchor[:, None]).sum(-1, keepdim=True) * anchor[:, None]


def random_ways(pair: Pair, codes: torch.Tensor, anchor: torch.Tensor, seed: int = 0) -> torch.Tensor:
    """Directions of real residuals from random training prompts, each at the angle of the arm's own answer."""
    g = torch.Generator().manual_seed(seed)
    picked = pair.ways[torch.randint(len(pair.ways), codes.shape[:2], generator=g).to(codes.device)]
    side = unit(tangent(picked, anchor))
    cos = (codes * anchor[:, None]).sum(-1, keepdim=True).clamp(-1, 1)
    return cos * anchor[:, None] + (1 - cos.square()).sqrt() * side


# Judgment by the stored kinds


class Inventory:
    """All stored kinds without the rows that were read after a reserved prompt."""

    def __init__(self, d: choice.Data, hidden: set[int]):
        self.d = d
        self.open = ~torch.isin(d.category, torch.tensor(sorted(hidden), dtype=torch.long, device=d.device))

    def near(self, codes: torch.Tensor, where: torch.Tensor, part: int = 2048) -> torch.Tensor:
        """``(N, kinds)``: the best similarity to any code of a kind that was not read after the tested prompt."""
        d, out = self.d, []
        for k in range(0, len(codes), part):
            near = (codes[k : k + part] @ d.x.T).masked_fill(~self.open[None] | (where[k : k + part, None] == d.category[None]), -2)
            out.append(torch.full((len(near), d.kinds), -2.0, device=d.device).scatter_reduce_(1, d.number.expand(len(near), -1), near, "amax"))
        return torch.cat(out)

    def answers(self, codes: torch.Tensor, where: torch.Tensor) -> dict[str, torch.Tensor]:
        near = self.near(codes, where)
        value, at = near.topk(2, 1)
        away = (2 - 2 * value).clamp_min(0).sqrt()
        trained = near.masked_fill(~self.d.known[None], -2).amax(1)
        return {"kind": at[:, 0], "ratio": away[:, 0] / away[:, 1].clamp_min(1e-6), "angle to the nearest kind": degrees(value[:, 0]), "angle to the nearest trained kind": degrees(trained), "trained": self.d.known[at[:, 0]], "listed": self.d.is_listed[where, at[:, 0]]}

    def middles(self, chosen: Sequence[int]) -> torch.Tensor:
        """The mean clean code of the listed kinds of every category, zero without one."""
        d, out = self.d, []
        for c in chosen:
            rows = self.open & (d.category != c) & d.is_listed[c][d.number]
            out.append(unit(d.x[rows].mean(0)) if rows.any() else torch.zeros(d.x.shape[1], device=d.device))
        return torch.stack(out)


def degrees(cos: torch.Tensor) -> torch.Tensor:
    return torch.rad2deg(cos.clamp(-1, 1).acos())


@torch.no_grad()
def measure(d: choice.Data, inventory: Inventory, chosen: Sequence[int], codes: torch.Tensor, anchor: torch.Tensor, limit: float) -> tuple[dict, list[dict]]:
    """Location, commitment and geometry of one arm. ``codes`` ``(C, S, D)``. The second value has one row for each category."""
    n, s = codes.shape[:2]
    where = torch.tensor(chosen, device=d.device).repeat_interleave(s)
    found = {k: v.view(n, s) for k, v in inventory.answers(codes.flatten(0, 1), where).items()}
    middle = inventory.middles(chosen)
    usable = middle.norm(dim=1) > 0.5
    shift = middle[usable].mean(0)
    own = unit(codes - shift) @ unit(middle - shift).T
    own = own.masked_fill(~usable[None, None], -2)
    # The rank of the own category for a single answer, not for the mean of the answers.
    rank = (own > own[torch.arange(n), :, torch.arange(n)][..., None]).sum(-1).float()
    cos = (codes * anchor[:, None]).sum(-1).clamp(-1, 1)
    side, same = unit(tangent(codes, anchor)), codes @ codes.transpose(1, 2)
    rows = []
    for i, c in enumerate(chosen):
        kinds = found["kind"][i].tolist()
        good = [k for k, x in zip(kinds, found["listed"][i].tolist()) if x]
        row = {k: float(v[i].float().mean()) for k, v in found.items() if k != "kind"} | {
            "clear": float((found["ratio"][i] <= limit).float().mean()), "listed and clear": float((found["listed"][i] & (found["ratio"][i] <= limit)).float().mean()), "listed and never trained": float((found["listed"][i] & ~found["trained"][i]).float().mean()),
            "different kinds": float(len(set(kinds))), "effective kinds": choice.effective([str(k) for k in kinds]), "share of the most frequent kind": Counter(kinds).most_common(1)[0][1] / s, "different listed kinds": float(len(set(good))),
            "angle to the point": float(degrees(cos[i]).mean()), "length of the residual": float((codes[i] - anchor[i]).norm(dim=-1).mean()), "radial part": float((cos[i] - 1).mean()), "tangential part": float((1 - cos[i].square()).sqrt().mean()),
        }  # fmt: skip
        if s > 1:
            row["angle between two answers"] = float(degrees(same[i][~torch.eye(s, dtype=torch.bool, device=d.device)]).mean())
        rows_of = inventory.open & (d.category != c) & d.is_listed[c][d.number]
        if usable[i] and rows_of.any():
            row |= {"own category first": float((rank[i] == 0).float().mean()), "own category among the first five": float((rank[i] < 5).float().mean())}
            if float(cos[i].min()) < 1 - 1e-6:
                real = unit(tangent(d.x[rows_of][None], anchor[i][None]))[0]
                row["direction: best cosine with the way to a listed kind"] = float((side[i] @ real.T).amax(1).mean())
        rows.append({"category": c} | row)
    keys = list(dict.fromkeys(k for r in rows for k in r if k != "category"))
    return {k: round(statistics.fmean(v), 4) for k in keys if (v := [r[k] for r in rows if k in r])} | {"categories": n, "median ratio": round(float(found["ratio"].median()), 4)}, rows


@torch.no_grad()
def points_against_truth(pair: Pair, inventory: Inventory, groups: Mapping[str, Sequence[int]]) -> dict:
    """Are the points of training prompts as far from their kinds as those of new prompts? Else the training would leak."""
    d, out = pair.d, {}
    for name, chosen in groups.items():
        middle = inventory.middles(chosen)
        ok = middle.norm(dim=1) > 0.5
        out[name] = round(float(degrees((middle * pair.place_anchor[list(chosen)]).sum(1)[ok]).mean()), 2)
    full = choice.linear_map(d.context, unit(torch.stack([d.x[r.to(d.device)].mean(0) for r in d.rows])), 0.01)(d.place[list(groups["train"])])
    middle = inventory.middles(groups["train"])
    ok = middle.norm(dim=1) > 0.5
    return {"mean angle between the point and the mean clean code of the listed kinds": out | {"train, map that saw the prompts": round(float(degrees((middle * full).sum(1)[ok]).mean()), 2)}}


def path_check(d: choice.Data, settings: choice.Settings, pair: Pair, inventory: Inventory) -> dict:
    """Exact kinds through both coordinate systems and the judgment. Needed before any training."""
    rows = choice.groups(d)
    out: dict = {}
    for name in ("trained names", "dev names"):
        x, where = d.x[rows[name]], d.category[rows[name]]
        anchor = pair.place_anchor[where]
        model = pair.trainers[RESIDUAL].model
        back = unit(((x - anchor - model.mean) / model.std) * model.std + model.mean + anchor)
        near = back @ d.x.T
        out[name] = {"largest error after the way there and back": float((back - x).abs().max()), "same kind": round(float((d.number[near.argmax(1)] == d.number[rows[name]]).float().mean()), 4)}
    return out | {"passed": all(v["same kind"] >= 0.99 and v["largest error after the way there and back"] < 1e-4 for v in out.values())}


# Run


def run(args, settings: choice.Settings) -> int:
    clock = learned_feedback.Clock(args.out / "time.json", "residual", args.minutes, args.reserve)
    device = torch.device(args.device)
    if (args.out / "result.json").exists():
        raise SystemExit("this folder holds an earlier result")
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
    entries = relations.load(relations.ENTRIES)
    hidden = args.hidden if args.hidden is not None else reserved(entries)
    result: dict = {"code": generate.code_state(contract.ROOT), "status": "exploratory", "limit in minutes": args.minutes, "stopped": None, "seconds": {}, "reserved categories, not used": sorted(hidden)}

    def log(text: str) -> None:
        result["seconds"][text] = round(clock.elapsed(), 1)
        if device.type == "cuda":
            result["peak allocated gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
        (args.out / "result.json").write_text(json.dumps(result, indent=1, ensure_ascii=False) + "\n", "utf-8")
        (args.out / "progress.txt").write_text(f"{clock.elapsed():.0f} s: {text}\n")
        clock.write()
        print(f"{clock.elapsed():.0f} s: {text}", flush=True)

    try:
        s, bank, relative, x = choice.stored(args)
        d = choice.Data(s, bank, relative, x, device)
        inventory = Inventory(d, hidden)
        groups = {split: [c for c in d.of(split, settings.judged) if c not in hidden] for split in choice.SPLITS}
        result["categories"] = {k: len(v) for k, v in groups.items()}
        trial = Pair(d, settings, settings.steps)
        log("loaded")
        result["exact kinds"] = path_check(d, settings, trial, inventory)
        result["points"] = points_against_truth(trial, inventory, groups)
        if not result["exact kinds"]["passed"]:
            result["stopped"] = "exact kinds do not pass"
            log("end")
            return 1
        reader = choice.Trainer(choice.Reader(d.x.shape[1], d.states.shape[2], settings.width).to(device), settings, settings.steps, device)
        g = torch.Generator(device).manual_seed(0)

        def reader_step() -> None:
            names = d.trained_rows[torch.randint(len(d.trained_rows), (settings.names,), generator=g, device=device)]
            noise = torch.randn(len(names), d.x.shape[1], generator=g, device=device) / d.x.shape[1] ** 0.5
            made = reader.model(unit(d.x[names] + 0.5 * torch.rand(len(names), 1, generator=g, device=device) * noise))
            reader.step(choice.reader_loss(d, made, names))

        sync = torch.cuda.synchronize if device.type == "cuda" else lambda: None
        for _ in range(20):
            trial.step()
        sync()
        began = time.monotonic()
        for _ in range(100):
            trial.step()
        sync()
        each = (time.monotonic() - began) / 100
        steps = min(settings.steps, int(clock.left(clock.reserve) / (1.1 * 1.6 * each)))
        result["speed"] = {"steps of both flows each second": round(1 / each, 1), "steps": steps}
        log("speed measured")
        if steps < settings.least_steps:
            raise learned_feedback.OutOfTime
        pair = Pair(d, settings, steps)
        looks = sorted({k for k in LOOKS if k < steps} | {steps})
        result["looks"] = []
        for step in range(1, steps + 1):
            pair.step()
            if step in looks:
                clock.need()
                pair.keep(step)
                look: dict = {"step": step, "loss": {n: t.mean() for n, t in pair.trainers.items()}}
                for name in (FLOW, RESIDUAL):
                    for split in ("train", "dev"):
                        at = torch.tensor(groups[split], device=device)
                        found = measure(d, inventory, groups[split], pair.codes(name, step, at), pair.place_anchor[at], settings.limit)[0]
                        look[f"{name}, {split}"] = {k: found[k] for k in ("own category first", "listed", "listed and clear", "median ratio", "different listed kinds", "angle to the point", "angle between two answers") if k in found}
                result["looks"].append(look)
        log("both flows trained")
        # One rule for both: dev categories, the code itself, so no reader takes part.
        value = lambda look, name: look[f"{name}, dev"]["listed"] + look[f"{name}, dev"]["listed and clear"]  # noqa: E731
        best = {n: max(result["looks"], key=lambda k: (value(k, n), -k["step"]))["step"] for n in (FLOW, RESIDUAL)}  # noqa: B023
        result["best step"] = best
        torch.save({"best": {n: pair.kept[k][n] for n, k in best.items()}, "last": pair.kept[steps], "step": best | {"last": steps}}, args.out / "flows.pt")
        for _ in range(steps):
            reader_step()
            if clock.left(20) < 0:
                break
        result["reader steps"] = reader.average.count
        torch.save(reader.average.copy.state_dict(), args.out / "reader.pt")
        rows = choice.groups(d)
        with torch.no_grad():
            result["reader, exact kinds"] = {k: choice.restored(d, settings, reader.average.copy(d.x[rows[k]]), torch.full((len(rows[k]),), loop.ROWS, device=device), rows[k])["right and clear"] for k in ("trained names", "dev names")}
        log("reader trained")
        result["arms"], each_category, kept = evaluate(d, settings, pair, inventory, groups, best, steps, reader.average.copy)
        (args.out / "categories.json").write_text(json.dumps(each_category) + "\n", "utf-8")
        (args.out / "answers.json").write_text(json.dumps(kept, ensure_ascii=False) + "\n", "utf-8")
        log("answers judged")
    except learned_feedback.OutOfTime:
        result["stopped"] = "the time limit"
    log("end")
    return 0


@torch.no_grad()
def evaluate(d, settings, pair: Pair, inventory: Inventory, groups, best: Mapping[str, int], last: int, reader) -> tuple[dict, list[dict], list[dict]]:
    out: dict = defaultdict(dict)
    each, kept = [], []
    for split, chosen in groups.items():
        at = torch.tensor(chosen, device=d.device)
        anchor = pair.place_anchor[at]
        arms = {(n, look, 1.0): pair.codes(n, step, at) for n in (FLOW, RESIDUAL) for look, step in (("best", best[n]), ("last", last))}
        for n in (FLOW, RESIDUAL):
            arms |= {(n, "best", v): scaled(arms[n, "best", 1.0], anchor, v) for v in STRENGTHS if v != 1}
        arms[RANDOM, "best", 1.0] = random_ways(pair, arms[RESIDUAL, "best", 1.0], anchor)
        arms[POINT, "best", 0.0] = anchor[:, None]
        for (name, look, strength), codes in arms.items():
            title = f"{name}, {look}, strength {strength}"
            found, rows = measure(d, inventory, chosen, codes, anchor, settings.limit)
            if look == "best" and strength in (0.0, 1.0):
                # The same reader for all arms, trained on exact kinds only.
                where = at.repeat_interleave(codes.shape[1])
                read = reader(codes.flatten(0, 1))
                seen = choice.identify(d, read, without=where, only=torch.bincount(d.number[inventory.open], minlength=d.kinds) > 0)
                found["after the reader"] = {"listed": round(float(d.is_listed[where, seen["kind"]].float().mean()), 4), "same kind as the code": round(float((seen["kind"] == inventory.answers(codes.flatten(0, 1), where)["kind"]).float().mean()), 4), "median ratio": round(float(seen["ratio"].median()), 4)}
            out[title][split] = found
            each += [{"arm": title, "split": split} | {k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()} for r in rows]
            if split in ("near", "far"):
                few = codes[:, :DRAWS]
                got = inventory.answers(few.flatten(0, 1), at.repeat_interleave(few.shape[1]))
                kept += [{"category": chosen[i // few.shape[1]], "split": split, "source": title, "kind": d.key[k], "trained": t} for i, (k, t) in enumerate(zip(got["kind"].tolist(), got["trained"].tolist()))]
        if split in ("near", "far"):
            near = inventory.near(anchor, at).cpu().double().numpy()
            for i, c in enumerate(chosen):
                usable = (near[i] > -1.5).nonzero()[0]
                w = whole_name.matched(near[i][usable])
                picked = torch.multinomial(torch.from_numpy(w), DRAWS, replacement=True, generator=torch.Generator().manual_seed(c)).tolist()
                kept += [{"category": c, "split": split, "source": SIMILAR, "kind": d.key[int(usable[k])], "trained": bool(d.known[int(usable[k])])} for k in picked]
        # What a real kind looks like from the point: clean codes of listed kinds.
        real = [degrees((d.x[rows] @ pair.place_anchor[c])).mean() for c in chosen if (rows := inventory.open & (d.category != c) & d.is_listed[c][d.number]).any()]
        out["listed kinds themselves"][split] = {"angle to the point": round(float(torch.stack(real).mean()), 4)}
    return out, each, kept


# Reading

READ = {FLOW: f"{FLOW}, best, strength 1.0", RESIDUAL: f"{RESIDUAL}, best, strength 1.0", f"{FLOW}, last": f"{FLOW}, last, strength 1.0", f"{RESIDUAL}, last": f"{RESIDUAL}, last, strength 1.0",
        f"{RESIDUAL}, strength 0.5": f"{RESIDUAL}, best, strength 0.5", f"{FLOW}, strength 0.5": f"{FLOW}, best, strength 0.5", RANDOM: f"{RANDOM}, best, strength 1.0", SIMILAR: SIMILAR, POINT: f"{POINT}, best, strength 0.0"}  # fmt: skip


def draw(answers: Sequence[Mapping], places: Sequence[int], entries: Sequence[Mapping], hidden: set[int], seed: int = 20251229) -> tuple[list[dict], list[str]]:
    if set(places) & hidden:
        raise ValueError("a reserved category would be read")
    g, back = random.Random(seed), {v: k for k, v in READ.items()}
    spelled = {teacher.key(n): n for e in entries for n in reversed(e["names"])}
    rows = [{"category": r["category"], "split": r["split"], "source": back[r["source"]], "kind": spelled[r["kind"]], "trained": r["trained"]} for r in answers if r["category"] in places and r["source"] in back]
    rows += [{"category": c, "split": entries[c]["split"], "source": "listed", "kind": spelled[teacher.key(g.choice(entries[c]["names"]))], "trained": None} for c in places]
    kinds: dict[int, set[str]] = defaultdict(set)
    for r in rows:
        kinds[r["category"]].add(r["kind"])
    order, lines = sorted(kinds), []
    g.shuffle(order)
    for c in order:
        shown = sorted(kinds[c])
        g.shuffle(shown)
        lines.append(f"{c} {entries[c]['prompt']}: " + " | ".join(shown))
    return rows, lines


def judge(rows: Sequence[Mapping], label: Mapping[tuple[int, str], str]) -> dict:
    each: dict = defaultdict(lambda: defaultdict(list))
    split_of = {r["category"]: r["split"] for r in rows}
    for r in rows:
        each[r["source"]][r["category"]].append((label[r["category"], r["kind"]], r["kind"], r["trained"]))
    share = lambda v, wanted: statistics.fmean(x in wanted for x, _, _ in v)  # noqa: E731
    valid = lambda v: [k for x, k, _ in v if x == "V"]  # noqa: E731
    measures: dict[str, Callable] = {"valid": lambda v: share(v, "V"), "sibling": lambda v: share(v, "S"), "contradiction": lambda v: share(v, "X"), "associated": lambda v: share(v, relations.ASSOCIATED), "unrelated": lambda v: share(v, "U"),
                "different valid kinds": lambda v: float(len(set(valid(v)))), "different kinds": lambda v: float(len({k for _, k, _ in v})), "share of the most frequent kind": lambda v: Counter(k for _, k, _ in v).most_common(1)[0][1] / len(v),
                "trained": lambda v: statistics.fmean(bool(t) for _, _, t in v), "valid and never trained": lambda v: statistics.fmean(x == "V" and not t for x, _, t in v)}  # fmt: skip
    out: dict = {"sources": {}, "differences": {}, "categories": {}}
    for part in ("all", "near", "far"):
        cats = [c for c in sorted(split_of) if part in ("all", split_of[c])]
        out["sources"][part] = {s: {n: relations.interval([f(by[c]) for c in cats]) for n, f in measures.items() if s != "listed" or "trained" not in n} for s, by in each.items()}
        for a, b in ((RESIDUAL, FLOW), (RESIDUAL, RANDOM), (RESIDUAL, SIMILAR), (RESIDUAL, POINT), (FLOW, SIMILAR), (f"{RESIDUAL}, last", f"{FLOW}, last"), (f"{RESIDUAL}, strength 0.5", RESIDUAL), (f"{RESIDUAL}, strength 0.5", f"{FLOW}, strength 0.5"), (f"{RESIDUAL}, strength 0.5", SIMILAR)):
            out["differences"].setdefault(part, {})[f"{a} - {b}"] = {n: relations.interval([measures[n](each[a][c]) - measures[n](each[b][c]) for c in cats]) for n in ("valid", "different valid kinds", "unrelated", "valid and never trained")}
    out["categories"] = {s: {c: {n: round(f(v), 3) for n, f in measures.items() if s != "listed" or "trained" not in n} for c, v in sorted(by.items())} for s, by in each.items()}
    d = out["differences"]["all"]
    gap = lambda b, n: d[f"{RESIDUAL} - {b}"][n]  # noqa: E731
    return out | {"verdict": conclude(gap(FLOW, "valid"), gap(FLOW, "different valid kinds")[0], gap(RANDOM, "valid")[1] > 0 and gap(SIMILAR, "valid")[1] > 0)}


def conclude(valid: Sequence[float], different: float, controls: bool) -> str:
    """``valid``: residual minus present flow with its interval. ``different``: the same for different valid kinds."""
    if valid[2] < 0:
        return "the residual flow is worse"
    if valid[1] <= 0:
        return "no difference shown"
    if different < 0:
        return "more valid answers, but fewer kinds"
    return "the learned way from the point chooses better" if controls else "the point does the work, not the learned way"


def exact(rows: Sequence[Mapping], label: Mapping[tuple[int, str], str], key: Sequence[Mapping], known: Mapping[tuple[int, str], str]) -> dict:
    """Control of the judgment: the nearest clean kind of *exact* codes of listed kinds, read with the same letters.

    ``rows`` hold these codes, ``key`` the answers of the selectors, both with letters in ``label`` and ``known``.
    """
    letter = known | label
    by, answers = defaultdict(list), defaultdict(lambda: defaultdict(list))
    for r in rows:
        by[r["category"]].append(r | {"letter": letter[r["category"], teacher.key(r["kind"])]})
    for r in key:
        answers[r["source"]][r["category"]].append((letter[r["category"], teacher.key(r["kind"])] == "V", r["kind"]))
    share = {c: statistics.fmean(r["letter"] == "V" for r in v) for c, v in by.items()}
    different = {c: float(len({teacher.key(r["kind"]) for r in v if r["letter"] == "V"})) for c, v in by.items()}
    out: dict = {}
    for part in ("all", "near", "far"):
        cats = [c for c in sorted(by) if part in ("all", by[c][0]["split"])]
        flat = [r for c in cats for r in by[c]]
        clear = [r for r in flat if r["ratio"] <= 0.75]
        out[part] = {"valid": relations.interval([share[c] for c in cats]), "different valid kinds": relations.interval([different[c] for c in cats]), "codes": len(flat),
                     "same kind as the exact one": round(statistics.fmean(teacher.key(r["intended"]) == teacher.key(r["kind"]) for r in flat), 3),
                     "clear": [sum(r["letter"] == "V" for r in clear), len(clear)], "not clear": [sum(r["letter"] == "V" for r in flat if r["ratio"] > 0.75), len(flat) - len(clear)]}  # fmt: skip
        for source in (FLOW, RESIDUAL, f"{RESIDUAL}, strength 0.5", POINT):
            hit = answers[source]
            out[part][f"exact - {source}"] = {"valid": relations.interval([share[c] - statistics.fmean(v for v, _ in hit[c]) for c in cats]), "different valid kinds": relations.interval([different[c] - len({k for v, k in hit[c] if v}) for c in cats])}
    seen = [p for p in label if p in known]
    return out | {"pairs that were read before, same verdict on valid": [sum((label[p] == "V") == (known[p] == "V") for p in seen), len(seen)]}


def read(folder: Path, blind: str = "blind.txt", letters: str = "letters.txt") -> dict[tuple[int, str], str]:
    found = relations.join(*((folder / n).read_text("utf-8").splitlines() for n in (blind, letters)))
    return {(c, teacher.key(k)): v for (c, k), v in found.items()}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("train", "draw", "judge", "exact"))
    for name in ("base", "widths"):
        parser.add_argument(f"--{name}", type=Path)
    parser.add_argument("--out", type=Path, default=FOLDER)
    parser.add_argument("--minutes", type=float, default=4.6, help="limit of the training, loading and evaluation included")
    parser.add_argument("--reserve", type=float, default=50, help="seconds that the training leaves for the evaluation")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args(argv)
    args.hidden = None
    args.out.mkdir(parents=True, exist_ok=True)
    if args.command == "train":
        return run(args, choice.load_plan())
    if args.command == "draw":
        entries = relations.load(relations.ENTRIES)
        places = {p["category"] for p in relations.load(whole_name.FOLDER / "pools.json")["pools"]}
        rows, lines = draw(relations.load(args.out / "answers.json"), sorted(places), entries, reserved(entries))
        (args.out / "blind.txt").write_text("\n".join(lines) + "\n", "utf-8")
        (args.out / "key.json").write_text(json.dumps(rows, indent=0, ensure_ascii=False) + "\n", "utf-8")
        return 0
    if args.command == "exact":
        earlier = relations.FOLDER.parent
        known = read(relations.FOLDER) | read(earlier / "krea2-teacher-selector", "blind-choices.txt", "letters-choices.txt") | read(whole_name.FOLDER) | read(args.out)
        found = exact(relations.load(args.out / "exact.json"), read(args.out, "blind-exact.txt", "letters-exact.txt"), relations.load(args.out / "key.json"), known)
        (args.out / "score-exact.json").write_text(json.dumps(found, indent=1) + "\n", "utf-8")
        print(json.dumps(found, indent=1))
        return 0
    label = relations.join(*((args.out / n).read_text("utf-8").splitlines() for n in ("blind.txt", "letters.txt")))
    found = judge(relations.load(args.out / "key.json"), label)
    (args.out / "score.json").write_text(json.dumps(found, indent=1) + "\n", "utf-8")
    print(json.dumps({k: found[k] for k in ("sources", "differences", "verdict")}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
