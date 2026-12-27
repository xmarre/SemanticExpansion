"""The encoder's own next-token output as a teacher for the flow selector. Stored states only.

``gate``: can the code space carry what the teacher knows? CPU only. Writes the teacher for the training prompts.
``train``: the same flow selector twice, on the listed kinds and on the kinds that the teacher weights. Needs a passed gate.
``draw`` and ``score``: a reading of the answers without the arm.
``choices``, ``draw-choices`` and ``score-choices``: a reading of the kinds that the teacher itself would give.
The teacher exists in training only. The selector itself never sees a vocabulary.
Protocol: ``docs/experiments/krea2-teacher-selector.md``.
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import random
import statistics
import time
from collections import Counter, defaultdict
from collections.abc import Collection, Mapping, Sequence
from pathlib import Path

import torch

from semantic_expansion import contract, generate
from semantic_expansion.slots import choice, learned_feedback, loop, relation_test, relations, teacher
from semantic_expansion.slots.selection import unit

LISTED, TAUGHT = "B flow", "B flow, teacher"
FOLDER = relations.FOLDER.parent / "krea2-teacher-selector"
SEEDS = 12  # answers of each arm and category in the reading
PICTURED = ("a dancewear item",)  # not read before, but used in a picture test


# The teacher


def log_probability(states: torch.Tensor, table: torch.Tensor, tokens: torch.Tensor) -> torch.Tensor:
    """``(prompts, tokens)``. The normalization covers the whole token table."""
    return torch.cat([(x.float() @ table.T).log_softmax(-1)[:, tokens] for x in states.split(64)])


def lift(own: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
    """Log of the probability after this prompt over its mean, taken over the training categories and this prompt.

    Prompts of the evaluation never enter the mean of another prompt. A token that training categories never raise stays
    finite, because the own prompt is part of the mean."""
    n = len(reference)
    return own - (torch.logaddexp(reference.logsumexp(0), own) - math.log(n + 1))


def weights(gain: torch.Tensor, token: torch.Tensor, pool: torch.Tensor, split: bool = True) -> torch.Tensor:
    """Share of every kind for one prompt. ``token``: place of each kind's first token in ``gain``.

    Only kinds that the prompt makes more likely than an average prompt does are eligible. The weight is this factor, not
    the probability, so a kind that is frequent everywhere gains nothing. Kinds with one first token share its weight."""
    value = torch.where(gain > 0, gain.exp(), 0.0)[..., token] * pool
    if split:
        value = value / torch.bincount(token[pool], minlength=gain.shape[-1]).clamp_min(1)[token]
    return value / value.sum(-1, keepdim=True).clamp_min(1e-12)


def spread(w: torch.Tensor, token: torch.Tensor, pool: torch.Tensor, tokens: int) -> dict[str, float]:
    """Width of one distribution, over kinds and over first tokens."""
    count = torch.bincount(token[pool], minlength=tokens)
    each = torch.zeros(tokens, dtype=w.dtype, device=w.device).index_add_(0, token, w)
    entropy = lambda p: float(-(p[p > 0] * p[p > 0].log()).sum())  # noqa: E731
    return {
        "entropy": entropy(w), "effective kinds": math.exp(entropy(w)), "effective first tokens": math.exp(entropy(each)), "eligible kinds": float((w > 0).sum()),
        "largest share of a kind": float(w.max()), "largest share of a first token": float(each.max()), "share of the ten largest kinds": float(w.topk(min(10, len(w))).values.sum()),
        "share on first tokens of several kinds": float(each[count > 1].sum()), "share on first tokens of ten or more kinds": float(each[count >= 10].sum()),
    }  # fmt: skip


def middle(rows: Sequence[Mapping[str, float]]) -> dict:
    return {k: {"median": round(statistics.median(v), 4), "mean": round(statistics.fmean(v), 4)} for k in rows[0] for v in [[r[k] for r in rows if k in r]]} if rows else {}


# The gate


def clean_means(d: choice.Data, c: int) -> tuple[torch.Tensor, torch.Tensor]:
    """The mean code of every kind without the rows after this prompt, and which kinds have one."""
    rows = d.category != c
    total = torch.zeros(d.kinds, d.x.shape[1], device=d.device).index_add_(0, d.number[rows], d.x[rows])
    return unit(total), torch.bincount(d.number[rows], minlength=d.kinds) > 0


def pairwise(code: torch.Tensor, w: torch.Tensor, good: Mapping[int, torch.Tensor], bad: Mapping[int, torch.Tensor]) -> float:
    """As ``relation_test.above``, but both judged kinds leave the weighted mean first. The length of the mean has no effect."""
    whole, wins = w @ code, []
    for a, x in good.items():
        for b, y in bad.items():
            q = whole - w[a] * code[a] - w[b] * code[b]
            p, n = float((x @ q).max()), float((y @ q).max())
            wins.append((p > n) + 0.5 * (p == n))
    return statistics.mean(wins)


def decide(teacher: Sequence[float], gain: Sequence[float]) -> str:
    """``teacher``, ``gain``: mean and 95% interval of the teacher's point and of its difference to the linear map."""
    if teacher[0] >= 0.65 and gain[1] > 0:
        return "passed"
    return "failed: below the level" if teacher[0] < 0.65 and gain[1] > 0 else "failed: not better than the linear map" if teacher[0] >= 0.65 else "failed: below the level and not better than the linear map"


@torch.no_grad()
def gate(d: choice.Data, cases: Sequence[tuple[int, set[int], set[int]]], gain: torch.Tensor, token: torch.Tensor) -> dict:
    """``cases``: a category, its valid and its related wrong kinds. ``gain`` ``(categories, tokens)``, ``token`` for each kind."""
    linear, values, shape, on = relation_test.forecasts(d)["linear map"], defaultdict(list), [], defaultdict(list)
    common = unit(d.x[d.trained_rows].mean(0))
    away = lambda q: q - (q @ common) * common  # noqa: E731
    for c, good, bad in cases:
        good, bad = (relation_test.codes_of(d, c, sorted(x)) for x in (good, bad))
        bad = {k: v for k, v in bad.items() if int(token[k]) not in {int(token[g]) for g in good}}
        if not good or not bad:
            continue
        code, pool = clean_means(d, c)
        w = weights(gain[c], token, pool)
        point = unit(w @ code)
        value = {
            "teacher": point,
            "linear map": linear[c],
            "teacher, trained kinds only": unit(weights(gain[c], token, pool & d.known) @ code),
            "teacher, first tokens not split": unit(weights(gain[c], token, pool, False) @ code),
            "teacher, common direction removed": away(point),
            "linear map, common direction removed": away(linear[c]),
        }
        for name, q in value.items():
            values[name].append(relation_test.above(q, good, bad))
        values["teacher, judged pair left out"].append(pairwise(code, w, good, bad))
        values["first tokens alone, no code"].append(relations.above([float(gain[c, token[k]]) for k in good], [float(gain[c, token[k]]) for k in bad])["share"])
        shape.append(spread(w, token, pool, gain.shape[1]))
        on["valid kinds"].append(float(w[list(good)].sum()))
        on["related wrong kinds"].append(float(w[list(bad)].sum()))
        on["judged pair, mean over pairs"].append(statistics.mean(float(w[a] + w[b]) for a in good for b in bad))
    found = {n: relation_test.interval(v) for n, v in values.items()}
    over = {f"{n} - linear map": relation_test.interval([a - b for a, b in zip(values[n], values["linear map"])]) for n in values if n != "linear map"}
    return {"categories": len(values["teacher"]), "values": found, "differences": over, "verdict": decide(found["teacher"], over["teacher - linear map"]), "teacher": middle(shape), "share of the teacher": {k: round(statistics.fmean(v), 4) for k, v in on.items()}}


def judged(d: choice.Data, read: Mapping[tuple[int, str], str], sources: Mapping[tuple[int, str], set[str]]) -> list[tuple[int, set[int], set[int]]]:
    """The read pairs of the relation test: all related wrong kinds, against the listed kinds and those read as valid."""
    number, wrong, valid = {k: i for i, k in enumerate(d.key)}, defaultdict(set), defaultdict(set)
    for (c, kind), letter in read.items():
        if sources[c, kind] & set(relation_test.SOURCES):
            if letter == "V":
                valid[c].add(number[kind])
            elif letter in relation_test.GROUPS["related, all"]:
                wrong[c].add(number[kind])
    return [(c, set(d.listed[c]) | valid[c], own) for c, own in sorted(wrong.items())]


# What the teacher would teach


def identities(token: torch.Tensor, pool: torch.Tensor) -> dict:
    count = torch.bincount(token[pool])
    count = count[count > 0]
    n = int(pool.sum())
    return {"kinds": n, "first tokens": len(count), "scores for each kind": round(len(count) / n, 4), "share of kinds with a shared first token": round(float(count[count > 1].sum()) / n, 4), "most kinds of one first token": int(count.max()), "median kinds of one first token": int(count.median())}


@torch.no_grad()
def taught(d: choice.Data, gain: torch.Tensor, token: torch.Tensor, plain: int, need=lambda: None) -> dict:
    """The teacher on the training prompts. ``plain``: number of contexts that ask for a whole category, the rest are narrower requests."""
    pool, tokens = d.known, gain.shape[1]
    owner = [int(d.category[r[0]]) for r in d.rows]
    whole: dict[int, int] = {}
    for i in range(plain):
        whole.setdefault(owner[i], i)
    out, order = {}, defaultdict(lambda: defaultdict(list))
    reach = defaultdict(lambda: torch.zeros(d.kinds, dtype=torch.float64))
    for name, part in (("categories", range(plain)), ("narrower requests", range(plain, len(d.rows)))):
        shape, single, other = [], [], Counter()
        for i in part:
            w, listed = weights(gain[i], token, pool), d.number[d.rows[i]].unique()
            reach["teacher"] += w.double().cpu()
            reach["lists"].index_add_(0, d.number[d.rows[i]].cpu(), torch.full((len(d.rows[i]),), 1 / len(d.rows[i]), dtype=torch.float64))
            shape.append(spread(w, token, pool, tokens) | {"share on the kinds of the list": float(w[listed].sum()), "kinds of the list": float(len(listed)), "listed kinds that are eligible": float((w[listed] > 0).float().mean())})
            single.append(spread(weights(gain[i], token, pool, False), token, pool, tokens))
            if name == "narrower requests" and owner[i] in whole:
                rest = sorted({int(d.number[r]) for r in d.rows[whole[owner[i]]].tolist()} - set(listed.tolist()))
                if rest:
                    other["requests"] += 1
                    kinds = listed.tolist()
                    broad = weights(gain[whole[owner[i]]], token, pool)
                    score = lambda g, x: [float(g[token[k]]) for k in x]  # noqa: E731
                    order[owner[i]]["request as the prompt"].append(relations.above(score(gain[i], kinds), score(gain[i], rest))["share"])
                    order[owner[i]]["whole category as the prompt"].append(relations.above(score(gain[whole[owner[i]]], kinds), score(gain[whole[owner[i]]], rest))["share"])
                    held = lambda v: float(v[kinds].sum() / v[kinds + rest].sum()) if float(v[kinds + rest].sum()) > 0 else 0.5  # noqa: E731, B023
                    order[owner[i]]["share of the weight on kinds that fit, request"].append(held(w))
                    order[owner[i]]["share of the weight on kinds that fit, whole category"].append(held(broad))
        out[name] = {"contexts": len(shape), "split over shared first tokens": middle(shape), "not split": middle(single)}
    names = ("request as the prompt", "whole category as the prompt", "share of the weight on kinds that fit, request", "share of the weight on kinds that fit, whole category")
    each = {n: [statistics.fmean(v[n]) for v in order.values()] for n in names}
    out["narrower requests: kinds that fit above kinds of the category that do not"] = {"categories": len(order)} | {n: relation_test.interval(v) for n, v in each.items() if v}
    if order:
        out["narrower requests: kinds that fit above kinds of the category that do not"]["request - whole category"] = relation_test.interval([a - b for a, b in zip(each[names[0]], each[names[1]])])
    out["all contexts together"] = {}
    for name, w in reach.items():
        top = (w / w.sum()).topk(min(20, len(w)))
        entropy = float(-(w[w > 0] / w.sum() * (w[w > 0] / w.sum()).log()).sum())
        out["all contexts together"][name] = {"effective kinds": round(math.exp(entropy)), "kinds with any weight": int((w > 0).sum()), "largest share": round(float(top.values[0]), 5), "largest kinds": [[d.key[k], round(v, 5)] for k, v in zip(top.indices.tolist(), top.values.tolist())]}
    return out


# The training


class TaughtArm(choice.Arm):
    """The flow with the same start, prompts, noise and reader. Only the kinds that it learns to choose come from the teacher."""

    def __init__(self, d: choice.Data, settings: choice.Settings, steps: int, cumulative: torch.Tensor, kinds: torch.Tensor, seed: int = 0):
        super().__init__(LISTED, d, settings, steps, seed)
        self.name, self.cumulative, self.kinds = TAUGHT, cumulative, kinds
        self.apart = torch.Generator(d.device).manual_seed(seed + 1)  # picks the row of a kind, so the shared numbers stay in step
        self.order = d.trained_rows[d.number[d.trained_rows].argsort(stable=True)]
        self.count = torch.bincount(d.number[d.trained_rows], minlength=d.kinds)
        self.start = self.count.cumsum(0) - self.count

    def drawn(self, c: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
        own = self.cumulative[c]
        kind = self.kinds[torch.searchsorted(own, (u.double() * own[:, -1:]), right=True).clamp_max(own.shape[1] - 1)]
        part = torch.rand(kind.shape, generator=self.apart, device=kind.device)
        return self.order[self.start[kind] + (part * self.count[kind]).long()]

    def choice_step(self) -> None:
        d, z, g = self.d, self.settings, self.g
        c = torch.randint(len(d.rows), (z.batch,), generator=g, device=d.device)
        rows = self.drawn(c, torch.rand(z.batch, z.targets, generator=g, device=d.device))
        self.choice.step(self.choice.model.loss(self.context[c], d.x[rows], g))


def cumulative(d: choice.Data, gain: torch.Tensor, token: torch.Tensor, part: int = 256) -> tuple[torch.Tensor, torch.Tensor]:
    kinds = d.known.nonzero()[:, 0]
    out = torch.cat([weights(x.double(), token, d.known)[:, kinds].cumsum(1) for x in gain.split(part)])
    if not bool((out[:, -1] > 0.999).all()):
        raise ValueError("a training prompt has no eligible kind")
    return out, kinds


def concentration(rows: Sequence[Mapping], d: choice.Data, field: str) -> dict:
    """How many different kinds the seeds of one category reach, and how often categories share an answer."""
    by, listed = defaultdict(list), defaultdict(list)
    for r in rows:
        by[r["category"]].append(r[field])
        if r["code listed" if field == "code kind" else "clean listed"]:
            listed[r["category"]].append(r[field])
    every = Counter(k for v in by.values() for k in v)
    mean = lambda v: round(statistics.fmean(v), 3)  # noqa: E731
    return {"effective kinds": mean([choice.effective(v) for v in by.values()]), "different kinds": mean([len(set(v)) for v in by.values()]), "share of the most frequent kind": mean([Counter(v).most_common(1)[0][1] / len(v) for v in by.values()]),
            "different listed kinds": mean([len(set(listed[c])) for c in by]), "effective listed kinds": mean([choice.effective(listed[c]) for c in by]), "effective kinds over all categories": round(choice.effective(list(every.elements())), 1), "most frequent over all categories": every.most_common(5)}  # fmt: skip


@torch.no_grad()
def judge(d: choice.Data, settings: choice.Settings, arms: Mapping[str, choice.Arm], rule: choice.Rule, need) -> tuple[list[dict], dict, dict]:
    kept: dict = {}
    rows = choice.answer_all(d, settings, arms, rule, need, kept)
    linear, found = choice.mapped(d)[1], {}
    for split in choice.SPLITS:
        at = torch.tensor(d.of(split, settings.judged), device=d.device)
        rows += choice.answers(d, relations.LINEAR, "closed-form rule", "own prompt", split, at.tolist(), *rule(unit(linear[at])), 1, unit(linear[at]))
        found[split] = choice.located(d, {"linear map": (at, unit(linear[at]))} | {arm: (w, unit(x.mean(1))) for (arm, s, prompt), (w, x) in kept.items() if s == split and prompt == "own prompt"}, split)
    return rows, found, kept


def describe(d: choice.Data, rows: Sequence[Mapping], names: Collection[str], settings: choice.Settings) -> dict:
    out: dict = defaultdict(dict)
    for arm in names:
        for split in choice.SPLITS:
            own = [r for r in rows if r["arm"] == arm and r["split"] == split and r["prompt"] == "own prompt" and r["reading"] == "trained reader"]
            if own:
                share = lambda f, own=own: round(statistics.fmean(map(f, own)), 4)  # noqa: E731
                out[arm][split] = {
                    "before the reader": {"nearest is listed": share(lambda r: r["code listed"]), "listed and never trained": share(lambda r: r["code listed"] and not r["code trained"]), "nearest is a trained kind": share(lambda r: r["code trained"]), "ratio": round(statistics.median(r["code ratio"] for r in own), 4), "ratio at most 0.5": share(lambda r: r["code ratio"] <= 0.5), "ratio at most 0.75": share(lambda r: r["code ratio"] <= settings.limit)} | concentration(own, d, "code kind"),
                    "after the reader": {"nearest is listed": share(lambda r: r["clean listed"]), "listed and never trained": share(lambda r: r["clean listed"] and not r["clean trained"]), "nearest is a trained kind": share(lambda r: r["clean trained"]), "listed and clear": share(lambda r: r["clean listed"] and r["clean ratio"] <= settings.limit), "ratio": round(statistics.median(r["clean ratio"] for r in own), 4)} | concentration(own, d, "clean kind"),
                }  # fmt: skip
    return out


def train(args, settings: choice.Settings) -> int:
    clock = learned_feedback.Clock(args.out / "time.json", "teacher", args.minutes, args.reserve)
    device = torch.device(args.device)
    if (args.out / "result.json").exists():
        raise SystemExit("this folder holds an earlier result")
    if json.loads(args.gate.read_text("utf-8"))["gate"]["verdict"] != "passed":
        raise SystemExit("the gate did not pass, so nothing trains")
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
    result: dict = {"code": generate.code_state(contract.ROOT), "status": "exploratory", "limit in minutes": args.minutes, "stopped": None, "seconds": {}}
    last = [clock.elapsed()]

    def log(text: str) -> None:
        now = clock.elapsed()
        result["seconds"][text] = round(now - last[0], 1)
        last[0], result["total seconds"] = now, round(now, 1)
        if device.type == "cuda":
            result["peak allocated gb"] = max(result.get("peak allocated gb", 0), round(torch.cuda.max_memory_allocated() / 1e9, 2))
        (args.out / "result.json").write_text(json.dumps(result, indent=1, ensure_ascii=False) + "\n", "utf-8")
        (args.out / "progress.txt").write_text(f"{now:.0f} s: {text}\n")
        clock.write()
        print(f"{now:.0f} s: {text}", flush=True)

    def record(row: dict) -> None:
        with (args.out / "curve.jsonl").open("a") as f:
            f.write(json.dumps(row) + "\n")

    def store(rows: Sequence[Mapping], name: str) -> None:
        with gzip.open(args.out / name, "wt") as f:
            json.dump(rows, f, ensure_ascii=False)

    try:
        s, bank, relative, x = choice.stored(args)
        d = choice.Data(s, bank, relative, x, device)
        rule = choice.Rule(d, d.x, 0.1)
        held = torch.load(args.teacher, weights_only=True, map_location=device)
        if held["gain"].shape[0] != len(d.rows):
            raise ValueError("the teacher and the training prompts differ")
        table = cumulative(d, held["gain"], held["token"])
        log("loaded")
        result["complete path"] = choice.complete_path(d, settings, [LISTED], rule, clock.need, record)[LISTED]
        log("complete path checked")
        if not result["complete path"]["passed"] and not args.go_on:
            result["stopped"] = "exact kinds do not pass the path behind the selector"
            log("end")
            return 0
        make = lambda name, d, settings, steps: TaughtArm(d, settings, steps, *table) if name == TAUGHT else choice.Arm(name, d, settings, steps)  # noqa: E731
        arms, result["timing of the arms"] = choice.fit_arms(d, settings, [LISTED, TAUGHT], lambda: clock.left(clock.reserve), clock.need, log, record, make)
        result["looks"] = {k: choice.choose(d, settings, a, record) for k, a in arms.items()}
        log("looks chosen on dev")
        for name in ("best", "last"):
            if name == "last":
                for a in arms.values():
                    a.take(max(a.kept), max(a.kept))
            torch.save({k: {"selector": a.choice.average.copy.state_dict(), "reader": a.reader.average.copy.state_dict()} for k, a in arms.items()}, args.out / f"arms-{name}.pt")
            rows, found, kept = judge(d, settings, arms, rule, clock.need)
            torch.save({k: (w.cpu(), x.half().cpu()) for k, (w, x) in kept.items()}, args.out / f"codes-{name}.pt")
            store(rows, f"answers-{name}.json.gz")
            result[name] = {"category found": found, "answers": describe(d, rows, arms, settings)}
            log(f"{name} look judged")
    except learned_feedback.OutOfTime:
        result["stopped"] = "the time limit"
    log("end")
    return 0


# The reading


def fresh(entries: Sequence[Mapping], read: Collection[int], used: Collection[int]) -> list[int]:
    """Unseen categories that no reading of kinds and no picture used."""
    return [c for c, e in enumerate(entries) if e["split"] in ("near", "far") and c not in read and c not in used]


def draw(answers: Sequence[Mapping], entries: Sequence[Mapping], chosen: Collection[int], seed: int = 20251226) -> tuple[list[dict], list[str]]:
    """Pairs of a category and a kind without the arm. Every listed kind of a small sample controls the reader of the pairs."""
    g, rows = random.Random(seed), []
    for r in answers:
        if r["category"] in chosen and r["prompt"] == "own prompt":
            if r["arm"] in (LISTED, TAUGHT) and r["reading"] == "trained reader" and r["seed"] < SEEDS:
                rows += [{"category": r["category"], "arm": r["arm"], "seed": r["seed"], "view": v, "kind": r[k], "trained": r[t]} for v, k, t in (("code", "code kind", "code trained"), ("state", "clean kind", "clean trained"))]
            elif r["arm"] == relations.LINEAR:
                rows.append({"category": r["category"], "arm": "linear map", "seed": 0, "view": "code", "kind": r["code kind"], "trained": r["code trained"]})
            elif (r["arm"], r["reading"]) == ("perfect choice", "exact states") and r["seed"] < 2:
                rows.append({"category": r["category"], "arm": "listed", "seed": r["seed"], "view": "state", "kind": r["kind"], "trained": r["trained"]})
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


def reading(rows: Sequence[Mapping], label: Mapping[tuple[int, str], str]) -> dict:
    """The primary result is the code, before any reader."""
    each: dict = defaultdict(lambda: defaultdict(list))
    for r in rows:
        each[r["arm"], r["view"]][r["category"]].append((label[r["category"], r["kind"]], r["kind"], r["trained"]))
    share = lambda v, wanted: statistics.fmean(x in wanted for x, _, _ in v)  # noqa: E731
    valid = lambda v: [k for x, k, _ in v if x == "V"]  # noqa: E731
    measures = {
        "valid": lambda v: share(v, "V"), "sibling": lambda v: share(v, "S"), "contradiction": lambda v: share(v, "X"), "associated": lambda v: share(v, relations.ASSOCIATED), "unrelated": lambda v: share(v, "U"),
        "different valid kinds": lambda v: float(len(set(valid(v)))), "effective valid kinds": lambda v: choice.effective(valid(v)), "effective kinds": lambda v: choice.effective([k for _, k, _ in v]), "share of the most frequent kind": lambda v: Counter(k for _, k, _ in v).most_common(1)[0][1] / len(v),
        "valid and never trained": lambda v: statistics.fmean(x == "V" and not t for x, _, t in v),
    }  # fmt: skip
    out: dict = {f"{arm}, {view}": {"categories": len(by)} | {n: relations.interval([f(v) for _, v in sorted(by.items())]) for n, f in measures.items()} for (arm, view), by in each.items()}
    for view in ("code", "state"):
        a, b = each[TAUGHT, view], each[LISTED, view]
        out[f"teacher - lists, {view}"] = {n: relations.interval([f(a[c]) - f(b[c]) for c in sorted(a)]) for n, f in measures.items()}
    return out | {"verdict": conclude(out["teacher - lists, code"]["valid"], out[f"{TAUGHT}, code"]["effective valid kinds"][0], out[f"{LISTED}, code"]["effective valid kinds"][0])}


def conclude(valid: Sequence[float], own: float, base: float) -> str:
    """``valid``: difference of the valid share with its interval. ``own``, ``base``: effective number of valid kinds."""
    if valid[1] > 0:
        return "more valid kinds" if own >= 0.9 * base else "more valid answers, but fewer kinds"
    return "worse" if valid[2] < 0 else "no difference shown"


# The teacher's own choices

UNSEEN, SEEN, DRAWS = 30, 40, 3  # categories of each unseen split, training categories, draws of each


def places_of(entries: Sequence[Mapping], read: Collection[int], seed: int = 20251227) -> dict[str, list[int]]:
    """Unseen categories that hold earlier read answers of the flow and the linear map, and training categories."""
    g = random.Random(seed)
    out = {s: sorted(g.sample([c for c in sorted(read) if entries[c]["split"] == s], UNSEEN)) for s in ("near", "far")}
    return out | {"train": sorted(g.sample([c for c, e in enumerate(entries) if e["split"] == "train"], SEEN))}


def chosen_kinds(w: torch.Tensor, category: int) -> list[int]:
    return torch.multinomial(w.double(), DRAWS, replacement=True, generator=torch.Generator().manual_seed(category)).tolist()


def pairs_of_choices(chosen: Mapping[str, Sequence[str]], answers: Sequence[Mapping], entries: Sequence[Mapping], seed: int = 20251227) -> tuple[list[dict], list[str]]:
    """The draws of the teacher among answers of the flow, of the linear map and listed kinds. One order for all, no arm shown."""
    g, rows, spelled = random.Random(seed), [], {}
    # One spelling for each kind. The stored answers hold short forms, which would show the arm.
    for e in entries:
        for n in e["names"]:
            spelled.setdefault(teacher.key(n), n)
    written = lambda arm, kind: spelled[kind if arm in ("flow", "linear map") else teacher.key(kind)]  # noqa: E731
    code = {(r["arm"], r["category"], r["seed"]): r["code kind"] for r in answers if r["prompt"] == "own prompt" and r["reading"] == "closed-form rule" and r["arm"] in (LISTED, relations.LINEAR)}
    for c, kinds in sorted((int(c), k) for c, k in chosen.items()):
        split = entries[c]["split"]
        own = [("teacher", k) for k in kinds]
        if split != "train":
            own += [("flow", code[LISTED, c, s]) for s in g.sample(range(32), DRAWS)] + [("linear map", code[relations.LINEAR, c, 0])]
        own.append(("listed", g.choice(entries[c]["names"])))
        rows += [{"category": c, "split": split, "arm": a, "kind": written(a, k)} for a, k in own]
    kinds_of: dict[int, set[str]] = defaultdict(set)
    for r in rows:
        kinds_of[r["category"]].add(r["kind"])
    order, lines = sorted(kinds_of), []
    g.shuffle(order)
    for c in order:
        shown = sorted(kinds_of[c])
        g.shuffle(shown)
        lines.append(f"{c} {entries[c]['prompt']}: " + " | ".join(shown))
    return rows, lines


def judge_choices(rows: Sequence[Mapping], label: Mapping[tuple[int, str], str]) -> dict:
    each: dict = defaultdict(lambda: defaultdict(list))
    for r in rows:
        for part in {r["split"], "unseen" if r["split"] != "train" else "train"}:
            each[r["arm"], part][r["category"]].append(label[r["category"], r["kind"]])
    share = lambda v, wanted: statistics.fmean(x in wanted for x in v)  # noqa: E731
    groups = {"valid": "V", "sibling": "S", "contradiction": "X", "associated": relations.ASSOCIATED, "unrelated": "U"}
    out: dict = {f"{a}, {p}": {"categories": len(by), "pairs": sum(map(len, by.values()))} | {n: relations.interval([share(v, w) for v in by.values()]) for n, w in groups.items()} for (a, p), by in sorted(each.items())}
    gain = {a: relations.interval([share(v, "V") - share(each[a, "unseen"][c], "V") for c, v in each["teacher", "unseen"].items()]) for a in ("flow", "linear map")}
    return out | {"valid, teacher minus": gain, "verdict": usable(out["teacher, unseen"]["valid"][0], gain["flow"])}


def usable(valid: float, gain: Sequence[float]) -> str:
    """``gain``: valid share of the teacher minus the flow, with its interval."""
    if gain[1] <= 0 or valid < 1 / 3:
        return "the first-token teacher is too noisy as a source of targets"
    return "the teacher's choices are a better source than the present selector" if valid >= 0.5 else "better than the present selector, but mostly not valid"


def sources_of_teacher(args) -> tuple[choice.Data, learned_feedback.Bank, torch.Tensor, torch.Tensor, torch.Tensor]:
    """The stored data, the token table and the first token of every kind."""
    from transformers import AutoTokenizer

    s, bank, relative, x = choice.stored(args)
    d = choice.Data(s, bank, relative, x, torch.device("cpu"))
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
    first = {n: tokenizer(f" {name}").input_ids[0] for n, name in zip(bank.number.tolist(), s.names)}
    tokens, token = torch.tensor([first[k] for k in range(d.kinds)]).unique(return_inverse=True)
    return d, bank, relation_test.token_table(args.text_encoder), tokens, token


def choose(args) -> int:
    began = time.monotonic()
    d, bank, table, tokens, token = sources_of_teacher(args)
    entries = relations.load(relations.ENTRIES)
    s, places = d.s, places_of(entries, {r["category"] for r in relations.load(relations.FOLDER / "key.json")})
    values = log_probability(s.place[:, 0, loop.DEPTHS.index("end")], table, tokens)
    w = weights(lift(values, values[s.of("train")]), token, d.known)
    spelled = dict(zip(bank.number.tolist(), s.names))
    out = {"code": generate.code_state(contract.ROOT), "seconds": round(time.monotonic() - began, 1), "chosen": {c: [spelled[k] for k in chosen_kinds(w[c], c)] for own in places.values() for c in own}}
    (args.out / "choices.json").write_text(json.dumps(out, indent=0, ensure_ascii=False) + "\n", "utf-8")
    print(json.dumps({k: out[k] for k in ("code", "seconds")}))
    return 0


def teach(args) -> int:
    began = time.monotonic()
    d, _, table, tokens, token = sources_of_teacher(args)
    s = d.s
    folder = relations.FOLDER
    read = relations.join((folder / "blind.txt").read_text("utf-8").splitlines(), (folder / "letters.txt").read_text("utf-8").splitlines())
    sources = defaultdict(set)
    for r in relations.load(folder / "key.json"):
        sources[r["category"], r["kind"]].add(r["arm"])
    end = loop.DEPTHS.index("end")
    places = log_probability(s.place[:, 0, end], table, tokens)
    reference = places[s.of("train")]
    cases = judged(d, read, sources)
    out: dict = {"code": generate.code_state(contract.ROOT), "gate": gate(d, cases, lift(places, reference), token), "seconds": {"gate": round(time.monotonic() - began, 1)}}
    args.out.mkdir(parents=True, exist_ok=True)
    save = lambda: (args.out / "gate.json").write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n", "utf-8")  # noqa: E731
    save()
    print(json.dumps(out["gate"], indent=1), flush=True)
    states, rows = learned_feedback.contexts_of(s, s.of("train"), True)
    if [r.tolist() for r in rows] != [r.tolist() for r in d.rows]:
        raise ValueError("the training prompts have another order")
    gain = lift(log_probability(states[:, end], table, tokens), reference)
    torch.save({"gain": gain, "token": token}, args.out / "teacher.pt")
    out["identities"] = {"all kinds": identities(token, torch.ones(d.kinds, dtype=torch.bool)), "trained kinds": identities(token, d.known)}
    out["training prompts"] = taught(d, gain, token, len(learned_feedback.contexts_of(s, s.of("train"), False)[1]))
    out["seconds"]["all"] = round(time.monotonic() - began, 1)
    save()
    print(json.dumps({k: out[k] for k in ("identities", "training prompts", "seconds")}, indent=1, ensure_ascii=False))
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("gate", "train", "draw", "score", "choices", "draw-choices", "score-choices"))
    for name in ("base", "widths", "text-encoder", "tokenizer", "teacher", "gate"):
        parser.add_argument(f"--{name}", type=Path)
    parser.add_argument("--out", type=Path, default=FOLDER)
    parser.add_argument("--minutes", type=float, default=4.75, help="limit of the training, loading and evaluation included")
    parser.add_argument("--reserve", type=float, default=50, help="seconds that the training leaves for the evaluation")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--go-on", action="store_true", help="do not stop after a failed check. For tests on artificial data")
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    if args.command == "gate":
        return teach(args)
    if args.command == "train":
        return train(args, choice.load_plan())
    if args.command == "choices":
        return choose(args)
    if args.command == "draw-choices":
        rows, lines = pairs_of_choices(relations.load(args.out / "choices.json")["chosen"], relations.load(relations.ANSWERS), relations.load(relations.ENTRIES))
        (args.out / "blind-choices.txt").write_text("\n".join(lines) + "\n", "utf-8")
        (args.out / "key-choices.json").write_text(json.dumps(rows, indent=0, ensure_ascii=False) + "\n", "utf-8")
        return 0
    if args.command == "score-choices":
        label = relations.join(*((args.out / f"{n}-choices.txt").read_text("utf-8").splitlines() for n in ("blind", "letters")))
        found = judge_choices(relations.load(args.out / "key-choices.json"), label)
        (args.out / "score-choices.json").write_text(json.dumps(found, indent=1) + "\n", "utf-8")
        print(json.dumps(found, indent=1))
        return 0
    if args.command == "draw":
        entries = relations.load(relations.ENTRIES)
        read = {r["category"] for r in relations.load(relations.FOLDER / "key.json")} | {json.loads(x)["category"] for x in (FOLDER.parent / "krea2-reader-control" / "relations.jsonl").read_text("utf-8").splitlines()}
        rows, lines = draw(relations.load(args.out / "answers-best.json.gz"), entries, fresh(entries, read, {c for c, e in enumerate(entries) if e["prompt"] in PICTURED}))
        (args.out / "blind.txt").write_text("\n".join(lines) + "\n", "utf-8")
        (args.out / "key.json").write_text(json.dumps(rows, indent=0) + "\n", "utf-8")
        return 0
    label = relations.join((args.out / "blind.txt").read_text("utf-8").splitlines(), (args.out / "letters.txt").read_text("utf-8").splitlines())
    found = reading(relations.load(args.out / "key.json"), label)
    (args.out / "score.json").write_text(json.dumps(found, indent=1) + "\n", "utf-8")
    print(json.dumps(found, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
