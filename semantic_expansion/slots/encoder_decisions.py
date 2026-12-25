"""Can one fixed map follow the encoder's own choice if it is fitted on choices that the encoder made itself?

``prepare``: the stored map from states to codes, as tensors. CPU.
``collect``: the only step with the encoder, on the GPU. States before the answer, the complete answers, and the states of these answers as conditioning.
``fit``: closed-form fits and their codes for the saved evaluation states. CPU.
``blind`` and ``judge``: letters for new answers, then the values, with the rules of ``encoder_translation``. CPU.
Generated answers are training targets and a judgment. The maps read encoder states only.
Protocol: ``docs/experiments/krea2-encoder-decisions.md``.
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

import numpy as np
import torch

from semantic_expansion import contract, generate
from semantic_expansion.slots import choice as selectors
from semantic_expansion.slots import encoder_choice as choice
from semantic_expansion.slots import encoder_sites as sites
from semantic_expansion.slots import encoder_translation as before
from semantic_expansion.slots import learned_feedback, loop, neutral, relations, residual
from semantic_expansion.slots.selection import unit

PLAN = contract.ROOT / "experiments" / "encoder-decisions.json"
FOLDER = contract.ROOT / "results" / "krea2-encoder-decisions"
LATE, FINAL, ALL, WORD = "layers 32 and 35", "final state", "layers 32, 35 and final state", "first token and generic state"
OWN, OWN_EVEN, OWN_FINAL, OWN_ALL, WITH_NAMES = DIRECT = ("own choices, not balanced", "own choices", "own choices, final state", "own choices, three states", "own choices and named requests")
FIRST, FIRST_PLUS = DIAGNOSIS = ("first token, own choices", "first token and generic state, own choices")
SPLIT, CHANGE, CENTERED = "generic state and change", "change to change", "differences inside a category"
EXACT_START = ", exact start"
OLD = ("layers 32 and 35, linear", "first token, linear", "first token and generic state, linear")


# Before the run


def prepare(args, sizes: tuple[int, int] = (192, 320)) -> dict:
    d = selectors.Data(*selectors.stored(args), torch.device("cpu"))
    way = neutral.Compression(d, sizes)
    torch.save({"mean": way.codes.mean, "basis": way.codes.basis, "turn": way.turn, "state mean": d.s.mean, "state std": d.s.std}, args.out / "compression.pt")
    return {"largest error of the rebuilt compression": round(way.error, 5), "passed": way.error < 0.01}


class Coder:
    """Fused states of the rows of a name to its code, as for the stored codes."""

    def __init__(self, saved: Mapping, device):
        self.codes, self.turn = loop.Codes(saved["mean"].to(device), saved["basis"].to(device)), saved["turn"].to(device)
        self.mean, self.std = saved["state mean"].to(device), saved["state std"].to(device)

    def __call__(self, states: torch.Tensor, counts: torch.Tensor) -> torch.Tensor:
        real = torch.arange(states.shape[1], device=states.device) < counts.to(states.device)[:, None]
        small = torch.float16 if states.device.type == "cuda" else torch.float32
        return unit(self.codes(loop.Codes.pool((((states - self.mean) / self.std) * real[..., None]).to(small), counts)) @ self.turn)


def spelled(answer: str, names: Mapping[tuple[str, ...], str]) -> str:
    """An answer as a name of the stored lists: their spelling if they hold it, else small letters without article and period."""
    words = choice.plain(answer)
    if words in names:
        return names[words]
    text = " ".join(answer.strip().strip(".").lower().split())
    return next((text[len(a) :] for a in ("a ", "an ", "the ") if text.startswith(a) and len(text) > len(a)), text)


class Reader(before.Reader):
    """Also keeps the final normalized state, which the output matrix reads, and the tokens of each answer."""

    @torch.no_grad()
    def decide(self, ids: torch.Tensor, points: Sequence[int], change: tuple, steps: int) -> dict:
        seen: dict = {}

        def call(p, x):
            y = (x.float() + change[1][..., None] * change[2][:, None]).to(x.dtype) if p == change[0] else None
            if p in points:
                seen[p] = (x if y is None else y)[:, -1]
            return y

        hooks = self._points(sorted({*points, change[0]}), call)
        try:
            out = self.model(input_ids=ids, use_cache=steps > 0)
        finally:
            for h in hooks:
                h.remove()
        last = out.last_hidden_state[:, -1]
        logits = self._logits(last)
        found = {"states": torch.stack([*(seen[p] for p in points), last], 1).half().cpu(), "first": logits.argmax(-1).cpu()}
        if steps:
            tokens, log = self._write(logits, out.past_key_values, steps)
            found |= {"tokens": tokens, "log": log}
        return found

    def _write(self, logits, cache, steps: int) -> tuple[torch.Tensor, torch.Tensor]:
        """The most likely tokens, ``-1`` behind the end, and the log probability of the whole answer with its end, or minus infinity without one."""
        total, open_, said = torch.zeros(len(logits), device=self.device), torch.ones(len(logits), dtype=torch.bool, device=self.device), []
        for k in range(steps):
            log = logits.log_softmax(-1)
            token = log.argmax(-1)
            stop = torch.isin(token, self.ends)
            total = total + torch.where(stop, log[:, self.ends].logsumexp(-1), log.gather(1, token[:, None])[:, 0]) * open_
            said.append(torch.where(open_ & ~stop, token, -1))
            open_ = open_ & ~stop
            if k == steps - 1 or not open_.any():
                break
            out = self.model(input_ids=token[:, None], past_key_values=cache, use_cache=True)
            cache, logits = out.past_key_values, self._logits(out.last_hidden_state[:, -1])
        out = torch.full((len(total), steps), -1)
        out[:, : len(said)] = torch.stack(said, 1).cpu()
        return out, total.masked_fill(open_, -torch.inf).cpu()

    def place(self, prompts: Sequence[str]) -> tuple[torch.Tensor, torch.Tensor]:
        spans = [self.spans(None, p) for p in prompts]
        ids, at = torch.tensor([s[0] for s in spans], device=self.device), torch.zeros((len(prompts), len(spans[0][0])), device=self.device)
        for i, s in enumerate(spans):
            at[i, list(s[2])] = 1
        return ids, at

    def norms(self, ids: torch.Tensor, at: torch.Tensor, point: int) -> torch.Tensor:
        found: list = []
        self.last(ids, (), look=(point, lambda x: found.append((x.float().norm(dim=-1) * at).sum(1) / at.sum(1))))
        return found[0]


def pushes(plan, category: int, width: int) -> torch.Tensor:
    """New directions for every category, so that no direction can stand for a kind."""
    return unit(torch.randn(plan["seeds"], width, generator=torch.Generator().manual_seed(plan["seed"] * 1000 + category)))


def batches(site: Reader, categories: Sequence[int], entries, rows: int, most: int, seed: int) -> list[list[int]]:
    by, out = defaultdict(list), []
    for c in categories:
        by[len(site.ids(site.request(entries[c]["prompt"])))].append(c)
    size = max(1, most // rows)
    for own in by.values():
        out += [own[k : k + size] for k in range(0, len(own), size)]
    random.Random(seed).shuffle(out)
    return out


def targets(second: loop.SecondPass, code: Coder, prompts: Sequence[str], names: Sequence[str], need: Callable[[], bool], batch: int = 256) -> dict | None:
    """States of ``<prompt>, <name>`` in the image template: the 12 layers that Krea 2 reads, the fused states, and the code. Only the rows of the name."""
    ids = []
    for p, n in zip(prompts, names):
        head, whole = second.own_ids(f"{p},"), second.own_ids(f"{p}, {n}")
        ids.append(whole[len(head) :] if whole[: len(head)] == head else [])
    good = [i for i, x in enumerate(ids) if x]
    counts, codes = torch.tensor([len(x) for x in ids]), torch.zeros(len(ids), code.turn.shape[1])
    taps, states = [None] * len(ids), [None] * len(ids)
    order = sorted(good, key=lambda i: len(ids[i]))
    for k in range(0, len(order), batch):
        if not need():
            return None
        part = order[k : k + batch]
        n = counts[part]
        rows = torch.zeros(len(part), int(n.max()), second.table.shape[1], device=second.device)
        for j, i in enumerate(part):
            rows[j, : len(ids[i])] = second.table[ids[i]].float()
        found = second.taps([f"{prompts[i]}," for i in part], rows)
        state = second.fuse(found)
        real = (torch.arange(rows.shape[1]) < n[:, None])[..., None].to(state)
        codes[part] = code(state * real, n).cpu()
        found, state = found.half().cpu(), state.half().cpu()
        for j, i in enumerate(part):
            taps[i], states[i] = found[j, : len(ids[i])], state[j, : len(ids[i])]
    return {"counts": counts, "codes": codes, "taps": torch.cat([taps[i] for i in good]), "states": torch.cat([states[i] for i in good]), "tokens of the names": [torch.tensor(x) for x in ids]}


def collect(args, plan, entries, hidden: set[int]) -> int:
    clock, old_plan = choice.Clock(args.started or time.time(), args.seconds), args.old_plan
    if (args.out / "decisions.pt").exists():
        raise SystemExit("this folder holds an earlier result")
    load = lambda folder, n: torch.load(folder / n, weights_only=True, map_location="cpu")  # noqa: E731
    stored, saved, compression = load(args.before, "prepared.pt"), load(args.before, "seeded.pt"), load(args.out, "compression.pt")
    parts = before.groups_of(stored, entries, old_plan)
    judged = [c for c in saved if c in set(parts[before.UNSEEN]) | set(parts[before.HELD])]
    train = [c for c in parts[before.FITTED] + parts[before.HELD] if c not in set(judged)]
    if (set(train) | set(judged) | set(stored["category"].tolist())) & hidden:
        raise SystemExit("a reserved category would be read")
    result: dict = {"code": generate.code_state(contract.ROOT), "limit in seconds, from the start of the process": args.seconds, "stopped": None, "training categories planned": len(train), "seconds": {}}

    def log(text: str) -> None:
        result["seconds"][text] = round(clock.elapsed(), 1)
        if args.device == "cuda":
            result["peak allocated gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
        (args.out / "run.json").write_text(json.dumps(result, indent=1) + "\n", "utf-8")
        print(f"{clock.elapsed():.0f} s: {text}", flush=True)

    log("started")
    encoder = args.reader(args)
    site, second, code = Reader(encoder.model, encoder.tokenizer), loop.SecondPass(encoder), Coder(compression, encoder.device)
    site.wording = sites.WORDINGS[old_plan["wording"]]
    log("encoder loaded")
    # A known name must pass the complete way to its stored code before anything else is read.
    some = random.Random(plan["seed"]).sample(range(len(stored["names"])), min(plan["check_names"], len(stored["names"])))
    first = lambda c: learned_feedback.wordings(entries[c]["prompt"])[0]  # noqa: E731
    with torch.no_grad():
        known = targets(second, code, [first(int(stored["category"][i])) for i in some], [stored["names"][i] for i in some], lambda: True)
    close = (known["codes"] * stored["codes"][some].float()).sum(1)
    result["stored names read again"] = {"names": len(some), "mean cosine": round(float(close.mean()), 5), "lowest": round(float(close.min()), 5), "passed": float(close.mean()) >= plan["check_cosine"]}
    if not result["stored names read again"]["passed"]:
        result["stopped"] = "the way to the codes does not repeat stored codes"
        log("end")
        return 1
    log("stored names read again")

    points, point, longest = old_plan["points"], old_plan["site"], 0.0

    def run(part: Sequence[int], ways: Mapping[int, torch.Tensor], steps: int) -> dict:
        """``ways``: for each category the rows to add, in units of the usual length there. The first row is zero."""
        ids, at = site.place([entries[c]["prompt"] for c in part])
        norm, rows = site.norms(ids, at, point), len(ways[part[0]])
        delta = torch.cat([ways[c].to(site.device) * n for c, n in zip(part, norm)])
        found = site.decide(ids.repeat_interleave(rows, 0), points, (point, at.repeat_interleave(rows, 0), delta), steps)
        return {c: {k: v[i * rows : (i + 1) * rows].clone() for k, v in found.items()} for i, c in enumerate(part)}

    width = site.table.shape[1]
    zero = torch.zeros(1, width)
    fixed, again = before.pushes(old_plan, width), {}
    for part in batches(site, judged, entries, len(fixed) + 1, plan["rows_in_a_batch"], plan["seed"]):
        again |= run(part, {c: torch.cat([zero, fixed * saved[c]["strength"]]) for c in part}, 0)
    same = [int((again[c]["first"] == saved[c]["first"]).sum()) for c in again]
    cos = torch.cat([torch.nn.functional.cosine_similarity(again[c]["states"][:, :2].float(), saved[c]["states"].float(), dim=-1) for c in again])
    result["evaluation states read again"] = {"categories": len(again), "same first token": round(sum(same) / sum(len(saved[c]["first"]) for c in again), 5), "mean cosine": round(float(cos.mean()), 5), "lowest": round(float(cos.min()), 5)}
    torch.save({c: {"final": r["states"][:, 2]} for c, r in again.items()}, args.out / "final.pt")
    log(f"final states of {len(again)} evaluation categories")

    strength = torch.tensor([plan["strengths"][s % len(plan["strengths"])] for s in range(plan["seeds"])])[:, None]
    made: dict = {}
    for part in batches(site, train, entries, plan["seeds"] + 1, plan["rows_in_a_batch"], plan["seed"] + 1):
        # The states of the answers still have to be read.
        if clock.left() < 1.5 * longest + args.reserve:
            result["stopped"] = "the time limit, in the collection"
            break
        began = time.time()
        made |= run(part, {c: torch.cat([zero, pushes(plan, c, width) * strength]) for c in part}, plan["answer_tokens"])
        longest = max(longest, time.time() - began)
    log(f"own choices of {len(made)} training categories")
    texts = {c: [site.tokenizer.decode([t for t in row if t >= 0]) if p > -torch.inf else None for row, p in zip(r["tokens"].tolist(), r["log"].tolist())] for c, r in made.items()}
    torch.save({"states": torch.stack([r["states"] for r in made.values()]), "categories": list(made), "first": torch.stack([r["first"] for r in made.values()]), "tokens": torch.stack([r["tokens"] for r in made.values()]), "log": torch.stack([r["log"] for r in made.values()]), "answers": list(texts.values())}, args.out / "decisions.pt")
    log("states saved")
    names = {choice.plain(n): n for n in stored["kind names"][::-1]}
    pairs = list(dict.fromkeys((c, spelled(a, names)) for c, own in [*((c, [a for a, _ in saved[c]["answers"]]) for c in judged), *texts.items()] for a in own if a and a != "<unfinished>" and choice.plain(a)))
    with torch.no_grad():
        found = targets(second, code, [first(c) for c, _ in pairs], [n for _, n in pairs], lambda: clock.left() > 6)
    if found is None:
        result["stopped"] = result["stopped"] or "the time limit, in the states of the answers"
    else:
        taps = found.pop("taps")
        torch.save({"pairs": [list(p) for p in pairs], **found}, args.out / "targets.pt")
        log(f"states of {len(pairs)} answers as conditioning")
        words = torch.cat([torch.stack([r["first"] for r in made.values()]).flatten(), *(saved[c]["first"] for c in saved)]).unique()
        torch.save({"tokens": words, "rows": site.table[words.to(site.device)].half().cpu()}, args.out / "tokens.pt")
        if clock.left() > 5:
            torch.save(taps, args.out / "taps.pt")
            log(f"their 12 layers saved, {len(taps)} rows")
    log("end")
    return 0


# Fits


def even(category: torch.Tensor, kind: torch.Tensor) -> torch.Tensor:
    """Every different answer of a category has the same total weight, however often it came."""
    _, pair, count = torch.stack([category, kind], 1).unique(dim=0, return_inverse=True, return_counts=True)
    return 1 / count[pair].double()


class Fit:
    """Weighted ridge regression with a mean, or without one (``center=False``) for differences."""

    def __init__(self, x: torch.Tensor, y: torch.Tensor, w: torch.Tensor, fold: torch.Tensor, folds: int, center: bool = True):
        self.x, self.y, self.w, self.fold, self.center, self.folds = x, y, w, fold, center, folds
        self.parts = []
        for k in range(folds):
            own = fold == k
            f, g, v = x[own], y[own], w[own][:, None]
            self.parts.append(((f * v).T @ f, (f * v).T @ g, (f * v).sum(0), (g * v).sum(0), v.sum()))

    def solve(self, without: int | None, ridges: Sequence[float]) -> dict[float, Callable]:
        use = [p for k, p in enumerate(self.parts) if k != without]
        square, cross, a, b, n = (sum(p[i] for p in use) for i in range(5))
        a, b = (a / n, b / n) if self.center else (torch.zeros_like(a), torch.zeros_like(b))
        square, cross = square / n - a[:, None] * a[None], cross / n - a[:, None] * b[None]
        ways = {r: before.solve(square, cross, r) for r in ridges}
        return {r: (lambda x, w=w: (x - a) @ w + b) for r, w in ways.items()}

    def choose(self, ridges: Sequence[float], score: Callable[[torch.Tensor, torch.Tensor], float]) -> tuple[float, float, Callable]:
        """``score(prediction, rows)`` in categories that a part of the fit did not see. The best weight, its score, and the fit on all rows."""
        total = {r: 0.0 for r in ridges}
        for k in range(self.folds):
            rows = (self.fold == k).nonzero()[:, 0]
            for r, way in self.solve(k, ridges).items():
                total[r] += score(way(self.x[rows]), rows) / self.folds
        best = max(total, key=lambda r: (total[r], r))
        return best, total[best], self.solve(None, (best,))[best]


def fit(args, plan, entries) -> dict:
    began, load = time.time(), lambda folder, n: torch.load(folder / n, weights_only=True, map_location="cpu")
    stored, saved, taught, judged, generic = (load(args.before, f"{n}.pt") for n in ("prepared", "seeded", "fit", "judged", "generic"))
    made, final, goal, words = (load(args.out, f"{n}.pt") for n in ("decisions", "final", "targets", "tokens"))
    known, parts = before.Known(stored, entries), before.groups_of(stored, entries, args.old_plan)
    names = {choice.plain(n): n for n in stored["kind names"][::-1]}
    at = {(c, n): i for i, (c, n) in enumerate(goal["pairs"]) if int(goal["counts"][i]) > 0}
    refs = stored["references"].float()

    # One row for each finished answer of a training category
    rows = [(i, s, at[c, spelled(a, names)]) for i, (c, own) in enumerate(zip(made["categories"], made["answers"])) for s, a in enumerate(own) if a and choice.plain(a) and (c, spelled(a, names)) in at]
    i, s, target = torch.tensor(rows).T
    states, base = made["states"][i, s].double(), made["states"][i, 0].double()
    category = torch.tensor(made["categories"])[i]
    identity = {}
    number = torch.tensor([identity.setdefault(choice.plain(goal["pairs"][t][1]), len(identity)) for t in target.tolist()])
    codes, first = goal["codes"][target].double(), made["first"][i, s]
    start = {int(c): t for c, k, t in zip(category, s, target) if int(k) == 0}
    started = torch.tensor([int(c) in start for c in category])
    c0 = goal["codes"][torch.tensor([start.get(int(c), 0) for c in category])].double()
    place = torch.zeros(int(words["tokens"].max()) + 1, dtype=torch.long)
    place[words["tokens"]] = torch.arange(len(words["tokens"]))
    fold = torch.zeros(len(entries), dtype=torch.long)
    mine = category.unique()
    fold[mine[torch.randperm(len(mine), generator=torch.Generator().manual_seed(plan["seed"]))]] = torch.arange(len(mine)) % plan["folds"]
    bank = unit(torch.zeros(len(identity), codes.shape[1], dtype=torch.float64).index_add_(0, number, codes))
    weight = even(category, number)

    # Evaluation states, saved by the test before, and their final states
    order = sorted(c for c in saved if c in final)
    size = args.old_plan["seeds"] + 1
    asked = torch.cat([torch.cat([saved[c]["states"], final[c]["final"][:, None]], 1) for c in order]).double()
    asked0 = torch.cat([asked[n * size : n * size + 1].expand(size, -1, -1) for n in range(len(order))])
    asked_first = torch.cat([saved[c]["first"] for c in order])

    def view(source: str, h, f, h0) -> list[torch.Tensor]:
        word = lambda: words["rows"][place[f]].double()  # noqa: E731
        return {LATE: lambda: [h[:, 0], h[:, 1]], FINAL: lambda: [h[:, 2]], ALL: lambda: [h[:, 0], h[:, 1], h[:, 2]], FIRST: lambda: [word()], WORD: lambda: [word(), h0[:, 1]]}[source]()

    result: dict = {"rows in the fit": len(rows), "categories": len(mine), "different answers": len(identity), "different answers inside categories": len(set(zip(category.tolist(), number.tolist()))), "fits": {}, "seconds": {}}
    raw: dict = {}

    def exact(own, w):
        return lambda y, r: float(((unit(y) @ bank.T).argmax(1).eq(own[r]).double() * w[r]).sum() / w[r].sum())

    def note(title: str, ridge: float, score: float, what: str) -> None:
        result["fits"][title] = {"ridge": ridge, what: round(score, 4)}
        result["seconds"][title] = round(time.time() - began, 1)
        print(f"{time.time() - began:.0f} s: {title}", flush=True)

    ways: dict = {}
    for title, source, w in ((OWN, LATE, torch.ones_like(weight)), (OWN_EVEN, LATE, weight), (OWN_FINAL, FINAL, weight), (OWN_ALL, ALL, weight), (FIRST, FIRST, weight), (FIRST_PLUS, WORD, weight)):
        x = view(source, states, first, base)
        scale = before.Scale(x)
        f = Fit(scale(x), codes, w, fold[category], plan["folds"])
        ridge, score, way = f.choose(plan["ridges"], exact(number, weight))
        ways[title] = (source, scale, way)
        raw[title] = way(scale(view(source, asked, asked_first, asked0)))
        note(title, ridge, score, "own answers right in categories left out, balanced")

    # Named requests of the earlier fit join, with half of the weight
    look = torch.tensor(taught["rows"])
    spell = load(args.before, "tokens.pt")["spellings"]
    good = torch.tensor([any(x[0] == t for x in spell[known.own[r]]) for r, t in zip(taught["rows"], taught["first"].tolist())])
    allowed = torch.tensor([c in set(made["categories"]) for c in stored["category"][look].tolist()])
    look, named = look[good & allowed], taught["states"][good & allowed].double()
    x = [torch.cat([named[:, k], states[:, k]]) for k in (0, 1)]
    w = torch.cat([torch.full((len(look),), 0.5 / len(look), dtype=torch.float64), 0.5 * weight / weight.sum()])
    scale = before.Scale(x)
    own = torch.cat([torch.full((len(look),), -1), number])
    f = Fit(scale(x), torch.cat([stored["codes"][look].double(), codes]), w, fold[torch.cat([stored["category"][look], category])], plan["folds"])
    only = lambda y, r: exact(number, weight)(y[own[r] >= 0], r[own[r] >= 0] - len(look))  # noqa: E731
    ridge, score, way = f.choose(plan["ridges"], only)
    ways[WITH_NAMES], raw[WITH_NAMES] = (LATE, scale, way), way(scale(view(LATE, asked, asked_first, asked0)))
    note(WITH_NAMES, ridge, score, "own answers right in categories left out, balanced")
    rate = lambda t: result["fits"][t]["own answers right in categories left out, balanced"]  # noqa: E731
    main = max(DIRECT, key=rate)

    # The change of the state
    source = FINAL if rate(OWN_FINAL) > rate(OWN_EVEN) else LATE
    result["main fit"], result["states of the difference maps"] = main, source
    x, x0 = view(source, states, first, base), view(source, base, first, base)
    q, q0 = view(source, asked, asked_first, asked0), view(source, asked0, asked_first, asked0)
    pair = [*x0, *(a - b for a, b in zip(x, x0))]
    scale = before.Scale(pair)
    f = Fit(scale(pair), codes, weight, fold[category], plan["folds"])
    ridge, score, way = f.choose(plan["ridges"], exact(number, weight))
    raw[SPLIT] = way(scale([*q0, *(a - b for a, b in zip(q, q0))]))
    note(SPLIT, ridge, score, "own answers right in categories left out, balanced")
    del f, pair
    spread = [a.std(0).clamp_min(1e-6) * (a.shape[1] * len(x)) ** 0.5 for a in x]
    move = lambda a, b: torch.cat([(p - r) / v for p, r, v in zip(a, b, spread)], 1)  # noqa: E731
    changed = started & (codes - c0).norm(dim=1).gt(1e-3)
    delta, asked_delta = move(x, x0), move(q, q0)
    along = lambda goal, w_, keep: lambda y, r: float((torch.nn.functional.cosine_similarity(y, goal[r], dim=1) * w_[r] * keep[r]).sum() / (w_[r] * keep[r]).sum())  # noqa: E731
    f = Fit(delta[started], (codes - c0)[started], weight[started], fold[category[started]], plan["folds"], False)
    ridge, score, way = f.choose(plan["ridges"], along((codes - c0)[started], weight[started], changed[started].double()))
    shift = {CHANGE: way(asked_delta)}
    note(CHANGE, ridge, score, "cosine of the predicted change in categories left out")
    # All balanced pairs of answers inside a category at once: the difference of every row to the balanced mean of its category
    total = torch.zeros(len(entries), dtype=torch.float64).index_add_(0, category, weight)
    middle = lambda v: (torch.zeros(len(entries), v.shape[1], dtype=torch.float64).index_add_(0, category, v * weight[:, None]) / total[:, None].clamp_min(1e-9))[category]  # noqa: E731
    dx, dy = delta - middle(delta), codes - middle(codes)
    several = dy.norm(dim=1).gt(1e-3)
    f = Fit(dx[several], dy[several], weight[several], fold[category[several]], plan["folds"], False)
    ridge, score, way = f.choose(plan["ridges"], along(dy[several], weight[several], torch.ones(int(several.sum()), dtype=torch.float64)))
    shift[CENTERED] = way(asked_delta)
    note(CENTERED, ridge, score, "cosine of the predicted change in categories left out")
    start_codes = torch.stack([goal["codes"][at[c, n]].double() if (n := spelled(saved[c]["answers"][0][0], names)) and (c, n) in at else torch.zeros(codes.shape[1], dtype=torch.float64) for c in order]).repeat_interleave(size, 0)
    guess = raw[main][torch.arange(len(order)).repeat_interleave(size) * size]
    for title, d in shift.items():
        raw[title], raw[title + EXACT_START] = guess + d, start_codes + d

    # Values for the judgment
    dump = lambda name, data: (args.out / name).write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")) + "\n", "utf-8")  # noqa: E731
    notes, sims, moved = {}, {}, {}
    # The answers of the evaluation categories with their own codes after their category
    truth = [[at.get((c, spelled(a, names))) if a != "<unfinished>" else None for a, _ in saved[c]["answers"]] for c in order]
    for title, y in raw.items():
        near = torch.cat([v @ refs.T for v in unit(y).float().split(2048)])
        value, best = near.topk(2, 1)
        away = (2 - 2 * value).clamp_min(0).sqrt()
        for n, c in enumerate(order):
            part, answers = slice(n * size, (n + 1) * size), [known.find(a, c) for a, _ in saved[c]["answers"]]
            some = sorted({k for k in answers if k is not None} | known.stored[c])
            notes.setdefault(str(c), {})[title] = {"nearest": best[part, 0].tolist(), "ratio": [round(v, 4) for v in (away[part, 0] / away[part, 1].clamp_min(1e-6)).tolist()], "rank": [None if k is None else int((v > v[k]).sum()) for v, k in zip(near[part], answers)], "length": [round(float(v), 3) for v in y[part].norm(dim=1)]}
            sims[f"{c}/{title}"] = near[part][:, some].half().numpy()
            t = truth[n]
            if t[0] is not None and not title.endswith(EXACT_START):
                goal_ = torch.stack([goal["codes"][j].double() if j is not None else torch.zeros(codes.shape[1], dtype=torch.float64) for j in t]) - goal["codes"][t[0]].double()
                cos = torch.nn.functional.cosine_similarity(y[part] - y[part][:1], goal_, dim=1)
                moved.setdefault(str(c), {})[title] = [round(float(v), 4) if j is not None and float(g.norm()) > 1e-3 else None for v, j, g in zip(cos, t, goal_)]
    dump("codes.json", notes)
    dump("moved.json", moved)
    np.savez_compressed(args.out / "near.npz", **sims)
    torch.save({"categories": order, **{t: v.half() for t, v in raw.items()}}, args.out / "codes.pt")
    result["length of the output of the main fit, median"] = round(float(raw[main].norm(dim=1).median()), 4)
    result["own rows of the fit"] = own_rows(ways[main], view(ways[main][0], states, first, base), number, bank, plan)
    dump("answers.json", [{"category": c, "answers": [[a, round(float(v), 4) if v > -torch.inf else 0.0] for a, v in zip(own, log.exp().tolist())], "kinds": [None if a is None else known.find(a, c) for a in own]} for c, own, log in zip(made["categories"], made["answers"], made["log"])])
    result["states"] = mismatch(entries, stored, known, taught, judged, generic, made, saved, order, parts, plan)
    result["seconds"]["end"] = round(time.time() - began, 1)
    (args.out / "fit.json").write_text(json.dumps(result, indent=1) + "\n", "utf-8")
    return result


def own_rows(way, x, number, bank, plan) -> dict:
    """What the map gives for rows it was fitted on: does it also average there?"""
    some = torch.randperm(len(number), generator=torch.Generator().manual_seed(1))[:3000]
    y = way[2](way[1](x)[some])
    value, at = (unit(y) @ bank.T).topk(2, 1)
    away = (2 - 2 * value).clamp_min(0).sqrt()
    return {"rows": len(some), "right answer": round(float(at[:, 0].eq(number[some]).float().mean()), 4), "clear": round(float((away[:, 0] / away[:, 1] <= 0.75).float().mean()), 4), "median length": round(float(y.norm(dim=1).median()), 4)}


def mismatch(entries, stored, known, taught, judged, generic, made, saved, order, parts, plan) -> dict:
    """Named and own states with the same answer, and the directions in which a choice moves the state. Layers 32 and 35, each scaled by its spread."""
    where = {(int(stored["category"][r]), known.own[r]): v for d in (taught, judged) for r, v in zip(d["rows"], d["states"])}
    base = {int(c): v[0] for c, v in zip(made["categories"], made["states"][:, :, :2])} | {c: saved[c]["states"][0] for c in order}
    spread = taught["states"][:4000].float().std(0).clamp_min(1e-6)
    flat = lambda v: (v.float() / spread).flatten(-2)  # noqa: E731
    out: dict = {}

    def pairs_of(source):
        found = []
        for c, own, v in source:
            by = defaultdict(list)
            for k, x in zip(own, v):
                if k is not None and (c, k) in where:
                    by[k].append(flat(x))
            found += [(c, k, torch.stack(x).mean(0), flat(where[c, k])) for k, x in by.items()]
        return found

    unseen = set(parts[before.UNSEEN])
    learn = pairs_of((int(c), [None if a is None else known.find(a, int(c)) for a in own], v[:, :2]) for c, own, v in zip(made["categories"], made["answers"], made["states"]))
    test = pairs_of((c, [known.find(a, c) for a, _ in saved[c]["answers"]], saved[c]["states"]) for c in order if c in unseen)
    middle_named = {}
    for (c, _), v in where.items():
        middle_named.setdefault(c, []).append(flat(v))
    middle_named = {c: torch.stack(v).mean(0) for c, v in middle_named.items()}
    for name, found in (("training categories", learn), ("unseen categories", test)):
        gap = torch.stack([a - b for *_, a, b in found])
        per = defaultdict(list)
        for (c, *_), g in zip(found, gap):
            per[c].append(g)
        mean, several = gap.mean(0), [torch.stack(v) for v in per.values() if len(v) > 1]
        inside = torch.cat([v - v.mean(0) for v in several]) if several else gap[:0]
        free = sum(len(v) - 1 for v in several)
        whole = float((gap**2).sum(1).mean())
        rest = float((inside**2).sum()) / max(free, 1)
        same = float((mean**2).sum())
        out[name] = {"pairs of one answer": len(found), "categories": len(per), "squared difference, same for all requests": round(same / whole, 4), "of the category": round(1 - same / whole - rest / whole, 4), "of the kind": round(rest / whole, 4), "squared distance of two named kinds of one category to their mean": round(float(np.mean([float(((flat(where[c, k]) - middle_named[c]) ** 2).sum()) for c, k, *_ in found])) / whole, 4)}
    # Can one map turn own states into named states? Differences to the unchanged request and to the mean named state
    a = torch.stack([x - flat(base[c]) for c, _, x, _ in learn]).double()
    b = torch.stack([y - middle_named[c] for c, *_, y in learn]).double()
    scale = (a.shape[1]) ** 0.5
    fold = {c: n % plan["folds"] for n, c in enumerate(sorted({x[0] for x in learn}))}
    f = Fit(a / scale, b, torch.ones(len(a), dtype=torch.float64), torch.tensor([fold[x[0]] for x in learn]), plan["folds"], False)
    ridge, _, way = f.choose(plan["ridges"], lambda y, r: float(torch.nn.functional.cosine_similarity(y, b[r], dim=1).mean()))
    turned = way(torch.stack([x - flat(base[c]) for c, _, x, _ in test]).double() / scale).float()
    right: dict = defaultdict(list)
    for (c, k, x, _), t in zip(test, turned):
        own = {j: flat(v) - middle_named[c] for (d, j), v in where.items() if d == c}
        if len(own) > 1:
            near = lambda v: max(own, key=lambda j: float(torch.nn.functional.cosine_similarity(v, own[j], dim=0))) == k  # noqa: E731, B023
            right["own state, difference to the unchanged request"].append(near(x - flat(base[c])))
            right["own state, difference to the mean named state"].append(near(x - middle_named[c]))
            right["the same after a fitted map"].append(near(t))
            right["by chance"].append(1 / len(own))
    out["nearest named state has the same kind, unseen categories"] = {"ridge": ridge, "answers": len(right["by chance"]), **{n: round(float(np.mean(v)), 4) for n, v in right.items()}}

    # Directions
    def basis(v):
        v = (v - v.mean(0)).double()
        w, u = torch.linalg.eigh(v @ v.T)
        return (v.T @ u[:, -plan["directions"] :] / w[-plan["directions"] :].clamp_min(1e-9).sqrt()).float()

    some = made["categories"][:1000]
    between = basis(torch.stack([flat(base[int(c)]) for c in some]))
    g = random.Random(plan["seed"])
    keys = [k for k in where if k[0] in set(some)]
    kinds = basis(torch.stack([flat(where[k]) - middle_named[k[0]] for k in g.sample(keys, min(3000, len(keys)))]))
    moves = {"seed changes the answer": [], "seed keeps the answer": []}
    for c in order:
        if c in unseen:
            words = [choice.plain(a) for a, _ in saved[c]["answers"]]
            for w, v in zip(words[1:], saved[c]["states"][1:]):
                moves["seed keeps the answer" if w == words[0] else "seed changes the answer"].append(flat(v) - flat(base[c]))
    out["change of the state by a seed, unseen categories"] = {}
    for name, v in moves.items():
        v = torch.stack(v)
        out["change of the state by a seed, unseen categories"][name] = {"seeds": len(v), "median length": round(float(v.norm(dim=1).median()), 3)} | {n: round(float(((v @ b_) ** 2).sum() / (v**2).sum()), 4) for n, b_ in (("share in the main directions between categories", between), ("share in the main directions between named kinds", kinds))}
    a, b = torch.stack([flat(base[int(c)]) for c in some]), torch.stack([flat(where[k]) - middle_named[k[0]] for k in keys[:3000]])
    out["change of the state by a seed, unseen categories"]["for comparison"] = {"differences between categories in the main directions between named kinds": round(float((((a - a.mean(0)) @ kinds) ** 2).sum() / ((a - a.mean(0)) ** 2).sum()), 4), "median distance of a category to the mean": round(float((a - a.mean(0)).norm(dim=1).median()), 3), "median distance of a named kind to the mean of its category": round(float(b.norm(dim=1).median()), 3), "share of a random vector": round(plan["directions"] / a.shape[1], 4)}
    return out


# Reading


def label_of(out: Path, entries) -> Callable:
    """Letters of the test before, with the letters of the new reading."""
    names, old = json.loads((before.FOLDER / "kinds.json").read_text("utf-8")), before.reader_of(before.FOLDER, entries)
    new, at = {}, {}
    if (out / "letters.txt").exists():
        for c, own in choice.read_labels(*((out / n).read_text("utf-8").splitlines() for n in ("blind.txt", "letters.txt")), entries).items():
            new |= {(c, k): v for k, v in own.items()}
    for i, n in enumerate(names):
        at.setdefault(choice.plain(n), i)

    def valid(c: int, text: str, kind: int | None) -> tuple[str, int | None]:
        found, words = old(c, text, kind), choice.plain(text)
        if found[0] == "?" and (c, words) in new:
            letter, name = new[c, words]
            return letter, at.get(choice.plain(name), kind)
        return found

    return valid


def blind(out: Path, plan, entries) -> list[str]:
    """New nearest kinds of the main fit and of the difference maps, and a random sample of answers of training categories, in one list."""
    names, codes, run, answers = json.loads((before.FOLDER / "kinds.json").read_text("utf-8")), *(json.loads((out / n).read_text("utf-8")) for n in ("codes.json", "fit.json", "answers.json"))
    valid = label_of(out, entries)
    unseen = {c for c in map(int, codes) if entries[c]["split"] != "train"}
    asked = [(c, names[k]) for c in unseen for a in (run["main fit"], CHANGE, CENTERED) for k in codes[str(c)][a]["nearest"]]
    pool = sorted({(r["category"], " ".join(choice.plain(a))) for r in answers for a, _ in r["answers"] if a and choice.plain(a) and choice.plain(a) not in choice.known(entries[r["category"]])})
    asked += random.Random(plan["seed"]).sample(pool, min(plan["sample"], len(pool)))
    texts = defaultdict(set)
    for c, a in asked:
        if valid(c, a, None)[0] == "?":
            texts[c].add(a)
    return choice.blind([{"category": c, "answers": sorted(v), "drawn": {}} for c, v in texts.items()], entries, plan["seed"])


def support(answers: Sequence[Mapping], entries, valid: Callable, level: float) -> dict:
    """How many decisions the fit has really seen. Listed answers are valid. The others count apart."""
    count, all_, sure_other, per, valid_sets, wide, common = Counter(), Counter(), Counter(), [], [], [], []
    for r in answers:
        c, own = r["category"], [None if a is None or not choice.plain(a) else choice.plain(a) for a, _ in r["answers"]]
        listed, start = choice.known(entries[c]), own[0]
        good, any_ = set(), set()
        for (_, p), w, k in zip(r["answers"], own, r["kinds"]):
            state = "no finished answer" if w is None else "listed for the category" if w in listed else "a name of another list" if k is not None else "in no list"
            count[state] += 1
            count["confident, " + state] += p >= level
            if w is None:
                continue
            all_[w] += 1
            if p >= level:
                any_.add(w)
                if w in listed:
                    good.add(w)
                if w != start:
                    sure_other[w] += 1
        seen = Counter(w for w in own if w is not None)
        if seen:
            common.append(seen.most_common(1)[0][1] / sum(seen.values()))
            per.append(len(seen))
        valid_sets.append(len(good))
        wide.append(len(any_))
    p = np.array(list(all_.values())) / max(sum(all_.values()), 1)
    return {
        "states": sum(len(r["answers"]) for r in answers), "categories": len(answers), "answers": dict(count), "different answers": len(all_), "effective number of answers": round(float(np.exp(-(p * np.log(p)).sum())), 1), "different confident answers other than the unchanged one": len(sure_other),
        "different answers of a category, mean": round(statistics.fmean(per), 3), "share of the most common answer of a category, mean": round(statistics.fmean(common), 3),
        "categories with confident listed answers, at least 2 / 3": [sum(v >= n for v in valid_sets) for n in (2, 3)], "categories with any confident answers, at least 2 / 3": [sum(v >= n for v in wide) for n in (2, 3)],
    }  # fmt: skip


def order_kept(sim: np.ndarray, at: Mapping[int, int], kinds: Mapping[int, int], part: Callable = lambda i, j: True) -> list[float]:
    """For two seeds with different kinds: does the difference of the codes point from one kind to the other? Every common start of the two codes cancels. Chance is one half."""
    by, out = defaultdict(list), []
    for i, k in kinds.items():
        by[k].append(i)
    order = sorted(by)
    for n, a in enumerate(order):
        for b in order[n + 1 :]:
            both = [(i, j) for i in by[a] for j in by[b] if part(i, j)]
            if both:
                out.append(float(np.mean([sim[i, at[a]] - sim[i, at[b]] > sim[j, at[a]] - sim[j, at[b]] for i, j in both])))
    return out


def detail(notes, near, moved, valid: Callable, seen: set, names, old_plan) -> dict:
    """Changed choices split by whether the fit saw their kind, and values without the start of the code."""
    rows, counts = defaultdict(list), Counter()
    for r in notes:
        c, p, at = r["category"], [v for _, v in r["answers"]], {k: i for i, k in enumerate(r["candidates"])}
        read = [valid(c, a, k) for (a, _), k in zip(r["answers"], r["kinds"])]
        kind = [k if k in at else None for _, k in read]
        sure = {i: kind[i] for i in range(1, len(p)) if p[i] >= old_plan["committed"] and read[i][0] == "V" and kind[i] is not None}
        other = [i for i in sure if kind[i] != kind[0] and choice.plain(r["answers"][i][0]) != choice.plain(r["answers"][0][0])]
        known = {k: choice.plain(names[k]) in seen for k in sure.values()}
        counts["changed confident choices, kind in the fit"] += sum(known[sure[i]] for i in other)
        counts["changed confident choices, kind not in the fit"] += sum(not known[sure[i]] for i in other)
        for a, e in r["codes"].items():
            sim, row = near[f"{c}/{a}"].astype(np.float32), {"category": c}
            for name, part in (("kind in the fit", [i for i in other if known[sure[i]]]), ("kind not in the fit", [i for i in other if not known[sure[i]]])):
                if part:
                    row[f"changed choice exact, {name}"] = float(np.mean([e["nearest"][i] == sure[i] for i in part]))
                    row[f"changed choice among the first five, {name}"] = float(np.mean([e["rank"][i] is not None and e["rank"][i] < 5 for i in part]))
            for name, some in (("direction between two choices", {i: k for i, k in sure.items()}), ("direction between two choices, kinds not in the fit", {i: k for i, k in sure.items() if not known[k]})):
                if found := order_kept(sim, at, some):
                    row[name] = float(np.mean(found))
            if found := order_kept(sim, at, sure, lambda i, j: r["first"][i] == r["first"][j]):  # noqa: B023
                row["direction between two choices, same first token"] = float(np.mean(found))
            cos = moved.get(str(c), {}).get(a)
            if cos:
                for name, part in (("cosine of the change, confident changed choice", other), ("cosine of the change, any changed answer", range(1, len(p)))):
                    if own := [cos[i] for i in part if cos[i] is not None]:
                        row[name] = float(np.mean(own))
            rows[a].append(row)
    return {"counts": dict(counts), "values, last number: categories": {a: {n: [*sites.interval([x[n] for x in v if n in x]), sum(n in x for x in v)] for n in dict.fromkeys(n for x in v for n in x if n != "category")} for a, v in rows.items()}}


def verdict(value: Mapping, gaps: Mapping, main: str, old_plan) -> dict:
    """The rule of the test before, and a separate comparison with the first token and the category."""
    first = before.verdict(value, gaps, main, 0.0, old_plan)["seeded"]
    names = ("two choices, both followed", "alternative, exact kind")
    against = {b: [gaps[b][n] for n in names] for b in (FIRST_PLUS, OLD[2], OLD[0])}
    reached = all(against[b][k][1] > -0.1 for b in (FIRST_PLUS, OLD[2]) for k in (0, 1))
    better = any(against[OLD[0]][k][1] > 0 for k in (0, 1))
    return {"seeded": first, "against the map from named requests": "better" if better else "not shown better", "against the first token and the category": "reaches it" if reached else "does not reach it"}


def judge(out: Path, plan, entries, old_plan) -> dict:
    load = lambda folder, n: json.loads((folder / n).read_text("utf-8"))  # noqa: E731
    names, old, codes, moved, run, answers = load(before.FOLDER, "kinds.json"), load(before.FOLDER, "seeded.json"), *(load(out, n) for n in ("codes.json", "moved.json", "fit.json", "answers.json"))
    near, valid, main = dict(np.load(before.FOLDER / "near.npz")) | dict(np.load(out / "near.npz")), label_of(out, entries), run["main fit"]
    notes = [{**r, "codes": {a: r["codes"][a] for a in (*OLD, before.ANCHOR)} | codes[str(r["category"])]} for r in old if str(r["category"]) in codes]
    seen = {choice.plain(a) for r in answers for a, _ in r["answers"] if a}
    found: dict = {"main fit": main, "support": support(answers, entries, valid, old_plan["committed"])}
    letters = Counter(v[0] for v in (choice.read_labels(*((out / n).read_text("utf-8").splitlines() for n in ("blind.txt", "letters.txt")), entries) if (out / "letters.txt").exists() else {}).values() for v in v.values())
    found["letters of the new reading, listed names included"] = dict(letters)
    pool = sorted({(r["category"], " ".join(choice.plain(a))) for r in answers for a, _ in r["answers"] if a and choice.plain(a) and choice.plain(a) not in choice.known(entries[r["category"]])})
    found["sample of answers outside the lists of their training category"] = dict(Counter(valid(c, a, None)[0] for c, a in random.Random(plan["seed"]).sample(pool, min(plan["sample"], len(pool))))) | {"of different answers": len(pool)}
    for p in dict.fromkeys(r["part"] for r in notes):
        own = [r for r in notes if r["part"] == p]
        kinds = {choice.plain(a) for r in own for a, _ in r["answers"]}
        found[p] = {"different answers there": len(kinds), "of these answers in the fit": len(kinds & seen), "main": before.judge_seeded(own, near, names, old_plan, main, valid), "detail": detail(own, near, moved, valid, seen, names, old_plan)}
        for a in (CHANGE, CENTERED):
            other = before.judge_seeded(own, near, names, old_plan, a, valid)
            found[p][f"random pairing and unchanged request, {a}"] = {n: {k: other["differences of the main fit"][n].get(k) for k in ("two choices, both followed", "alternative, exact kind")} for n in ("shuffled", "unchanged answer")}
    part = found[before.UNSEEN]["main"]
    return {"verdict": verdict(part["values, last number: categories"], part["differences of the main fit"], main, old_plan), **found}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("prepare", "collect", "fit", "blind", "judge"))
    for name in ("base", "widths", "before", "weights", "text-encoder", "tokenizer"):
        parser.add_argument(f"--{name}", type=Path)
    parser.add_argument("--out", type=Path, default=FOLDER)
    parser.add_argument("--seconds", type=float, default=160, help="limit from the start of the process, loading included")
    parser.add_argument("--reserve", type=float, default=35, help="seconds that the collection leaves for the states of the answers and for saving")
    parser.add_argument("--started", type=float, help="time at which the process was started, in seconds since 1970")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args(argv)
    args.reader, args.old_plan = learned_feedback.load_encoder, json.loads(before.PLAN.read_text("utf-8"))
    args.out.mkdir(parents=True, exist_ok=True)
    plan, entries = json.loads(PLAN.read_text("utf-8")), relations.load(relations.ENTRIES)
    if args.command == "prepare":
        found = prepare(args)
        print(json.dumps(found, indent=1))
        return 0 if found["passed"] else 1
    if args.command == "collect":
        return collect(args, plan, entries, residual.reserved(entries))
    if args.command == "fit":
        print(json.dumps(fit(args, plan, entries), indent=1))
        return 0
    if args.command == "blind":
        (args.out / "blind.txt").write_text("\n".join(blind(args.out, plan, entries)) + "\n", "utf-8")
        return 0
    found = judge(args.out, plan, entries, args.old_plan)
    (args.out / "score.json").write_text(json.dumps(found, indent=1, ensure_ascii=False) + "\n", "utf-8")
    print(json.dumps(found["verdict"], indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
