"""Does one fixed map turn the encoder's own choice into the code of a kind, and does the code follow a change of this choice?

``prepare``: stored codes, neutral references and the linear map from the prompt, without the reserved categories. CPU.
``measure``: the only step with the encoder, on the GPU. States of the last request row for named, generic and seeded requests.
``fit``: two closed-form fits (ridge, and ridge on fixed random features) and their codes. CPU, from saved states.
``blind`` and ``judge``: a reading of the answers without their source, then the values. CPU.
Names are training targets and a judgment here. The map itself reads encoder states only.
Protocol: ``docs/experiments/krea2-encoder-translation.md``.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

import numpy as np
import torch

from semantic_expansion import contract, generate
from semantic_expansion.slots import choice as selectors
from semantic_expansion.slots import encoder_choice as choice
from semantic_expansion.slots import encoder_sites as sites
from semantic_expansion.slots import knowledge, neutral, relations, residual
from semantic_expansion.slots.selection import unit

PLAN = contract.ROOT / "experiments" / "encoder-translation.json"
FOLDER = contract.ROOT / "results" / "krea2-encoder-translation"
UNSEEN, HELD, FITTED = "unseen categories", "training categories left out of the fit", "training categories in the fit"
WITHHELD = "withheld kinds of training categories in the fit"
L32, L35, BOTH, TOKEN, TOKEN_PLUS = INPUTS = ("layer 32", "layer 35", "layers 32 and 35", "first token", "first token and generic state")
LINEAR, CURVED = "linear", "random features"
FITS = (*((x, LINEAR) for x in INPUTS), *((x, CURVED) for x in (L35, BOTH, TOKEN_PLUS)))
ANCHOR = "linear map from the prompt"
STRATA = ("one token", "several tokens, first token unique", "first token shared", "two or more tokens shared")


def arm(source: str, fit: str) -> str:
    return f"{source}, {fit}"


# Stored codes, without the encoder


def prepare(args, plan, entries, hidden: set[int]) -> dict:
    d = selectors.Data(*selectors.stored(args), torch.device("cpu"))
    saved = torch.load(args.references, weights_only=True, map_location="cpu")
    open_ = torch.tensor([c not in hidden for c in d.category.tolist()])
    rows = open_.nonzero()[:, 0]
    if [e["prompt"] for e in entries] != [e.prompt for e in d.s.entries]:
        raise SystemExit("the stored categories are not those of this repository")
    refs = neutral.References(d, saved["kinds"], saved["codes"])
    right = refs.recover(d.x[rows], d.number[rows])["right"].float()
    found = {"rows": len(rows), "references": len(saved["kinds"]), "stored codes that find their own kind": round(float(right.mean()), 4)}
    found["passed"] = found["stored codes that find their own kind"] >= plan["rule"]["exact_codes"]
    place = unit(selectors.mapped(d)[1])
    place[sorted(hidden)] = 0
    keep = rows.tolist()
    torch.save({
        "names": [d.s.names[i] for i in keep], "category": d.category[rows], "number": d.number[rows], "used": d.used[rows], "codes": d.x[rows].half(),
        "kinds": saved["kinds"], "kind names": saved["names"], "references": saved["codes"].half(), "anchor": place.half(), "check": found,
    }, args.out / "prepared.pt")  # fmt: skip
    return found


def groups_of(stored: Mapping, entries, plan) -> dict[str, list[int]]:
    """Which category has which part. Drawn before anything is measured."""
    g, there = random.Random(plan["seed"]), set(stored["category"].tolist())
    train = [i for i, e in enumerate(entries) if e["split"] == "train" and i in there]
    held = sorted(g.sample(train, plan["held_out_categories"]))
    fitted = [c for c in train if c not in set(held)]
    n = plan["seeded_training_categories"]
    return {UNSEEN: [i for i, e in enumerate(entries) if e["split"] in ("near", "far") and i in there], HELD: held, FITTED: fitted, f"seeded, {HELD}": sorted(g.sample(held, min(n, len(held)))), f"seeded, {FITTED}": sorted(g.sample(fitted, min(n, len(fitted))))}


# Encoder


class Reader(sites.Sites):
    @torch.no_grad()
    def last(self, ids: torch.Tensor, points: Sequence[int], steps: int = 0, change: tuple[int, torch.Tensor, torch.Tensor] | None = None, look: tuple[int, Callable] | None = None) -> dict:
        """Requests of one length, ``(rows, length)``. ``change``: a point, the rows of each request to change ``(rows, length)``, and what to add ``(rows, width)``."""
        seen: dict = {}

        def call(p, x):
            y = None
            if change and p == change[0]:
                y = (x.float() + change[1][..., None] * change[2][:, None]).to(x.dtype)
            if look and p == look[0]:
                look[1](x if y is None else y)
            if p in points:
                seen[p] = (x if y is None else y)[:, -1].float()
            return y

        hooks = self._points(sorted({*points, *([change[0]] if change else []), *([look[0]] if look else [])}), call)
        try:
            out = self.model(input_ids=ids, use_cache=steps > 0)
        finally:
            for h in hooks:
                h.remove()
        logits = self._logits(out.last_hidden_state[:, -1])
        found = {"logits": logits}
        if points:
            found["states"] = torch.stack([seen[p] for p in points], 1).half().cpu()
        if steps:
            found["answers"] = self.greedy(logits, out.past_key_values, steps)
        return found

    def many(self, texts: Sequence[str], points: Sequence[int], steps: int, clock, reserve: float, batch: int = 384) -> dict | None:
        """The same for requests of any length, in groups of one length. ``None`` if the time ends."""
        ids, by = [self.ids(t) for t in texts], defaultdict(list)
        for i, x in enumerate(ids):
            by[len(x)].append(i)
        states, top, chance, answers = torch.zeros(len(ids), len(points), self.table.shape[1], dtype=torch.float16), torch.zeros(len(ids), dtype=torch.long), torch.zeros(len(ids)), [None] * len(ids)
        for own in by.values():
            for k in range(0, len(own), batch):
                if clock.left() < reserve:
                    return None
                part = own[k : k + batch]
                got = self.last(torch.tensor([ids[i] for i in part], device=self.device), points, steps)
                p, t = got["logits"].softmax(-1).max(-1)
                states[part], top[part], chance[part] = got["states"], t.cpu(), p.cpu()
                for i, a in zip(part, got.get("answers", ())):
                    answers[i] = a
        return {"states": states, "first": top, "chance of the first": chance, "answers": answers}


def pushes(plan, width: int) -> torch.Tensor:
    """One random direction of length 1 for each semantic seed, the same in every category."""
    return unit(torch.stack([torch.randn(width, generator=torch.Generator().manual_seed(plan["seed"] + s)) for s in range(plan["seeds"])]))


def seeded(site: Reader, prompts: Sequence[str], plan) -> list[dict]:
    """Categories whose requests have one length. Row 0 of each is unchanged. The strength gives the same mean change of the next token."""
    spans = [site.spans(None, p) for p in prompts]
    ids, count = torch.tensor([s[0] for s in spans], device=site.device), len(prompts)
    place = torch.zeros(ids.shape, device=site.device)
    for i, s in enumerate(spans):
        place[i, list(s[2])] = 1
    norm: list = []
    site.last(ids, (), look=(plan["site"], lambda x: norm.append((x.float().norm(dim=-1) * place).sum(1) / place.sum(1))))
    way, factors = pushes(plan, site.table.shape[1]).to(site.device), plan["factors"]
    zero = torch.zeros_like(way[:1])

    def run(each: Sequence[torch.Tensor], steps: int, points):
        rows = len(each[0])
        delta = torch.cat([v * n for v, n in zip(each, norm[0])])
        return site.last(ids.repeat_interleave(rows, 0), points, steps, (plan["site"], place.repeat_interleave(rows, 0), delta))

    few = way[: plan["calibration_seeds"]]
    p = run([torch.cat([zero, *(few * f for f in factors)])] * count, 0, ())["logits"].softmax(-1).view(count, 1 + len(factors) * len(few), -1)
    curve = [choice.divergence(x[1:], x[:1]).view(len(factors), len(few)).mean(1).tolist() for x in p]
    del p
    factor = [choice.factor_for(c, factors, min(plan["divergence"], max(c))) for c in curve]
    got = run([torch.cat([zero, way * f]) for f in factor], plan["answer_tokens"], plan["points"])
    share = got["logits"].softmax(-1).view(count, plan["seeds"] + 1, -1)
    out = []
    for i in range(count):
        at = slice(i * (plan["seeds"] + 1), (i + 1) * (plan["seeds"] + 1))
        out.append({"states": got["states"][at].clone(), "first": share[i].argmax(-1).cpu(), "answers": got["answers"][at], "strength": round(factor[i], 4), "curve": [round(v, 4) for v in curve[i]], "divergence": [round(v, 4) for v in choice.divergence(share[i], share[i][:1]).tolist()]})
    return out


def measure(args, plan, entries, hidden: set[int]) -> int:
    clock = choice.Clock(args.started or time.time(), args.seconds)
    if (args.out / "seeded.pt").exists():
        raise SystemExit("this folder holds an earlier result")
    stored = torch.load(args.out / "prepared.pt", weights_only=True, map_location="cpu")
    if set(stored["category"].tolist()) & hidden:
        raise SystemExit("the stored rows hold a reserved category")
    if not stored["check"]["passed"]:
        raise SystemExit("exact codes do not find their own kind")
    parts = groups_of(stored, entries, plan)
    result: dict = {"code": generate.code_state(contract.ROOT), "check of the stored codes": stored["check"], "limit in seconds, from the start of the process": args.seconds, "stopped": None, "seconds": {}}

    def log(text: str) -> None:
        result["seconds"][text] = round(clock.elapsed(), 1)
        if args.device == "cuda":
            result["peak allocated gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
        (args.out / "run.json").write_text(json.dumps(result, indent=1) + "\n", "utf-8")
        print(f"{clock.elapsed():.0f} s: {text}", flush=True)

    log("started")
    site = args.reader(args)
    site.wording = sites.WORDINGS[plan["wording"]]
    log("encoder loaded")

    def change(categories: Sequence[int], out: dict) -> bool:
        by, longest = defaultdict(list), 0.0
        for c in categories:
            by[len(site.ids(site.request(entries[c]["prompt"])))].append(c)
        for own in by.values():
            for k in range(0, len(own), 8):
                if clock.left() < 1.5 * longest + 4:
                    return False
                began = time.time()
                part = own[k : k + 8]
                out.update(zip(part, seeded(site, [entries[c]["prompt"] for c in part], plan)))
                longest = max(longest, time.time() - began)
        return True

    changed: dict = {}
    good = change(parts[UNSEEN], changed)
    torch.save(changed, args.out / "seeded.pt")
    log(f"seeded, {len(changed)} unseen categories")
    names, category, used = stored["names"], stored["category"].tolist(), stored["used"].tolist()
    ask = lambda i: site.request(f"{names[i]}, {entries[category[i]]['prompt']}")  # noqa: E731
    fitted, held, unseen = (set(parts[k]) for k in (FITTED, HELD, UNSEEN))
    rows = {"fit": [i for i, c in enumerate(category) if c in fitted and used[i]], "judged": [i for i, c in enumerate(category) if c in unseen or c in held and used[i] or c in fitted and not used[i]]}
    plain = parts[FITTED] + parts[HELD]
    # The table gives the baseline of the first token. No step of the translation reads it.
    keep = {"table rows": {}, "spellings": [[site.ids(s) for s in choice.spellings(n)] for n in stored["kind names"]]}
    for name, texts, steps in (("fit", [ask(i) for i in rows["fit"]], 0), ("judged", [ask(i) for i in rows["judged"]], plan["answer_tokens"]), ("generic", [site.request(entries[c]["prompt"]) for c in plain], 0)):
        got = site.many(texts, plan["points"], steps, clock, 4) if good else None
        good = got is not None
        if good:
            torch.save({"rows": rows.get(name, plain), **got}, args.out / f"{name}.pt")
            keep[name] = got["first"]
        log(f"{name}, {len(texts)} requests" + ("" if good else ", not finished"))
    if good:
        good = change(parts[f"seeded, {FITTED}"] + parts[f"seeded, {HELD}"], changed)
        torch.save(changed, args.out / "seeded.pt")
        log(f"seeded, {len(changed)} categories in total")
    tokens = torch.cat([*(keep[k] for k in ("fit", "judged", "generic") if k in keep), *(r["first"] for r in changed.values())]).unique()
    torch.save({"tokens": tokens, "rows": site.table[tokens.to(site.device)].half().cpu(), "spellings": keep["spellings"]}, args.out / "tokens.pt")
    if not good:
        result["stopped"] = "the time limit"
    log("end")
    return 0


# Two closed-form fits


class Scale:
    """Mean and spread of the fitted rows. Every part of the input gets the same total variance."""

    def __init__(self, parts: Sequence[torch.Tensor]):
        self.mean, self.std = [p.mean(0) for p in parts], [p.std(0).clamp_min(1e-6) for p in parts]

    def __call__(self, parts: Sequence[torch.Tensor]) -> torch.Tensor:
        return torch.cat([(p - m) / s / (p.shape[1] * len(parts)) ** 0.5 for p, m, s in zip(parts, self.mean, self.std)], 1)


class Features:
    """Cosines of fixed random directions, the usual approximation of a Gaussian kernel. ``width`` is relative to the median distance of two inputs."""

    def __init__(self, x: torch.Tensor, count: int, width: float, seed: int):
        g = torch.Generator().manual_seed(seed)
        a, b = x[torch.randint(len(x), (2, 2000), generator=g)]
        self.way = torch.randn(x.shape[1], count, generator=g, dtype=x.dtype) / (width * float((a - b).norm(dim=1).median()))
        self.shift = 2 * np.pi * torch.rand(count, generator=g, dtype=x.dtype)

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        return (2 / len(self.shift)) ** 0.5 * torch.cos(x @ self.way + self.shift)


def solve(square: torch.Tensor, cross: torch.Tensor, ridge: float) -> torch.Tensor:
    return torch.cholesky_solve(cross, torch.linalg.cholesky(square + (ridge * square.diagonal().mean() + 1e-12) * torch.eye(len(square), dtype=square.dtype)))


def fitted(f: torch.Tensor, y: torch.Tensor, fold: torch.Tensor, own: torch.Tensor, bank: torch.Tensor, plan) -> tuple[float, float, Callable]:
    """The ridge weight with the most right kinds in categories that a part of the fit did not see. ``bank`` holds codes of fitted kinds only."""
    middle = [(f[fold == k].sum(0), y[fold == k].sum(0), int((fold == k).sum())) for k in range(plan["folds"])]
    square = [f[fold == k].T @ f[fold == k] for k in range(plan["folds"])]
    cross = [f[fold == k].T @ y[fold == k] for k in range(plan["folds"])]

    def system(folds):
        n = sum(middle[k][2] for k in folds)
        a, b = sum(middle[k][0] for k in folds) / n, sum(middle[k][1] for k in folds) / n
        return (sum(square[k] for k in folds) - n * a[:, None] * a[None]) / n, (sum(cross[k] for k in folds) - n * a[:, None] * b[None]) / n, a, b

    right = {r: 0 for r in plan["ridges"]}
    for k in range(plan["folds"]):
        s, c, a, b = system([j for j in range(plan["folds"]) if j != k])
        x, goal = f[fold == k] - a, own[fold == k]
        for r in right:
            made = unit(x @ solve(s, c, r) + b).float()
            right[r] += sum(int((m @ bank.T).argmax(1).eq(g).sum()) for m, g in zip(made.split(2048), goal.split(2048)))
    best = max(right, key=lambda r: (right[r], r))
    s, c, a, b = system(range(plan["folds"]))
    w = solve(s, c, best)
    return right[best] / len(f), best, lambda x: unit((x - a) @ w + b).float()


class Known:
    """Names of all references. Of two kinds with one spelling, the first counts."""

    def __init__(self, stored: Mapping, entries):
        self.at = {}
        for i, n in enumerate(stored["kind names"]):
            self.at.setdefault(choice.plain(n), i)
        place = {int(k): i for i, k in enumerate(stored["kinds"].tolist())}
        self.own = [place[k] for k in stored["number"].tolist()]
        self.stored, self.listed = defaultdict(set), {}
        for c, k in zip(stored["category"].tolist(), self.own):
            self.stored[c].add(k)
        for c in self.stored:
            self.listed[c] = {choice.plain(n): self.at[choice.plain(n)] for n in entries[c]["names"] if choice.plain(n) in self.at}

    def find(self, answer: str, c: int) -> int | None:
        """The reference of an answer: the whole answer, or else a listed name inside it, such as ``Ribeye steak``."""
        if answer == "<unfinished>":
            return None
        whole = self.at.get(choice.plain(answer))
        return whole if whole is not None else knowledge.find(answer, self.listed.get(c, {}))


def stratum(own: Sequence[int], others: Sequence[Sequence[int]]) -> int:
    """How many first tokens of ``own`` stand in another name: 0, 1, or 2 and more. A name of one token is its own case."""
    if len(own) == 1:
        return 0
    if any(x[:2] == own[:2] for x in others if len(x) > 1):
        return 3
    return 2 if len(others) else 1


def fit(args, plan, entries) -> dict:
    load = lambda n: torch.load(args.out / n, weights_only=True, map_location="cpu")  # noqa: E731
    stored, taught, judged, generic, changed, tokens = (load(n) for n in ("prepared.pt", "fit.pt", "judged.pt", "generic.pt", "seeded.pt", "tokens.pt"))
    began, parts, known = time.time(), groups_of(stored, entries, plan), Known(stored, entries)
    refs, codes = stored["references"].float(), stored["codes"].float()
    category, own = stored["category"], torch.tensor(known.own)
    place = torch.zeros(int(tokens["tokens"].max()) + 1, dtype=torch.long)
    place[tokens["tokens"]] = torch.arange(len(tokens["tokens"]))
    size = taught["states"].shape[-1]
    base = torch.zeros(len(entries), size)
    base[generic["rows"]] = generic["states"][:, -1].float()
    for c, r in changed.items():
        base[c] = r["states"][0, -1].float()

    def inputs(source: str, states: torch.Tensor, first: torch.Tensor, where: torch.Tensor) -> list[torch.Tensor]:
        word = lambda: tokens["rows"][place[first]].double()  # noqa: E731
        return {L32: lambda: [states[:, 0].double()], L35: lambda: [states[:, 1].double()], BOTH: lambda: [states[:, 0].double(), states[:, 1].double()], TOKEN: lambda: [word()], TOKEN_PLUS: lambda: [word(), base[where].double()]}[source]()

    rows = torch.tensor(taught["rows"])
    begins = lambda k, t: any(s[0] == t for s in tokens["spellings"][k])  # noqa: E731
    keep = torch.tensor([begins(k, t) for k, t in zip(own[rows].tolist(), taught["first"].tolist())])
    rows, states, first = rows[keep], taught["states"][keep], taught["first"][keep]
    fold = torch.full((len(entries),), -1)
    mine = category[rows].unique()
    fold[mine[torch.randperm(len(mine), generator=torch.Generator().manual_seed(plan["seed"]))]] = torch.arange(len(mine)) % plan["folds"]
    fold, target = fold[category[rows]], codes[rows].double()
    # Only kinds of the fit, each as the mean of its own stored codes. No reference has a part in any choice of the fit.
    kinds, own_kind = own[rows].unique(return_inverse=True)
    bank = unit(torch.zeros(len(kinds), codes.shape[1]).index_add_(0, own_kind, codes[rows]))
    result = {"rows in the fit": len(rows), "share of rows whose answer starts with the named kind": round(float(keep.float().mean()), 4), "kinds in the fit": len(kinds), "width of a state": size, "fits": {}, "seconds": {}}

    seeds = plan["seeds"] + 1
    order = sorted(changed)
    asked = {"judged": (judged["states"], judged["first"], category[torch.tensor(judged["rows"])]), "seeded": (torch.cat([changed[c]["states"] for c in order]), torch.cat([changed[c]["first"] for c in order]), torch.tensor(order).repeat_interleave(seeds)), "fitted": (states, first, category[rows])}
    made: dict = {n: {} for n in asked}
    for source, form in FITS:
        x = inputs(source, states, first, category[rows])
        scale = Scale(x)
        x = scale(x)
        tried = []
        for width in plan["widths"] if form == CURVED else (None,):
            turn = Features(x, plan["features"], width, plan["seed"]) if width else (lambda v: v)
            tried.append((*fitted(turn(x), target, fold, own_kind, bank, plan), width, turn))
        share, ridge, way, width, turn = max(tried, key=lambda t: t[0])
        for n, (s, f, w) in asked.items():
            made[n][arm(source, form)] = torch.cat([way(turn(scale(inputs(source, s[k : k + 4096], f[k : k + 4096], w[k : k + 4096])))) for k in range(0, len(s), 4096)])
        result["fits"][arm(source, form)] = {"right kinds in categories left out inside the fit": round(share, 4), "ridge": ridge, "width": width}
        result["seconds"][arm(source, form)] = round(time.time() - began, 1)
        print(f"{time.time() - began:.0f} s: {arm(source, form)}", flush=True)
    scores = {form: result["fits"][arm(plan["main_input"], form)]["right kinds in categories left out inside the fit"] for form in (LINEAR, CURVED)}
    result["main fit"] = arm(plan["main_input"], CURVED if scores[CURVED] > scores[LINEAR] else LINEAR)
    for n in ("judged", "seeded"):
        made[n][ANCHOR] = stored["anchor"].float()[asked[n][2]]
    torch.save({"categories": order, **{n: {a: x.half() for a, x in v.items()} for n, v in made.items() if n != "fitted"}}, args.out / "codes.pt")

    def against(x: torch.Tensor) -> dict[str, list]:
        value, at = torch.cat([v.topk(2, 1).values for v in (part @ refs.T for part in x.split(2048))]), torch.cat([(part @ refs.T).argmax(1) for part in x.split(2048)])
        away = (2 - 2 * value).clamp_min(0).sqrt()
        return {"nearest": at.tolist(), "ratio": [round(v, 4) for v in (away[:, 0] / away[:, 1].clamp_min(1e-6)).tolist()], "distance": [round(v, 4) for v in away[:, 0].tolist()]}

    away = lambda a, b: [round(v, 4) for v in (a - b).norm(dim=1).tolist()]  # noqa: E731

    # Named requests
    fit_kinds, group = set(kinds.tolist()), {k: p for p in (UNSEEN, HELD, FITTED) for k in parts[p]}
    begin = [defaultdict(list) for _ in range(3)]
    for k, s in enumerate(tokens["spellings"]):
        for v in range(3):
            begin[v][s[min(v, len(s) - 1)][0]].append(k)
    lines, near_groups, look = [], [], torch.tensor(judged["rows"])
    fit_first = [{tokens["spellings"][k][min(v, len(tokens["spellings"][k]) - 1)][0] for k in fit_kinds} for v in range(3)]
    for i, (row, t, (answer, p)) in enumerate(zip(judged["rows"], judged["first"].tolist(), judged["answers"])):
        k, c = known.own[row], int(category[row])
        forms = tokens["spellings"][k]
        v = next((n for n, s in enumerate(forms) if s[0] == t), 0)
        spell = lambda j: tokens["spellings"][j][min(v, len(tokens["spellings"][j]) - 1)]  # noqa: E731, B023
        others = [j for j in begin[v][forms[v][0]] if j != k]
        lines.append({"category": c, "part": WITHHELD if group[c] == FITTED else group[c], "kind": k, "answer": known.find(answer, c), "probability": p, "in the fit": k in fit_kinds, "tokens": len(forms[v]), "stratum": stratum(forms[v], [spell(j) for j in others]), "first token begins a kind of the fit": forms[v][0] in fit_first[v], "others": len(others), "others in the category": len([j for j in others if j in known.stored[c]])})
        near_groups.append((others, [j for j in others if j in known.stored[c]]))
    want = torch.tensor([r["kind"] for r in lines])
    table = {}
    for a, x in made["judged"].items():
        near = torch.cat([part @ refs.T for part in x.split(2048)])
        mine = near[torch.arange(len(x)), want]
        inside = lambda n: [None if not g[n] else int(mine[i] > near[i, g[n]].max()) for i, g in enumerate(near_groups)]  # noqa: E731, B023
        table[a] = against(x) | {"rank": (near > mine[:, None]).sum(1).tolist(), "distance to the own reference": [round(float(v), 4) for v in (2 - 2 * mine).clamp_min(0).sqrt()], "distance to the stored code": away(x, codes[look]), "first among all with this first token": inside(0), "first among these in the category": inside(1)}
    exact = against(codes[look]) | {"rank": ((codes[look] @ refs.T) > (codes[look] * refs[want]).sum(1, keepdim=True)).sum(1).tolist()}

    # Rows of the fit, a sample: how well the fit repeats what it has seen
    some = torch.randperm(len(rows), generator=torch.Generator().manual_seed(1))[:3000]
    result["own rows of the fit, right kind"] = {a: round(float(((x[some] @ refs.T).argmax(1) == own[rows][some]).float().mean()), 4) for a, x in made["fitted"].items()}

    # Seeded requests
    notes, sims = [], {}
    named = {int(category[r]): [] for r in judged["rows"]}
    for i, r in enumerate(judged["rows"]):
        named[int(category[r])].append((known.own[r], judged["states"][i]))
    for i, r in enumerate(taught["rows"]):
        if int(category[r]) in changed:
            named.setdefault(int(category[r]), []).append((known.own[r], taught["states"][i]))
    each = {a: against(x) for a, x in made["seeded"].items()}
    for n, c in enumerate(order):
        r, at = changed[c], slice(n * seeds, (n + 1) * seeds)
        found = [known.find(a, c) for a, _ in r["answers"]]
        rank = lambda x: [None if k is None else int((v > v[k]).sum()) for v, k in zip(x[at] @ refs.T, found)]  # noqa: E731, B023
        some_kinds = sorted({k for k in found if k is not None} | known.stored[c])
        for a, x in made["seeded"].items():
            sims[f"{c}/{a}"] = (x[at] @ refs[some_kinds].T).half().numpy()
        own_named = named.get(c, [])
        alike = []
        if len(own_named) > 1:
            bank_ = torch.stack([s for _, s in own_named]).float()
            middle = bank_.mean(0)
            cos = torch.einsum("spd,kpd->psk", unit(r["states"].float() - middle), unit(bank_ - middle))
            who = [k for k, _ in own_named]
            for i, k in enumerate(found):
                if k in who:
                    j, rest = who.index(k), [m for m, w in enumerate(who) if w != k]
                    alike.append({"seed": i, "own": [round(float(v), 3) for v in cos[:, i, j]], "others": [round(float(v), 3) for v in cos[:, i, rest].mean(1)], "nearest is own": [int(v) for v in cos[:, i, j] > cos[:, i, rest].amax(1)], "kinds": len(set(who))})
        notes.append({
            "category": c, "part": group[c], "answers": r["answers"], "first": r["first"].tolist(), "kinds": found, "candidates": some_kinds, "in the fit": [k in fit_kinds for k in some_kinds], "strength": r["strength"], "curve": r["curve"], "divergence": r["divergence"],
            "named states": alike, "codes": {a: {m: v[at] for m, v in e.items()} | {"rank": rank(made["seeded"][a])} for a, e in each.items()},
        })  # fmt: skip
    dump = lambda name, data: (args.out / name).write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")) + "\n", "utf-8")  # noqa: E731
    dump("named.json", {"rows": lines, "codes": table, "exact codes": exact})
    dump("seeded.json", notes)
    dump("kinds.json", stored["kind names"])
    np.savez_compressed(args.out / "near.npz", **sims)
    result["seconds"]["end"] = round(time.time() - began, 1)
    (args.out / "fit.json").write_text(json.dumps(result, indent=1) + "\n", "utf-8")
    return result


# Reading


def earlier() -> dict[tuple[int, tuple[str, ...]], tuple[str, str]]:
    """Letters of earlier blind readings. An answer that was read before is not read again."""
    out = {(c, choice.plain(k)): ("V" if v == "V" else "W", k) for (c, k), v in (neutral.letters_so_far() | residual.read(neutral.FOLDER, "blind-kinds.txt", "letters-kinds.txt")).items()}
    entries = relations.load(relations.ENTRIES)
    for folder in (choice.FOLDER, sites.FOLDER):
        for c, own in choice.read_labels(*((folder / n).read_text("utf-8").splitlines() for n in ("blind.txt", "letters.txt")), entries).items():
            out |= {(c, k): v for k, v in own.items()}
    return out


def blind(notes: Sequence[Mapping], names: Sequence[str], main: str, entries, before: Mapping, seed: int = 20251236) -> list[str]:
    """Complete answers and nearest kinds of codes in one list for each unseen category, in random order and without their source."""
    texts = [{"category": r["category"], "answers": [a for a, _ in r["answers"]] + [names[k] for a in (main, ANCHOR) for k in r["codes"][a]["nearest"]], "drawn": {}} for r in notes if r["part"] == UNSEEN]
    for r in texts:
        r["answers"] = [a for a in r["answers"] if (r["category"], choice.plain(a)) not in before]
    return [x for x in choice.blind(texts, entries, seed) if not x.endswith(": ")]


def shuffled(codes: np.ndarray, seeds: Sequence[int], g) -> np.ndarray:
    out = codes.copy()
    out[list(seeds)] = codes[list(g.permutation(seeds))]
    return out


def pairs(sim: np.ndarray, at: Mapping[int, int], kinds: Mapping[int, int], part: Callable | None = None) -> list[float]:
    """For two seeds with different kinds: does each code lie nearer to its own kind than to the kind of the other? One value for each two kinds."""
    by, out = defaultdict(list), []
    for i, k in kinds.items():
        by[k].append(i)
    order = sorted(by)
    for n, a in enumerate(order):
        for b in order[n + 1 :]:
            both = [(i, j) for i in by[a] for j in by[b] if part is None or part(i, j)]
            if both:
                out.append(float(np.mean([sim[i, at[a]] > sim[i, at[b]] and sim[j, at[b]] > sim[j, at[a]] for i, j in both])))
    return out


def judge_seeded(notes, near, names, plan, main: str, valid: Callable) -> dict:
    """``valid``: category and words of an answer to its letter and the reference it belongs to."""
    g, rows, counts, bins = np.random.default_rng(0), defaultdict(list), defaultdict(int), defaultdict(lambda: defaultdict(list))
    arms = [a for a in notes[0]["codes"]]
    for r in notes:
        c, p = r["category"], np.array([v for _, v in r["answers"]])
        read = [valid(c, a, k) for (a, _), k in zip(r["answers"], r["kinds"])]
        at = {k: i for i, k in enumerate(r["candidates"])}
        ok = [letter == "V" for letter, _ in read]
        kind = [k if k in at else None for _, k in read]
        seeds = range(1, len(p))
        sure = {i: kind[i] for i in seeds if p[i] >= plan["committed"] and ok[i] and kind[i] is not None}
        same = lambda i: ok[i] and choice.plain(r["answers"][i][0]) == choice.plain(r["answers"][0][0]) or kind[i] is not None and kind[i] == kind[0]  # noqa: E731, B023
        other = [i for i in sure if not same(i)]
        counts["seeds"] += len(p) - 1
        for i in seeds:
            level = "confident" if p[i] >= plan["committed"] else "not confident"
            state = "the original answer" if same(i) else {"V": "another valid kind", "G": "too general"}.get(read[i][0], "no valid kind")
            counts[f"{level}, {state}"] += 1
            if state == "another valid kind" and level == "confident":
                counts["confident alternatives with a reference" if kind[i] is not None else "confident alternatives, valid but without a reference"] += 1
        for a in [*arms, "unchanged answer", "shuffled"]:
            e = r["codes"][main if a in ("unchanged answer", "shuffled") else a]
            sim = near[f"{c}/{main if a in ('unchanged answer', 'shuffled') else a}"].astype(np.float32)
            which = np.zeros(len(p), int) if a == "unchanged answer" else np.arange(len(p))
            tries = [shuffled(which, list(sure), g) for _ in range(100)] if a == "shuffled" else [which]
            row: dict = {"category": c}
            both = [pairs(sim[w], at, sure) for w in tries]
            if both[0]:
                row["two choices, both followed"] = float(np.mean([np.mean(x) for x in both]))
            for name, test in (("two choices with one first token, both followed", lambda i, j: r["first"][i] == r["first"][j]), ("two choices with different first tokens, both followed", lambda i, j: r["first"][i] != r["first"][j])):
                some = [pairs(sim[w], at, sure, test) for w in tries]
                if some[0]:
                    row[name] = float(np.mean([np.mean(x) for x in some]))
            exact = lambda i, w: e["nearest"][w[i]] == kind[i]  # noqa: E731, B023
            share = lambda own, f: float(np.mean([[f(i, w) for i in own] for w in tries]))  # noqa: E731, B023
            back = [i for i in sure if same(i)]
            if back:
                row["original kept, exact kind"] = share(back, exact)
            if other:
                row |= {
                    "alternative, exact kind": share(other, exact), "alternative, exact and clear": share(other, lambda i, w: exact(i, w) and e["ratio"][w[i]] <= plan["clear"]),  # noqa: B023
                    "alternative, distance to its reference": share(other, lambda i, w: float(np.sqrt(max(0, 2 - 2 * sim[w[i], at[kind[i]]])))),  # noqa: B023
                }  # fmt: skip
                if a != "shuffled" and a != "unchanged answer":
                    row["alternative, among the first five"] = share(other, lambda i, w: e["rank"][i] is not None and e["rank"][i] < 5)  # noqa: B023
                if kind[0] is not None:
                    row["alternative, still the original kind"] = share(other, lambda i, w: e["nearest"][w[i]] == kind[0])  # noqa: B023
                    row["alternative, nearer to it than to the original"] = share(other, lambda i, w: sim[w[i], at[kind[i]]] > sim[w[i], at[kind[0]]])  # noqa: B023
            if a != "shuffled":
                found = [valid(c, names[k], k) for k in e["nearest"]]
                good, clear = [x[0] == "V" for x in found], [x <= plan["clear"] for x in e["ratio"]]
                row |= {
                    "all seeds, nearest kind valid": float(np.mean([good[which[i]] for i in seeds])), "all seeds, valid and clear": float(np.mean([good[which[i]] and clear[which[i]] for i in seeds])),
                    "all seeds, different valid nearest kinds": len({found[which[i]][1] for i in seeds if good[which[i]]}), "all seeds, different valid and clear kinds": len({found[which[i]][1] for i in seeds if good[which[i]] and clear[which[i]]}),
                    "all seeds, the encoder's valid answer translated": float(np.mean([ok[i] and exact(i, which) for i in seeds])), "different valid answers translated": len({kind[i] for i in seeds if ok[i] and exact(i, which)}),
                    "all seeds, median ratio": float(np.median([e["ratio"][which[i]] for i in seeds])),
                }  # fmt: skip
                if a == main:
                    for i in seeds:
                        if ok[i] and kind[i] is not None:
                            bins[f"{min(int(p[i] * 4), 3) / 4:.2f} and more"]["original" if same(i) else "alternative"].append(exact(i, which))
            rows[a].append(row)
        rows["encoder"].append({"category": c, "different valid answers, any probability": len({kind[i] if kind[i] is not None else choice.plain(r["answers"][i][0]) for i in seeds if ok[i]}), "different confident valid answers": len({kind[i] if kind[i] is not None else choice.plain(r["answers"][i][0]) for i in seeds if ok[i] and p[i] >= plan["committed"]}), "highest answer valid": float(np.mean([ok[i] for i in seeds]))})
    mean = lambda v: {n: [*sites.interval([x[n] for x in v if n in x]), sum(n in x for x in v)] for n in dict.fromkeys(n for x in v for n in x if n != "category")}  # noqa: E731
    gap = lambda a, b: {n: [*sites.interval([x[n] - y[n] for x, y in zip(rows[a], rows[b]) if n in x and n in y]), sum(n in x and n in y for x, y in zip(rows[a], rows[b]))] for n in dict.fromkeys(n for x in rows[a] for n in x if n != "category")}  # noqa: E731
    return {
        "categories": len(notes), "counts": dict(sorted(counts.items())), "values, last number: categories": {a: mean(v) for a, v in rows.items()}, "differences of the main fit": {b: gap(main, b) for b in [*arms, "unchanged answer", "shuffled"] if b != main},
        "exact kind by probability of the answer": {k: {n: [round(float(np.mean(x)), 4), len(x)] for n, x in v.items()} for k, v in sorted(bins.items())},
    }  # fmt: skip


def judge_states(notes, plan) -> dict:
    """Seeded states against named states of the same category, each relative to the mean named state there."""
    out: dict = {}
    for q, p in enumerate(plan["points"]):
        by = defaultdict(list)
        for r in notes:
            for x in r["named states"]:
                sure = r["answers"][x["seed"]][1] >= plan["committed"]
                changed = r["kinds"][x["seed"]] != r["kinds"][0]
                by["confident alternative" if sure and changed else "confident original" if sure else "not confident"].append((r["category"], x["own"][q], x["others"][q], x["nearest is own"][q], 1 / x["kinds"]))
        table = {}
        for name, v in by.items():
            each = defaultdict(list)
            for c, *x in v:
                each[c].append(x)
            value = np.array([np.mean(x, 0) for x in each.values()])
            table[name] = {"seeds": len(v), "categories": len(each), "cosine to its named state": sites.interval(value[:, 0]), "to those of other kinds": sites.interval(value[:, 1]), "its named state is the nearest": sites.interval(value[:, 2]), "by chance": round(float(value[:, 3].mean()), 4)}
        out[f"layer {p}"] = table
    return out


def judge_named(found: Mapping, names, plan, valid: Callable) -> dict:
    rows = found["rows"]
    in_fit = lambda r: "kind in the fit" if r["in the fit"] else "kind not in the fit"  # noqa: E731
    cuts = {
        "part": lambda r: r["part"], "unseen categories, by kind": lambda r: in_fit(r) if r["part"] == UNSEEN else None,
        "unseen categories, kind not in the fit, by first token": lambda r: ("first token begins a kind of the fit" if r["first token begins a kind of the fit"] else "first token new") if r["part"] == UNSEEN and not r["in the fit"] else None,
        "unseen categories, by tokens": lambda r: STRATA[r["stratum"]] if r["part"] == UNSEEN else None,
        "unseen categories, kind not in the fit, by tokens": lambda r: STRATA[r["stratum"]] if r["part"] == UNSEEN and not r["in the fit"] else None,
        "unseen categories, by answer": lambda r: ("the encoder answers the named kind" if r["answer"] == r["kind"] else "another answer") if r["part"] == UNSEEN else None,
        "unseen categories, by probability": lambda r: ("confident" if r["probability"] >= plan["committed"] else "not confident") if r["part"] == UNSEEN else None,
    }  # fmt: skip
    out: dict = {}
    for a, v in {**found["codes"], "exact codes": found["exact codes"]}.items():
        good = [valid(r["category"], names[k], k)[0] == "V" for r, k in zip(rows, v["nearest"])]
        one = lambda i: {"exact kind": v["nearest"][i] == rows[i]["kind"], "among the first five": v["rank"][i] < 5, "nearest kind valid": good[i], "clear": v["ratio"][i] <= plan["clear"], "exact and clear": v["nearest"][i] == rows[i]["kind"] and v["ratio"][i] <= plan["clear"], "ratio": v["ratio"][i]} | ({n: v[n][i] for n in ("distance to the own reference", "distance to the stored code", "first among all with this first token", "first among these in the category") if v[n][i] is not None} if "distance to the stored code" in v else {})  # noqa: E731, B023
        for cut, f in cuts.items():
            by = defaultdict(lambda: defaultdict(list))
            for i, r in enumerate(rows):
                if (name := f(r)) is not None:
                    by[name][r["category"]].append(one(i))
            for name, each in by.items():
                flat = [x for xs in each.values() for x in xs]
                out.setdefault(cut, {}).setdefault(name, {"requests": len(flat), "categories": len(each)})[a] = {n: round(float(np.mean([x[n] for x in flat if n in x])), 4) for n in dict.fromkeys(n for x in flat for n in x)} | {"exact kind, over categories": sites.interval([np.mean([x["exact kind"] for x in xs]) for xs in each.values()])}
    chance = lambda key: round(float(np.mean([1 / (1 + r[key]) for r in rows if r["part"] == UNSEEN and r[key]] or [0])), 4)  # noqa: E731
    out["chance inside a group"] = {"all with this first token": chance("others"), "in the category": chance("others in the category")}
    out["named requests answered with the named kind"] = {p: round(float(np.mean([r["answer"] == r["kind"] for r in rows if r["part"] == p])), 4) for p in dict.fromkeys(r["part"] for r in rows)}
    return out


def verdict(value: Mapping, gaps: Mapping, main: str, named: float, plan) -> dict:
    rule, own = plan["rule"], value[main]
    follow, count = own.get("two choices, both followed", [0, 0, 0, 0]), own.get("two choices, both followed", [0] * 4)[3]
    exact = own.get("alternative, exact kind", [0, 0, 0, 0])
    beyond = gaps["shuffled"].get("two choices, both followed", [0, 0, 0])[1] > 0
    more = gaps["unchanged answer"].get("alternative, exact kind", [0, 0, 0])[1] > 0
    if count < rule["categories"]:
        seeded_ = "no statement, too few categories with two confident valid kinds"
    elif follow[0] >= rule["pairs"] and beyond and exact[0] >= rule["exact"]:
        seeded_ = "the code follows the choice"
    else:
        seeded_ = "the code follows the choice in part" if beyond and more else "the code does not follow the choice"
    return {"seeded": seeded_, "named, unseen categories": "transfers" if named >= rule["exact"] else "does not transfer"}


def reader_of(out: Path, entries) -> Callable:
    """The letter of an answer in a category, and the reference that it belongs to."""
    names, label, listed, at = json.loads((out / "kinds.json").read_text("utf-8")), earlier(), {c: choice.known(e) for c, e in enumerate(entries)}, {}
    for own in ((c, k, v) for c, found in choice.read_labels(*((out / n).read_text("utf-8").splitlines() for n in ("blind.txt", "letters.txt")), entries).items() for k, v in found.items()):
        label[own[:2]] = own[2]
    for i, n in enumerate(names):
        at.setdefault(choice.plain(n), i)

    def valid(c: int, text: str, kind: int | None) -> tuple[str, int | None]:
        words = choice.plain(text)
        if words in listed[c]:
            return "V", at.get(words, kind)
        if (c, words) in label:
            letter, name = label[c, words]
            return letter, at.get(choice.plain(name), kind)
        inside = knowledge.find(text, listed[c]) if entries[c]["split"] == "train" else None
        return ("V", kind) if inside else ("?", kind)

    return valid


def judge(out: Path, plan, entries) -> dict:
    load = lambda n: json.loads((out / n).read_text("utf-8"))  # noqa: E731
    names, notes, main, valid = load("kinds.json"), load("seeded.json"), load("fit.json")["main fit"], reader_of(out, entries)
    found = {"main fit": main, "seeded": {p: judge_seeded([r for r in notes if r["part"] == p], np.load(out / "near.npz"), names, plan, main, valid) for p in dict.fromkeys(r["part"] for r in notes)}, "states": {p: judge_states([r for r in notes if r["part"] == p], plan) for p in dict.fromkeys(r["part"] for r in notes)}, "named": judge_named(load("named.json"), names, plan, valid)}
    part = found["seeded"][UNSEEN]
    return {"verdict": verdict(part["values, last number: categories"], part["differences of the main fit"], main, found["named"]["part"][UNSEEN][main]["exact kind, over categories"][0], plan), **found}


def open_reader(args) -> Reader:
    from semantic_expansion.backends import krea2

    text = krea2.TextEncoder.load(args.text_encoder, args.tokenizer, args.device)
    return Reader(getattr(text.text_encoder, "language_model", text.text_encoder), text.tokenizer)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("prepare", "measure", "fit", "blind", "judge"))
    for name in ("base", "widths", "references", "text-encoder", "tokenizer"):
        parser.add_argument(f"--{name}", type=Path)
    parser.add_argument("--out", type=Path, default=FOLDER)
    parser.add_argument("--seconds", type=float, default=160, help="limit from the start of the process, loading included")
    parser.add_argument("--started", type=float, help="time at which the process was started, in seconds since 1970")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args(argv)
    args.reader = open_reader
    args.out.mkdir(parents=True, exist_ok=True)
    plan, entries = json.loads(PLAN.read_text("utf-8")), relations.load(relations.ENTRIES)
    if args.command == "prepare":
        found = prepare(args, plan, entries, residual.reserved(entries))
        print(json.dumps(found, indent=1))
        return 0 if found["passed"] else 1
    if args.command == "measure":
        return measure(args, plan, entries, residual.reserved(entries))
    if args.command == "fit":
        print(json.dumps(fit(args, plan, entries), indent=1))
        return 0
    if args.command == "blind":
        lines = blind(relations.load(args.out / "seeded.json"), relations.load(args.out / "kinds.json"), json.loads((args.out / "fit.json").read_text("utf-8"))["main fit"], entries, earlier())
        (args.out / "blind.txt").write_text("\n".join(lines) + "\n", "utf-8")
        return 0
    found = judge(args.out, plan, entries)
    (args.out / "score.json").write_text(json.dumps(found, indent=1, ensure_ascii=False) + "\n", "utf-8")
    print(json.dumps(found["verdict"], indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
