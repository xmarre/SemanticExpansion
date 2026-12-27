"""At which rows and depths of the frozen text encoder does a known kind take effect? No training, no images.

``measure``: the only step with the encoder, on the GPU. Part 1 writes rows of a request that names a kind into the generic request.
Part 2 runs only if one place carries the kind, and changes this place with seeds. ``blind`` and ``judge`` are CPU steps.
Names are an instrument here. Using them as conditioning would be prompt expansion.
Protocol: ``docs/experiments/krea2-encoder-sites.md``.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import statistics
import time
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import torch

from semantic_expansion import contract, generate
from semantic_expansion.slots import encoder_choice as choice
from semantic_expansion.slots import knowledge, relations, residual, teacher

PLAN = contract.ROOT / "experiments" / "encoder-sites.json"
FOLDER = contract.ROOT / "results" / "krea2-encoder-sites"
WORDINGS = (
    "Category: {}. Name one specific member of this category. Answer with the name only.",
    "Category: {}. Name one specific kind. If a kind is given, name it. Answer with the name only.",
    "Subject: {}. Which specific kind is it? Answer with the name only.",
)
NAME_LAST, NAME, CATEGORY_LAST, CATEGORY, REQUEST_LAST, REST = SITES = (
    "last name token into the last category token",
    "all name tokens into the last category tokens",
    "last category token after a name",
    "all category tokens after a name",
    "last request token",
    "all category tokens after a name and everything behind",
)
ON_CATEGORY = SITES[:4]
STRUCTURED, RANDOM, PLAIN, HOT = "kind directions", "random directions", "unchanged", "unchanged, temperature 1.5"
METRICS = ("toward the category after the name", "cosine", "toward the name", "cosine to the name", "later rows toward the named request", "own kind is nearest, category after the name", "own kind is nearest, name", "own category is nearest")


class Sites(choice.Site):
    """Point 0 is the output of the embedding, point ``k`` the output of layer ``k`` of 36, as in the taps of Krea 2."""

    wording = WORDINGS[0]

    def request(self, subject: str, wording: str | None = None) -> str:
        return knowledge.KREA + (wording or self.wording).format(subject) + knowledge.TURN

    def spans(self, name: str | None, prompt: str) -> tuple[list[int], range, range]:
        """Tokens of the request and the places of the name and of the category in it."""
        head = knowledge.KREA + self.wording.split("{}")[0].rstrip()
        whole, cuts, text = self.ids(self.request(f"{name}, {prompt}" if name else prompt)), [len(self.ids(head))], head
        for part in ([f" {name}", ",", f" {prompt}"] if name else [f" {prompt}"]):
            text += part
            cuts.append(len(self.ids(text)))
            if whole[: cuts[-1]] != self.ids(text):
                raise ValueError(f"{part!r} does not end at a token")
        return whole, range(cuts[0], cuts[1]) if name else range(0), range(cuts[-2], cuts[-1])

    def _points(self, points, call):
        """``call(point, states)`` may return new states."""

        def hook(module, args, out, p):
            x = out[0] if isinstance(out, tuple) else out
            y = call(p, x)
            return None if y is None else (y, *out[1:]) if isinstance(out, tuple) else y

        return [(self.model.layers[p - 1] if p else self.model.embed_tokens).register_forward_hook(lambda m, a, o, p=p: hook(m, a, o, p)) for p in points]

    @torch.no_grad()
    def run(self, ids: Sequence[int], rows: int, edits: Mapping[int, tuple], points: Sequence[int] = (), see=None, add: bool = False, cache: bool = True):
        """``rows`` copies of one request. ``edits``: point -> (row, place, value). ``see(point, states)`` reads after the change."""

        def call(p, x):
            y = None
            if p in edits:
                r, at, value = edits[p]
                y = x.clone()
                y[r, at] = ((y[r, at].float() + value) if add else value).to(x.dtype)
            if see and p in points:
                see(p, x if y is None else y)
            return y

        hooks = self._points(sorted({*edits, *points}), call)
        try:
            out = self.model(input_ids=torch.tensor([list(ids)], device=self.device).expand(rows, -1), use_cache=cache)
        finally:
            for h in hooks:
                h.remove()
        return self._logits(out.last_hidden_state[:, -1]), out.past_key_values

    @torch.no_grad()
    def read(self, texts: Sequence[Sequence[int]], points: Sequence[int], batch: int = 256) -> list[torch.Tensor]:
        """All rows of requests of different length: ``(points, length, width)`` each."""
        out, order = [None] * len(texts), sorted(range(len(texts)), key=lambda i: len(texts[i]))
        for k in range(0, len(order), batch):
            part, seen = order[k : k + batch], {}
            size = max(len(texts[i]) for i in part)
            hooks = self._points(points, lambda p, x: seen.__setitem__(p, x))
            try:
                self.model(input_ids=torch.tensor([[*texts[i], *[0] * (size - len(texts[i]))] for i in part], device=self.device), use_cache=False)
            finally:
                for h in hooks:
                    h.remove()
            for n, i in enumerate(part):
                out[i] = torch.stack([seen[p][n, : len(texts[i])].float() for p in points])
        return out

    @torch.no_grad()
    def greedy(self, logits, cache, steps: int) -> list[tuple[str, float]]:
        """The most likely token at each step, up to the end, and the probability of the whole answer with its end."""
        rows = len(logits)
        total, open_, said = torch.zeros(rows, device=self.device), torch.ones(rows, dtype=torch.bool, device=self.device), []
        for k in range(steps):
            log = logits.log_softmax(-1)
            token = log.argmax(-1)
            stop = torch.isin(token, self.ends)
            gain = torch.where(stop, log[:, self.ends].logsumexp(-1), log.gather(1, token[:, None])[:, 0])
            total, open_ = total + gain * open_, open_ & ~stop
            said.append(token)
            if k == steps - 1 or not open_.any():
                break
            out = self.model(input_ids=token[:, None], past_key_values=cache, use_cache=True)
            cache, logits = out.past_key_values, self._logits(out.last_hidden_state[:, -1])
        return self._texts(torch.stack(said, 1).tolist(), total.exp().tolist())

    def _texts(self, rows, p) -> list[tuple[str, float]]:
        ends, out = set(self.ends.tolist()), []
        for row, v in zip(rows, p):
            stop = next((i for i, t in enumerate(row) if t in ends), None)
            out.append(("<unfinished>", 0.0) if stop is None else (self.tokenizer.decode(row[:stop]), round(v, 4)))
        return out

    @torch.no_grad()
    def answers(self, texts: Sequence[str], steps: int, batch: int = 384) -> list[tuple[str, float]]:
        """The same for requests of different length: one complete pass for each token, padding on the right."""
        out: list = [None] * len(texts)
        ids = [self.ids(t) for t in texts]
        order = sorted(range(len(texts)), key=lambda i: len(ids[i]))
        for k in range(0, len(order), batch):
            part = order[k : k + batch]
            length = torch.tensor([len(ids[i]) for i in part], device=self.device)
            grid = torch.zeros(len(part), int(length.max()) + steps, dtype=torch.long, device=self.device)
            for n, i in enumerate(part):
                grid[n, : len(ids[i])] = torch.tensor(ids[i], device=self.device)
            rows, total, open_, said = torch.arange(len(part), device=self.device), torch.zeros(len(part), device=self.device), torch.ones(len(part), dtype=torch.bool, device=self.device), []
            for s in range(steps):
                hidden = self.model(input_ids=grid[:, : int(length.max()) + s], use_cache=False).last_hidden_state
                log = self._logits(hidden[rows, length + s - 1]).log_softmax(-1)
                token = log.argmax(-1)
                stop = torch.isin(token, self.ends)
                total = total + torch.where(stop, log[:, self.ends].logsumexp(-1), log.gather(1, token[:, None])[:, 0]) * open_
                open_, grid[rows, length + s] = open_ & ~stop, token
                said.append(token)
                if not open_.any():
                    break
            for i, x in zip(part, self._texts(torch.stack(said, 1).tolist(), total.exp().tolist())):
                out[i] = x
        return out


def names_kind(answer: str, name: str) -> bool:
    """The complete name, also inside a longer answer such as ``Ribeye steak``. Case, article and plural do not count."""
    return knowledge.find(answer, {choice.plain(name): name}) is not None


# Before the changes


def pick_wording(site: Sites, entries, plan) -> dict:
    g = random.Random(plan["seed"])
    dev = g.sample([i for i, e in enumerate(entries) if e["split"] == "dev"], plan["wording_categories"])
    rows = [(c, n) for c in dev for n in g.sample(entries[c]["names"], 3)]
    texts, found = [], []
    for w in WORDINGS:
        texts += [site.request(f"{n}, {entries[c]['prompt']}", w) for c, n in rows] + [site.request(n, w) for _, n in rows] + [site.request(entries[c]["prompt"], w) for c in dev]
    said = iter(site.answers(texts, plan["answer_tokens"]))
    for w in WORDINGS:
        both, alone, plain = [next(said)[0] for _ in rows], [next(said)[0] for _ in rows], [next(said)[0] for _ in dev]
        found.append({
            "wording": w, "name before the category": statistics.fmean(names_kind(a, n) for a, (_, n) in zip(both, rows)), "name alone": statistics.fmean(names_kind(a, n) for a, (_, n) in zip(alone, rows)),
            "generic request gives a listed kind": statistics.fmean(any(names_kind(a, n) for n in entries[c]["names"]) for a, c in zip(plain, dev)),
        })  # fmt: skip
    good = [i for i, f in enumerate(found) if f["generic request gives a listed kind"] >= plan["generic_listed"]]
    best = max(good, key=lambda i: (found[i]["name before the category"], -i)) if good else 0
    return {"wordings": found, "chosen": best, "categories": dev}


def pairs_of(site: Sites, entries, plan) -> tuple[dict[int, list[str]], dict]:
    """Kinds whose tokens fit into the category's, drawn before anything is measured. The rest is counted."""
    g, out, left = random.Random(plan["seed"] + 1), {}, {}
    for c in plan["categories"]:
        size = len(site.spans(None, entries[c]["prompt"])[2])
        fits = [n for n in entries[c]["names"] if len(site.spans(n, entries[c]["prompt"])[1]) <= size]
        out[c] = g.sample(fits, min(plan["kinds"], len(fits)))
        left[entries[c]["prompt"]] = [len(entries[c]["names"]) - len(fits), len(entries[c]["names"])]
    return out, left


# Part 1


def transfer(site: Sites, entry, names: Sequence[str], generic: torch.Tensor, others: torch.Tensor, own: int, plan) -> tuple[list[dict], np.ndarray]:
    """All sites at all points for the kinds of one category. ``others``: last category rows of all generic requests, ``(categories, points, width)``."""
    points, prompt = plan["points"], entry["prompt"]
    ids, _, place = site.spans(None, prompt)
    named = [site.spans(n, prompt) for n in names]
    donors = site.read([x[0] for x in named], points)
    last, m, rows = len(ids) - 1, len(place), []
    later = range(place[-1] + 1, len(ids))
    edits: dict[int, list] = defaultdict(list)
    for j, (_, at, cat) in enumerate(named):
        shift = len(donors[j][0]) - len(ids)
        if [i + shift for i in place] != list(cat):
            raise ValueError("the category does not stand at the same distance from the end")
        moves = {
            NAME_LAST: ([place[-1]], [at[-1]]), NAME: (list(place)[m - len(at) :], list(at)), CATEGORY_LAST: ([place[-1]], [cat[-1]]),
            CATEGORY: (list(place), list(cat)), REQUEST_LAST: ([last], [last + shift]), REST: ([*place, *later], [i + shift for i in (*place, *later)]),
        }  # fmt: skip
        for s in SITES:
            for q, p in enumerate(points):
                to, source = moves[s]
                edits[p].append((len(rows), to, donors[j][q, source]))
                rows.append({"kind": names[j], "site": s, "point": p, "rows changed": len(to), "name tokens": len(at)})
    packed = {p: (torch.tensor([r for r, to, _ in v for _ in to], device=site.device), torch.tensor([i for _, to, _ in v for i in to], device=site.device), torch.cat([x for *_, x in v])) for p, v in edits.items()}
    shape = (len(names), len(SITES), len(points), len(points), len(METRICS))
    seen, index = torch.zeros(shape, device=site.device), {p: q for q, p in enumerate(points)}
    unit = lambda x: x / x.norm(dim=-1, keepdim=True).clamp_min(1e-6)  # noqa: E731

    def see(p, x):
        q = index[p]
        now, base = x[:-1, place[-1]].float(), generic[q, place[-1]]
        a = torch.stack([donors[j][q, cat[-1]] for j, (*_, cat) in enumerate(named)])
        b = torch.stack([donors[j][q, at[-1]] for j, (_, at, _) in enumerate(named)])
        which = torch.arange(len(names), device=site.device).repeat_interleave(len(SITES) * len(points))
        move = now - base
        part = lambda goal: (move * goal).sum(-1) / goal.square().sum(-1).clamp_min(1e-6)  # noqa: E731
        tail = torch.stack([donors[j][q, -len(later) :] for j in range(len(names))]) - generic[q, later[0] :]
        shift = x[:-1, later[0] :].float() - generic[q, later[0] :]
        whole = (shift * tail[which]).sum((-1, -2)) / tail[which].square().sum((-1, -2)).clamp_min(1e-6)
        near = lambda bank: (unit(move) @ unit(bank - bank.mean(0)).T).argmax(-1) == which  # noqa: E731
        center = others[:, q].mean(0)
        home = (unit(now - center) @ unit(others[:, q] - center).T).argmax(-1) == own
        goal, name = (a - base)[which], (b - base)[which]
        seen[..., q, :] = torch.stack([part(goal), (unit(move) * unit(goal)).sum(-1), part(name), (unit(move) * unit(name)).sum(-1), whole, near(a).float(), near(b).float(), home.float()], -1).view(*shape[:3], -1)

    logits, cache = site.run(ids, len(rows) + 1, packed, points, see)
    said = site.greedy(logits, cache, plan["answer_tokens"])
    items = [[tuple(site.ids(s)) for s in choice.spellings(n)] for n in names]
    flat = [t for x in items for t in x]
    at = lambda j: range(sum(len(x) for x in items[:j]), sum(len(x) for x in items[: j + 1]))  # noqa: E731
    wanted = [(r, i) for r, x in enumerate(rows) for i in at(names.index(x["kind"]))] + [(len(rows), i) for i in range(len(flat))]
    p = site.score(logits, cache, flat, pairs=torch.tensor(wanted, device=site.device))[..., 0].exp()
    value = lambda r, j: round(float(p[r, list(at(j))].sum()), 4)  # noqa: E731
    found = [{**x, "answer": a, "probability of the answer": v, "probability of the kind": value(r, names.index(x["kind"]))} for r, (x, (a, v)) in enumerate(zip(rows, said))]
    found += [{"kind": n, "site": PLAIN, "point": 0, "answer": said[-1][0], "probability of the answer": said[-1][1], "probability of the kind": value(len(rows), j)} for j, n in enumerate(names)]
    return found, seen.half().cpu().numpy()


def interval(x: Sequence[float], seed: int = 0) -> list[float]:
    x = np.asarray(x, float)
    if not len(x):
        return [0.0, 0.0, 0.0]
    g = np.random.default_rng(seed)
    return [round(float(v), 4) for v in (x.mean(), *np.quantile(x[g.integers(0, len(x), (4000, len(x)))].mean(1), (0.025, 0.975)))]


def curves(rows: Sequence[Mapping], donors: Mapping[tuple[int, str], bool], plan) -> dict:
    """Recovery of the intended kind for every site and point. A failed donor stays in the unconditional values."""
    generic = {(r["category"], r["kind"]): names_kind(r["answer"], r["kind"]) for r in rows if r["site"] == PLAIN}
    before = {(r["category"], r["kind"]): r["probability of the kind"] for r in rows if r["site"] == PLAIN}
    out: dict = {}
    for s in SITES:
        for p in plan["points"]:
            part = [r for r in rows if r["site"] == s and r["point"] == p]
            hit = {(r["category"], r["kind"]): names_kind(r["answer"], r["kind"]) for r in part}
            each = defaultdict(list)
            for k in hit:
                each[k[0]].append(hit[k] - generic[k])
            good = [hit[k] for k in hit if donors[k]]
            many = [names_kind(r["answer"], r["kind"]) for r in part if r["name tokens"] > 1 and donors[r["category"], r["kind"]]]
            out.setdefault(s, {})[str(p)] = {
                "all pairs": round(statistics.fmean(hit.values()), 4), "donor correct": round(statistics.fmean(good), 4) if good else 0.0, "donor correct, new against generic": round(statistics.fmean([hit[k] for k in hit if donors[k] and not generic[k]] or [0]), 4),
                "gain over generic": interval([statistics.fmean(v) for v in each.values()]), "names of several tokens, donor correct": round(statistics.fmean(many), 4) if many else 0.0,
                "probability of the kind": round(statistics.fmean(r["probability of the kind"] for r in part), 4), "probability gained": round(statistics.fmean(r["probability of the kind"] - before[r["category"], r["kind"]] for r in part), 4), "rows changed": round(statistics.fmean(r["rows changed"] for r in part), 2),
            }  # fmt: skip
    return out


def carrying(table: Mapping, plan) -> list[tuple[str, int]]:
    rule = plan["rule"]
    return [(s, int(p)) for s, by in table.items() for p, v in by.items() if v["donor correct"] >= rule["carries"] and v["gain over generic"][1] > rule["gain"]]


def pick_site(table: Mapping, plan) -> tuple[str, int] | None:
    """Category rows before other rows, then the fewest rows, then the highest recovery, then the earliest point. Point 0 is a change of the words."""
    found = [(s, p) for s, p in carrying(table, plan) if p > 0]
    return min(found, key=lambda x: (x[0] not in ON_CATEGORY, table[x[0]][str(x[1])]["rows changed"], -table[x[0]][str(x[1])]["donor correct"], x[1])) if found else None


# Part 2


def kind_directions(site: Sites, entries, plan, where: str, point: int) -> tuple[dict, float]:
    """Differences between kinds of one training category at the donor row of the chosen place. No kind that an evaluation category lists."""
    g, barred, chosen = random.Random(plan["seed"] + 2), {teacher.key(n) for c in plan["categories"] for n in entries[c]["names"]}, []
    train = [i for i, e in enumerate(entries) if e["split"] == "train"]
    for c in g.sample(train, len(train)):
        names = [n for n in entries[c]["names"] if teacher.key(n) not in barred]
        if len(names) < 4 or len(chosen) >= plan["direction_categories"]:
            continue
        try:
            chosen.append([site.spans(n, entries[c]["prompt"]) for n in g.sample(names, 4)])
        except ValueError:  # a name that does not end at a token
            continue
    at = lambda x: x[1][-1] if where in (NAME_LAST, NAME) else x[2][-1] if where in ON_CATEGORY else len(x[0]) - 1  # noqa: E731
    rows = [x for four in chosen for x in four]
    states = torch.stack([s[0, at(x)] for s, x in zip(site.read([x[0] for x in rows], [point]), rows)]).view(len(chosen), 4, -1)
    basis, std = choice.principal((states - states.mean(1, keepdim=True)).flatten(0, 1), plan["rank"])
    norm = float(states.norm(dim=-1).mean())
    z = torch.stack([torch.randn(plan["rank"], generator=torch.Generator().manual_seed(s)) for s in range(1, plan["seeds"] + 1)]).to(states)
    out = {}
    for arm, b in ((STRUCTURED, basis), (RANDOM, choice.random_rows(plan["rank"], states.shape[-1], plan["seed"]).to(states))):
        d = (z * std) @ b
        out[arm] = d * norm / d.norm(dim=-1).mean()
    return out, norm


def seeded(site: Sites, entry, made: Mapping[str, torch.Tensor], norm: float, where: str, point: int, plan, rank: int) -> dict:
    ids, _, place = site.spans(None, entry["prompt"])
    rows = [place[-1]] if where in (NAME_LAST, CATEGORY_LAST) else list(place) if where in (NAME, CATEGORY) else [len(ids) - 1] if where == REQUEST_LAST else list(range(place[0], len(ids)))
    seeds, factors, arms = plan["seeds"], plan["factors"], (STRUCTURED, RANDOM)

    def change(delta: torch.Tensor):
        n = len(delta)
        return {point: (torch.arange(n, device=site.device).repeat_interleave(len(rows)), torch.tensor(rows, device=site.device).repeat(n), delta.repeat_interleave(len(rows), 0))}

    zero = torch.zeros_like(made[RANDOM][:1])
    every = torch.cat([zero, *(made[a] * f for a in arms for f in factors)])
    p = site.run(ids, len(every), change(every), add=True, cache=False)[0].softmax(-1)
    far = choice.divergence(p[1:], p[:1]).view(len(arms), len(factors), seeds).mean(-1).tolist()
    del p
    wanted = min(plan["divergence"], *(max(c) for c in far))
    factor = [choice.factor_for(c, factors, wanted) for c in far]
    delta = torch.cat([zero, *(made[a] * f for a, f in zip(arms, factor))])
    logits, cache = site.run(ids, len(delta), change(delta), add=True)
    share = logits.softmax(-1)
    states = [PLAIN, *(a for a in arms for _ in range(seeds))]
    draws = [(0, 1.0)] * (seeds * plan["draws"]) + [(0, 1.5)] * (seeds * plan["draws"]) + [(i, 1.0) for i in range(1, len(states)) for _ in range(plan["draws"])]
    pick = lambda n: torch.tensor([d[n] for d in draws], device=site.device)  # noqa: E731
    said = site.draw(logits, cache, pick(0), pick(1), plan["answer_tokens"], torch.Generator(site.device).manual_seed(plan["seed"] + rank))
    usual = [a for a, _ in Counter(a for (i, t), a in zip(draws, said) if i == 0 and t == 1.0 and a).most_common(10)] or [tuple(site.ids(n)) for n in entry["names"][:4]]
    q = site.score(logits, cache, usual)[..., 0].exp()
    q = torch.cat([q, (1 - q.sum(1, keepdim=True)).clamp_min(0)], 1)
    table: dict = {}
    for (i, t), a in zip(draws, said):
        table.setdefault(HOT if t != 1.0 else states[i], Counter())["<unfinished>" if a is None else site.tokenizer.decode(list(a))] += 1
    return {
        "states": states, "highest": site.greedy(logits, cache, plan["answer_tokens"]), "drawn": {s: dict(c.most_common()) for s, c in table.items()}, "wanted": round(wanted, 4), "factor": {a: round(f, 4) for a, f in zip(arms, factor)},
        "displacement": {a: round(float((made[a] * f).norm(dim=-1).mean()) / norm, 4) for a, f in zip(arms, factor)}, "curve": {a: [round(x, 4) for x in c] for a, c in zip(arms, far)},
        "first token": {"divergence": [round(x, 4) for x in choice.divergence(share, share[:1]).tolist()], "entropy": [round(x, 4) for x in (torch.special.entr(share).sum(-1) / math.log(2)).tolist()]},
        "answer divergence": [round(x, 4) for x in choice.divergence(q, q[:1]).tolist()],
    }  # fmt: skip


# Run


def exact(site: Sites, entry, name: str, plan) -> dict:
    """Name rows at point 0 must equal a request with these words, and unchanged rows must change nothing."""
    ids, _, place = site.spans(None, entry["prompt"])
    donor, at, _ = site.spans(name, entry["prompt"])
    to = list(place)[len(place) - len(at) :]
    swapped = list(ids)
    for i, k in zip(to, at):
        swapped[i] = donor[k]
    rows, own = site.read([donor], [0])[0][0, list(at)], site.read([ids], [plan["points"][5]])[0][0]
    zeros = lambda n: torch.zeros(n, dtype=torch.long, device=site.device)  # noqa: E731
    items = [tuple(site.ids(s)) for s in choice.spellings(name)]
    value = lambda ids_, edits: site.score(*site.run(ids_, 1, edits), items)[0, :, 0]  # noqa: E731
    a = value(ids, {0: (zeros(len(to)), torch.tensor(to, device=site.device), rows)}) - value(swapped, {})
    b = value(ids, {plan["points"][5]: (zeros(len(ids)), torch.arange(len(ids), device=site.device), own)}) - value(ids, {})
    gap = {"name rows at point 0 against the same words": round(float(a.abs().max()), 4), "own rows against no change": round(float(b.abs().max()), 4)}
    return gap | {"passed": max(gap.values()) <= 1.0}


def measure(args, plan) -> int:
    clock = choice.Clock(args.started or time.time(), args.seconds)
    if (args.out / "transfer.json").exists():
        raise SystemExit("this folder holds an earlier result")
    entries = relations.load(relations.ENTRIES)
    if set(plan["categories"]) & residual.reserved(entries):
        raise SystemExit("the plan names a reserved category")
    result: dict = {"code": generate.code_state(contract.ROOT), "limit in seconds, from the start of the process": args.seconds, "stopped": None, "seconds": {}}
    write = lambda name, data: (args.out / name).write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")) + "\n", "utf-8")  # noqa: E731

    def log(text: str) -> None:
        result["seconds"][text] = round(clock.elapsed(), 1)
        if args.device == "cuda":
            result["peak allocated gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
        (args.out / "run.json").write_text(json.dumps(result, indent=1) + "\n", "utf-8")
        print(f"{clock.elapsed():.0f} s: {text}", flush=True)

    log("started")
    site = open_site(args)
    log("encoder loaded")
    result["wording"] = pick_wording(site, entries, plan)
    site.wording = WORDINGS[result["wording"]["chosen"]]
    log("wording chosen")
    pairs, result["kinds with more tokens than their category, of all listed"] = pairs_of(site, entries, plan)
    result["check"] = exact(site, entries[plan["categories"][0]], pairs[plan["categories"][0]][0], plan)
    if not result["check"]["passed"]:
        result["stopped"] = "a change of the rows does not equal the same words"
        log("end")
        return 1
    flat = [(c, n) for c, names in pairs.items() for n in names]
    said = site.answers([site.request(f"{n}, {entries[c]['prompt']}") for c, n in flat] + [site.request(n) for _, n in flat], plan["answer_tokens"])
    donors = [{"category": c, "kind": n, "name before the category": said[i], "name alone": said[len(flat) + i]} for i, (c, n) in enumerate(flat)]
    write("donors.json", donors)
    log("donors read")
    order = random.Random(plan["seed"] + 3).sample(plan["categories"], len(plan["categories"]))
    spans = [site.spans(None, entries[c]["prompt"]) for c in order]
    generic = site.read([s[0] for s in spans], plan["points"])
    others = torch.stack([g[:, s[2][-1]] for g, s in zip(generic, spans)])
    rows, metrics, longest = [], {}, 0.0
    for k, c in enumerate(order):
        if clock.left() < longest * 1.3 + 3:
            result["stopped"] = "the time limit, in part 1"
            break
        began = time.time()
        found, seen = transfer(site, entries[c], pairs[c], generic[k], others, k, plan)
        rows += [{"category": c, **r} for r in found]
        metrics[str(c)] = seen
        longest = max(longest, time.time() - began)
        if k == 0:
            log("first category, part 1")
    write("transfer.json", rows)
    np.savez_compressed(args.out / "rows.npz", **metrics)
    done = {r["category"] for r in rows}
    good = {(d["category"], d["kind"]): names_kind(d["name before the category"][0], d["kind"]) for d in donors if d["category"] in done}
    chosen = pick_site(curves(rows, good, plan), plan)
    result["place for part 2"] = chosen
    log(f"part 1, {len(done)} categories")
    notes, longest = [], 0.0
    if chosen and not result["stopped"]:
        made, norm = kind_directions(site, entries, plan, *chosen)
        log("directions made")
        for k, c in enumerate(order):
            if clock.left() < longest * 1.3 + 3:
                result["stopped"] = "the time limit, in part 2"
                break
            began = time.time()
            notes.append({"category": c, **seeded(site, entries[c], made, norm, *chosen, plan, k)})
            longest = max(longest, time.time() - began)
            if k == 0:
                log("first category, part 2")
        write("seeded.json", notes)
    log(f"part 2, {len(notes)} categories")
    log("end")
    return 0


def open_site(args) -> Sites:
    from semantic_expansion.backends import krea2

    text = krea2.TextEncoder.load(args.text_encoder, args.tokenizer, args.device)
    return Sites(getattr(text.text_encoder, "language_model", text.text_encoder), text.tokenizer)


# Reading


def as_notes(notes: Sequence[Mapping]) -> list[dict]:
    """Part 2 in the form that ``encoder_choice.blind`` reads."""
    return [{"category": r["category"], "answers": [a for a, _ in r["highest"] if a != "<unfinished>"], "drawn": r["drawn"]} for r in notes]


def judge_seeded(notes, label, plan) -> dict:
    rows, g = defaultdict(list), np.random.default_rng(0)
    for r in notes:
        own = label[r["category"]]
        kind = lambda t: ("U", t) if t == "<unfinished>" else own.get(choice.plain(t), ("U", t))  # noqa: E731, B023
        best, states = [(kind(a), p) for a, p in r["highest"]], np.array(r["states"])
        for a in (PLAIN, STRUCTURED, RANDOM, HOT):
            drawn = [kind(t) for t, n in r["drawn"][a].items() for _ in range(n)]
            many = statistics.fmean(len({drawn[i] for i in g.permutation(len(drawn))[: plan["compare_draws"]] if drawn[i][0] == "V"}) for _ in range(200))
            row = {"category": r["category"], "valid share": statistics.fmean(k[0] == "V" for k in drawn), "different valid kinds in equal draws": many, "too general": statistics.fmean(k[0] == "G" for k in drawn), "related, no member": statistics.fmean(k[0] == "W" for k in drawn), "unrelated": statistics.fmean(k[0] == "U" for k in drawn)}
            if a != HOT:
                at = np.where(states == a)[0]
                sure = [best[i][0] for i in at if best[i][0][0] == "V" and best[i][1] >= plan["committed"]]
                row |= {
                    "highest answer valid": statistics.fmean(best[i][0][0] == "V" for i in at), "other highest answer": statistics.fmean(best[i][0] != best[0][0] for i in at), "committed valid other answer": sum(k != best[0][0] for k in sure) / len(at),
                    "different committed valid answers": len(set(sure)), "probability of the highest answer": statistics.fmean(best[i][1] for i in at), "first-token divergence": float(np.mean(np.array(r["first token"]["divergence"])[at])), "first-token entropy": float(np.mean(np.array(r["first token"]["entropy"])[at])), "answer divergence": float(np.mean(np.array(r["answer divergence"])[at])),
                }  # fmt: skip
                if a != PLAIN:
                    row["displacement"] = r["displacement"][a]
            rows[a].append(row)
    table = {a: {n: interval([x[n] for x in v]) for n in v[0] if n != "category"} for a, v in rows.items()}
    gaps = {f"{a} - {b}": {n: interval([x[n] - y[n] for x, y in zip(rows[a], rows[b])]) for n in rows[a][0] if n != "category" and n in rows[b][0]} for a, b in ((STRUCTURED, RANDOM), (STRUCTURED, PLAIN), (RANDOM, PLAIN), (STRUCTURED, HOT), (RANDOM, HOT))}
    return {"categories": len(notes), "values": table, "differences": gaps, "absolute": {a: absolute(table, gaps, a, plan) for a in (STRUCTURED, RANDOM)}, "structured against random": incremental(table, gaps, plan)}


def absolute(table, gaps, arm: str, plan) -> str:
    if gaps[f"{arm} - {PLAIN}"]["different committed valid answers"][1] <= 0:
        return "no gain over the unchanged encoder"
    kept = table[arm]["valid share"][0] >= plan["rule"]["valid"] * table[PLAIN]["valid share"][0]
    return "more committed valid kinds, validity kept" if kept else "more committed valid kinds, validity lost"


def incremental(table, gaps, plan) -> str:
    gap, ratio = gaps[f"{STRUCTURED} - {RANDOM}"], table[STRUCTURED]["answer divergence"][0] / max(table[RANDOM]["answer divergence"][0], 1e-9)
    if not 1 / plan["rule"]["divergence_ratio"] <= ratio <= plan["rule"]["divergence_ratio"]:
        return "no statement, not matched for complete answers"
    return "advantage of the structured directions" if gap["committed valid other answer"][1] > 0 and gap["different committed valid answers"][1] > 0 else "no advantage shown"


def judge(out: Path, plan, entries) -> dict:
    rows, donors = relations.load(out / "transfer.json"), relations.load(out / "donors.json")
    done = {r["category"] for r in rows}
    donors = [d for d in donors if d["category"] in done]
    hit = lambda d, n: names_kind(d[n][0], d["kind"])  # noqa: E731
    good = {(d["category"], d["kind"]): hit(d, "name before the category") for d in donors}
    generic = [r for r in rows if r["site"] == PLAIN]
    table = curves(rows, good, plan)
    found = {
        "donors": {"pairs": len(donors), "categories": len(done), "name before the category": statistics.fmean(good.values()), "name alone": statistics.fmean(hit(d, "name alone") for d in donors), "failed": [[d["kind"], d["name before the category"][0]] for d in donors if not good[d["category"], d["kind"]]]},
        "generic request already gives the kind": [r["kind"] for r in generic if names_kind(r["answer"], r["kind"])],
        "curves": table, "carrying": carrying(table, plan), "place for part 2": pick_site(table, plan),
    }  # fmt: skip
    data = np.load(out / "rows.npz")
    mean = np.mean([data[k].astype(np.float32).mean(0) for k in data.files], 0)
    found["rows of the encoder"] = {s: {str(p): {str(t): dict(zip(METRICS, np.round(mean[i, a, b], 3).tolist())) for b, t in enumerate(plan["points"])} for a, p in enumerate(plan["points"])} for i, s in enumerate(SITES)}
    if (out / "seeded.json").exists():
        lines = [(out / n).read_text("utf-8").splitlines() for n in ("blind.txt", "letters.txt")]
        found["part 2"] = judge_seeded(relations.load(out / "seeded.json"), choice.read_labels(*lines, entries), plan)
    return found


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("measure", "blind", "judge"))
    for name in ("text-encoder", "tokenizer"):
        parser.add_argument(f"--{name}", type=Path)
    parser.add_argument("--out", type=Path, default=FOLDER)
    parser.add_argument("--seconds", type=float, default=108, help="limit from the start of the process, loading included")
    parser.add_argument("--started", type=float, help="time at which the process was started, in seconds since 1970")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    plan = json.loads(PLAN.read_text("utf-8"))
    if args.command == "measure":
        return measure(args, plan)
    entries = relations.load(relations.ENTRIES)
    if args.command == "blind":
        if (args.out / "seeded.json").exists():
            (args.out / "blind.txt").write_text("\n".join(choice.blind(as_notes(relations.load(args.out / "seeded.json")), entries)) + "\n", "utf-8")
        return 0
    found = judge(args.out, plan, entries)
    (args.out / "score.json").write_text(json.dumps(found, indent=1, ensure_ascii=False) + "\n", "utf-8")
    print(json.dumps({k: found[k] for k in ("donors", "carrying", "place for part 2")}, indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
