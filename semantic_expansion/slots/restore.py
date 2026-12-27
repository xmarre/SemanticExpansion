"""Can one network without prompt and category turn an unclear code into one clear kind that it never saw?

``train``: checks, one training and the evaluation. Stored states only, no encoder, no images.
``evaluate``: the evaluation again from the saved network, on any device.
``draw`` and ``judge``: a reading of the answers without their source. CPU.
The network sees only a code. The references judge its answers and are no part of it.
Protocol: ``docs/experiments/krea2-restoration.md``.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import statistics
import time
from collections import Counter, defaultdict
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

import torch
from torch import nn

from semantic_expansion import contract, generate
from semantic_expansion.slots import choice, clean, learned_feedback, neutral, relations, residual, teacher, whole_name
from semantic_expansion.slots.clean import NEUTRAL, SAVED, STORED
from semantic_expansion.slots.neutral import References, share
from semantic_expansion.slots.residual import POINT, RANDOM, degrees
from semantic_expansion.slots.selection import unit

FOLDER = relations.FOLDER.parent / "krea2-restoration"
RANDOM_CLEAN = f"{RANDOM} as {STORED}"
UNTOUCHED, RESTORED, LAST, LINEAR, RETRIEVED = "untouched", "restored", "restored, last step", "linear forecast", "nearest training identity"
TREATMENTS = (UNTOUCHED, RESTORED, LAST, LINEAR, RETRIEVED)
SOURCES = (STORED, RANDOM_CLEAN, POINT, SAVED)  # read without their origin
MAIN = (STORED, RANDOM_CLEAN)
OWN = "level read from the code"
STARTS = (0.3, 0.45, 0.6)
ANGLES = (30, 45, 60, 70)
OLD_LIMIT = 0.75
LOOKS = (1000, 2000, 4000, 8000, 14000, 20000)
PARTS, BATCH, WIDTH, STEPS, LEAST = 32, 1024, 1024, 20000, 4000
FAR_NAME = 20  # a kind outside the nearest 20 of the input is another region
Treatment = Callable[[torch.Tensor], torch.Tensor]


# Which kinds may the network see?


def tokens(key: str) -> tuple[str, ...]:
    return tuple(re.sub(r"s$", "", t) if len(t) > 3 else t for t in re.sub(r"[^a-z0-9 ]", " ", key.replace("'", "")).split())


def related_names(names: Sequence[str], held: Sequence[str]) -> set[str]:
    """Names that spell a held name in another way, or that are a narrower or broader form of it with the same last word."""
    joined, sets, last = {"".join(tokens(k)) for k in held}, {frozenset(tokens(k)) for k in held}, defaultdict(list)
    for k in held:
        if tokens(k):
            last[tokens(k)[-1]].append(set(tokens(k)))
    out = set()
    for k in names:
        t = tokens(k)
        if t and ("".join(t) in joined or frozenset(t) in sets or any(set(t) <= s or s <= set(t) for s in last.get(t[-1], ()))):
            out.add(k)
    return out


def permitted(d: choice.Data, refs: References, hidden: set[int], closest: float = 25.0) -> tuple[torch.Tensor, torch.Tensor, dict]:
    """Rows that may train, the held kinds, and what was removed.

    Held: every kind after or listed for a dev, near or far category, and the kinds that no training ever used.
    """
    split = [e.split for e in d.s.entries]
    is_train = torch.tensor([split[c] == "train" and c not in hidden for c in d.category.tolist()], device=d.device)
    is_open = torch.tensor([split[c] != "train" and c not in hidden for c in d.category.tolist()], device=d.device)
    held = torch.zeros(d.kinds, dtype=torch.bool, device=d.device)
    held[d.number[is_open]] = True
    for c, own in d.listed.items():
        if split[c] != "train" and c not in hidden:
            held[own] = True
    held[d.number[is_train & ~d.known[d.number]]] = True
    base = torch.zeros_like(held)
    base[d.number[is_train & d.used]] = True
    same = base & held
    left = base & ~held
    names = [d.key[k] for k in left.nonzero()[:, 0].tolist()]
    close = related_names(names, [d.key[k] for k in held.nonzero()[:, 0].tolist()])
    named = left & torch.tensor([k in close for k in d.key], device=d.device)
    left = left & ~named
    kinds, others = left.nonzero()[:, 0], held.nonzero()[:, 0]
    others = others[refs.at[others] >= 0]
    near = torch.cat([(part @ refs.codes[refs.at[others]].T).amax(1) for part in refs.codes[refs.at[kinds]].split(1024)])
    beside = kinds[degrees(near) < closest]
    left[beside] = False
    rows = (is_train & d.used & left[d.number]).nonzero()[:, 0]
    return rows, held, {"training kinds before": int(base.sum()), "removed, the same kind": int(same.sum()), "removed, other spelling, narrower or broader name": int(named.sum()), f"removed, neutral code closer than {closest:g} degrees": len(beside), "kinds left": int(left.sum()), "rows left": len(rows), "held kinds": int(held.sum()), "smallest angle between a training kind and a held kind": round(float(degrees(near[degrees(near) >= closest]).min()), 2)}


# Network


class Restorer(nn.Module):
    """A code between a corruption and a kind gives the kind. No other input. ``level`` estimates how much of the kind is present."""

    def __init__(self, size: int, width: int = WIDTH, blocks: int = 4, dropout: float = 0.1):
        super().__init__()
        self.scale = size**0.5
        self.register_buffer("waves", 2.0 ** torch.arange(6) * math.pi / 2)
        self.register_buffer("lengths", torch.ones(101))
        self.first, self.last = nn.Linear(size, width), nn.Linear(width, size)
        self.time = nn.Sequential(nn.Linear(12, width), nn.SiLU(), nn.Linear(width, 2 * width * blocks))
        self.norms = nn.ModuleList(nn.LayerNorm(width, elementwise_affine=False) for _ in range(blocks))
        self.body = nn.ModuleList(nn.Sequential(nn.Linear(width, 2 * width), nn.SiLU(), nn.Dropout(dropout), nn.Linear(2 * width, width)) for _ in range(blocks))
        self.of_level = nn.Sequential(nn.Linear(size, width), nn.SiLU(), nn.LayerNorm(width), nn.Linear(width, width), nn.SiLU(), nn.Linear(width, 1))
        nn.init.zeros_(self.last.weight)
        nn.init.zeros_(self.last.bias)

    def forward(self, y: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        """``y`` ``(N, D)`` and level ``a`` ``(N, 1)`` give the forecast of the kind."""
        x = self.first(y * self.scale)
        for part, norm, body in zip(self.time(torch.cat([(a * self.waves).sin(), (a * self.waves).cos()], -1)).chunk(len(self.body), -1), self.norms, self.body):
            size, move = part.chunk(2, -1)
            x = x + body(norm(x) * (1 + size) + move)
        return a * y + self.last(nn.functional.silu(x)) / self.scale

    def level(self, codes: torch.Tensor) -> torch.Tensor:
        return self.of_level(unit(codes) * self.scale).sigmoid()

    def length(self, a: torch.Tensor) -> torch.Tensor:
        return self.lengths[(a * 100).round().long().clamp(0, 100)]

    @torch.no_grad()
    def restore(self, codes: torch.Tensor, start: float | str, parts: int = PARTS) -> torch.Tensor:
        """Unit codes ``(..., D)`` to unit codes, along the learned way from the start level to 1."""
        u = unit(codes).flatten(0, -2)
        a0 = self.level(u).clamp(0.1, 0.99) if start == OWN else torch.full((len(u), 1), float(start), device=u.device)
        y = u * self.length(a0)
        for j in range(parts):
            a = a0 + (1 - a0) * j / parts
            y = y + (self(y, a) - y) / (parts - j)
        return unit(y).view_as(codes)


class Corruption:
    """States between a corruption and a permitted training code. Three equally strong forms of corruption."""

    def __init__(self, d: choice.Data, rows: torch.Tensor):
        order = rows[d.category[rows].argsort()]
        self.x, category = d.x[order], d.category[order]
        _, at, count = category.unique_consecutive(return_inverse=True, return_counts=True)
        self.begin, self.count = (count.cumsum(0) - count)[at], count[at]
        self.middle = self.x.mean(0)

    def shaped(self, n: int, g: torch.Generator, mix: int = 256) -> torch.Tensor:
        """Noise along the differences of real codes."""
        pool = self.x[torch.randint(len(self.x), (mix,), generator=g, device=self.x.device)] - self.middle
        return unit(torch.randn(n, mix, generator=g, device=self.x.device) @ pool)

    def siblings(self, row: torch.Tensor, g: torch.Generator) -> torch.Tensor:
        """The mean of 1, 2, 4 or 8 permitted codes of the same category."""
        n = len(row)
        many = 2 ** torch.randint(4, (n, 1), generator=g, device=row.device)
        pick = self.begin[row][:, None] + (torch.rand(n, 8, generator=g, device=row.device) * self.count[row][:, None]).long()
        return unit((self.x[pick] * (torch.arange(8, device=row.device)[None] < many)[..., None]).sum(1))

    def batch(self, n: int, g: torch.Generator, level: float | None = None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """State, level and goal."""
        device = self.x.device
        row = torch.randint(len(self.x), (n,), generator=g, device=device)
        kind = torch.randint(3, (n, 1), generator=g, device=device)
        even = unit(torch.randn(n, self.x.shape[1], generator=g, device=device))
        start = torch.where(kind == 0, even, torch.where(kind == 1, self.shaped(n, g), self.siblings(row, g)))
        a = 0.1 + 0.9 * torch.rand(n, 1, generator=g, device=device) if level is None else torch.full((n, 1), level, device=device)
        return (1 - a) * start + a * self.x[row], a, self.x[row]

    def lengths(self, g: torch.Generator) -> torch.Tensor:
        return torch.stack([self.batch(2048, g, i / 100)[0].norm(dim=1).mean() for i in range(101)])


def loss_of(model: Restorer, y: torch.Tensor, a: torch.Tensor, goal: torch.Tensor) -> torch.Tensor:
    away = (model(y, a) - goal).square().sum(1, keepdim=True)
    return (away / ((1 - a).square() + 0.1)).mean() + (model.level(y) - a).square().mean()


def linear_forecast(corrupt: Corruption, level: float, g: torch.Generator, batches: int = 100, ridge: float = 1e-3) -> Treatment:
    """The best linear forecast of the kind from the direction of a state at this level."""
    size = corrupt.x.shape[1]
    a, b = torch.zeros(size + 1, size + 1, device=corrupt.x.device, dtype=torch.float64), torch.zeros(size + 1, size, device=corrupt.x.device, dtype=torch.float64)
    one = lambda u: torch.cat([u, torch.ones(len(u), 1, device=u.device)], 1)  # noqa: E731
    for _ in range(batches):
        y, _, goal = corrupt.batch(2048, g, level)
        u = one(unit(y)).double()
        a, b = a + u.T @ u, b + u.T @ goal.double()
    w = torch.linalg.solve(a + ridge * a.diagonal().mean() * torch.eye(size + 1, device=a.device, dtype=a.dtype), b).float()
    return lambda codes: unit(one(codes.flatten(0, -2)) @ w).view_as(codes)


def retrieve(corrupt: Corruption, codes: torch.Tensor) -> torch.Tensor:
    return torch.cat([corrupt.x[(part @ corrupt.x.T).argmax(1)] for part in codes.flatten(0, -2).split(4096)]).view_as(codes)


# Judgment


def looked(refs: References, codes: torch.Tensor, before: torch.Tensor, limits: Mapping[str, float], where: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
    """Answers of flat codes. ``before`` are the same codes without any treatment."""
    out: dict[str, list] = defaultdict(list)
    for i in range(0, len(codes), 4096):
        got = refs.answers(codes[i : i + 4096], None if where is None else where[i : i + 4096])
        old = before[i : i + 4096] @ refs.codes.T
        mine = old.gather(1, refs.at[got["kind"]][:, None])
        got["other region"] = (old > mine).sum(1) >= FAR_NAME
        got["moved"] = degrees((codes[i : i + 4096] * before[i : i + 4096]).sum(1))
        for k, v in got.items():
            out[k].append(v)
    found = {k: torch.cat(v) for k, v in out.items()}
    return found | {n: found["ratio"] <= v for n, v in limits.items()}


def restored_table(refs: References, treatments: Mapping[str, Treatment], codes: torch.Tensor, own: torch.Tensor, limits: Mapping[str, float], groups: Mapping[str, torch.Tensor]) -> dict:
    """Recovery of known kinds. For every treatment, group and measure."""
    out: dict = defaultdict(dict)
    for name, use in treatments.items():
        v = looked(refs, use(codes), codes, limits)
        right = v["kind"] == own
        for group, m in groups.items():
            if m.any():
                out[group][name] = {"codes": int(m.sum()), "same kind": share(right[m]), **{f"same kind and {n}": share((right & v[n])[m]) for n in limits}, "median ratio": round(float(v["ratio"][m].median()), 4), "other region": share(v["other region"][m])}
    return dict(out)


def selector_table(refs: References, treatments: Mapping[str, Treatment], codes: torch.Tensor, at: torch.Tensor, seen: torch.Tensor, limits: Mapping[str, float]) -> dict:
    """``codes`` ``(C, S, D)``. The lists are incomplete, so *listed* is a lower limit of *valid*."""
    where, out = at.repeat_interleave(codes.shape[1]), {}
    for name, use in treatments.items():
        v = looked(refs, use(codes).flatten(0, 1), codes.flatten(0, 1), limits, where)
        kind = v["kind"].view(len(at), -1).tolist()
        good = v["listed"].view(len(at), -1).tolist()
        total = Counter(k for r in kind for k in r)
        out[name] = {"listed": share(v["listed"]), **{f"{n}": share(v[n]) for n in limits}, **{f"listed and {n}": share(v["listed"] & v[n]) for n in limits}, "median ratio": round(float(v["ratio"].median()), 4), "different listed kinds": round(statistics.fmean(len({k for k, x in zip(r, g) if x}) for r, g in zip(kind, good)), 3), "share of the most frequent kind": round(statistics.fmean(Counter(r).most_common(1)[0][1] / len(r) for r in kind), 4), "share of the ten most frequent kinds of all categories": round(sum(n for _, n in total.most_common(10)) / sum(total.values()), 4),
                     "kind in the training of the network": share(seen[v["kind"]]), "listed, not in the training of the network": share(v["listed"] & ~seen[v["kind"]]), "other region": share(v["other region"]), "mean angle moved": round(float(v["moved"].mean()), 2)}  # fmt: skip
    return out


def geometry(refs: References, basis: torch.Tensor, middle: torch.Tensor, codes: torch.Tensor) -> dict:
    """Is a code of the selector like a code with noise? ``basis`` holds the strongest 64 directions of the training codes."""
    flat = codes.flatten(0, -2)
    near = torch.cat([(p @ refs.codes.T).topk(50, 1).values for p in flat.split(4096)])
    away = (2 - 2 * near).clamp_min(0).sqrt()
    off = flat - middle
    return {"distance to the nearest kind": round(float(away[:, 0].median()), 4), "ratio": round(float((away[:, 0] / away[:, 1]).median()), 4), "distance to kind 50 against the nearest": round(float((away[:, 49] / away[:, 0]).median()), 4), "part in the strongest 64 directions": round(float(((off @ basis).square().sum(1) / off.square().sum(1)).mean()), 4), "distance to the mean of all training codes": round(float(off.norm(dim=1).median()), 4)}


def noisy(codes: torch.Tensor, side: torch.Tensor, angle: float) -> torch.Tensor:
    a = math.radians(angle)
    return math.cos(a) * codes + math.sin(a) * unit(side - (side * codes).sum(-1, keepdim=True) * codes)


def between(a: torch.Tensor, b: torch.Tensor, part: float) -> torch.Tensor:
    return unit(part * a + (1 - part) * b)


def mixtures(d: choice.Data, refs: References, own_rows: Mapping[int, torch.Tensor], chosen: Sequence[int], open_rows: torch.Tensor, seeds: int, g: torch.Generator) -> dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Codes between kinds: the code, the main kind, the other kind (or -1) and the category."""
    first_row = torch.full((d.kinds,), -1, dtype=torch.long, device=d.device)
    first_row[d.number[open_rows].flip(0)] = open_rows.flip(0)
    out: dict[str, list] = defaultdict(list)
    for c in chosen:
        rows = own_rows[c]
        if len(d.number[rows].unique()) < 2:
            continue
        a = rows[torch.randint(len(rows), (seeds,), generator=g, device=d.device)]
        other = (d.number[rows][None] != d.number[a][:, None]).float()
        b = rows[torch.multinomial(other, 1, generator=g)[:, 0]]
        near = (d.x[a] @ refs.codes.T).masked_fill(d.is_listed[c][refs.kinds][None] | (first_row[refs.kinds] < 0)[None], -2).topk(10, 1).indices
        wrong = first_row[refs.kinds[near[torch.arange(seeds, device=d.device), torch.randint(10, (seeds,), generator=g, device=d.device)]]]
        many = rows[torch.randint(len(rows), (seeds, 8), generator=g, device=d.device)]
        where, none = torch.full((seeds,), c, device=d.device), torch.full((seeds,), -1, device=d.device)
        for part in (0.5, 0.7):
            out[f"two siblings, {part:g} of the first"].append((between(d.x[a], d.x[b], part), d.number[a], d.number[b], where))
            out[f"kind and related kind outside the list, {part:g} of the kind"].append((between(d.x[a], d.x[wrong], part), d.number[a], d.number[wrong], where))
        out["mean of eight siblings"].append((unit(d.x[many].sum(1)), none, none, where))
    return {k: tuple(torch.cat(x) for x in zip(*v)) for k, v in out.items()}  # type: ignore[misc]


def mixture_table(refs: References, treatments: Mapping[str, Treatment], made: Mapping, limits: Mapping[str, float]) -> dict:
    out: dict = defaultdict(dict)
    for kind, (codes, first, second, where) in made.items():
        for name, use in treatments.items():
            v = looked(refs, use(codes), codes, limits, where)
            a, b = v["kind"] == first, v["kind"] == second
            out[kind][name] = {"codes": len(codes), "listed": share(v["listed"]), **{n: share(v[n]) for n in limits}, **{f"listed and {n}": share(v["listed"] & v[n]) for n in limits}, "median ratio": round(float(v["ratio"].median()), 4), "first kind": share(a), "second kind": share(b), "another kind": share(~a & ~b), "other region": share(v["other region"])}
    return dict(out)


def clarity(d: choice.Data, refs: References, rows: Mapping[str, torch.Tensor], made: Mapping[str, Mapping]) -> dict:
    """Which limit fits the whole population? Fixed rule: 90% of the exact codes of training categories that find their own kind pass."""
    def ratios(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        got = [refs.answers(p) for p in x.split(4096)]
        return torch.cat([g["ratio"] for g in got]), torch.cat([g["kind"] for g in got])

    out: dict = {"exact codes": {}, "even mixtures of two siblings": {}}
    limit = OLD_LIMIT
    levels = (0.1, 0.25, 0.5, 0.75, 0.9, 0.95)
    for split, own in rows.items():
        r, k = ratios(d.x[own])
        good = r[k == d.number[own]]
        if split == "train":
            limit = round(float(good.double().quantile(0.9)), 4)
        out["exact codes"][split] = {"codes": len(own), "same kind": share(k == d.number[own]), "ratio, quantiles 0.1 0.25 0.5 0.75 0.9 0.95": [round(float(good.double().quantile(q)), 4) for q in levels]}
    for split, mix in made.items():
        r, _ = ratios(mix["two siblings, 0.5 of the first"][0])
        out["even mixtures of two siblings"][split] = {"codes": len(r), "ratio, quantiles 0.1 0.25 0.5 0.75 0.9 0.95": [round(float(r.double().quantile(q)), 4) for q in levels], "pass the new limit": share(r <= limit), f"pass {OLD_LIMIT}": share(r <= OLD_LIMIT)}
    fits = out["even mixtures of two siblings"]["train"]["pass the new limit"] <= 0.10
    return out | {"limit of the population": limit, "separates mixtures": fits, "limit": limit if fits else OLD_LIMIT}


# Run


def selectors(d: choice.Data, arms: clean.Arms, flows: Mapping, saved: Mapping, at: torch.Tensor, seeds: int) -> dict[str, torch.Tensor]:
    """The answers of the saved selectors, repeated from their weights."""
    noise, anchor, out = arms.noise(seeds), arms.place_anchor[at], {}
    weights = {SAVED: saved["best"][residual.RESIDUAL], STORED: flows["best"][STORED], NEUTRAL: flows["best"][NEUTRAL]}
    with torch.no_grad():
        for name, w in weights.items():
            model = arms.model(name, w)
            out[name] = clean.to_code(clean.follow(clean.learned(model, d.place[at]), noise, len(at), arms.settings.flow_parts), model, anchor)
        for name in tuple(weights):
            arms.ways = arms.ways_of[name]
            out[f"{RANDOM} as {name}"] = residual.random_ways(arms, out[name], anchor)
    return out | {POINT: anchor[:, None]}


def fit(args, clock, d, corrupt: Corruption, steps: int, log: Callable[[str], None], result: dict) -> dict[int, dict[str, torch.Tensor]]:
    """One training. The moving average of the weights is kept at every look."""
    sync = torch.cuda.synchronize if d.device.type == "cuda" else lambda: None

    def fresh(count: int) -> tuple[choice.Trainer, torch.Generator]:
        torch.manual_seed(0)
        g = torch.Generator(d.device).manual_seed(0)
        model = Restorer(d.x.shape[1], args.width)
        model.lengths = corrupt.lengths(torch.Generator(d.device).manual_seed(5)).cpu()
        return choice.Trainer(model.to(d.device), choice.Settings(), count, d.device), g

    trial, g = fresh(steps)
    for i in range(120):
        if i == 20:
            sync()
            began = time.monotonic()
        trial.step(loss_of(trial.model, *corrupt.batch(args.batch, g)))
    sync()
    pace = (time.monotonic() - began) / 100
    count = min(steps, int(clock.left(clock.reserve) / (1.1 * pace)))
    result["speed"] = {"steps each second": round(1 / pace, 1), "steps": count, "values of the network": sum(p.numel() for p in trial.model.parameters())}
    log("speed measured")
    if count < args.least:
        raise learned_feedback.OutOfTime
    trainer, g = fresh(count)
    kept, result["loss"], looks = {}, {}, {k for k in LOOKS if k < count} | {count}
    for step in range(1, count + 1):
        trainer.step(loss_of(trainer.model, *corrupt.batch(args.batch, g)))
        if step in looks:
            clock.need(clock.reserve * 0.6)
            kept[step] = {k: v.detach().clone() for k, v in trainer.average.copy.state_dict().items()}
            result["loss"][str(step)] = round(trainer.mean(), 5)
    return kept


def network(args, d: choice.Data, weights: Mapping[str, torch.Tensor]) -> Restorer:
    model = Restorer(d.x.shape[1], args.width).to(d.device)
    model.load_state_dict(weights)
    return model.eval().requires_grad_(False)


@torch.no_grad()
def pick(refs: References, options: Mapping[tuple, Treatment], codes: Sequence[torch.Tensor], at: torch.Tensor, limit: float) -> tuple[tuple, dict]:
    """Dev categories only: listed, plus listed and clear, as mean of the selectors."""
    value = {}
    for name, use in options.items():
        parts = [looked(refs, use(x).flatten(0, 1), x.flatten(0, 1), {"clear": limit}, at.repeat_interleave(x.shape[1])) for x in codes]
        value[name] = round(statistics.fmean(share(v["listed"]) + share(v["listed"] & v["clear"]) for v in parts), 4)
    return max(value, key=lambda k: value[k]), {str(k): v for k, v in value.items()}


def run(args, settings: choice.Settings) -> int:
    clock = learned_feedback.Clock(args.out / "time.json", args.command, args.minutes, args.reserve)
    device, store = torch.device(args.device), args.out / "restorer.pt"
    if args.command == "train" and store.exists():
        raise SystemExit("this folder holds an earlier result")
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
    hidden = args.hidden if args.hidden is not None else residual.reserved(relations.load(relations.ENTRIES))
    result: dict = {"code": generate.code_state(contract.ROOT), "limit in minutes": args.minutes, "stopped": None, "seconds": {}, "reserved categories, not used": sorted(hidden)}

    def save(name: str, data) -> None:
        (args.out / name).write_text(json.dumps(data, indent=1 if isinstance(data, dict) else None, ensure_ascii=False) + "\n", "utf-8")

    def log(text: str) -> None:
        result["seconds"][text] = round(clock.elapsed(), 1)
        if device.type == "cuda":
            result["peak allocated gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
        save(f"{args.command}.json", result)
        (args.out / "progress.txt").write_text(f"{clock.elapsed():.0f} s: {text}\n")
        clock.write()
        print(f"{clock.elapsed():.0f} s: {text}", flush=True)

    try:
        d = choice.Data(*choice.stored(args), device)
        found = torch.load(args.references, weights_only=True, map_location=device)
        refs = References(d, found["kinds"], found["codes"].float())
        saved, flows = (torch.load(p, weights_only=True, map_location=device) for p in (args.flows, args.clean))
        arms = clean.Arms(d, refs, settings, settings.steps)
        groups = {split: [c for c in d.of(split, settings.judged) if c not in hidden] for split in choice.SPLITS}
        at = {k: torch.tensor(v, device=device) for k, v in groups.items()}
        result["categories"] = {k: len(v) for k, v in groups.items()}
        codes = {k: selectors(d, arms, flows, saved, v, settings.seeds) for k, v in at.items()}
        earlier, repeat = defaultdict(list), []
        for r in relations.load(args.earlier):
            if r["source"] == STORED:
                earlier[r["category"]].append(r["kind"])
        for split in ("near", "far"):
            few = codes[split][STORED][:, : residual.DRAWS]
            kinds = refs.answers(few.flatten(0, 1))["kind"].view(len(few), -1).tolist()
            repeat += [d.key[k] == e for c, row in zip(groups[split], kinds) for k, e in zip(row, earlier[c])]
        result["earlier answers of the clean-code flow repeated"] = [sum(repeat), len(repeat)]
        log("loaded")
        rows, _, result["leakage"] = permitted(d, refs, hidden)
        seen = torch.zeros(d.kinds, dtype=torch.bool, device=device)
        seen[d.number[rows]] = True
        corrupt = Corruption(d, rows)
        open_rows = (~torch.isin(d.category, torch.tensor(sorted(hidden), dtype=torch.long, device=device))).nonzero()[:, 0]
        listed = open_rows[d.is_listed[d.category[open_rows], d.number[open_rows]]]
        own_rows = {c: listed[d.category[listed] == c] for v in groups.values() for c in v}
        exact = {k: torch.cat([own_rows[c] for c in v]) for k, v in groups.items()}
        g = torch.Generator(device).manual_seed(11)
        mixed = {k: mixtures(d, refs, own_rows, v, open_rows, 16, g) for k, v in groups.items()}
        result["clarity"] = clarity(d, refs, exact, mixed)
        limit = result["clarity"]["limit"]
        limits = {"clear": limit, f"clear at {OLD_LIMIT}": OLD_LIMIT}
        log("checked")
        if sum(repeat) < 0.99 * len(repeat) or result["leakage"]["kinds left"] < args.least_kinds:
            result["stopped"] = "a check failed"
            log("end")
            return 1
        if args.command == "train":
            torch.save(fit(args, clock, d, corrupt, args.steps, log, result), store)
            log("trained and saved")
        kept = torch.load(store, weights_only=True, map_location=device)
        # Everything that has a choice is chosen on dev categories.
        dev = [codes["dev"][n][:, :8] for n in (SAVED, STORED, NEUTRAL, *(f"{RANDOM} as {n}" for n in (SAVED, STORED, NEUTRAL)))]
        models = {k: network(args, d, w) for k, w in kept.items()}
        way = lambda m, s: lambda x: m.restore(x, s)  # noqa: E731
        best, result["choice on dev categories"] = pick(refs, {(k, s): way(m, s) for k, m in models.items() for s in (OWN, *STARTS)}, dev, at["dev"], limit)
        lines = {(v,): linear_forecast(corrupt, v, torch.Generator(device).manual_seed(6)) for v in STARTS}
        straight, result["choice of the linear forecast"] = pick(refs, lines, dev, at["dev"], limit)
        last = max(models)
        result["chosen"] = {"step": best[0], "start": best[1], "last step": last, "level of the linear forecast": straight[0]}
        treatments: dict[str, Treatment] = {UNTOUCHED: lambda x: x, RESTORED: way(models[best[0]], best[1]), LAST: way(models[last], best[1]), LINEAR: lines[straight], RETRIEVED: lambda x: retrieve(corrupt, x), "restored, with the level read from the code": way(models[best[0]], OWN)}
        log("chosen")
        # 1. Codes of known kinds.
        clock.need(20)
        basis = torch.linalg.svd(corrupt.x - corrupt.middle, full_matrices=False).Vh[:64].T
        shape = lambda x: geometry(refs, basis, corrupt.middle, x)  # noqa: E731
        result["geometry"], result["known kinds"] = {"exact codes": shape(d.x[exact["far"]])}, {}
        every = torch.cat([exact[k] for k in groups])
        split_of = torch.cat([torch.full((len(exact[k]),), i, device=device) for i, k in enumerate(groups)])
        few = torch.randperm(len(every), generator=g, device=device)[:12000]
        every, split_of = every[few], split_of[few]
        own = d.number[every]
        held_out = {"kinds in the training of the network": seen[own], "kinds of training categories, never trained": (split_of == 0) & ~d.known[own], "dev, near and far categories": split_of > 0, "near categories": split_of == list(groups).index("near"), "far categories": split_of == list(groups).index("far")}
        angle = torch.cat([degrees((p @ refs.codes[seen[refs.kinds]].T).amax(1)) for p in refs.codes[refs.at[own]].split(4096)])
        held_out |= {f"unseen kinds, nearest training kind at {a} to {b} degrees": ~seen[own] & (angle >= a) & (angle < b) for a, b in ((0, 40), (40, 50), (50, 90))}
        result["known kinds"]["exact codes"] = restored_table(refs, treatments, d.x[every], own, limits, held_out)
        for form in ("even noise", "noise along real differences"):
            side = torch.randn(len(every), d.x.shape[1], generator=g, device=device) if form == "even noise" else torch.cat([corrupt.shaped(len(p), g) for p in every.split(1024)])
            for a in ANGLES:
                x = noisy(d.x[every], side, a)
                result["known kinds"][f"{form}, {a} degrees"] = restored_table(refs, treatments, x, own, limits, held_out)
                result["geometry"][f"{form}, {a} degrees"] = shape(x[split_of > 1])
        log("known kinds judged")
        # 2. Mixtures, and 3. the answers of the selectors.
        result["mixtures"] = {k: mixture_table(refs, treatments, v, limits) for k, v in mixed.items()}
        for name, (x, *_) in mixed["far"].items():
            result["geometry"][name] = shape(x)
        result["selectors"], answers = {}, []
        for split, by in codes.items():
            result["selectors"][split] = {n: selector_table(refs, treatments, x, at[split], seen, limits) for n, x in by.items()}
            if split in ("near", "far"):
                for n, x in by.items():
                    result["geometry"][f"{n}, {split}"] = shape(x)
                    draws = x[:, : residual.DRAWS]
                    for t in TREATMENTS if n in SOURCES else ():
                        v = looked(refs, treatments[t](draws).flatten(0, 1), draws.flatten(0, 1), limits)
                        answers += [{"category": groups[split][i // draws.shape[1]], "split": split, "source": n, "treatment": t, "kind": d.key[k], "seen": bool(seen[k]), "trained": bool(seen[k]), "ratio": round(float(v["ratio"][i]), 4), "other region": bool(v["other region"][i])} for i, k in enumerate(v["kind"].tolist())]
        save("answers.json", answers)
        log("selectors judged")
        result["synthetic gate"] = synthetic(result)
    except learned_feedback.OutOfTime:
        result["stopped"] = "the time limit"
    log("end")
    return 0


# Fixed criteria


def synthetic(result: Mapping) -> dict:
    """Unseen categories, at the angle whose distance to the nearest kind is closest to that of the clean-code flow."""
    shape, goal = result["geometry"], result["geometry"][f"{STORED}, far"]["distance to the nearest kind"]
    out = {}
    for form in ("even noise", "noise along real differences"):
        a = min(ANGLES, key=lambda a: abs(shape[f"{form}, {a} degrees"]["distance to the nearest kind"] - goal))
        row = result["known kinds"][f"{form}, {a} degrees"]["dev, near and far categories"]
        value = {t: row[t]["same kind and clear"] for t in TREATMENTS}
        out[form] = {"matched angle": a} | value | {"passed": value[RESTORED] - max(value[UNTOUCHED], value[LINEAR], value[RETRIEVED]) >= 0.10}
    known = result["known kinds"]["exact codes"]["dev, near and far categories"]
    trained = [result["known kinds"][f"{f}, {out[f]['matched angle']} degrees"]["kinds in the training of the network"] for f in ("even noise", "noise along real differences")]
    return out | {"passed": any(out[f]["passed"] for f in ("even noise", "noise along real differences")), "trained kinds improve": any(r[RESTORED]["same kind and clear"] - r[UNTOUCHED]["same kind and clear"] >= 0.10 for r in trained), "exact codes keep their kind": [known[UNTOUCHED]["same kind"], known[RESTORED]["same kind"]], "no damage": known[RESTORED]["same kind"] >= 0.9 * known[UNTOUCHED]["same kind"]}


def actual(differences: Mapping[str, Mapping[str, Sequence[float]]]) -> dict:
    """``differences``: restored minus each other treatment, as mean and interval."""
    base = differences[UNTOUCHED]
    parts = {"clear and valid, at least 0.20 more than untouched": base["valid and clear"][0] >= 0.20 and base["valid and clear"][1] > 0,
             "clear and valid, at least 0.10 more than linear and retrieval": all(differences[t]["valid and clear"][0] >= 0.10 and differences[t]["valid and clear"][1] > 0 for t in (LINEAR, RETRIEVED)),
             "valid, at most 0.05 lost": base["valid"][0] >= -0.05, "different valid kinds, at most 0.2 lost": base["different valid kinds"][0] >= -0.2, "unrelated, at most 0.05 more": base["unrelated"][0] <= 0.05, "contradictions, at most 0.05 more": base["contradiction"][0] <= 0.05}  # fmt: skip
    return parts | {"passed": all(parts.values())}


def conclude(gate: Mapping, real: Mapping[str, Mapping]) -> str:
    if any(v["passed"] for v in real.values()) and gate["no damage"]:
        return "restoration improves real selector outputs" if gate["passed"] else "real selector outputs improve, but known unseen kinds are not restored"
    if gate["passed"]:
        return "restoration of unseen kinds works on artificial corruption only"
    return "only trained kinds are restored" if gate["trained kinds improve"] else "nothing is restored"


# Reading


def draw(rows: Sequence[Mapping], places: set[int], entries: Sequence[Mapping], known: Mapping[tuple[int, str], str], hidden: set[int], seed: int = 20260102) -> tuple[list[dict], list[str]]:
    if places & hidden:
        raise ValueError("a reserved category would be read")
    g, spelled = random.Random(seed), {teacher.key(n): n for e in entries for n in reversed(e["names"])}
    kept, new, old = [dict(r) for r in rows if r["category"] in places], defaultdict(set), defaultdict(list)
    for r in kept:
        if (r["category"], r["kind"]) not in known:
            new[r["category"]].add(r["kind"])
    for c, k in sorted(known):
        if c in places and k in spelled:
            old[c].append(k)
    lines = []
    for c in g.sample(sorted(new), len(new)):
        shown = sorted(new[c] | set(g.sample(old[c], min(2, len(old[c])))))
        g.shuffle(shown)
        lines.append(f"{c} {entries[c]['prompt']}: " + " | ".join(spelled[k] for k in shown))
    return kept, lines


def judge(rows: Sequence[Mapping], label: Mapping[tuple[int, str], str], limit: float) -> dict:
    each: dict = defaultdict(lambda: defaultdict(list))
    split_of = {r["category"]: r["split"] for r in rows}
    for r in rows:
        k = teacher.key(r["kind"])
        each[r["source"], r["treatment"]][r["category"]].append((label[r["category"], k], k, r["seen"], r["ratio"] <= limit))
    part = lambda ok: lambda v: statistics.fmean(ok(*x) for x in v)  # noqa: E731
    measures: dict[str, Callable] = {"valid": part(lambda x, k, t, c: x == "V"), "clear": part(lambda x, k, t, c: c), "valid and clear": part(lambda x, k, t, c: x == "V" and c), "different valid kinds": lambda v: float(len({k for x, k, _, _ in v if x == "V"})), "different valid and clear kinds": lambda v: float(len({k for x, k, _, c in v if x == "V" and c})), "share of the most frequent kind": lambda v: Counter(k for _, k, _, _ in v).most_common(1)[0][1] / len(v),
                "kind in the training of the network": part(lambda x, k, t, c: t), "valid, not in the training of the network": part(lambda x, k, t, c: x == "V" and not t), "valid and clear, not in the training of the network": part(lambda x, k, t, c: x == "V" and c and not t), "sibling": part(lambda x, k, t, c: x == "S"), "contradiction": part(lambda x, k, t, c: x == "X"), "associated": part(lambda x, k, t, c: x in relations.ASSOCIATED), "unrelated": part(lambda x, k, t, c: x == "U")}  # fmt: skip
    out: dict = {"values": {}, "restored minus": {}}
    for name in ("all", "near", "far"):
        cats = [c for c in sorted(split_of) if name in ("all", split_of[c])]
        out["values"][name] = {s: {t: {n: relations.interval([f(each[s, t][c]) for c in cats]) for n, f in measures.items()} for t in TREATMENTS} for s in SOURCES}
        out["restored minus"][name] = {s: {t: {n: relations.interval([f(each[s, RESTORED][c]) - f(each[s, t][c]) for c in cats]) for n, f in measures.items()} for t in TREATMENTS if t != RESTORED} for s in SOURCES}
    return out


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("train", "evaluate", "draw", "judge"))
    for name, text in (("base", "stored states"), ("widths", "stored codes"), ("flows", "saved velocity flow"), ("clean", "saved clean-code flows"), ("references", "neutral codes")):
        parser.add_argument(f"--{name}", type=Path, help=text)
    parser.add_argument("--earlier", type=Path, default=clean.FOLDER / "answers.json")
    parser.add_argument("--out", type=Path, default=FOLDER)
    parser.add_argument("--minutes", type=float, default=4.6, help="limit, loading and evaluation included")
    parser.add_argument("--reserve", type=float, default=80, help="seconds that the training leaves for the evaluation")
    for name, value in (("steps", STEPS), ("least", LEAST), ("batch", BATCH), ("width", WIDTH), ("least-kinds", 4000)):
        parser.add_argument(f"--{name}", type=int, default=value)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args(argv)
    args.hidden = None
    args.out.mkdir(parents=True, exist_ok=True)
    if args.command in ("train", "evaluate"):
        return run(args, choice.load_plan())
    entries = relations.load(relations.ENTRIES)
    known = residual.read(clean.FOLDER) | residual.read(neutral.FOLDER, "blind-kinds.txt", "letters-kinds.txt") | neutral.letters_so_far()
    if args.command == "draw":
        places = {p["category"] for p in relations.load(whole_name.FOLDER / "pools.json")["pools"]}
        rows, lines = draw(relations.load(args.out / "answers.json"), places, entries, known, residual.reserved(entries))
        (args.out / "blind.txt").write_text("\n".join(lines) + "\n", "utf-8")
        (args.out / "key.json").write_text(json.dumps(rows, ensure_ascii=False) + "\n", "utf-8")
        return 0
    fresh, result = residual.read(args.out), relations.load(args.out / "train.json")
    rows, label = relations.load(args.out / "key.json"), fresh | known
    limit = result["clarity"]["limit"]
    found = judge(rows, label, limit)
    found["actual outputs"] = {s: actual(found["restored minus"]["all"][s]) for s in MAIN}
    found["verdict"] = conclude(result["synthetic gate"], found["actual outputs"])
    found[f"values at {OLD_LIMIT}"] = {s: {t: v["valid and clear"] for t, v in x.items()} for s, x in judge(rows, label, OLD_LIMIT)["values"]["all"].items()}
    twice = [p for p in fresh if p in known]
    found["pairs that were read before, same verdict on valid"] = [sum((fresh[p] == "V") == (known[p] == "V") for p in twice), len(twice)]
    (args.out / "score.json").write_text(json.dumps(found, indent=1, ensure_ascii=False) + "\n", "utf-8")
    print(json.dumps({k: found[k] for k in ("actual outputs", "verdict")}, indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
