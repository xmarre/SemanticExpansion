"""Does the encoder's expectation identify kinds of new categories, and which small selector turns it into one clear kind?

Everything runs on the stored states of the first training. No encoder, no image model, no text.

``run``   checks the limits on perfect answers, ranks kinds with a trained score, and stops there if this fails.
          Otherwise it trains three selectors under equal conditions, each with its own reader, and judges all answers.
``compare`` trains and judges the selectors without a new rank test. It needs its own release, because the gate of ``run``
          was missed. Rules: ``docs/experiments/krea2-selector-comparison.md``.
``check`` only checks the limits on perfect answers and trains nothing. CPU.

A stored code carries a trace of the prompt after which its name was read. A listed kind of a new category would be found
by this trace alone. *Clean* values therefore never use a row that was read after the prompt under test.

Rules: ``docs/experiments/krea2-selector-choice.md``.
"""

from __future__ import annotations

import argparse
import copy
import gzip
import json
import math
import random
import statistics
import time
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path

import torch
from torch import nn

from semantic_expansion import contract, generate
from semantic_expansion.slots import alignment, diagnosis, learned_feedback, loop, selection, teacher, train, widths
from semantic_expansion.slots.selection import unit

PLAN = contract.ROOT / "experiments" / "selector-choice.json"
ARMS = {"A 2x128": (2, 128), "A 6x64": (6, 64), "B flow": None}
MAPPED = " after the linear map"  # an arm with this ending reads the output of the linear map, not the expectation
EXTRA = {"A 6x64" + MAPPED: (6, 64)}
EARLY = (60, 125)  # shown for compare, they never choose
LOOKS = (250, 500, 1000, 2000, 4000, 8000, 12000, 16000)
SPLITS = ("train", "dev", "near", "far")
SHORT = 64
TRIED = (1, 4, 16, 64)  # numbers of nearest contexts, dev categories choose


@dataclass(frozen=True)
class Settings:
    limit: float = 0.75
    check: Mapping[str, float] = field(default_factory=lambda: {"trained": 0.7, "dev": 0.6, "even mixtures": 0.05})
    score_steps: int = 2000
    reader_steps: int = 2000  # of the check of the complete path
    score_seeds: int = 3
    score_batch: int = 256
    steps: int = 16000
    least_steps: int = 4000
    batch: int = 128
    targets: int = 8
    names: int = 128  # in one batch of a reader
    width: int = 1024
    rate: float = 1e-3
    dropout: float = 0.3
    flow_parts: int = 32
    seeds: int = 32
    judged: int = 48  # training categories. All dev, near and far categories are judged
    part_of_ceiling: float = 0.25
    against_other_prompt: float = 2.0
    kinds: float = 2.0


def load_plan(path: Path = PLAN) -> Settings:
    plan = json.loads(path.read_text("utf-8"))
    contract.check_plan(plan["evaluation"])
    return Settings(**plan["settings"])


# Data on one device


class Data:
    def __init__(self, s: learned_feedback.States, bank: learned_feedback.Bank, relative: loop.Relative, x: torch.Tensor, device):
        self.s, self.device = s, device
        to = lambda v: v.to(device)  # noqa: E731
        self.x, self.states, self.counts = unit(to(x).float()), to(s.states), to(s.counts)
        self.category, self.number, self.used = to(s.category), to(bank.number), to(s.used)
        self.short = loop.Codes(to(bank.codes.mean), to(bank.codes.basis))
        self.table = self.short(loop.Codes.pool(self.states.float(), self.counts))
        self.kinds = int(self.number.max()) + 1
        self.key = [""] * self.kinds
        for k, n in zip(s.keys, bank.number.tolist()):
            self.key[n] = k
        count = lambda rows: torch.zeros(self.kinds, device=device).index_add_(0, self.number[rows], torch.ones(len(rows), device=device))  # noqa: E731
        self.known = count(self.used.nonzero()[:, 0]) > 0
        own = to(loop.Relative(relative.mean, relative.std, relative.basis).basis)
        project = lambda v: torch.cat([(((p.to(device).float() - to(relative.mean)) / to(relative.std)).flatten(1) @ own) for p in v.split(1024)])  # noqa: E731
        self.place = project(s.place[:, 0])
        states, rows = learned_feedback.contexts_of(s, s.of("train"), True)
        self.context, self.rows = project(states), rows
        most = max(map(len, rows))
        self.choices = to(torch.stack([torch.nn.functional.pad(r, (0, most - len(r))) for r in rows]))
        self.choice_count = to(torch.tensor([len(r) for r in rows]))
        numbers = {k: i for i, k in enumerate(self.key)}
        self.listed = {c: sorted({numbers[teacher.key(n)] for n in e.names if teacher.key(n) in numbers}) for c, e in enumerate(s.entries)}
        self.is_listed = torch.zeros(len(s.entries), self.kinds, dtype=torch.bool, device=device)
        for c, k in self.listed.items():
            self.is_listed[c, k] = True
        self.trained_rows = self.used.nonzero()[:, 0]

    def of(self, split: str, count: int) -> list[int]:
        return learned_feedback.pick(self.s, split, count if split == "train" else len(self.s.entries))


def plain(x: torch.Tensor) -> torch.Tensor:
    return x


def steady(d: Data, floor: float = 0.1) -> Callable[[torch.Tensor], torch.Tensor]:
    """A linear map that weakens the directions in which one kind changes with its prompt. Fitted on trained rows only."""
    rows = d.trained_rows
    total = torch.zeros(d.kinds, d.x.shape[1], device=d.device).index_add_(0, d.number[rows], d.x[rows])
    count = torch.bincount(d.number[rows], minlength=d.kinds)
    many = rows[count[d.number[rows]] > 1]
    off = d.x[many] - total[d.number[many]] / count[d.number[many], None]
    spread = (off.T @ off).double() / max(len(many), 1)
    value, vector = torch.linalg.eigh(spread)
    scale = (value.clamp_min(0) + floor * value.clamp_min(0).mean() + 1e-9).rsqrt()
    matrix = ((vector * scale) @ vector.T).float()
    middle = d.x[rows].mean(0)
    return lambda x: unit((x - middle) @ matrix)


class Kinds:
    """One code for each kind, and for a listed kind of a tested category a code without the rows after its prompt."""

    def __init__(self, d: Data, change: Callable[[torch.Tensor], torch.Tensor] = plain):
        self.d, self.change = d, change
        self.total = torch.zeros(d.kinds, d.x.shape[1], device=d.device).index_add_(0, d.number, d.x)
        self.count = torch.bincount(d.number, minlength=d.kinds)
        rows = d.trained_rows
        self.trained_total = torch.zeros_like(self.total).index_add_(0, d.number[rows], d.x[rows])
        # A trained kind is always represented by trained rows alone.
        self.code = change(unit(torch.where(d.known[:, None], self.trained_total, self.total)))

    def clean(self, c: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Kinds listed for ``c`` that another prompt also holds, their clean codes, and their codes after this prompt."""
        d = self.d
        own = (d.category == c).nonzero()[:, 0]
        kinds = d.number[own]
        # Two spellings of one kind can stand in one category. Both were read after its prompt.
        here = torch.zeros_like(self.total).index_add_(0, kinds, d.x[own])
        rest, left = (self.total - here)[kinds], self.count[kinds] - torch.bincount(kinds, minlength=d.kinds)[kinds]
        ok = d.is_listed[c, kinds] & (left > 0)
        good = torch.where((d.known[kinds] & (d.s.entries[c].split != "train"))[:, None], self.trained_total[kinds], rest)
        return kinds[ok], self.change(unit(good[ok])), self.change(d.x[own[ok]])


# Part 1. Rank


class Score(nn.Module):
    def __init__(self, context: int, code: int, width: int, dropout: float, size: int = 256):
        super().__init__()
        self.drop = nn.Dropout(dropout)
        self.left, self.right = selection.block(context, width, size), selection.block(code, width, size)
        self.heat = nn.Parameter(torch.tensor(math.log(10.0)))

    def query(self, x: torch.Tensor) -> torch.Tensor:
        return self.heat.exp().clamp_max(100) * unit(self.left(self.drop(x)))

    def answer(self, codes: torch.Tensor) -> torch.Tensor:
        return unit(self.right(codes))


class Average:
    """A moving average of the weights. It makes a look during the training comparable with its end."""

    def __init__(self, model: nn.Module):
        self.model, self.copy, self.count = model, copy.deepcopy(model).eval().requires_grad_(False), 0
        self.pairs = [list(self.copy.parameters()), list(model.parameters())]

    @torch.no_grad()
    def step(self) -> None:
        self.count += 1
        torch._foreach_lerp_(self.pairs[0], self.pairs[1], 1 - min(0.999, (1 + self.count) / (10 + self.count)))


class Trainer:
    def __init__(self, model: nn.Module, settings: Settings, steps: int, device):
        self.model, self.average = model, Average(model)
        self.optimizer = torch.optim.AdamW(model.parameters(), settings.rate, weight_decay=0.05, fused=device.type == "cuda")
        warm = 200
        self.schedule = torch.optim.lr_scheduler.LambdaLR(self.optimizer, lambda i: min(1, (i + 1) / warm) * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * min(i / steps, 1)))))
        self.total, self.steps = torch.zeros((), device=device), 0

    def step(self, loss: torch.Tensor) -> None:
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
        self.optimizer.step()
        self.schedule.step()
        self.average.step()
        self.total += loss.detach()
        self.steps += 1

    def mean(self) -> float:
        value = float(self.total) / max(self.steps, 1)
        if not math.isfinite(value):
            raise FloatingPointError("the training gave a value that is not finite")
        self.total.zero_()
        self.steps = 0
        return round(value, 4)


def ranked(d: Data, kinds: Kinds, chosen: Sequence[int], value: Callable[[int, torch.Tensor], torch.Tensor]) -> list[dict]:
    """The rank of every cleanly judged kind. ``value(place in chosen, codes)`` scores codes, higher is better.

    Trained kinds stand among all trained kinds, never-trained kinds among all never-trained kinds. Other listed kinds
    do not compete, so a long list is no disadvantage.
    """
    out = []
    for i, c in enumerate(chosen):
        own, clean, traced = kinds.clean(c)
        if not len(own):
            continue
        rest = value(i, kinds.code)
        for group in (True, False):
            here = d.known[own] == group
            if here.any():
                others = rest[(d.known == group) & ~d.is_listed[c]]
                better = [(others[None] > value(i, codes[here])[:, None]).sum(1).tolist() for codes in (clean, traced)]
                out += [{"category": c, "kind": d.key[k], "trained": group, "among": len(others), "rank": a, "rank with trace": b} for k, a, b in zip(own[here].tolist(), *better)]
    return out


def recalled(rows: Sequence[Mapping], d: Data, trained: bool, field: str = "rank") -> dict[int, float]:
    """For each category: share of the judged kinds that stand among the first *n*, *n* is the length of the list."""
    by = defaultdict(list)
    for r in rows:
        if r["trained"] == trained:
            by[r["category"]].append(float(r[field] < len(d.listed[r["category"]])))
    return {c: statistics.mean(v) for c, v in by.items()}


def average(parts: Sequence[Mapping[int, float]]) -> dict[int, float]:
    return {c: statistics.mean(p[c] for p in parts) for c in parts[0]}


def interval(values: Sequence[float], draws: int = 4000, seed: int = 0) -> list[float]:
    """95% interval of the mean over categories, which are drawn again."""
    g = random.Random(seed)
    means = sorted(statistics.mean(g.choices(values, k=len(values))) for _ in range(draws))
    return [round(means[int(q * draws)], 4) for q in (0.025, 0.975)]


def compared(a: Mapping[int, float], b: Mapping[int, float]) -> dict:
    change = [a[c] - b[c] for c in a]
    return {"difference": round(statistics.mean(change), 4), "interval": interval(change), "categories": len(change)}


def linear_map(context: torch.Tensor, target: torch.Tensor, ridge: float) -> Callable[[torch.Tensor], torch.Tensor]:
    f = torch.cat([context, torch.ones(len(context), 1, device=context.device)], 1)
    square = (f.T @ f).double()
    w = torch.linalg.solve(square + ridge * square.diagonal().mean() * torch.eye(len(square), device=f.device, dtype=torch.float64), (f.T @ target).double()).float()
    return lambda x: unit(x @ w[:-1] + w[-1])


def mapped(d: Data, ridge: float = 0.01, folds: int = 10) -> tuple[torch.Tensor, torch.Tensor]:
    """The expectation of every training context and of every category as the mean code that the linear map forecasts.

    The map fits its own training contexts too well. A selector would learn from better inputs than a new category
    gives. So every training category gets the forecast of a map that did not see this category."""
    middle = unit(torch.stack([d.x[r.to(d.device)].mean(0) for r in d.rows]))
    owner = d.category[torch.stack([r[0] for r in d.rows]).to(d.device)]
    own = owner.unique()
    fold = torch.full((len(d.place),), -1, device=d.device)
    fold[own[torch.randperm(len(own), generator=torch.Generator().manual_seed(9)).to(d.device)]] = torch.arange(len(own), device=d.device) % folds
    context, place = torch.zeros(len(d.context), d.x.shape[1], device=d.device), linear_map(d.context, middle, ridge)(d.place)
    for k in range(folds):
        mine = fold[owner] == k
        if mine.any():
            forecast = linear_map(d.context[~mine], middle[~mine], ridge)
            context[mine], place[fold == k] = forecast(d.context[mine]), forecast(d.place[fold == k])
    scale = context.shape[1] ** 0.5
    return context * scale, place * scale


def nearest_contexts(d: Data, query: torch.Tensor, most: int) -> tuple[torch.Tensor, torch.Tensor]:
    near = unit(query) @ unit(d.context).T
    return near.topk(min(most, len(d.context)), 1)


def rank_test(d: Data, settings: Settings, record: Callable[[dict], None], need: Callable[[], None]) -> dict:
    device, trained = d.device, d.known.nonzero()[:, 0]
    place_of = torch.full((d.kinds,), -1, device=device)
    place_of[trained] = torch.arange(len(trained), device=device)
    # Every context as an even share over its kinds.
    owner = torch.repeat_interleave(torch.arange(len(d.rows), device=device), d.choice_count)
    target = torch.zeros(len(d.rows), len(trained), device=device)
    target[owner, place_of[d.number[torch.cat(d.rows).to(device)]]] = 1
    target = target / target.sum(1, keepdim=True)
    where = {split: d.of(split, settings.judged) for split in SPLITS}
    views = {"plain": Kinds(d), "steady": Kinds(d, steady(d))}
    rows: dict[str, dict[str, list]] = defaultdict(dict)
    timing, chosen_step = {}, {}

    def judge(name: str, kinds: Kinds, value: Callable[[torch.Tensor], Callable[[int, torch.Tensor], torch.Tensor]]) -> None:
        for split, chosen in where.items():
            x = d.place[chosen]
            rows[name][split] = ranked(d, kinds, chosen, value(x))
            # The answer to another category of the same split, for two shifts.
            rows[name + " | other category"][split] = [r for part in (2, 3) for r in ranked(d, kinds, chosen, value(x.roll(max(len(x) // part, 1), 0)))]

    for view, kinds in views.items():
        for seed in range(settings.score_seeds):
            began = time.monotonic()
            torch.manual_seed(seed)
            g = torch.Generator(device).manual_seed(seed)
            t = Trainer(Score(d.context.shape[1], d.x.shape[1], settings.width, settings.dropout).to(device), settings, settings.score_steps, device)
            codes, best, every = kinds.code[trained], (math.inf, 0, None), max(settings.score_steps // 20, 1)
            dev = [(i, own[d.known[own]], code[d.known[own]]) for i, c in enumerate(where["dev"]) for own, code, _ in [kinds.clean(c)] if d.known[own].any()]

            def dev_loss(model: Score) -> float:
                q, table = model.query(d.place[where["dev"]]), model.answer(codes)
                return statistics.mean(float((torch.logsumexp(q[i] @ table.T, 0) - model.answer(code) @ q[i]).mean()) for i, _, code in dev)  # noqa: B023

            for step in range(1, settings.score_steps + 1):
                c = torch.randint(len(d.rows), (settings.score_batch,), generator=g, device=device)
                logits = t.model.query(d.context[c]) @ t.model.answer(codes).T
                t.step(-(logits.log_softmax(1) * target[c]).sum(1).mean())
                if step % every == 0:
                    need()
                    with torch.no_grad():
                        value = dev_loss(t.average.copy) if dev else 0.0
                    record({"part": "score", "view": view, "seed": seed, "step": step, "training": t.mean(), "dev": round(value, 4)})
                    if value < best[0]:
                        best = (value, step, {k: v.clone() for k, v in t.average.copy.state_dict().items()})
            t.average.copy.load_state_dict(best[2])
            name, model = f"score {view} {seed}", t.average.copy
            chosen_step[name] = {"step": best[1], "loss on dev": round(best[0], 4)}
            seconds = time.monotonic() - began
            timing[name] = {"seconds": round(seconds, 2), "steps per second": round(settings.score_steps / seconds, 1)}
            with torch.no_grad():
                judge(name, kinds, lambda x, m=model: (lambda q: lambda i, codes: m.answer(codes) @ q[i])(m.query(x)))
    began = time.monotonic()
    kinds = views["plain"]
    middle = unit(target @ kinds.code[trained])
    f = torch.cat([d.context, torch.ones(len(d.context), 1, device=device)], 1)
    square = (f.T @ f).double()
    for ridge in (0.01, 0.1, 1.0, 10.0):
        w = torch.linalg.solve(square + ridge * square.diagonal().mean() * torch.eye(len(square), device=device, dtype=torch.float64), (f.T @ middle).double()).float()
        judge(f"linear {ridge}", kinds, lambda x, w=w: (lambda q: lambda i, codes: codes @ q[i])(unit(x @ w[:-1] + w[-1])))
    for most in TRIED:

        def by_code(x: torch.Tensor, most: int = most) -> Callable:
            near, at = nearest_contexts(d, x, most)
            q = unit(torch.einsum("cm,cmd->cd", (near / 0.05).softmax(1), middle[at]))
            return lambda i, codes: codes @ q[i]

        judge(f"nearest contexts, codes {most}", kinds, by_code)
        # Kinds that the nearest contexts hold stand first. The middle of their codes orders the rest.
        for split, chosen in where.items():
            x, out = d.place[chosen], []
            near, at = nearest_contexts(d, x, most)
            held = torch.zeros(len(x), d.kinds, device=device)
            held[:, trained] = 10 * torch.einsum("cm,cmk->ck", (near / 0.05).softmax(1), target[at])
            value = by_code(x)
            for i, c in enumerate(chosen):
                own, clean, _ = kinds.clean(c)
                every, mine = value(i, kinds.code) + held[i], value(i, clean) + held[i, own]
                for k, v in zip(own.tolist(), mine):
                    group = bool(d.known[k])
                    others = every[(d.known == group) & ~d.is_listed[c]]
                    rank = int((others > v).sum())
                    out.append({"category": c, "kind": d.key[k], "trained": group, "among": len(others), "rank": rank, "rank with trace": rank})
            rows[f"nearest contexts, lists {most}"][split] = out
    # The middle of the other listed kinds: what a good knowledge of the category could reach.
    for split, chosen in where.items():
        out = []
        for c in chosen:
            own, clean, _ = kinds.clean(c)
            for j, k in enumerate(own.tolist()):
                rest = [n for n in d.listed[c] if n != k]
                if rest:
                    q = unit(kinds.code[rest].mean(0))
                    group = bool(d.known[k])
                    others = kinds.code[(d.known == group) & ~d.is_listed[c]] @ q
                    out.append({"category": c, "kind": d.key[k], "trained": group, "among": len(others), "rank": (n := int((others > clean[j] @ q).sum())), "rank with trace": n})
        rows["other listed kinds, reference"][split] = out
    timing["closed-form controls"] = {"seconds": round(time.monotonic() - began, 2)}
    return {"rows": rows, "timing": timing, "chosen": chosen_step} | rank_summary(d, rows, settings)


def rank_summary(d: Data, rows: Mapping[str, Mapping[str, list]], settings: Settings) -> dict:
    """Dev categories choose the view of the score and the form of each control. Test categories choose nothing."""
    level = lambda name, split, trained=True, field="rank": recalled(rows[name][split], d, trained, field)  # noqa: E731
    mean = lambda v: statistics.mean(v.values()) if v else 0.0  # noqa: E731
    seeds = lambda view: [f"score {view} {i}" for i in range(settings.score_seeds)]  # noqa: E731
    over = lambda names, *a: average([level(n, *a) for n in names])  # noqa: E731
    view = max(("plain", "steady"), key=lambda v: mean(over(seeds(v), "dev")))
    best = lambda start: max((n for n in rows if n.startswith(start) and "|" not in n), key=lambda n: mean(level(n, "dev")))  # noqa: E731
    names = {"score": seeds(view), "other category": [f"{n} | other category" for n in seeds(view)], "nearest contexts": [best("nearest contexts")], "linear map": [best("linear")], "other listed kinds, reference": ["other listed kinds, reference"]}
    out: dict = {"view": view, "controls": {k: v[0] for k, v in names.items() if len(v) == 1}, "all": {}, "splits": {}}
    for split in SPLITS:
        part = out["splits"][split] = {}
        for trained, group in ((True, "trained kinds"), (False, "never-trained kinds")):
            values = {k: over(v, split, trained) for k, v in names.items()}
            if not values["score"]:
                continue
            traced = over(seeds(view), split, trained, "rank with trace")
            ranks = [r["rank"] / r["among"] for n in seeds(view) for r in rows[n][split] if r["trained"] == trained]
            part[group] = {"categories": len(values["score"]), "kinds": len(ranks) // settings.score_seeds, "recall": {k: round(mean(v), 4) for k, v in values.items()}, "recall with the trace of the own prompt": round(mean(traced), 4), "median place, share of all candidates": round(statistics.median(ranks), 5),
                           "against": {k: compared(values["score"], values[k]) for k in ("other category", "nearest contexts", "linear map")}, "other view": round(mean(over(seeds({"plain": "steady", "steady": "plain"}[view]), split, trained)), 4)}  # fmt: skip
        out["all"][split] = {n: round(mean(level(n, split)), 4) for n in rows}
    above = lambda split, control: out["splits"][split]["trained kinds"]["against"][control]["interval"][0] > 0  # noqa: E731
    out["better than another category"], out["better than the nearest contexts"] = (all(above(s, c) for s in ("near", "far")) for c in ("other category", "nearest contexts"))
    never = [out["splits"][s].get("never-trained kinds") for s in ("near", "far")]
    out["also for never-trained kinds"] = all(v and v["against"]["other category"]["interval"][0] > 0 and v["against"]["nearest contexts"]["interval"][0] > 0 for v in never)
    out["passed"] = out["better than another category"] and out["better than the nearest contexts"]
    return {"summary": out}


# Part 2. Selectors and readers


class Flow(nn.Module):
    """Context and noise to a code, by the velocity of a straight path."""

    def __init__(self, context: int, mean: torch.Tensor, std: torch.Tensor, width: int, dropout: float):
        super().__init__()
        size = len(mean)
        self.register_buffer("mean", mean)
        self.register_buffer("std", std)
        self.register_buffer("waves", 2.0 ** torch.arange(6) * math.pi / 2)
        self.drop = nn.Dropout(dropout)
        self.read = nn.Sequential(nn.Linear(context, width), nn.SiLU(), nn.LayerNorm(width), nn.Linear(width, width), nn.SiLU())
        self.turn = nn.Sequential(nn.Linear(width + 12, width), nn.SiLU(), nn.Linear(width, 4 * width))
        self.first, self.a, self.b, self.last = nn.Linear(size, width), nn.Linear(width, width), nn.Linear(width, width), nn.Linear(width, size)
        self.norms = nn.ModuleList(nn.LayerNorm(width, elementwise_affine=False) for _ in range(3))

    def forward(self, hidden: torch.Tensor, y: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        act = nn.functional.silu
        s1, m1, s2, m2 = self.turn(torch.cat([hidden, (t * self.waves).sin(), (t * self.waves).cos()], -1)).chunk(4, -1)
        x = self.first(y)
        x = x + self.a(act(self.norms[0](x) * (1 + s1) + m1))
        x = x + self.b(act(self.norms[1](x) * (1 + s2) + m2))
        return self.last(act(self.norms[2](x)))

    def loss(self, context: torch.Tensor, codes: torch.Tensor, g: torch.Generator) -> torch.Tensor:
        goal = (codes - self.mean) / self.std
        start, t = torch.randn(goal.shape, generator=g, device=goal.device), torch.rand(*goal.shape[:-1], 1, generator=g, device=goal.device)
        hidden = self.read(self.drop(context))[:, None].expand(*goal.shape[:-1], -1)
        return (self(hidden, (1 - t) * start + t * goal, t) - (goal - start)).square().mean()

    @torch.no_grad()
    def draw(self, context: torch.Tensor, noise: torch.Tensor, parts: int) -> torch.Tensor:
        """``context`` ``(C, H)`` and ``noise`` ``(S, D)``: one seed gives the same start in every category."""
        y = noise.expand(len(context), -1, -1)
        hidden = self.read(context)[:, None].expand(-1, len(noise), -1)
        for j in range(parts):
            y = y + self(hidden, y, torch.full((*y.shape[:-1], 1), j / parts, device=y.device)) / parts
        return unit(y * self.std + self.mean)


class Reader(nn.Module):
    """Four rows of a state from a code alone. The number of rows is fixed, so no length comes from outside."""

    def __init__(self, code: int, dim: int, width: int, rows: int = loop.ROWS):
        super().__init__()
        self.rows, self.body = rows, selection.block(code, width, rows * dim)

    def forward(self, code: torch.Tensor) -> torch.Tensor:
        return self.body(code).unflatten(-1, (self.rows, -1))


class Rule:
    """The linear rule from a code to the states of its name. ``counts`` are forecast from the code unless they are given."""

    def __init__(self, d: Data, x: torch.Tensor, ridge: float):
        self.d, self.x, self.maps = d, x, {}
        rows = d.trained_rows
        self.most = int(d.counts.max())
        solve = lambda f, y: torch.linalg.solve((f.T @ f).double() + 2 * ridge * torch.eye(f.shape[1], device=f.device, dtype=torch.float64), (f.T @ y).double()).float()  # noqa: E731
        one = lambda v: torch.cat([v, torch.ones(len(v), 1, device=v.device)], 1)  # noqa: E731
        self.one = one
        for n in range(1, self.most + 1):
            own = rows[d.counts[rows] == n]
            if len(own) >= 8:
                y = d.states[own, :n].float().flatten(1)
                self.maps[n] = solve(one(x[own]), y - y.mean(0)), y.mean(0)
        self.sizes = sorted(self.maps)
        self.count = solve(one(x[rows]), torch.nn.functional.one_hot(d.counts[rows], self.most + 1)[:, self.sizes].float())

    @torch.no_grad()
    def counts(self, codes: torch.Tensor) -> torch.Tensor:
        return torch.tensor(self.sizes, device=codes.device)[(self.one(codes) @ self.count).argmax(1)]

    @torch.no_grad()
    def __call__(self, codes: torch.Tensor, counts: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        counts = self.counts(codes) if counts is None else counts
        out = torch.zeros(len(codes), self.most, self.d.states.shape[2], device=codes.device)
        for n, (weight, mean) in self.maps.items():
            mine = (counts == n).nonzero()[:, 0]
            if len(mine):
                out[mine, :n] = (self.one(codes[mine]) @ weight + mean).unflatten(1, (n, -1))
        return out, counts


@torch.no_grad()
def identify(d: Data, states: torch.Tensor, counts: torch.Tensor | None = None, without: torch.Tensor | None = None, only: torch.Tensor | None = None, part: int = 512) -> dict[str, torch.Tensor]:
    """Nearest kind and the next one. ``lean`` is the place on the line from the next kind (0) to the nearest one (1): an
    even mixture has 0.5. ``without`` names a category whose rows do not count, for each state. ``only`` marks usable kinds."""
    counts = torch.full((len(states),), states.shape[1], device=d.device) if counts is None else counts
    out = defaultdict(list)
    order = torch.arange(len(d.table), device=d.device)
    for k in range(0, len(states), part):
        x, n = states[k : k + part].float(), counts[k : k + part]
        near = d.short(loop.Codes.pool(x, n)) @ d.table.T
        if without is not None:
            near = near.masked_fill(without[k : k + part, None] == d.category[None], -2)
        if only is not None:
            near = near.masked_fill(~only[d.number][None], -2)
        packed = ((near.double() + 3) * 1e9).long() * len(order) + order
        best = torch.zeros(len(x), d.kinds, dtype=torch.long, device=d.device).scatter_reduce_(1, d.number.expand(len(x), -1), packed, "amax", include_self=False)
        rows = best.topk(min(SHORT, d.kinds), 1).values % len(order)
        cost = torch.empty(rows.shape, device=d.device)
        names, lengths = d.states[rows].float(), d.counts[rows]
        for m in n.unique().tolist():
            own = n == m
            pair = alignment.token_cost(x[own, None, :m], names[own])
            flat = pair.flatten(0, 1)
            cost[own] = (flat * alignment.path(flat, lengths[own].flatten())).sum((1, 2)).view(pair.shape[:2])
        # A removed row can still be on the short list if few rows are left.
        cost = cost.masked_fill(near.gather(1, rows) <= -2, torch.inf)
        at = cost.argmin(1, keepdim=True)
        kind = d.number[rows.gather(1, at)[:, 0]]
        out["kind"].append(kind)
        out["distance"].append(cost.gather(1, at)[:, 0])
        rest, second = cost.masked_fill(d.number[rows] == kind[:, None], torch.inf).min(1)
        out["other"].append(rest)
        a, b = (unit(loop.Codes.pool(d.states[r].float(), d.counts[r])) for r in (rows.gather(1, at)[:, 0], rows.gather(1, second[:, None])[:, 0]))
        line = a - b
        out["lean"].append(((unit(loop.Codes.pool(x, n)) - b) * line).sum(1) / line.square().sum(1).clamp_min(1e-9))
    found = {k: torch.cat(v) for k, v in out.items()}
    return found | {"ratio": found["distance"] / found["other"].clamp_min(1e-9)}


def code_view(d: Data, codes: torch.Tensor, without: torch.Tensor | None = None, part: int = 4096) -> tuple[torch.Tensor, torch.Tensor]:
    """Nearest kind of a code itself, before any reader, and its distance as a part of the distance to the next kind."""
    kind, ratio = [], []
    for k in range(0, len(codes), part):
        near = codes[k : k + part] @ d.x.T
        if without is not None:
            near = near.masked_fill(without[k : k + part, None] == d.category[None], -2)
        best = torch.full((len(near), d.kinds), -2.0, device=d.device).scatter_reduce_(1, d.number.expand(len(near), -1), near, "amax")
        value, at = best.topk(2, 1)
        away = (2 - 2 * value).clamp_min(0).sqrt()
        kind.append(at[:, 0])
        ratio.append(away[:, 0] / away[:, 1].clamp_min(1e-6))
    return torch.cat(kind), torch.cat(ratio)


def own_distance(d: Data, states: torch.Tensor, counts: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
    out = torch.empty(len(states), device=d.device)
    for m in counts.unique().tolist():
        own = counts == m
        out[own] = alignment.aligned_cost(states[own, :m].float(), d.states[rows[own]].float(), d.counts[rows[own]])
    return out


def reader_loss(d: Data, made: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
    cost = alignment.table(made, d.states[rows].float(), d.counts[rows])
    same = (d.number[rows][:, None] == d.number[rows]) & ~torch.eye(len(rows), dtype=torch.bool, device=d.device)
    specific = nn.functional.cross_entropy((-cost / 0.1).masked_fill(same, -torch.inf), torch.arange(len(rows), device=d.device))
    return cost.diagonal().mean() + 0.2 * specific


class Arm:
    """One selector and its reader. Both train in the same steps and with their own losses."""

    def __init__(self, name: str, d: Data, settings: Settings, steps: int, seed: int = 0):
        self.name, self.d, self.settings, device = name, d, settings, d.device
        torch.manual_seed(seed)
        self.g = torch.Generator(device).manual_seed(seed)
        known = d.x[torch.cat(d.rows).unique().to(device)]
        size, form = d.x.shape[1], (ARMS | EXTRA)[name]
        self.context, self.place = mapped(d) if name.endswith(MAPPED) else (d.context, d.place)
        self.levels = form[0] if form else 0
        if form:
            middle = known.mean(0)
            book = selection.Codebook(size, *form).to(device).fit(known - middle, torch.Generator(device).manual_seed(seed))
            self.entries = torch.cat([book.write(x - middle) for x in d.x.split(2048)])
            self.written = unit(book.read(self.entries) + middle)
            model = selection.DiscreteSelector(self.context.shape[1], book, settings.width, settings.dropout, middle)
        else:
            self.entries, self.written = None, d.x
            model = Flow(self.context.shape[1], known.mean(0), known.std(0).clamp_min(1e-4), settings.width, settings.dropout)
        self.choice = Trainer(model.to(device), settings, steps, device)
        self.reader = Trainer(Reader(size, d.states.shape[2], settings.width).to(device), settings, steps, device)
        self.kept: dict[int, tuple[dict, dict]] = {}
        self.taken, self.seconds = 0, 0.0

    def noisy(self, codes: torch.Tensor) -> torch.Tensor:
        """The flow does not land exactly on a code, so its reader learns with noise."""
        if self.entries is not None:
            return codes
        noise = torch.randn(codes.shape, generator=self.g, device=codes.device) / codes.shape[1] ** 0.5
        return unit(codes + 0.5 * torch.rand(len(codes), 1, generator=self.g, device=codes.device) * noise)

    def step(self) -> None:
        self.choice_step()
        self.reader_step()
        self.taken += 1

    def choice_step(self) -> None:
        d, z, g = self.d, self.settings, self.g
        c = torch.randint(len(d.rows), (z.batch,), generator=g, device=d.device)
        rows = d.choices[c].gather(1, (torch.rand(z.batch, z.targets, generator=g, device=d.device) * d.choice_count[c][:, None]).long())
        model = self.choice.model
        if self.entries is None:
            self.choice.step(model.loss(self.context[c], d.x[rows], g))
        else:
            self.choice.step(model.loss(self.context[c], d.x[rows], torch.ones(rows.shape, device=d.device), self.entries[rows]))

    def reader_step(self) -> None:
        d, z, g = self.d, self.settings, self.g
        names = d.trained_rows[torch.randint(len(d.trained_rows), (z.names,), generator=g, device=d.device)]
        self.reader.step(reader_loss(d, self.reader.model(self.noisy(self.written[names])), names))

    def keep(self) -> None:
        copy_of = lambda t: {k: v.clone() for k, v in t.average.copy.state_dict().items()}  # noqa: E731
        self.kept[self.taken] = copy_of(self.choice), copy_of(self.reader)

    def take(self, choice: int | None = None, reader: int | None = None) -> None:
        if choice:
            self.choice.average.copy.load_state_dict(self.kept[choice][0])
        if reader:
            self.reader.average.copy.load_state_dict(self.kept[reader][1])

    @torch.no_grad()
    def codes(self, categories: torch.Tensor, seeds: int) -> torch.Tensor:
        """One code for each seed after the prompts of these categories."""
        context = self.place[categories]
        model, size = self.choice.average.copy, self.d.x.shape[1] if self.entries is None else self.levels
        first = train.FIRST_EVALUATION_SEED
        draw = torch.randn if self.entries is None else torch.rand
        numbers = torch.stack([draw(size, generator=torch.Generator().manual_seed(first + i)) for i in range(seeds)]).to(context)
        if self.entries is None:
            return model.draw(context, numbers, self.settings.flow_parts)
        return model(context, numbers.expand(len(context), -1, -1))

    @torch.no_grad()
    def read(self, codes: torch.Tensor) -> torch.Tensor:
        return torch.cat([self.reader.average.copy(x) for x in codes.split(4096)])


def groups(d: Data, most: int = 400) -> dict[str, torch.Tensor]:
    """Names for the readers. ``new`` names belong to kinds that no trained row holds."""
    g, out = torch.Generator().manual_seed(7), {}
    split = [e.split for e in d.s.entries]
    of = lambda *splits: torch.tensor([split[c] in splits for c in d.s.category.tolist()], device=d.device)  # noqa: E731
    new = ~d.known[d.number]
    for name, mask in (("trained names", d.used), ("withheld names", of("train") & new), ("dev names", of("dev") & new), ("near names", of("near") & new), ("far names", of("far") & new)):
        rows = mask.nonzero()[:, 0]
        out[name] = rows[torch.randperm(len(rows), generator=g)[:most].to(d.device)]
    return out


@torch.no_grad()
def restored(d: Data, settings: Settings, states: torch.Tensor, counts: torch.Tensor, rows: torch.Tensor) -> dict:
    """Are states of exact codes the intended kind? And do they fall back on a trained kind?"""
    found = identify(d, states, counts)
    right, clear = found["kind"] == d.number[rows], found["ratio"] <= settings.limit
    trained = identify(d, states, counts, only=d.known)
    share = lambda x: round(float(x.float().mean()), 4)  # noqa: E731
    middle = lambda x: round(float(x.median()), 4)  # noqa: E731
    return {"names": len(rows), "right": share(right), "right and clear": share(right & clear), "clear": share(clear), "right and ratio at most 0.5": share(right & (found["ratio"] <= 0.5)), "lean": middle(found["lean"]), "clear and wrong": share(clear & ~right), "nearest is a trained kind": share(d.known[found["kind"]]),
            "clear and a trained kind": share(clear & d.known[found["kind"]]), "ratio": middle(found["ratio"]), "distance to the intended name": middle(own_distance(d, states, counts, rows)), "distance to the nearest trained kind": middle(trained["distance"])}  # fmt: skip


@torch.no_grad()
def memory(d: Data, settings: Settings, arms: Mapping[str, Arm], rule: Rule) -> dict:
    """Is a reader a memory of trained kinds?

    Exact codes of trained and of new kinds, and codes halfway between two trained kinds. A memory gives clear trained
    kinds for both of the last two, a rule gives something between.
    """
    out: dict = {}
    fixed = lambda rows: torch.full((len(rows),), loop.ROWS, device=d.device)  # noqa: E731
    parts = groups(d)
    base = {"nearest row in the codes is a trained kind": {}}
    for name, rows in parts.items():
        near = d.x[rows] @ d.x.T
        near = near.masked_fill(d.number[rows][:, None] == d.number[None], -2)
        base["nearest row in the codes is a trained kind"][name] = round(float(d.known[d.number[near.argmax(1)]].float().mean()), 4)
        # A pure memory would answer with the state of the nearest trained code.
        stored = d.trained_rows[(d.x[rows] @ d.x[d.trained_rows].T).argmax(1)]
        out.setdefault("pure memory: state of the nearest trained code", {})[name] = restored(d, settings, d.states[stored], d.counts[stored], rows)
        out.setdefault("rule, exact code, true number of tokens", {})[name] = restored(d, settings, *rule(d.x[rows], d.counts[rows]), rows)
        out.setdefault("rule, exact code", {})[name] = restored(d, settings, *rule(d.x[rows]), rows)
        for arm in arms.values():
            made = arm.read(arm.written[rows])
            out.setdefault(f"reader, {arm.name}", {})[name] = restored(d, settings, made, fixed(rows), rows)
            out[f"reader, {arm.name}"][name]["distance of the answer to the state of the nearest trained code"] = round(float(own_distance(d, made, fixed(rows), stored).median()), 4)
            if arm.entries is not None:
                out.setdefault(f"rule, written code, {arm.name}", {})[name] = restored(d, settings, *rule(arm.written[rows]), rows)
                out.setdefault(f"code itself, written, {arm.name}", {})[name] = code_answer(d, arm.written[rows], rows)
        out.setdefault("code itself, exact, own prompt left out", {})[name] = code_answer(d, d.x[rows], rows)
    return {"exact codes": out, "between two trained kinds of a category": between(d, settings, arms, rule, parts["trained names"], d.trained_rows),
            "between two new kinds of a category": {k: between(d, settings, arms, rule, parts[k], parts[k]) for k in ("near names", "far names")}, **base}  # fmt: skip


def code_answer(d: Data, codes: torch.Tensor, rows: torch.Tensor) -> dict:
    kind, ratio = code_view(d, codes, d.category[rows])
    # A kind that only its own prompt holds has no other code.
    held = torch.tensor([bool(((d.number == d.number[r]) & (d.category != d.category[r])).any()) for r in rows], device=d.device)
    return {"names with another code": int(held.sum()), "right": round(float((kind == d.number[rows])[held].float().mean()), 4) if held.any() else None, "ratio": round(float(ratio[held].median()), 4) if held.any() else None}


def between(d: Data, settings: Settings, arms: Mapping[str, Arm], rule: Rule, first: torch.Tensor, usable: torch.Tensor) -> dict:
    """Codes on the way between two kinds. ``code itself`` shows how unclear a code is before a reader sees it."""
    fixed = torch.full((len(first),), loop.ROWS, device=d.device)
    g = torch.Generator().manual_seed(8)
    second = usable[torch.randint(len(usable), (len(first),), generator=g).to(d.device)]
    # A partner from the same category where one exists: the difficult and usual case.
    for i, r in enumerate(first.tolist()):
        alike = usable[(d.category[usable] == d.category[r]) & (d.number[usable] != d.number[r])]
        if len(alike):
            second[i] = alike[int(torch.randint(len(alike), (1,), generator=g))]
    out: dict = {}
    for share in (0.5, 0.65, 0.8):
        codes = unit(share * d.x[first] + (1 - share) * d.x[second])
        made = {"rule": rule(codes)} | {f"reader, {a.name}": (a.read(codes), fixed) for a in arms.values()}
        for name, (states, counts) in made.items():
            found = identify(d, states, counts)
            parent = (found["kind"] == d.number[first]) | (found["kind"] == d.number[second])
            clear = found["ratio"] <= settings.limit
            out.setdefault(name, {})[str(share)] = {"clear and a trained kind": round(float((clear & d.known[found["kind"]]).float().mean()), 4), "ratio at most 0.5": round(float((found["ratio"] <= 0.5).float().mean()), 4), "ratio at most 0.25": round(float((found["ratio"] <= 0.25).float().mean()), 4), "clear": round(float(clear.float().mean()), 4), "clear and one of both": round(float((clear & parent).float().mean()), 4), "clear and a third kind": round(float((clear & ~parent).float().mean()), 4), "ratio": round(float(found["ratio"].median()), 4)}
        kind, ratio = code_view(d, codes)
        out.setdefault("code itself", {})[str(share)] = {"one of both": round(float(((kind == d.number[first]) | (kind == d.number[second])).float().mean()), 4), "ratio": round(float(ratio.median()), 4)}
    return out


@torch.no_grad()
def located(d: Data, points: Mapping[str, tuple[torch.Tensor, torch.Tensor]], split: str) -> dict:
    """Does a set of codes point to its own category? The rank of this category among all categories of the split.

    Every category stands as the mean clean code of its listed kinds, so no code was read after its own prompt. This is
    localization only. It says nothing about the choice of one kind."""
    kinds = Kinds(d)
    chosen = [c for c in d.of(split, len(d.s.entries)) if len(kinds.clean(c)[0]) > 1]
    middle = unit(torch.stack([kinds.clean(c)[1].mean(0) for c in chosen]))
    middle = unit(middle - middle.mean(0))
    out = {}
    for name, (where, codes) in points.items():
        code = dict(zip(where.tolist(), codes))
        both = [i for i, c in enumerate(chosen) if c in code]
        x = torch.stack([code[chosen[i]] for i in both])
        near = unit(x - x.mean(0)) @ middle.T
        rank = (near > near[torch.arange(len(both)), torch.tensor(both, device=d.device)][:, None]).sum(1).tolist()
        out[name] = {"categories": len(both), "among": len(chosen), "first": round(statistics.mean(r == 0 for r in rank), 4), "among the first five": round(statistics.mean(r < 5 for r in rank), 4), "median rank": statistics.median(rank)}
    return out


@torch.no_grad()
def answers(d: Data, name: str, reading: str, prompt: str, split: str, chosen: Sequence[int], states: torch.Tensor, counts: torch.Tensor, seeds: int, codes: torch.Tensor | None = None) -> list[dict]:
    """One row for each category and seed. ``states`` ``(C * S, K, D)`` in this order."""
    where = torch.tensor(chosen, device=d.device).repeat_interleave(seeds)
    full, clean = identify(d, states, counts), identify(d, states, counts, without=where)
    lists = [f["kind"].tolist() for f in (full, clean)], [f["ratio"].tolist() for f in (full, clean)]
    lean = full["lean"].tolist()
    right = [d.is_listed[where, f["kind"]].tolist() for f in (full, clean)]
    known = [d.known[f["kind"]].tolist() for f in (full, clean)]
    more: list[dict] = [{} for _ in where]
    if codes is not None:
        k, ratio = code_view(d, codes, where)
        more = [{"code kind": d.key[a], "code ratio": round(b, 4), "code listed": x, "code trained": y} for a, b, x, y in zip(k.tolist(), ratio.tolist(), d.is_listed[where, k].tolist(), d.known[k].tolist())]
    return [
        {"arm": name, "reading": reading, "prompt": prompt, "split": split, "category": int(c), "seed": i % seeds,
         "kind": d.key[lists[0][0][i]], "ratio": round(lists[1][0][i], 4), "lean": round(lean[i], 3), "listed": right[0][i], "trained": known[0][i],
         "clean kind": d.key[lists[0][1][i]], "clean ratio": round(lists[1][1][i], 4), "clean listed": right[1][i], "clean trained": known[1][i]} | more[i]
        for i, c in enumerate(where.tolist())
    ]  # fmt: skip


def effective(kinds: Sequence[str]) -> float:
    if not kinds:
        return 0.0
    share = [kinds.count(k) / len(kinds) for k in set(kinds)]
    return math.exp(-sum(p * math.log(p) for p in share))


def rates(rows: Sequence[Mapping], limit: float, contexts: Mapping[int, set[str]] | None = None) -> dict:
    """Means over categories. ``valid``: the nearest kind is listed and clear."""
    by = defaultdict(list)
    for r in rows:
        by[r["category"]].append(r)
    mean = lambda f: round(statistics.mean(statistics.mean(map(f, v)) for v in by.values()), 4)  # noqa: E731
    good = lambda r, p="": r[f"{p}listed"] and r[f"{p}ratio"] <= limit  # noqa: E731
    valid = [r for r in rows if good(r)]
    out = {
        "categories": len(by), "valid": mean(good), "valid interval": interval([statistics.mean(map(good, v)) for v in by.values()]), "nearest is listed": mean(lambda r: r["listed"]), "clear": mean(lambda r: r["ratio"] <= limit), "ratio": round(statistics.median(r["ratio"] for r in rows), 4),
        "valid, trained kind": mean(lambda r: good(r) and r["trained"]), "valid, never-trained kind": mean(lambda r: good(r) and not r["trained"]), "clear, trained kind": mean(lambda r: r["ratio"] <= limit and r["trained"]),
        "all answers, nearest is a trained kind": mean(lambda r: r["trained"]), "share of valid answers that are trained kinds": round(statistics.mean(r["trained"] for r in valid), 4) if valid else None,
        "nearest is listed and ratio at most 0.5": mean(lambda r: r["listed"] and r["ratio"] <= 0.5), "lean of valid answers": round(statistics.median(r["lean"] for r in valid), 3) if valid else None,
        "clean valid": mean(lambda r: good(r, "clean ")), "clean valid, never-trained kind": mean(lambda r: good(r, "clean ") and not r["clean trained"]), "clean nearest is listed": mean(lambda r: r["clean listed"]),
        "effective valid kinds, median category": round(statistics.median(effective([r["kind"] for r in v if good(r)]) for v in by.values()), 2), "categories without a valid answer": sum(not any(map(good, v)) for v in by.values()),
    }  # fmt: skip
    if contexts and valid:
        out["share of valid answers that the 16 nearest contexts hold"] = round(statistics.mean(r["kind"] in contexts[r["category"]] for r in valid), 4)
    return out


def verdict(table: Mapping[str, Mapping], ceiling: Mapping[str, Mapping], settings: Settings) -> dict:
    """The fixed rules for one arm and one way of reading. The clean value is compared with what a perfect choice reaches."""
    out: dict = {}
    for split in ("near", "far"):
        own, other, best = table[split]["own prompt"], table[split]["other prompt"], ceiling[split]
        out[split] = {"needed": (need := round(settings.part_of_ceiling * best["clean valid"], 4)), "clean valid": own["clean valid"], "enough": own["clean valid"] >= need > 0,
                      "against other prompt": own["clean valid"] >= settings.against_other_prompt * other["clean valid"] and own["clean valid"] > 0, "several kinds": own["effective valid kinds, median category"] >= settings.kinds}  # fmt: skip
    return out | {"passed": all(v[k] for v in (out["near"], out["far"]) for k in ("enough", "against other prompt", "several kinds"))}


def outcome(parts: Mapping[tuple, Sequence[Mapping]], own: tuple[str, str], settings: Settings) -> dict:
    """Passed, failed or undecided, from paired differences over categories. The three exclude each other."""

    def share(arm: str, reading: str, split: str, prompt: str) -> dict[int, float]:
        by = defaultdict(list)
        for r in parts[arm, reading, split, prompt]:
            by[r["category"]].append(r["clean listed"] and r["clean ratio"] <= settings.limit)
        return {c: statistics.mean(v) for c, v in by.items()}

    out: dict = {}
    for split in ("near", "far"):
        a, o = share(*own, split, "own prompt"), share(*own, split, "other prompt")
        best, copy_ = share("perfect choice", "exact states", split, "own prompt"), share("copy", "stored states", split, "own prompt")
        out[split] = {
            "above the needed part of the perfect choice": compared(a, {c: settings.part_of_ceiling * v for c, v in best.items()}),
            "above the other prompt": compared(a, {c: settings.against_other_prompt * v for c, v in o.items()}),
            "above a copy": compared(a, copy_),
        }
    first = [v[k]["interval"] for v in out.values() for k in list(v)[:2]]
    copies = [v["above a copy"]["interval"] for v in out.values()]
    word = lambda x, yes, no: yes if all(low > 0 for low, _ in x) else no if any(high < 0 for _, high in x) else "undecided"  # noqa: E731
    return out | {"choice": word(first, "passed", "failed"), "against a copy": word(copies, "better", "worse")}


def summary(d: Data, rows: Sequence[Mapping], settings: Settings) -> dict:
    contexts = {}
    for split in SPLITS:
        chosen = d.of(split, settings.judged)
        at = nearest_contexts(d, d.place[chosen], 16)[1].tolist()
        contexts |= {c: {d.s.keys[k] for i in own for k in d.rows[i].tolist()} for c, own in zip(chosen, at)}
    by: dict = defaultdict(lambda: defaultdict(dict))
    parts = defaultdict(list)
    for r in rows:
        parts[r["arm"], r["reading"], r["split"], r["prompt"]].append(r)
    for (arm, reading, split, prompt), own in parts.items():
        by[f"{arm} | {reading}"][split][prompt] = rates(own, settings.limit, contexts)
    ceiling = {split: v["own prompt"] for split, v in by.pop("perfect choice | exact states").items()}
    return {"answers": by, "perfect choice": ceiling, "verdicts": (found := {k: verdict(v, ceiling, settings) for k, v in by.items() if "near" in v and "other prompt" in v["near"]}),
            "outcomes": {k: outcome(parts, tuple(k.split(" | ")), settings) for k in found if ("copy", "stored states", "near", "own prompt") in parts}}  # fmt: skip


def shift(x: torch.Tensor) -> torch.Tensor:
    return x.roll(max(len(x) // 2, 1), 0)


@torch.no_grad()
def perfect(d: Data, settings: Settings, split: str) -> list[dict]:
    """Listed kinds drawn evenly, as their exact states after the prompt under test."""
    chosen, rows = d.of(split, settings.judged), []
    g = torch.Generator().manual_seed(5)
    for c in chosen:
        own = [i for i in (d.category == c).nonzero()[:, 0].tolist() if d.is_listed[c, d.number[i]]]
        rows += [own[int(k)] for k in torch.randint(len(own), (settings.seeds,), generator=g)]
    rows = torch.tensor(rows, device=d.device)
    return answers(d, "perfect choice", "exact states", "own prompt", split, chosen, d.states[rows], d.counts[rows], settings.seeds, d.x[rows])


def check(d: Data, settings: Settings, rule: Rule) -> dict:
    """The limit must accept exact codes that the rule reads, and refuse even mixtures of two real states."""
    parts = groups(d)
    out: dict = {k: restored(d, settings, *rule(d.x[rows], d.counts[rows]), rows) for k, rows in parts.items()}
    dev = parts["dev names"]
    mixtures, spread = {}, {}
    for share in (0.5, 0.55, 0.6, 0.65, 0.8):
        ratios = []
        for n in d.counts[dev].unique().tolist():
            own = dev[d.counts[dev] == n]
            other = own.roll(1)
            keep = d.number[own] != d.number[other]
            if keep.any():
                a, b = (d.states[r[keep]].float() for r in (own, other))
                # The distance sees directions alone. Without equal lengths, the longer state would take the larger share.
                b = b * a.norm(dim=-1, keepdim=True) / b.norm(dim=-1, keepdim=True).clamp_min(1e-6)
                mixed = share * a + (1 - share) * b
                ratios += identify(d, mixed, d.counts[own[keep]])["ratio"].tolist()
        mixtures[str(share)] = round(sum(r <= settings.limit for r in ratios) / max(len(ratios), 1), 4)
        spread[str(share)] = {str(q): round(sorted(ratios)[int(q * len(ratios))], 4) for q in (0.05, 0.25, 0.5, 0.75, 0.95)} | {f"at most {x}": round(sum(r <= x for r in ratios) / len(ratios), 4) for x in (0.5, 0.25)} if ratios else {}
    need = settings.check
    return {"states from exact codes, closed-form rule, true number of tokens": out, "mixtures of equal length that are clear, by share of the first name": mixtures, "ratios of these mixtures": spread, "right number of tokens from the code": {k: round(float((rule.counts(d.x[r]) == d.counts[r]).float().mean()), 4) for k, r in parts.items()},
            "passed": out["trained names"]["right and clear"] >= need["trained"] and out["dev names"]["right and clear"] >= need["dev"] and mixtures["0.5"] <= need["even mixtures"]}  # fmt: skip


def complete_path(d: Data, settings: Settings, names: Sequence[str], rule: Rule, need: Callable[[], None], record: Callable[[dict], None]) -> dict:
    """Can an exact kind pass everything behind the choice of an arm? Required before any selector trains.

    The path holds the codebook of the arm, its reader and the limits of the judgment. A reader is trained first, alone and
    on trained names, so a poor reader is not taken for a poor selector. Dev names choose its look. An arm passes if the
    learned reader or the closed-form rule gives enough right and clear kinds, for trained and for dev names. An arm that
    fails cannot be judged, and its selector does not train."""
    parts, out = groups(d), {}
    limits = {"trained names": settings.check["trained"], "dev names": settings.check["dev"]}
    for name in names:
        arm = Arm(name, d, settings, settings.reader_steps)
        by_rule = {k: restored(d, settings, *rule(arm.written[parts[k]]), parts[k])["right and clear"] for k in limits}
        looks = {}
        for step in range(1, settings.reader_steps + 1):
            arm.reader_step()
            if step == settings.reader_steps or step * 8 % settings.reader_steps < 8:
                need()
                found = {}
                for k in limits:
                    made = torch.cat([arm.reader.average.copy(x).detach() for x in arm.written[parts[k]].split(4096)])
                    found[k] = restored(d, settings, made, torch.full((len(made),), loop.ROWS, device=d.device), parts[k])["right and clear"]
                looks[step] = found
                record({"part": "complete path", "arm": name, "step": step, **found})
        best = max(looks, key=lambda k: (looks[k]["dev names"], -k))
        readings = {"trained reader": looks[best], "closed-form rule": by_rule}
        out[name] = {"right and clear": readings, "step of the reader": best, "last look was best": best == max(looks), "passed": any(all(v[k] >= limits[k] for k in limits) for v in readings.values())}
    return out


def fit_arms(d: Data, settings: Settings, names: Sequence[str], left: Callable[[], float], need: Callable[[], None], log: Callable[[str], None], record: Callable[[dict], None], make: Callable[..., Arm] = Arm) -> tuple[dict[str, Arm], dict]:
    """All arms get the same number of steps. Their measured speed and the time that is left set it once, before the training."""
    sync = torch.cuda.synchronize if d.device.type == "cuda" else lambda: None
    each = {}
    for name in names:
        trial = make(name, d, settings, settings.steps)
        for _ in range(20):
            trial.step()
        sync()
        began = time.monotonic()
        for _ in range(100):
            trial.step()
        sync()
        each[name] = (time.monotonic() - began) / 100
        del trial
    steps = min(settings.steps, int(left() / (1.1 * sum(each.values()))))
    timing: dict = {"measured steps per second": {k: round(1 / v, 1) for k, v in each.items()}, "steps of each arm": steps, "steps without the added arm": min(settings.steps, int(left() / (1.1 * sum(v for k, v in each.items() if k not in EXTRA))))}
    log(f"measured {timing['measured steps per second']}, {steps} steps for each arm")
    if steps < settings.least_steps:
        raise learned_feedback.OutOfTime
    arms = {}
    for name in names:
        began = time.monotonic()
        if d.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        arm = arms[name] = make(name, d, settings, steps)
        looks = {k for k in LOOKS + (EARLY if set(names) & set(EXTRA) else ()) if k < steps} | {steps}
        for step in range(1, steps + 1):
            arm.step()
            if step in looks:
                need()
                arm.keep()
                record({"part": "arm", "arm": name, "step": step, "choice loss": arm.choice.mean(), "reader loss": arm.reader.mean(), "seconds": round(time.monotonic() - began, 1)})
        sync()
        arm.seconds = time.monotonic() - began
        timing[name] = {"seconds": round(arm.seconds, 1), "steps per second": round(steps / arm.seconds, 1), "values in the selector": sum(p.numel() for p in arm.choice.model.parameters()), "values in the reader": sum(p.numel() for p in arm.reader.model.parameters())}
        if d.device.type == "cuda":
            timing[name]["peak allocated gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
        log(f"trained {name}")
    return arms, timing


@torch.no_grad()
def choose(d: Data, settings: Settings, arm: Arm, record: Callable[[dict], None]) -> dict:
    """Dev names choose the look of the reader, then dev categories choose the look of the selector. One rule for all arms."""
    rows, chosen = groups(d)["dev names"], d.of("dev", 0)
    counts = torch.full((len(rows),), loop.ROWS, device=d.device)
    found = {}
    for step in arm.kept:
        arm.take(reader=step)
        got = restored(d, settings, arm.read(arm.written[rows]), counts, rows)
        found[step] = got["right and clear"] + got["right"]
        record({"part": "look at the reader", "arm": arm.name, "step": step, **got})
    allowed = [k for k in arm.kept if k not in EARLY] or list(arm.kept)
    reader = max(allowed, key=lambda k: (found[k], -k))
    arm.take(reader=reader)
    found, where = {}, torch.tensor(chosen, device=d.device).repeat_interleave(settings.seeds)
    seen = torch.tensor(d.of("train", settings.judged), device=d.device)
    for step in arm.kept:
        arm.take(choice=step)
        made = identify(d, arm.read(arm.codes(torch.tensor(chosen, device=d.device), settings.seeds).flatten(0, 1)))
        listed, clear = d.is_listed[where, made["kind"]], made["ratio"] <= settings.limit
        value = {"listed": float(listed.float().mean()), "valid": float((listed & clear).float().mean()), "clear": float(clear.float().mean())}
        found[step] = value["listed"] + value["valid"]
        # The same for trained categories. It separates too little training from a loss of transfer.
        fitted = identify(d, arm.read(arm.codes(seen, settings.seeds).flatten(0, 1)))
        own, sure = d.is_listed[seen.repeat_interleave(settings.seeds), fitted["kind"]], fitted["ratio"] <= settings.limit
        trained = {"listed": own, "valid": own & sure, "clear": sure}
        record({"part": "look at the selector", "arm": arm.name, "step": step, **{k: round(v, 4) for k, v in value.items()}, "trained categories": {k: round(float(v.float().mean()), 4) for k, v in trained.items()}})
    choice = max(allowed, key=lambda k: (found[k], -k))
    arm.take(choice=choice)
    return {"step of the reader": reader, "step of the selector": choice, "first look was best": {"reader": reader == min(allowed), "selector": choice == min(allowed)}, "last look was best": {"reader": reader == max(arm.kept), "selector": choice == max(arm.kept)}}


def copied(d: Data, x: torch.Tensor, seeds: int, most: int = 4) -> torch.Tensor:
    """Simple retrieval as a control: draw one of the nearest training contexts, then one of its kinds."""
    near, at = nearest_contexts(d, x, most)
    g = torch.Generator().manual_seed(6)
    pick = torch.multinomial((near / 0.05).softmax(1).cpu(), seeds, replacement=True, generator=g).to(d.device)
    c = at.gather(1, pick).flatten()
    return d.choices[c].gather(1, (torch.rand(len(c), generator=g).to(d.device) * d.choice_count[c]).long()[:, None])[:, 0]


@torch.no_grad()
def answer_all(d: Data, settings: Settings, arms: Mapping[str, Arm], rule: Rule, need: Callable[[], None], kept: dict | None = None) -> list[dict]:
    rows = [r for split in SPLITS for r in perfect(d, settings, split)]
    for split in SPLITS:
        chosen = d.of(split, settings.judged)
        fixed = torch.full((len(chosen) * settings.seeds,), loop.ROWS, device=d.device)
        at = torch.tensor(chosen, device=d.device)
        for prompt, x in (("own prompt", at), ("other prompt", shift(at))):
            copies = copied(d, d.place[x], settings.seeds)
            rows += answers(d, "copy", "stored states", prompt, split, chosen, d.states[copies], d.counts[copies], settings.seeds, d.x[copies])
        for arm in arms.values():
            for prompt, x in (("own prompt", at), ("other prompt", shift(at))):
                need()
                codes = arm.codes(x, settings.seeds).flatten(0, 1)
                if kept is not None:
                    kept[arm.name, split, prompt] = at, codes.view(len(at), settings.seeds, -1)
                rows += answers(d, arm.name, "trained reader", prompt, split, chosen, arm.read(codes), fixed, settings.seeds, codes)
                rows += answers(d, arm.name, "closed-form rule", prompt, split, chosen, *rule(codes), settings.seeds, codes)
    return rows


@torch.no_grad()
def present(d: Data, settings: Settings, base: Path, bank: learned_feedback.Bank) -> list[dict]:
    """The selector of the first training, read by the rule for its own codes of 128 values. No new training."""
    result = json.loads((base / "result.json").read_text())
    model = diagnosis.rebuild(torch.load(base / "selectors.pt", weights_only=True, map_location="cpu")[result["main"]]).to(d.device)
    rule, rows = Rule(d, bank.table.to(d.device).float(), 1e-3), []
    for split in SPLITS:
        chosen = d.of(split, settings.judged)
        for prompt, x in (("own prompt", d.place[chosen]), ("other prompt", shift(d.place[chosen]))):
            codes = learned_feedback.draw(model, x, train.FIRST_EVALUATION_SEED, settings.seeds, False, result["temperature"]["chosen"]).flatten(0, 1)
            rows += answers(d, "present selector", "closed-form rule", prompt, split, chosen, *rule(codes), settings.seeds)
    return rows


def stored(args) -> tuple[learned_feedback.States, learned_feedback.Bank, loop.Relative, torch.Tensor]:
    s = learned_feedback.load_states(args.base / "states.pt")
    bank = widths.bank_of(s, torch.device("cpu"), args.base / "bank.pt")
    relative = loop.Relative(**torch.load(args.base / "relative.pt", weights_only=True, map_location="cpu"))
    return s, bank, relative, torch.load(args.widths / "inputs.pt", weights_only=True, map_location="cpu")["512"]


def run(args, settings: Settings) -> int:
    released = args.command == "compare"
    clock = learned_feedback.Clock(args.out / "time.json", "choice", args.minutes, args.reserve)
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
    commit, changed = generate.code_state(contract.ROOT)
    if released and (args.out / "result.json").exists():
        raise SystemExit("this folder holds an earlier result")
    first = json.loads(args.gate.read_text("utf-8")) if released else {}
    result: dict = ({"status": "exploratory continuation after a missed gate, released separately", "original verdict": first["verdict"], "original commit": first["commit"]} if released else {}) | {"commit": commit, "uncommitted changes": changed, "settings": asdict(settings), "limit in minutes": args.minutes, "stopped": None, "seconds": {}, "verdict": {}}
    last = [clock.elapsed()]
    result["seconds"]["start and imports"] = round(last[0], 1)

    def log(text: str) -> None:
        now = clock.elapsed()
        result["seconds"][text] = round(now - last[0], 1)
        last[0] = now
        result["total seconds"] = round(now, 1)
        if device.type == "cuda":
            result["peak allocated gb"] = max(result.get("peak allocated gb", 0), round(torch.cuda.max_memory_allocated() / 1e9, 2))
        (args.out / "result.json").write_text(json.dumps(result, indent=1, ensure_ascii=False), "utf-8")
        (args.out / "progress.txt").write_text(f"{now:.0f} s: {text}\n")
        clock.write()
        print(f"{now:.0f} s: {text}", flush=True)

    def record(row: dict) -> None:
        with (args.out / "curve.jsonl").open("a") as f:
            f.write(json.dumps(row) + "\n")

    def store(name: str, value) -> None:
        with gzip.open(args.out / name, "wt") as f:
            json.dump(value, f, ensure_ascii=False)

    try:
        s, bank, relative, x = stored(args)
        d = Data(s, bank, relative, x, device)
        rule = Rule(d, d.x, 0.1)
        result["data"] = {"kinds": d.kinds, "trained kinds": int(d.known.sum()), "contexts": len(d.rows), "categories": {k: len(d.of(k, settings.judged)) for k in SPLITS}}
        log("loaded")
        result["check"] = check(d, settings, rule)
        log("limits checked")
        if not result["check"]["passed"] and not args.go_on:
            result["stopped"] = result["verdict"]["check"] = "a perfect answer does not pass the limits"
            log("end")
            return 0
        if not released:
            found = rank_test(d, settings, record, clock.need)
            store("ranks.json.gz", found["rows"])
            result["rank test"], result["timing of the rank test"] = found["summary"] | {"training": found["chosen"]}, found["timing"]
            log("rank test")
        if not released and not found["summary"]["passed"] and not args.go_on:
            result["stopped"] = result["verdict"]["rank test"] = "not better than another category" if not found["summary"]["better than another category"] else "not better than the nearest contexts"
            log("end")
            return 0
        names = list(ARMS | EXTRA) if released else list(ARMS)
        result["complete path"] = complete_path(d, settings, names, rule, clock.need, record)
        log("complete path checked")
        names = [k for k in names if result["complete path"][k]["passed"] or args.go_on]
        if not names:
            result["stopped"] = result["verdict"]["complete path"] = "no arm gives an exact kind back, so no selector can be judged"
            log("end")
            return 0
        arms, result["timing of the arms"] = fit_arms(d, settings, names, lambda: clock.left(clock.reserve), clock.need, log, record)
        result["looks"] = {k: choose(d, settings, a, record) for k, a in arms.items()}
        log("looks chosen on dev")
        torch.save({k: {"selector": a.choice.average.copy.state_dict(), "reader": a.reader.average.copy.state_dict(), "last": dict(zip(("step", "selector", "reader"), (max(a.kept), *a.kept[max(a.kept)])))} for k, a in arms.items()}, args.out / "arms.pt")
        result["memory"] = memory(d, settings, arms, rule)
        log("readers judged")
        kept: dict = {}
        rows = answer_all(d, settings, arms, rule, clock.need, kept)
        if released:
            linear = mapped(d)[1]
            result["category found"], result["spread of the codes over seeds"] = {}, defaultdict(dict)
            for split in SPLITS:
                at = torch.tensor(d.of(split, settings.judged), device=d.device)
                points = {"linear map": (at, unit(linear[at]))} | {arm: (w, unit(x.mean(1))) for (arm, s_, prompt), (w, x) in kept.items() if s_ == split and prompt == "own prompt"}
                result["category found"][split] = located(d, points, split)
                rows += answers(d, "linear map, no choice", "closed-form rule", "own prompt", split, at.tolist(), *rule(unit(linear[at])), 1, unit(linear[at]))
                for (arm, s_, prompt), (_, x) in kept.items():
                    if s_ == split and prompt == "own prompt":
                        same = x @ x.transpose(1, 2)
                        result["spread of the codes over seeds"][arm][split] = round(float((1 - (same.sum((1, 2)) - settings.seeds) / (settings.seeds * (settings.seeds - 1))).mean()), 4)
            for split in SPLITS:
                chosen = d.of(split, settings.judged)
                at = nearest_contexts(d, d.place[chosen], 16)[1].tolist()
                held = {c: {n: {d.s.keys[k] for i in own[:n] for k in d.rows[i].tolist()} for n in (4, 16)} for c, own in zip(chosen, at)}
                for r in rows:
                    if r["split"] == split:
                        r |= {f"held by the {n} nearest contexts": r["clean kind"] in held[r["category"]][n] for n in (4, 16)}
            torch.save({k: (w.cpu(), x.half().cpu()) for k, (w, x) in kept.items()}, args.out / "codes.pt")
        store("answers.json.gz", rows)
        log("answers judged")
        rows += present(d, settings, args.base, bank)
        store("answers.json.gz", rows)
        result["selection"] = summary(d, rows, settings)
        result["verdict"] = {k: v["passed"] for k, v in result["selection"]["verdicts"].items()}
        log("summary")
    except learned_feedback.OutOfTime:
        result["stopped"] = "the time limit"
    log("end")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("check", "run", "compare"))
    parser.add_argument("--plan", type=Path, default=PLAN)
    parser.add_argument("--base", type=Path, required=True, help="folder of the first training, only read")
    parser.add_argument("--widths", type=Path, required=True, help="folder with the codes of 512 values, only read")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--minutes", type=float, default=11.5, help="limit for all processes together, loading included")
    parser.add_argument("--reserve", type=float, default=150, help="seconds that the training leaves for the evaluation")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--gate", type=Path, help="result.json with the missed gate, copied into the result of compare")
    parser.add_argument("--go-on", action="store_true", help="do not stop after a failed part. For tests on artificial data")
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    if args.command == "check":
        began, s, bank, relative, x = time.monotonic(), *stored(args)
        d = Data(s, bank, relative, x, torch.device(args.device))
        found = check(d, settings := load_plan(args.plan), Rule(d, d.x, 0.1)) | {"clean kinds": {split: {"categories": len(own := [k for k in (Kinds(d).clean(c)[0] for c in d.of(split, settings.judged)) if len(k)]), "trained": int(sum(d.known[k].sum() for k in own)), "never trained": int(sum((~d.known[k]).sum() for k in own))} for split in SPLITS}}
        found["seconds"] = round(time.monotonic() - began, 1)
        (args.out / "check.json").write_text(json.dumps(found, indent=1), "utf-8")
        print(json.dumps(found, indent=1))
        return 0
    return run(args, load_plan(args.plan))


if __name__ == "__main__":
    raise SystemExit(main())
