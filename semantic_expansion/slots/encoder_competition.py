"""Can a small trained translator with a learned competition turn the encoder's own choice into the code of its kind?

``train``: three arms with one objective, on saved states, on the GPU. No encoder pass.
``blind`` and ``judge``: letters for new nearest kinds, then the values, with the rules of ``encoder_translation``. CPU.
Names, codes of kinds and references are targets and judgment. The arms ``MEMORY`` and ``LINEAR`` read encoder states only.
Protocol: ``docs/experiments/krea2-encoder-competition.md``.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from semantic_expansion import contract, generate
from semantic_expansion.slots import encoder_choice as choice
from semantic_expansion.slots import encoder_decisions as decisions
from semantic_expansion.slots import encoder_sites as sites
from semantic_expansion.slots import encoder_translation as before
from semantic_expansion.slots import relations, residual
from semantic_expansion.slots.selection import unit

PLAN = contract.ROOT / "experiments" / "encoder-competition.json"
FOLDER = contract.ROOT / "results" / "krea2-encoder-competition"
MEMORY, LINEAR, TOKEN = ARMS = ("learned memory", "linear map", "learned memory and first token")
EXACT, STILL = "exact code of the answer", "learned memory, its output fixed to the mean"
OLD = (decisions.WITH_NAMES, decisions.FIRST_PLUS)


# Networks


class Memory(nn.Module):
    """Every head compares a query with its own learned directions. Softmax lets them compete, the winners write."""

    def __init__(self, size: int, out: int, plan: Mapping):
        super().__init__()
        self.heads, self.width = plan["heads"], plan["width"]
        self.ask = nn.Linear(size, self.heads * self.width, bias=False)
        self.keys = nn.Parameter(torch.randn(self.heads, plan["slots"], self.width))
        self.values = nn.Parameter(torch.randn(self.heads, plan["slots"], self.width) * self.width**-0.5)
        self.sharp = nn.Parameter(torch.full((self.heads,), float(plan["sharpness"])).log())
        self.write = nn.Linear(self.heads * self.width, out, bias=False)

    def weights(self, x: torch.Tensor) -> torch.Tensor:
        q = F.normalize(self.ask(x).unflatten(-1, (self.heads, self.width)), dim=-1)
        score = torch.einsum("bhd,hkd->bhk", q, F.normalize(self.keys, dim=-1))
        return (score * self.sharp.exp().clamp(max=100)[:, None]).softmax(-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.write(torch.einsum("bhk,hkd->bhd", self.weights(x), self.values).flatten(1))


class Translator(nn.Module):
    """A linear map, and beside it a memory. The softmax of the memory is the only nonlinear step."""

    def __init__(self, size: int, out: int, plan: Mapping, dropout: float, memory: bool):
        super().__init__()
        self.drop, self.line = nn.Dropout(dropout), nn.Linear(size, out)
        nn.init.normal_(self.line.weight, std=0.1 * size**-0.5)
        nn.init.zeros_(self.line.bias)
        self.memory = Memory(size, out, plan) if memory else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.drop(x)
        return self.line(x) + (self.memory(x) if self.memory is not None else 0)


# Data


class Rows:
    """Rows grouped by category and answer. A draw gives each answer of a category the same chance, however often it came."""

    def __init__(self, category: torch.Tensor, pair: torch.Tensor, rows: torch.Tensor, device):
        by: dict = defaultdict(lambda: defaultdict(list))
        for c, p, r in zip(category.tolist(), pair.tolist(), rows.tolist()):
            by[c][p].append(r)
        most, longest = max(len(v) for v in by.values()), max(len(r) for v in by.values() for r in v.values())
        self.table, self.count = torch.zeros(len(by), most, longest, dtype=torch.long), torch.zeros(len(by), most, dtype=torch.long)
        for i, v in enumerate(by.values()):
            for j, r in enumerate(v.values()):
                self.table[i, j, : len(r)], self.count[i, j] = torch.tensor(r), len(r)
        self.table, self.count = self.table.to(device), self.count.to(device)
        self.chance = (self.count > 0).sum(1).float()

    def draw(self, categories: int, answers: int, g: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
        """Rows and whether they are real, both ``categories x answers``. Answers of one category are different."""
        at = torch.multinomial(self.chance, categories, replacement=categories > len(self.chance), generator=g)
        there = self.count[at] > 0
        order = (torch.rand(there.shape, device=there.device, generator=g) + there).topk(min(answers, there.shape[1]), 1).indices
        count = self.count[at].gather(1, order)
        pick = (torch.rand(count.shape, device=count.device, generator=g) * count).long()
        return self.table[at].gather(1, order[..., None].expand(-1, -1, self.table.shape[2])).gather(2, pick[..., None])[..., 0], count > 0


def assemble(args, plan, entries, hidden: set[int]) -> dict:
    """All rows for training, development and judgment, as tensors on the CPU."""
    load = lambda folder, n: torch.load(folder / f"{n}.pt", weights_only=True, map_location="cpu")  # noqa: E731
    stored, saved, taught = (load(args.before, n) for n in ("prepared", "seeded", "fit"))
    made, goal, words, old_words = load(args.run, "decisions"), load(args.run, "targets"), load(args.run, "tokens"), load(args.before, "tokens")
    known, names = before.Known(stored, entries), {choice.plain(n): n for n in stored["kind names"][::-1]}
    at = {(c, n): i for i, (c, n) in enumerate(goal["pairs"]) if int(goal["counts"][i]) > 0}
    parts = before.groups_of(stored, entries, args.old_plan)
    judged = sorted(c for c in saved if c in set(parts[before.UNSEEN]) | set(parts[before.HELD]))
    if (set(made["categories"]) | set(judged)) & hidden or set(made["categories"]) & set(judged):
        raise SystemExit("a reserved category would be read, or a judged one trained")
    where = {c: i for i, c in enumerate(made["categories"])}
    mine = torch.tensor(sorted(where))
    mine = mine[torch.randperm(len(mine), generator=torch.Generator().manual_seed(plan["seed"]))].tolist()
    dev = set(mine[: max(1, round(plan["development_share"] * len(mine)))])

    number: dict = {}
    who = lambda n: number.setdefault(choice.plain(n), len(number))  # noqa: E731
    rows = [(i, s, at[c, decisions.spelled(a, names)], c, who(decisions.spelled(a, names))) for c, i in where.items() for s, a in enumerate(made["answers"][i]) if a and choice.plain(a) and (c, decisions.spelled(a, names)) in at]
    i, s, target, category, kind = torch.tensor(rows).T
    # Named requests whose answer starts with the named kind, as in the fit before
    look = torch.tensor(taught["rows"])
    good = torch.tensor([int(stored["category"][r]) in where and any(x[0] == t for x in old_words["spellings"][known.own[r]]) for r, t in zip(taught["rows"], taught["first"].tolist())])
    look = look[good]
    named_kind = torch.tensor([who(stored["names"][r]) for r in look.tolist()])
    named_category = stored["category"][look]
    base = made["states"][:, 0].float()
    first_rows = torch.cat([old_words["rows"], words["rows"]]).float()
    spot = {int(t): n for n, t in enumerate(torch.cat([old_words["tokens"], words["tokens"]]).tolist())}
    token = lambda f: torch.tensor([spot[int(t)] for t in f])  # noqa: E731
    asked = torch.cat([saved[c]["states"] for c in judged]).float()
    size = args.old_plan["seeds"] + 1
    begin = torch.arange(len(judged)).repeat_interleave(size) * size
    truth = torch.tensor([at.get((c, decisions.spelled(a, names)), -1) if a != "<unfinished>" else -1 for c in judged for a, _ in saved[c]["answers"]])
    codes = torch.cat([goal["codes"][target], stored["codes"][look]]).float()
    # One entry of the bank for each different answer of a category
    category_all, kind_all, named = torch.cat([category, named_category]), torch.cat([kind, named_kind]), torch.cat([torch.zeros(len(rows), dtype=torch.bool), torch.ones(len(look), dtype=torch.bool)])
    slot: dict = {}
    entry = torch.tensor([slot.setdefault(k, len(slot)) for k in zip(category_all.tolist(), kind_all.tolist(), named.tolist())])
    first_of = torch.zeros(len(slot), dtype=torch.long)
    first_of[entry.flip(0)] = torch.arange(len(entry) - 1, -1, -1)
    return {
        "stored": stored, "saved": saved, "known": known, "judged": judged, "size": size, "names": list(number), "categories": len(where),
        "generic": torch.cat([base[i], base[torch.tensor([where[c] for c in named_category.tolist()], dtype=torch.long)]]), "state": torch.cat([made["states"][i, s, :2], taught["states"][good]]).float(), "token": torch.cat([token(made["first"][i, s]), token(taught["first"][good])]),
        "category": category_all, "kind": kind_all, "named": named, "entry": entry, "codes": codes, "dev": torch.tensor([c in dev for c in category_all.tolist()]),
        "bank": codes[first_of], "bank category": category_all[first_of], "bank kind": kind_all[first_of], "bank dev": torch.tensor([c in dev for c in category_all[first_of].tolist()]),
        "asked": asked, "asked generic": asked[begin], "asked token": token(torch.cat([saved[c]["first"] for c in judged])), "begin": begin, "token rows": first_rows,
        "truth": truth, "truth codes": torch.where(truth[:, None] >= 0, goal["codes"][truth.clamp_min(0)].float(), torch.zeros(())),
    }  # fmt: skip


class Inputs:
    """The unchanged state and the change, each value in units of its spread over the training rows, blocks with equal weight."""

    def __init__(self, d: Mapping, train: torch.Tensor, device):
        g, s = d["generic"][:, :2].flatten(1).to(device), d["state"].flatten(1).to(device)
        blocks = (g, s - g, d["token rows"].to(device)[d["token"].to(device)])
        self.mean, self.std = [b[train].mean(0) for b in blocks], [b[train].std(0).clamp_min(1e-6) for b in blocks]
        self.rows, self.device, self.table = self(*blocks), device, d["token rows"].to(device)

    def __call__(self, *blocks: torch.Tensor) -> torch.Tensor:
        return torch.cat([(b - m) / s for b, m, s in zip(blocks, self.mean, self.std)], 1)

    def asked(self, d: Mapping) -> torch.Tensor:
        g, s = d["asked generic"].flatten(1).to(self.device), d["asked"].flatten(1).to(self.device)
        return self(g, s - g, self.table[d["asked token"].to(self.device)])

    def view(self, x: torch.Tensor, arm: str) -> torch.Tensor:
        """Only the diagnosis arm sees the embedding of the first token."""
        return x if arm == TOKEN else x[..., : 2 * self.mean[0].shape[0]]


# Training


def losses(y: torch.Tensor, rows: torch.Tensor, real: torch.Tensor, d: Mapping, plan) -> dict[str, torch.Tensor]:
    """``rows``: categories x answers. ``y``: the same with codes. The bank holds answers of training categories only."""
    target, category, kind, entry = d["codes"][rows], d["category"][rows], d["kind"][rows], d["entry"][rows]
    score = unit(y) @ d["bank"].T / plan["temperature"]
    own = entry[..., None] == torch.arange(len(d["bank"]), device=y.device)
    same = (kind[..., None] == d["bank kind"]) & ~own
    # Places without a real row count as zero later. Their scores must stay finite.
    empty = ~real[..., None]
    score = score.masked_fill((same | d["bank dev"]) & ~empty, -torch.inf)
    brothers = score.masked_fill((category[..., None] != d["bank category"]) & ~empty, -torch.inf)
    n = real.sum()
    pick = lambda s: -(s.log_softmax(-1).gather(-1, entry[..., None])[..., 0] * real).sum() / n  # noqa: E731
    # Different decisions of one category: the change of the output against the change of the target
    a, b = torch.triu_indices(rows.shape[1], rows.shape[1], 1, device=y.device)
    pair = real[:, a] & real[:, b]
    turn = F.cosine_similarity(y[:, a] - y[:, b], target[:, a] - target[:, b], dim=-1)
    return {"all kinds": pick(score), "siblings": pick(brothers), "distance": ((y - target).square().sum(-1) * real).sum() / n, "change": ((1 - turn) * pair).sum() / pair.sum().clamp_min(1)}


def nearest(y: torch.Tensor, bank: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """The nearest code and the ratio of the nearest to the second distance."""
    value, at = zip(*[(part @ bank.T).topk(2, 1) for part in unit(y).split(2048)])
    away = (2 - 2 * torch.cat(value)).clamp_min(0).sqrt()
    return torch.cat(at)[:, 0], away[:, 0] / away[:, 1].clamp_min(1e-6)


def develop(net: Translator, x: torch.Tensor, d: Mapping, rows: torch.Tensor, clear: float) -> dict:
    """Balanced share of right and of right and clear answers in development categories, among the answers of training and development categories. No reference has a part."""
    with torch.no_grad():
        y = net(x)
    at, _ = nearest(y, d["bank"])
    right = d["bank kind"][at] == d["kind"][rows]
    # For clearness the second code must belong to another kind
    sim = unit(y) @ d["bank"].T
    best = sim.gather(1, at[:, None])
    other = sim.masked_fill(d["bank kind"][None] == d["bank kind"][at][:, None], -1).amax(1, keepdim=True)
    sure = ((2 - 2 * best).clamp_min(0).sqrt() / (2 - 2 * other).clamp_min(1e-9).sqrt())[:, 0] <= clear
    w = d["even"][rows]
    share = lambda v: float((v.float() * w).sum() / w.sum())  # noqa: E731
    return {"right": share(right), "right and clear": share(right & sure), "cosine": share((unit(y) * d["codes"][rows]).sum(1)), "length": float(y.norm(dim=1).median())}


def fit(arm: str, rate: float, dropout: float, seed: int, inputs: Inputs, d: Mapping, plan, clear: float, stop: float) -> tuple[dict, dict, dict] | None:
    """One training. The best development state, the final state, and the notes. ``None`` if time runs out."""
    began, device = time.time(), inputs.device
    torch.manual_seed(seed)
    size = inputs.view(inputs.rows[:1], arm).shape[1]
    net = Translator(size, d["codes"].shape[1], plan, dropout, arm != LINEAR).to(device)
    optimizer = torch.optim.AdamW(net.parameters(), lr=rate, weight_decay=plan["weight_decay"], fused=device.type == "cuda")
    steps, warm = plan["steps"], plan["warmup"]
    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda k: min(1, (k + 1) / warm) * 0.5 * (1 + np.cos(np.pi * min(1, k / steps))))
    g = torch.Generator(device).manual_seed(seed)
    look = inputs.view(inputs.rows[d["dev rows"]], arm)
    curve, best = [], None
    keep = lambda: {k: v.detach().clone() for k, v in net.state_dict().items()}  # noqa: E731
    count = torch.zeros((), dtype=torch.long, device=device)
    for step in range(1, steps + 1):
        total, parts = 0, {}
        for source, categories, share in (("own", plan["own_categories"], 0.5), ("names", plan["named_categories"], 0.5)):
            rows, real = d[source].draw(categories, plan["answers_of_a_category"], g)
            y = net(inputs.view(inputs.rows[rows.flatten()], arm)).unflatten(0, rows.shape)
            found = losses(y, rows, real, d, plan)
            total = total + share * sum(plan["weights"][k] * v for k, v in found.items())
            parts |= {f"{source}, {k}": v for k, v in found.items()}
            count += real.sum()
        optimizer.zero_grad(set_to_none=True)
        total.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        optimizer.step()
        schedule.step()
        if step % plan["check_every"] == 0 or step == steps:
            if time.time() > stop:
                return None
            net.eval()
            now = develop(net, look, d, d["dev rows"], clear)
            net.train()
            now["score"] = (now["right"] + now["right and clear"]) / 2
            curve.append({"step": step, **{k: round(v, 4) for k, v in now.items()}, "loss": {k: round(float(v.detach()), 4) for k, v in parts.items()}})
            if best is None or now["score"] > best[0]:
                best = now["score"], step, keep()
    note = {"arm": arm, "learning rate": rate, "dropout": dropout, "seed": seed, "parameters": sum(p.numel() for p in net.parameters()), "steps": steps, "examples": int(count), "best step": best[1], "best score": round(best[0], 4), "final score": round(now["score"], 4), "best is the last check": best[1] == steps, "seconds": round(time.time() - began, 2), "curve": curve}
    return best[2], keep(), note


# What the memory does


def usage(net: Translator, x: torch.Tensor, train: torch.Tensor, d: Mapping, asked: torch.Tensor, plan) -> dict:
    """``train``: one row for each different answer of a training category. ``asked``: rows of the judged categories, the unchanged request first."""
    with torch.no_grad():
        weights = lambda v: torch.cat([net.memory.weights(p) for p in v.split(512)])  # noqa: E731
        w, q = weights(x), weights(asked)
    heads, slots = w.shape[1], w.shape[2]
    mean = w.mean(0)
    spread = lambda p: torch.exp(-(p * p.clamp_min(1e-12).log()).sum(-1))  # noqa: E731
    top, new = w.argmax(-1), q.argmax(-1)
    category, kind = d["category"][train], d["kind"][train]
    reuse = []
    for h in range(heads):
        order = top[:, h].argsort()
        for own in torch.split(order, top[:, h].bincount()[top[:, h].unique()].tolist()):
            if len(own) > 1:
                reuse.append((len(own), len(category[own].unique()), len(kind[own].unique())))
    # The trained row with the most heads in common
    share = torch.cat([(p[:, None] == top[None]).sum(-1).amax(1) for p in new.split(512)])
    alike = torch.cat([(p[:, None] == top[None]).sum(-1).masked_fill(category[n * 256 : n * 256 + len(p), None] == category[None], -1).amax(1) for n, p in enumerate(top.split(256))])
    size, begin = d["size"], new[d["begin"].to(new.device)]
    moved = (new != begin).float().mean(1).view(-1, size)[:, 1:]
    changed = d["changed"].to(new.device).view(-1, size)[:, 1:]
    combos = [len(p.unique(dim=0)) for p in new.view(-1, size, heads)[:, 1:]]
    seen = d["seen truth"].to(new.device)
    average = lambda v: round(float(v.float().mean()), 4) if len(v) else None  # noqa: E731
    r = np.array(reuse) if reuse else np.zeros((1, 3))
    return {
        "slots": slots, "sharpness of each head": [round(float(v), 2) for v in net.memory.sharp.detach().exp().clamp(max=100)], "effective number of slots over all training answers, each head": [round(float(v), 1) for v in spread(mean)],
        "slots that are the highest for no training answer, share": average(torch.stack([(top[:, h].bincount(minlength=slots) == 0).float().mean() for h in range(heads)])), "slots with less than a tenth of an even share": average(mean < 0.1 / slots),
        "effective number of slots for one row, each head": [round(float(v), 2) for v in spread(w).median(0).values], "the same, judged rows": [round(float(v), 2) for v in spread(q).median(0).values], "highest weight, median of each head": [round(float(v), 4) for v in w.amax(-1).median(0).values],
        "slots highest for several training answers": len(reuse), "their answers, categories, kinds, mean": [round(float(v), 2) for v in r.mean(0)], "of these in more than one category": round(float((r[:, 1] > 1).mean()), 4),
        "heads in common with the most similar training answer, of all heads": {"judged, kind trained": average(share[seen == 1]), "judged, kind not trained": average(share[seen == 0]), "training answer, other categories": average(alike)},
        "whole combination also in training": {"judged, kind trained": average(share[seen == 1] == heads), "judged, kind not trained": average(share[seen == 0] == heads)},
        "heads whose highest slot differs from the unchanged request": {"answer changed": average(moved[changed]), "answer kept": average(moved[~changed])}, "different combinations of a category over the seeds, mean": round(float(np.mean(combos)), 2),
    }  # fmt: skip


# The run


def train(args, plan, entries, hidden: set[int]) -> int:
    clock, clear, device = choice.Clock(args.started or time.time(), args.seconds), args.old_plan["clear"], torch.device(args.device)
    if (args.out / "run.json").exists():
        raise SystemExit("this folder holds an earlier result")
    torch.set_float32_matmul_precision("high")
    result: dict = {"code": generate.code_state(contract.ROOT), "limit in seconds, from the start of the process": args.seconds, "stopped": None, "device": torch.cuda.get_device_name() if device.type == "cuda" else "cpu", "seconds": {}, "trainings": []}

    def log(text: str) -> None:
        result["seconds"][text] = round(clock.elapsed(), 1)
        if device.type == "cuda":
            result["peak allocated gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
        (args.out / "run.json").write_text(json.dumps(result, indent=1) + "\n", "utf-8")
        print(f"{clock.elapsed():.0f} s: {text}", flush=True)

    d = assemble(args, plan, entries, hidden)
    trained, own = ~d["dev"], ~d["named"]
    d["even"] = decisions.even(d["entry"], d["entry"]).float()
    seen = {d["names"][k] for k in d["kind"][trained].unique().tolist()}
    chosen_on = {d["names"][k] for k in d["kind"][d["dev"]].unique().tolist()}
    result["data"] = {
        "training categories": len(d["category"][trained].unique()), "development categories": len(d["category"][d["dev"]].unique()), "own rows in training": int((trained & own).sum()), "different own answers of a category in training": len(d["entry"][trained & own].unique()), "different own answers in training": len(d["kind"][trained & own].unique()),
        "named rows in training": int((trained & ~own).sum()), "kinds in training, own and named": len(seen), "kinds only in development": len(chosen_on - seen), "bank for training": int((~d["bank dev"]).sum()), "judged categories": len(d["judged"]),
    }  # fmt: skip
    (args.out / "seen.json").write_text(json.dumps({"training": sorted(" ".join(k) for k in seen), "development": sorted(" ".join(k) for k in chosen_on)}, ensure_ascii=False) + "\n", "utf-8")
    log("rows assembled")
    inputs = Inputs(d, trained.to(device), device)
    d["own"], d["names of kinds"] = Rows(d["category"][trained & own], d["entry"][trained & own], (trained & own).nonzero()[:, 0], device), d["names"]
    d["names"] = Rows(d["category"][trained & ~own], d["entry"][trained & ~own], (trained & ~own).nonzero()[:, 0], device)
    d["dev rows"] = (d["dev"] & own).nonzero()[:, 0].to(device)
    for k in ("codes", "category", "kind", "entry", "bank", "bank category", "bank kind", "bank dev", "even"):
        d[k] = d[k].to(device)
    asked = inputs.asked(d)
    log("inputs on the device")

    stop, last = clock.started + args.seconds - args.reserve, 0.0
    grid: dict = {}
    for rate in plan["learning_rates"]:
        for dropout in plan["dropouts"]:
            for arm in ARMS:
                found = fit(arm, rate, dropout, plan["seed"], inputs, d, plan, clear, stop)
                if found is None:
                    result["stopped"] = "the time limit, in the choice of the settings"
                    break
                grid[arm, rate, dropout] = found
                result["trainings"].append(found[2])
                last = max(last, found[2]["seconds"])
                log(f"{arm}, rate {rate}, dropout {dropout}")
            if result["stopped"]:
                break
        if result["stopped"]:
            break
    # Only settings that every arm has finished
    full = [(r, p) for r in plan["learning_rates"] for p in plan["dropouts"] if all((a, r, p) in grid for a in ARMS)]
    if not full:
        log("end")
        return 1
    runs: dict = {}
    for arm in ARMS:
        r, p = max(full, key=lambda k: grid[arm, *k][2]["best score"])
        runs[arm] = [grid[arm, r, p]]
    for k in range(1, plan["runs"]):
        if result["stopped"] or time.time() + 3.5 * last > stop:
            result["stopped"] = result["stopped"] or f"the time limit, after {k} runs of each arm"
            break
        for arm in ARMS:
            n = runs[arm][0][2]
            found = fit(arm, n["learning rate"], n["dropout"], plan["seed"] + k, inputs, d, plan, clear, stop)
            if found is None:
                result["stopped"] = "the time limit, in a repetition"
                break
            runs[arm].append(found)
            result["trainings"].append(found[2])
            log(f"{arm}, run {k + 1}")
    least = min(len(v) for v in runs.values())
    runs = {a: v[:least] for a, v in runs.items()}
    result["chosen settings"] = {a: {k: v[0][2][k] for k in ("learning rate", "dropout")} for a, v in runs.items()}
    result["chosen run"] = {a: 1 + max(range(least), key=lambda k: v[k][2]["best score"]) for a, v in runs.items()}

    # Outputs for the judgment, and what the memory does
    raw: dict = {EXACT: d["truth codes"]}
    known, saved = d["known"], d["saved"]
    answers = [known.find(a, c) for c in d["judged"] for a, _ in saved[c]["answers"]]
    plain = [choice.plain(a) for c in d["judged"] for a, _ in saved[c]["answers"]]
    d["seen truth"] = torch.tensor([-1 if t < 0 else int(p in seen) for t, p in zip(d["truth"].tolist(), plain)])
    d["changed"] = torch.tensor([p != plain[b] for p, b in zip(plain, d["begin"].tolist())])
    pairs = d["entry"][(trained & own).to(device)]
    one = (trained & own).nonzero()[:, 0].to(device)[torch.tensor(np.unique(pairs.cpu().numpy(), return_index=True)[1], device=device)]
    refs, result["memory"], result["answers of the training"], states = d["stored"]["references"].float().to(device), {}, {}, {}
    number_of = {choice.plain(n): i for i, n in reversed(list(enumerate(d["stored"]["kind names"])))}
    mark = lambda rows: torch.tensor([number_of.get(d["names of kinds"][k], -1) for k in d["kind"][rows].tolist()], device=device)  # noqa: E731
    for arm, found in runs.items():
        for k, (best, final, _) in enumerate(found):
            net = Translator(inputs.view(asked[:1], arm).shape[1], refs.shape[1], plan, 0.0, arm != LINEAR).to(device).eval()
            for which, state in (("", best), (", final", final)):
                net.load_state_dict(state)
                title = f"{arm}, run {k + 1}{which}"
                states[title] = {n: v.half().cpu() for n, v in state.items()}
                with torch.no_grad():
                    raw[title] = net(inputs.view(asked, arm)).cpu()
                if which or k + 1 != result["chosen run"][arm]:
                    continue
                table = {}
                for name, rows in (("training", one), ("development", d["dev rows"])):
                    want = mark(rows)
                    with torch.no_grad():
                        y = net(inputs.view(inputs.rows[rows], arm))
                    at, ratio = nearest(y, refs)
                    exact, _ = nearest(d["codes"][rows], refs)
                    has, w = want >= 0, d["even"][rows]
                    share = lambda v: round(float((v.float() * w)[has].sum() / w[has].sum()), 4)  # noqa: B023, E731
                    table[name] = {"rows with a reference": int(has.sum()), "exact": share(at == want), "exact and clear": share((at == want) & (ratio <= clear)), "exact code finds it": share(exact == want), "cosine to the target": share((unit(y) * d["codes"][rows]).sum(1)), "median length": round(float(y.norm(dim=1).median()), 3)}
                result["answers of the training"][arm] = table
                if arm != LINEAR:
                    result["memory"][arm] = usage(net, inputs.view(inputs.rows[one], arm), one, d, inputs.view(asked, arm), plan)
                if arm == MEMORY:
                    with torch.no_grad():
                        x = inputs.view(asked, arm)
                        raw[STILL] = (net.line(x) + net.memory(inputs.view(inputs.rows[one], arm)).mean(0)).cpu()
    torch.save(states, args.out / "networks.pt")
    torch.save({"mean": [v.cpu() for v in inputs.mean], "std": [v.cpu() for v in inputs.std]}, args.out / "inputs.pt")
    torch.save({"categories": d["judged"], **{k: v.half() for k, v in raw.items()}}, args.out / "codes.pt")
    log("networks and codes saved")

    notes, sims, size = {}, {}, d["size"]
    for title, y in raw.items():
        near = unit(y.to(device)) @ refs.T
        at, ratio = nearest(y.to(device), refs)
        cos, near = F.cosine_similarity(y, d["truth codes"], dim=1), near.half().cpu()
        for n, c in enumerate(d["judged"]):
            part = slice(n * size, (n + 1) * size)
            some = sorted({k for k in answers[part] if k is not None} | known.stored[c])
            notes.setdefault(str(c), {})[title] = {"nearest": at[part].tolist(), "ratio": [round(v, 4) for v in ratio[part].tolist()], "rank": [None if k is None else int((v > v[k]).sum()) for v, k in zip(near[part].float(), answers[part])], "length": [round(v, 3) for v in y[part].norm(dim=1).tolist()], "cosine": [round(v, 4) if t >= 0 else None for v, t in zip(cos[part].tolist(), d["truth"][part].tolist())]}
            sims[f"{c}/{title}"] = near[part][:, some].numpy()
    (args.out / "codes.json").write_text(json.dumps(notes, separators=(",", ":")) + "\n", "utf-8")
    np.savez_compressed(args.out / "near.npz", **sims)
    log("end")
    return 0


# Reading


def label_of(out: Path, entries):
    """Letters of the two tests before, then those of this test."""
    old, names, new, at = decisions.label_of(decisions.FOLDER, entries), json.loads((before.FOLDER / "kinds.json").read_text("utf-8")), {}, {}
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


def chosen(run: Mapping) -> dict[str, str]:
    return {a: f"{a}, run {k}" for a, k in run["chosen run"].items()}


def blind(out: Path, plan, entries) -> list[str]:
    names, codes, run = json.loads((before.FOLDER / "kinds.json").read_text("utf-8")), *(json.loads((out / n).read_text("utf-8")) for n in ("codes.json", "run.json"))
    valid, texts = label_of(out, entries), defaultdict(set)
    for c in map(int, codes):
        if entries[c]["split"] != "train":
            for a in chosen(run).values():
                texts[c] |= {names[k] for k in codes[str(c)][a]["nearest"] if valid(c, names[k], None)[0] == "?"}
    return choice.blind([{"category": c, "answers": sorted(v), "drawn": {}} for c, v in texts.items() if v], entries, plan["seed"])


def strata(notes, near, valid, seen: set, looked: set, names, old_plan) -> dict:
    """Confident changed choices and pairs of choices, split by whether training saw the kinds."""
    rows, counts, hits = defaultdict(list), Counter(), defaultdict(list)
    for r in notes:
        c, p, at = r["category"], [v for _, v in r["answers"]], {k: i for i, k in enumerate(r["candidates"])}
        read = [valid(c, a, k) for (a, _), k in zip(r["answers"], r["kinds"])]
        kind = [k if k in at else None for _, k in read]
        sure = {i: kind[i] for i in range(1, len(p)) if p[i] >= old_plan["committed"] and read[i][0] == "V" and kind[i] is not None}
        # A kind is new only if neither its name nor the words of the answer were in training or development
        state = {i: "trained" if {choice.plain(names[k]), choice.plain(r["answers"][i][0])} & seen else "development" if {choice.plain(names[k]), choice.plain(r["answers"][i][0])} & looked else "new" for i, k in sure.items()}
        other = [i for i in sure if kind[i] != kind[0] and choice.plain(r["answers"][i][0]) != choice.plain(r["answers"][0][0])]
        counts.update(f"changed confident choices, kind {state[i]}" for i in other)
        for a, e in r["codes"].items():
            sim, row = near[f"{c}/{a}"].astype(np.float32), {"category": c}
            for group in ("all", "trained", "new"):
                part = [i for i in other if group in ("all", state[i])]
                some = {i: k for i, k in sure.items() if group in ("all", state[i])}
                if part:
                    right = [e["nearest"][i] == sure[i] for i in part]
                    row[f"exact, {group}"] = float(np.mean(right))
                    row[f"exact and clear, {group}"] = float(np.mean([x and e["ratio"][i] <= old_plan["clear"] for x, i in zip(right, part)]))
                    row[f"clear, {group}"] = float(np.mean([e["ratio"][i] <= old_plan["clear"] for i in part]))
                    row[f"nearest kind is a trained one, {group}"] = float(np.mean([choice.plain(names[e["nearest"][i]]) in seen for i in part]))
                    if "cosine" in e and all(e["cosine"][i] is not None for i in part):
                        row[f"cosine to the target, {group}"], row[f"length, {group}"] = float(np.mean([e["cosine"][i] for i in part])), float(np.mean([e["length"][i] for i in part]))
                    if group == "all":
                        hits[a] += [e["ratio"][i] for i in part]
                if found := before.pairs(sim, at, some):
                    row[f"both followed, {group}"] = float(np.mean(found))
                if found := decisions.order_kept(sim, at, some):
                    row[f"direction, {group}"] = float(np.mean(found))
                if group == "all" and (found := decisions.order_kept(sim, at, some, lambda i, j: r["first"][i] == r["first"][j])):  # noqa: B023
                    row["direction, same first token"] = float(np.mean(found))
            rows[a].append(row)
    table = {a: {n: [*sites.interval([x[n] for x in v if n in x]), sum(n in x for x in v)] for n in dict.fromkeys(n for x in v for n in x if n != "category")} for a, v in rows.items()}
    gap = lambda a, b: {n: [*sites.interval([x[n] - y[n] for x, y in zip(rows[a], rows[b]) if n in x and n in y]), sum(n in x and n in y for x, y in zip(rows[a], rows[b]))] for n in table[a] if n in table[b] and any(n in x and n in y for x, y in zip(rows[a], rows[b]))}  # noqa: E731
    return {"counts": dict(counts), "values, last number: categories": table, "ratio of changed choices, at 10, 25, 50, 75, 90%": {a: [round(float(v), 3) for v in np.percentile(x, (10, 25, 50, 75, 90))] for a, x in hits.items()}, "gap": gap}


def verdict(value: Mapping, gap, main: Mapping[str, str], first: Mapping, plan) -> dict:
    rule, both = plan["rule"], ("both followed, all", "exact, all")
    better = lambda a, b, names: any(gap(a, b).get(n, [0, 0])[1] > 0 for n in names)  # noqa: E731
    m, v = main[MEMORY], value[main[MEMORY]]
    gate = v[both[0]][0] >= rule["gate_pairs"] and v[both[1]][0] >= rule["gate_exact"] and v["exact and clear, all"][0] >= rule["gate_exact_and_clear"]
    return {
        "memory, the rule of the tests before": first["seeded"], "memory, ready for images": "yes" if gate else "no",
        "memory against the linear map": "better" if better(m, main[LINEAR], both) else "not shown better", "the same, new kinds only": "better" if better(m, main[LINEAR], ("both followed, new", "exact, new")) else "not shown better",
        "linear map against the closed form": "better" if better(main[LINEAR], OLD[0], both) else "not shown better", "memory against the closed form": "better" if better(m, OLD[0], both) else "not shown better",
        "memory against memory with the first token": "reaches it" if all(gap(m, main[TOKEN])[n][1] > -rule["margin"] for n in both) else "does not reach it",
        "exact and clear": {a: value[t]["exact and clear, all"] for a, t in main.items()},
    }  # fmt: skip


def judge(out: Path, plan, entries, old_plan) -> dict:
    load = lambda folder, n: json.loads((folder / n).read_text("utf-8"))  # noqa: E731
    names, old, codes, run, seen = load(before.FOLDER, "kinds.json"), load(before.FOLDER, "seeded.json"), load(out, "codes.json"), load(out, "run.json"), load(out, "seen.json")
    last, near, valid = load(decisions.FOLDER, "codes.json"), dict(np.load(before.FOLDER / "near.npz")) | dict(np.load(decisions.FOLDER / "near.npz")) | dict(np.load(out / "near.npz")), label_of(out, entries)
    notes = [{**r, "codes": {a: last[str(r["category"])][a] for a in OLD} | codes[str(r["category"])]} for r in old if str(r["category"]) in codes]
    trained, looked = ({tuple(x.split(" ")) for x in seen[k]} for k in ("training", "development"))
    main, found = chosen(run), {"chosen runs": chosen(run)}
    for p in dict.fromkeys(r["part"] for r in notes):
        own = [r for r in notes if r["part"] == p]
        parts, full = strata(own, near, valid, trained, looked, names, old_plan), before.judge_seeded(own, near, names, old_plan, main[MEMORY], valid)
        gap = parts.pop("gap")
        found[p] = {"main": full, "strata": parts, "differences": {f"{a} minus {b}": gap(a, b) for a, b in ((main[MEMORY], main[LINEAR]), (main[MEMORY], main[TOKEN]), (main[MEMORY], OLD[0]), (main[LINEAR], OLD[0]), (main[TOKEN], OLD[1]), (main[MEMORY], STILL))}}
        if p == before.UNSEEN:
            found["verdict"] = verdict(parts["values, last number: categories"], gap, main, before.verdict(full["values, last number: categories"], full["differences of the main fit"], main[MEMORY], 0.0, old_plan), plan)
    return found


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("train", "blind", "judge"))
    parser.add_argument("--before", type=Path, help="run folder of the translation test")
    parser.add_argument("--run", type=Path, help="run folder with the encoder's own choices")
    parser.add_argument("--out", type=Path, default=FOLDER)
    parser.add_argument("--seconds", type=float, default=275, help="limit from the start of the process, loading included")
    parser.add_argument("--reserve", type=float, default=30, help="seconds kept for the outputs and for saving")
    parser.add_argument("--started", type=float, help="time at which the process was started, in seconds since 1970")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args(argv)
    args.old_plan = json.loads(before.PLAN.read_text("utf-8"))
    args.out.mkdir(parents=True, exist_ok=True)
    plan, entries = json.loads(PLAN.read_text("utf-8")), relations.load(relations.ENTRIES)
    random.seed(plan["seed"])
    if args.command == "train":
        return train(args, plan, entries, residual.reserved(entries))
    if args.command == "blind":
        (args.out / "blind.txt").write_text("\n".join(blind(args.out, plan, entries)) + "\n", "utf-8")
        return 0
    found = judge(args.out, plan, entries, args.old_plan)
    (args.out / "score.json").write_text(json.dumps(found, indent=1, ensure_ascii=False) + "\n", "utf-8")
    print(json.dumps(found["verdict"], indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
