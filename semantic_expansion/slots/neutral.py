"""One code for every stored kind, read after a neutral prompt, as a common reference for the judgment of selectors. No training.

``encode``: reads the kinds and saves their codes. The only step with the encoder, on the GPU.
``evaluate``: exact codes and the saved selectors against these references. Works from saved files, on any device.
``manifest``: hashes and origin of the saved references. CPU.
``draw`` and ``judge``: a reading of the answers without their source. CPU.
Protocol: ``docs/experiments/krea2-neutral-references.md``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import statistics
from collections import Counter, defaultdict
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

import torch

from semantic_expansion import contract, generate
from semantic_expansion.slots import choice, learned_feedback, loop, relations, residual, teacher, whole_name
from semantic_expansion.slots.residual import FLOW, POINT, RANDOM, RESIDUAL, SIMILAR, degrees
from semantic_expansion.slots.selection import unit

FOLDER = relations.FOLDER.parent / "krea2-neutral-references"
TEMPLATE, SECOND = "something,", "an example,"
EXACT = "exact codes"
GATE, CLEAR = 0.8, 0.75
DRAWS = residual.DRAWS


# Reading


def eligible(d: choice.Data, hidden: set[int]) -> tuple[torch.Tensor, list[str]]:
    """Kinds with a row outside the reserved categories, and the first spelling of each from such a row."""
    first: dict[int, str] = {}
    for c, k, n in zip(d.category.tolist(), d.number.tolist(), d.s.names):
        if c not in hidden:
            first.setdefault(k, n)
    kinds = sorted(first)
    return torch.tensor(kinds, device=d.device), [first[k] for k in kinds]


class Compression:
    """The stored map from pooled states to 512 values, rebuilt from the trained rows and turned to the stored codes.

    Another device can return other signs or turn equal directions. The rotation removes this, and ``error`` checks it.
    """

    def __init__(self, d: choice.Data, sizes: tuple[int, int] = (192, 320)):
        s = d.s
        self.pooled = loop.Codes.pool(d.states.float(), d.counts)
        self.codes = loop.Codes.fit(self.pooled[d.used], d.category[d.used], *sizes)
        found = self.codes(self.pooled)
        u, _, v = torch.linalg.svd((found.T @ d.x).double(), full_matrices=False)
        self.turn = (u @ v).float()
        self.error = float((unit(found @ self.turn) - d.x).abs().max())
        self.mean, self.std = s.mean.to(d.device), s.std.to(d.device)

    def __call__(self, pooled: torch.Tensor) -> torch.Tensor:
        return unit(self.codes(pooled) @ self.turn)

    def pool(self, states: torch.Tensor, counts: torch.Tensor) -> torch.Tensor:
        """``states`` as the encoder gives them, before the standardization of the stored states."""
        real = torch.arange(states.shape[1], device=states.device) < counts.to(states.device)[:, None]
        small = torch.float16 if states.device.type == "cuda" else torch.float32
        return loop.Codes.pool((((states - self.mean) / self.std) * real[..., None]).to(small), counts)


def read(second: loop.SecondPass, way: Compression, prompts: Sequence[str], names: Sequence[str], need: Callable[[], None] = lambda: None, batch: int = 384) -> tuple[torch.Tensor, torch.Tensor]:
    pooled, counts = [], []
    for k in range(0, len(names), batch):
        need()
        states, n, _ = second.names(prompts[k : k + batch], names[k : k + batch])
        pooled.append(way.pool(states, n))
        counts.append(n)
    return torch.cat(pooled), torch.cat(counts)


def encode(args, d: choice.Data, way: Compression, hidden: set[int], second: loop.SecondPass, clock, log: Callable[[str], None], result: dict) -> dict:
    kinds, names = eligible(d, hidden)
    # The present encoder must repeat stored readings, else no comparison with stored codes is fair.
    open_rows = [i for i, c in enumerate(d.category.tolist()) if c not in hidden]
    again = random.Random(0).sample(open_rows, min(256, len(open_rows)))
    prompt = lambda i: f"{learned_feedback.wordings(d.s.entries[int(d.category[i])].prompt)[0]},"  # noqa: E731
    x = way(read(second, way, [prompt(i) for i in again], [d.s.names[i] for i in again])[0])
    cos = (x * d.x[again]).sum(1)
    result["stored readings repeated"] = {"names": len(again), "mean cosine": round(float(cos.mean()), 5), "lowest": round(float(cos.min()), 5), "largest error of the rebuilt compression": round(way.error, 5), "passed": float(cos.mean()) >= 0.99 and way.error < 0.01}
    log("stored readings repeated")
    if not result["stored readings repeated"]["passed"]:
        return {}
    pooled, counts = read(second, way, [args.template] * len(names), names, lambda: clock.need(40))
    log("neutral readings")
    # A second wording for the kinds of the unseen categories. It only locates a failure.
    wanted = sorted({k for c, own in d.listed.items() if c not in hidden and d.s.entries[c].split in ("near", "far") for k in own})
    place = {int(k): i for i, k in enumerate(kinds.tolist())}
    few = [place[k] for k in wanted]
    other = read(second, way, [args.second] * len(few), [names[i] for i in few], lambda: clock.need(30))[0]
    log("second wording")
    return {"kinds": kinds.cpu(), "names": names, "keys": [d.key[k] for k in kinds.tolist()], "codes": way(pooled).cpu(), "pooled": pooled.half().cpu(), "counts": counts.cpu(), "second kinds": torch.tensor(wanted), "second codes": way(other).cpu()}


# Judgment


class References:
    """One neutral code for each kind. No prompt under test had a part in any of them."""

    def __init__(self, d: choice.Data, kinds: torch.Tensor, codes: torch.Tensor):
        self.d, self.kinds, self.codes = d, kinds, codes
        self.at = torch.full((d.kinds,), -1, dtype=torch.long, device=codes.device)
        self.at[kinds] = torch.arange(len(kinds), device=codes.device)
        self.trained = d.known[kinds]

    def answers(self, codes: torch.Tensor, where: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        near = codes @ self.codes.T
        value, at = near.topk(2, 1)
        away = (2 - 2 * value).clamp_min(0).sqrt()
        kind = self.kinds[at[:, 0]]
        out = {"kind": kind, "next": self.kinds[at[:, 1]], "distance": away[:, 0], "ratio": away[:, 0] / away[:, 1].clamp_min(1e-6), "trained": self.trained[at[:, 0]], "angle to the nearest trained kind": degrees(near[:, self.trained].amax(1))}
        return out if where is None else out | {"listed": self.d.is_listed[where, kind]}

    def recover(self, codes: torch.Tensor, own: torch.Tensor, only: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        """Is the nearest reference the kind of the code? ``only`` marks the references that compete."""
        near = codes @ self.codes.T
        if only is not None:
            near = near.masked_fill(~only[None], -2)
        mine = near[torch.arange(len(codes), device=codes.device), self.at[own]]
        return {"right": near.argmax(1) == self.at[own], "rank": (near > mine[:, None]).sum(1), "distance to the own kind": (2 - 2 * mine).clamp_min(0).sqrt()}


def by_category(value: Mapping[str, torch.Tensor], where: torch.Tensor) -> tuple[dict, list[dict]]:
    rows = []
    for c in where.unique().tolist():
        own = where == c
        kinds = value["kind"][own].tolist()
        good = [k for k, x in zip(kinds, value["listed"][own].tolist()) if x]
        clear = value["ratio"][own] <= CLEAR
        rows.append({"category": c, "listed": len(good) / len(kinds), "listed and clear": float((value["listed"][own] & clear).float().mean()), "clear": float(clear.float().mean()), "median ratio": float(value["ratio"][own].median()), "distance": float(value["distance"][own].mean()),
                     "different listed kinds": float(len(set(good))), "different kinds": float(len(set(kinds))), "share of the most frequent kind": Counter(kinds).most_common(1)[0][1] / len(kinds), "trained": float(value["trained"][own].float().mean()), "angle to the nearest trained kind": float(value["angle to the nearest trained kind"][own].mean()), "answers": len(kinds)})  # fmt: skip
    return {k: round(statistics.fmean(r[k] for r in rows), 4) for k in rows[0] if k != "category"}, rows


def arms_of(d: choice.Data, settings: choice.Settings, saved: Mapping, at: torch.Tensor) -> tuple[residual.Pair, dict[str, torch.Tensor]]:
    """The answers of the saved selectors with the same prompts and seeds as in their own evaluation."""
    pair = residual.Pair(d, settings, 1)
    pair.kept = {0: saved["best"], 1: saved["last"]}
    anchor = pair.place_anchor[at]
    out = {FLOW: pair.codes(FLOW, 0, at), RESIDUAL: pair.codes(RESIDUAL, 0, at), f"{FLOW}, last": pair.codes(FLOW, 1, at), f"{RESIDUAL}, last": pair.codes(RESIDUAL, 1, at)}
    for name in (FLOW, RESIDUAL):
        out |= {f"{name}, strength {v}": residual.scaled(out[name], anchor, v) for v in (0.5, 1.5)}
    out[RANDOM] = residual.random_ways(pair, out[RESIDUAL], anchor)
    out[POINT] = anchor[:, None]
    return pair, out


def share(x: torch.Tensor) -> float:
    return round(float(x.float().mean()), 4) if len(x) else 0.0


def recovery(refs: References, codes: torch.Tensor, own: torch.Tensor, counts: torch.Tensor, groups: Mapping[str, torch.Tensor]) -> dict:
    got, answer = refs.recover(codes, own), refs.answers(codes)
    table = lambda m: {"codes": int(m.sum()), "right": share(got["right"][m]), "among the first five": share(got["rank"][m] < 5), "clear": share(answer["ratio"][m] <= CLEAR), "right and clear": share((got["right"] & (answer["ratio"] <= CLEAR))[m]), "median ratio": round(float(answer["ratio"][m].median()), 4), "median distance to the own kind": round(float(got["distance to the own kind"][m].median()), 4), "median distance to the nearest kind": round(float(answer["distance"][m].median()), 4)}  # noqa: E731
    trained = refs.d.known[own]
    parts = dict(groups) | {"trained kinds": trained, "kinds that never trained": ~trained} | {f"{n} tokens" if n < 5 else "5 or more tokens": (counts == n) if n < 5 else counts >= 5 for n in range(1, 6)}
    parts |= {f"unseen categories, {k}": v & (groups["near"] | groups["far"]) for k, v in (("trained kinds", trained), ("kinds that never trained", ~trained))}
    return {k: table(m) for k, m in parts.items() if m.any()}


# What do the prompts add to a code?


def groups_mean(x: torch.Tensor, group: torch.Tensor, count: int) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.zeros(count, x.shape[1], device=x.device).index_add_(0, group, x), torch.bincount(group, minlength=count)


def found_category(x: torch.Tensor, category: torch.Tensor, usable: torch.Tensor) -> torch.Tensor:
    """Is the middle of the *other* rows of the own category the nearest middle?"""
    total, count = groups_mean(x, category, len(usable))
    near = (unit(x) @ unit(total).T).masked_fill(~usable[None], -2)
    rows = torch.arange(len(x), device=x.device)
    near[rows, category] = (unit(x) * unit(total[category] - x)).sum(1)
    return near.argmax(1) == category


def contexts(refs: References, rows: torch.Tensor) -> dict:
    """Stored codes of the same kind after several prompts, against neutral codes. ``rows`` are the open rows."""
    d, n = refs.d, refs.codes
    x, kind, category = d.x[rows], d.number[rows], d.category[rows]
    pairs = torch.stack([kind, category], 1).unique(dim=0)
    several = torch.bincount(pairs[:, 0], minlength=d.kinds) > 1
    shared = several.nonzero()[:, 0]
    out: dict = {"kinds": len(refs.kinds), "kinds stored after several categories": len(shared)}
    total, _ = groups_mean(x, kind, d.kinds)
    right_other, right_neutral, inside_other, inside_neutral, same, to_neutral, rival_same, rival_other, rival_neutral = ([] for _ in range(9))
    for c in category.unique().tolist():
        here = (category == c).nonzero()[:, 0]
        part, _ = groups_mean(x[here], kind[here], d.kinds)
        other = unit(total - part)  # codes of all kinds without the rows after this prompt
        mine = here[several[kind[here]]]
        if not len(mine):
            continue
        rival = torch.zeros(d.kinds, dtype=torch.bool, device=x.device)
        rival[kind[here]] = True
        q, k = x[mine], kind[mine]
        line = torch.arange(len(q), device=x.device)
        a, b = q @ other.T, torch.full((len(q), d.kinds), -2.0, device=x.device)
        b[:, refs.kinds] = q @ n.T
        for near, right, inside, own, away in ((a, right_other, inside_other, same, rival_other), (b, right_neutral, inside_neutral, to_neutral, rival_neutral)):
            fair = near.masked_fill(~several[None], -2)  # the same candidates on both sides
            right.append(fair.argmax(1) == k)
            local = near.masked_fill(~(rival & several)[None], -2)
            if (rival & several).sum() > 1:
                inside.append(local.argmax(1) == k)
            own.append(near[line, k])
            fair[line, k] = -2
            away.append(fair.amax(1))
        beside = q @ x[here].T
        rival_same.append(beside.masked_fill(kind[here][None] == k[:, None], -2).amax(1))
    cat = lambda v: torch.cat(v)  # noqa: E731
    out["the same kinds as candidates, code after one prompt as the question"] = {"codes": len(cat(same)), "right, codes after other prompts": share(cat(right_other)), "right, neutral codes": share(cat(right_neutral)), "right among the kinds of the own category, codes after other prompts": share(cat(inside_other)), "right among the kinds of the own category, neutral codes": share(cat(inside_neutral))}
    mean = lambda v: round(float(degrees(cat(v)).mean()), 2)  # noqa: E731
    out["mean angles, degrees"] = {"same kind, other prompts": mean(same), "same kind, neutral": mean(to_neutral), "nearest other kind after the same prompt": mean(rival_same), "nearest other kind after other prompts": mean(rival_other), "nearest other kind, neutral": mean(rival_neutral)}
    usable = torch.bincount(category, minlength=len(d.s.entries)) >= 5
    keep = usable[category]
    neutral = n[refs.at[kind]]
    offset = x - neutral
    t, m = groups_mean(offset, category, len(usable))
    rest = (t[category] - offset) / (m[category] - 1).clamp_min(1)[:, None]
    left, spread = (offset - rest)[keep].square().sum(), (offset - offset.mean(0))[keep].square().sum()
    out["category in a code"] = {"codes": int(keep.sum()), "categories": int(usable.sum()), "own category found from the stored code": share(found_category(x[keep], category[keep], usable)), "from the neutral code": share(found_category(neutral[keep], category[keep], usable)), "from the difference of both": share(found_category(offset[keep], category[keep], usable)), "share of the difference that the other kinds of the category forecast": round(1 - float(left / spread), 4), "share of the difference that is the same for all codes": round(float(offset.mean(0).square().sum() / offset.square().sum(1).mean()), 4)}
    near = n @ n.T
    near.fill_diagonal_(-2)
    best, at = near.max(1)
    out["neutral codes among themselves"] = {"angle to the nearest other kind, quantiles 0.01 0.05 0.25 0.5 0.75": [round(float(degrees(best.double().quantile(1 - q))), 2) for q in (0.01, 0.05, 0.25, 0.5, 0.75)], "share with another kind closer than": {str(v): share(degrees(best) < v) for v in (5, 10, 20, 30)}}
    order = best.argsort(descending=True).tolist()
    seen, pairs_ = set(), []
    for i in order:
        j = int(at[i])
        if (j, i) not in seen and len(pairs_) < 60:
            seen.add((i, j))
            pairs_.append([d.key[int(refs.kinds[i])], d.key[int(refs.kinds[j])], round(float(degrees(best[i])), 2)])
    out["closest pairs of neutral codes"] = pairs_
    # Training sees one code of a kind for each prompt. Several codes of one kind occur only over several categories.
    used = rows[d.used[rows]]
    seen_pairs = torch.stack([d.number[used], d.category[used]], 1).unique(dim=0)
    times = torch.bincount(seen_pairs[:, 0], minlength=d.kinds)
    inside: dict[str, list] = {"stored": [], "neutral": []}
    for c in d.category[used].unique().tolist():
        own = used[d.category[used] == c]
        if len(own) > 1:
            for name, v in (("stored", d.x[own]), ("neutral", n[refs.at[d.number[own]]])):
                s = v @ v.T
                inside[name].append(float(degrees(s[~torch.eye(len(own), dtype=torch.bool, device=s.device)]).mean()))
    out["training targets"] = {"kinds": int((times > 0).sum()), "kinds with several codes": int((times > 1).sum()), "share of (category, kind) pairs whose kind has several codes": share(times[seen_pairs[:, 0]] > 1), "mean angle between two targets of one category": {k: round(statistics.fmean(v), 2) for k, v in inside.items()}}
    return out


def located(refs: References, way: Compression, pooled: torch.Tensor, second: tuple[torch.Tensor, torch.Tensor], ask: torch.Tensor, rows: torch.Tensor) -> dict:
    """Where would a missed kind be lost? The same questions with other forms of the codes. Exploratory. ``ask``: rows of the questions."""
    d, n = refs.d, refs.codes
    own, x = d.number[ask], d.x[ask]
    right = lambda q, r: share((unit(q) @ unit(r).T).argmax(1) == refs.at[own])  # noqa: E731
    base, full = d.used, pooled.float()
    size = full.shape[1] // 2
    p, middle, usual = way.pooled[ask], way.pooled[base].mean(0), full[refs.trained].mean(0)
    out = {"code": right(x, n), "code, without the mean of each side": right(x - d.x[base].mean(0), n - n[refs.trained].mean(0))}
    offset = d.x[rows] - n[refs.at[d.number[rows]]]
    t, m = groups_mean(offset, d.category[rows], len(d.s.entries))
    # The other kinds of the category tell how its prompt moves a code. This uses their names: a control, no method.
    mine = d.x[ask] - n[refs.at[own]]
    rest = (t[d.category[ask]] - mine) / (m[d.category[ask]] - 1).clamp_min(1)[:, None]
    out["code, without the mean shift of the other kinds of the category (control)"] = right(x - rest, n)
    out |= {"complete pooled state, one common mean": right(p - middle, full - middle), "complete pooled state, without the mean of each side": right(p - middle, full - usual), "mean over the tokens only": right((p - middle)[:, :size], (full - usual)[:, :size]), "last token only": right((p - middle)[:, size:], (full - usual)[:, size:])}
    kinds, codes = second
    only = torch.zeros(len(refs.kinds), dtype=torch.bool, device=n.device)
    only[refs.at[kinds]] = True
    fit = torch.isin(own, kinds)
    at = torch.full((d.kinds,), -1, dtype=torch.long, device=n.device)
    at[kinds] = torch.arange(len(kinds), device=n.device)
    out["wording, the same candidates"] = {"candidates": len(kinds), "first wording": share(refs.recover(x[fit], own[fit], only)["right"]), "second wording": share((x[fit] @ codes.T).argmax(1) == at[own[fit]]), "second wording as the question to the first": share(refs.recover(codes, kinds)["right"]), "mean angle between both wordings": round(float(degrees((codes * n[refs.at[kinds]]).sum(1)).mean()), 2)}
    return out


def senses(refs: References, ask: torch.Tensor, hidden: set[int]) -> list[int]:
    """Rank of the own category for the neutral code of a kind, among the middles of the neutral codes of all open categories."""
    d, n = refs.d, refs.codes
    middles, cats = [], [c for c in range(len(d.s.entries)) if c not in hidden and len(d.listed[c]) > 1]
    for c in cats:
        middles.append(n[refs.at[torch.tensor(d.listed[c], device=n.device)]].sum(0))
    middles = torch.stack(middles)
    out = []
    for i in ask.tolist():
        q, c = n[refs.at[d.number[i]]], cats.index(int(d.category[i]))
        # A kind takes no part in the middle of any category that lists it.
        holds = d.is_listed[torch.tensor(cats, device=n.device), d.number[i]]
        near = unit(middles - holds[:, None] * q) @ q
        out.append(int((near > near[c]).sum()))
    return out


@torch.no_grad()
def evaluate(args, d: choice.Data, way: Compression, hidden: set[int], saved: Mapping, settings: choice.Settings, result: dict, log: Callable[[str], None]) -> None:
    device = d.device
    refs = References(d, saved["kinds"].to(device), saved["codes"].to(device).float())
    rows = (~torch.isin(d.category, torch.tensor(sorted(hidden), device=device))).nonzero()[:, 0]
    if bool((refs.at[d.number[rows]] < 0).any()):
        raise ValueError("a kind has no neutral code")
    key = {(int(c), k): i for i, (c, k) in enumerate(zip(d.category.tolist(), d.s.keys))}
    control = relations.load(args.control)
    ask = torch.tensor([key[r["category"], teacher.key(r["intended"])] for r in control], device=device)
    kept, own = [], d.number[ask]
    counts = saved["counts"].to(device)
    split_of = [e.split for e in d.s.entries]
    of = lambda r: {s: torch.tensor([split_of[c] == s for c in d.category[r].tolist()], device=device) for s in choice.SPLITS}  # noqa: E731
    named = d.is_listed[d.category[rows], d.number[rows]]
    all_rows = rows[named]
    result["recovery"] = {EXACT: {"all": recovery(refs, d.x[ask], own, counts[refs.at[own]], of(ask) | {"all": torch.ones(len(ask), dtype=torch.bool, device=device)}), "categories": len({r["category"] for r in control})}, "every stored code of a listed kind": recovery(refs, d.x[all_rows], d.number[all_rows], counts[refs.at[d.number[all_rows]]], of(all_rows))}
    result["gate"] = {"right": (v := result["recovery"][EXACT]["all"]["all"]["right"]), "needed": GATE, "passed": v >= GATE}
    log("exact codes judged")
    got, answer = refs.recover(d.x[ask], own), refs.answers(d.x[ask], d.category[ask])
    for i, (r, sense) in enumerate(zip(control, senses(refs, ask, hidden))):
        kept.append({"category": r["category"], "split": r["split"], "source": EXACT, "intended": d.key[int(own[i])], "kind": d.key[int(answer["kind"][i])], "trained": bool(answer["trained"][i]), "intended trained": bool(d.known[own[i]]), "ratio": round(float(answer["ratio"][i]), 4), "distance": round(float(answer["distance"][i]), 4), "distance to the own kind": round(float(got["distance to the own kind"][i]), 4), "rank": int(got["rank"][i]), "tokens": int(counts[refs.at[own[i]]]), "rank of the own category": sense, "before": r["kind"]})  # fmt: skip
    result["where a kind is lost"] = located(refs, way, saved["pooled"].to(device), (saved["second kinds"].to(device), saved["second codes"].to(device).float()), ask, rows)
    result["codes and prompts"] = contexts(refs, rows)
    log("codes and prompts compared")
    flows = torch.load(args.flows, weights_only=True, map_location=device)
    groups = {split: [c for c in d.of(split, settings.judged) if c not in hidden] for split in choice.SPLITS}
    result["categories"] = {k: len(v) for k, v in groups.items()}
    old, each, repeat = residual.Inventory(d, hidden), [], []
    earlier: dict = defaultdict(list)
    for r in relations.load(args.earlier):
        earlier[r["source"], r["category"]].append(r["kind"])
    back = residual.READ
    result["arms"] = defaultdict(dict)
    for split, chosen in groups.items():
        at = torch.tensor(chosen, device=device)
        pair, arms = arms_of(d, settings, flows, at)
        listed = rows[torch.isin(d.category[rows], at) & named]
        flat = {name: (codes.flatten(0, 1), at.repeat_interleave(codes.shape[1])) for name, codes in arms.items()} | {EXACT: (d.x[listed], d.category[listed])}
        for name, (codes, where) in flat.items():
            value = refs.answers(codes, where)
            mean, lines = by_category(value, where)
            before = old.answers(codes, where)
            result["arms"][name][split] = mean | {"same kind as in the earlier judgment": share(value["kind"] == before["kind"]), "earlier judgment": {"listed": share(before["listed"]), "trained": share(before["trained"]), "clear": share(before["ratio"] <= CLEAR)}}
            each += [{"arm": name, "split": split} | {k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()} for r in lines]
            if split in ("near", "far") and name != EXACT:
                size = len(codes) // len(chosen)
                for i, c in enumerate(chosen):
                    few = range(i * size, i * size + min(DRAWS, size))
                    kept += [{"category": c, "split": split, "source": name, "kind": d.key[int(value["kind"][j])], "trained": bool(value["trained"][j]), "ratio": round(float(value["ratio"][j]), 4), "distance": round(float(value["distance"][j]), 4), "before": d.key[int(before["kind"][j])]} for j in few]
                    if name in back:
                        repeat += [d.key[int(before["kind"][j])] == k for j, k in zip(few, earlier[back[name], c])]
        if split in ("near", "far"):
            near = (pair.place_anchor[at] @ refs.codes.T).cpu().double().numpy()
            for i, c in enumerate(chosen):
                w = whole_name.matched(near[i])
                picked = torch.multinomial(torch.from_numpy(w), DRAWS, replacement=True, generator=torch.Generator().manual_seed(c)).tolist()
                kept += [{"category": c, "split": split, "source": SIMILAR, "kind": d.key[int(refs.kinds[k])], "trained": bool(refs.trained[k]), "ratio": None, "distance": None, "before": b} for k, b in zip(picked, earlier[SIMILAR, c] or [None] * DRAWS)]
    result["earlier answers repeated"] = [sum(repeat), len(repeat)]
    contexts_of = torch.bincount(torch.stack([d.number[rows], d.category[rows]], 1).unique(dim=0)[:, 0], minlength=d.kinds)
    for r in kept:
        for field in ("kind", "before"):
            r[f"prompts of {field}"] = int(contexts_of[d.key.index(teacher.key(r[field]))]) if r[field] else None
    result["references"] = {"trained": share(refs.trained), "stored after several categories": share(contexts_of[refs.kinds] > 1)}
    save = lambda name, data: (args.out / name).write_text(json.dumps(data, ensure_ascii=False) + "\n", "utf-8")  # noqa: E731
    save("answers.json", kept)
    save("categories.json", each)
    log("selectors judged")


def digest(file: Path) -> str:
    h = hashlib.sha256()
    with file.open("rb") as f:
        while block := f.read(1 << 24):
            h.update(block)
    return h.hexdigest()


def manifest(args) -> int:
    """What the saved references are and where they come from. Hashes only, no tensors."""
    saved = torch.load(args.out / "references.pt", weights_only=True, map_location="cpu")
    files = {"references.pt": args.out / "references.pt", "stored states": args.base / "states.pt", "stored codes": args.widths / "inputs.pt", "saved selectors": args.flows, "text encoder": args.text_encoder, "image model, for its fusion layers": args.weights}
    files |= {f"tokenizer, {f.name}": f for f in ([args.tokenizer] if args.tokenizer.is_file() else sorted(args.tokenizer.iterdir())) if f.is_file()}
    mapping = "\n".join(f"{k}\t{key}\t{name}" for k, key, name in zip(saved["kinds"].tolist(), saved["keys"], saved["names"]))
    # The name of a file without its folder, because folders of a computer do not belong in the record.
    found = {"about": saved["about"], "kinds": len(saved["names"]), "code size": saved["codes"].shape[1], "kinds of the second wording": len(saved["second kinds"]), "sha256 of the identity mapping": hashlib.sha256(mapping.encode()).hexdigest(), "files": {n: {"name": f.name, "bytes": f.stat().st_size, "sha256": digest(f)} for n, f in files.items()}}
    (args.out / "manifest.json").write_text(json.dumps(found, indent=1, ensure_ascii=False) + "\n", "utf-8")
    return 0


def run(args, settings: choice.Settings) -> int:
    clock = learned_feedback.Clock(args.out / "time.json", args.command, args.minutes, 0)
    device, store = torch.device(args.device), args.out / "references.pt"
    if args.command == "encode" and store.exists():
        raise SystemExit("this folder holds an earlier result")
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
    hidden = args.hidden if args.hidden is not None else residual.reserved(relations.load(relations.ENTRIES))
    result: dict = {"code": generate.code_state(contract.ROOT), "step": args.command, "limit in minutes": args.minutes, "stopped": None, "seconds": {}, "reserved categories, not used": sorted(hidden), "template": args.template, "second wording": args.second}

    def log(text: str) -> None:
        result["seconds"][text] = round(clock.elapsed(), 1)
        if device.type == "cuda":
            result["peak allocated gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
        (args.out / f"{args.command}.json").write_text(json.dumps(result, indent=1, ensure_ascii=False) + "\n", "utf-8")
        (args.out / "progress.txt").write_text(f"{clock.elapsed():.0f} s: {text}\n")
        clock.write()
        print(f"{clock.elapsed():.0f} s: {text}", flush=True)

    try:
        s, bank, relative, x = choice.stored(args)
        d = choice.Data(s, bank, relative, x, device)
        way = Compression(d, args.sizes)
        log("stored codes loaded")
        if args.command == "encode":
            with torch.no_grad():
                saved = encode(args, d, way, hidden, args.reader(args), clock, log, result)
            if not saved:
                result["stopped"] = "the encoder does not repeat the stored readings"
                log("end")
                return 1
            about = {"template": args.template, "second wording": args.second, "form": "<template> <name>, closing tokens of the image template after it", "code": result["code"], "normalization": "states standardized by the stored mean and spread, mean and last token, stored map to 512 values, unit length"}
            torch.save(saved | {"about": about}, store)
            log("neutral codes saved")
        saved = torch.load(store, weights_only=True, map_location="cpu")
        clock.need(20)
        evaluate(args, d, way, hidden, saved, settings, result, log)
    except learned_feedback.OutOfTime:
        result["stopped"] = "the time limit"
    log("end")
    return 0


# Reading of the answers

SOURCES = (FLOW, RESIDUAL, f"{FLOW}, last", f"{RESIDUAL}, last", *(f"{n}, strength {v}" for n in (FLOW, RESIDUAL) for v in (0.5, 1.5)), RANDOM, SIMILAR, POINT, EXACT)


def draw(rows: Sequence[Mapping], places: set[int], entries: Sequence[Mapping], known: Mapping[tuple[int, str], str], hidden: set[int], seed: int = 20251230) -> tuple[list[dict], dict[str, list[str]]]:
    """Three lists. Kinds without a letter mixed with known ones, missed exact kinds with their answer, and names whose senses are asked."""
    if places & hidden:
        raise ValueError("a reserved category would be read")
    g, spelled = random.Random(seed), {teacher.key(n): n for e in entries for n in reversed(e["names"])}
    kept = [dict(r) for r in rows if r["category"] in places]
    new: dict[int, set[str]] = defaultdict(set)
    old: dict[int, list[str]] = defaultdict(list)
    for c, k in sorted(known):
        if c in places and k in spelled:
            old[c].append(k)
    for r in kept:
        if (r["category"], r["kind"]) not in known:
            new[r["category"]].add(r["kind"])
    lists: dict[str, list[str]] = {"kinds": [], "missed": [], "senses": []}
    for c in g.sample(sorted(new), len(new)):
        shown = sorted(new[c] | set(g.sample(old[c], min(4, len(old[c])))))
        g.shuffle(shown)
        lists["kinds"].append(f"{c} {entries[c]['prompt']}: " + " | ".join(spelled[k] for k in shown))
    exact = [r for r in kept if r["source"] == EXACT]
    missed = sorted({(r["category"], r["intended"], r["kind"]) for r in exact if r["kind"] != r["intended"]})
    g.shuffle(missed)
    lists["missed"] = [f"{i + 1}. {entries[c]['prompt']}: {spelled[a]} > {spelled[b]}" for i, (c, a, b) in enumerate(missed)]
    names = sorted({(r["category"], r["intended"]) for r in exact})
    g.shuffle(names)
    lists["senses"] = [f"{i + 1}. {spelled[k]} ({entries[c]['prompt']})" for i, (c, k) in enumerate(names)]
    return kept, lists | {"key of missed": [json.dumps(x, ensure_ascii=False) for x in missed], "key of senses": [json.dumps(x, ensure_ascii=False) for x in names]}


def lettered(folder: Path, name: str, allowed: str) -> dict[tuple, str]:
    keys = [tuple(json.loads(x)) for x in (folder / f"key-{name}.txt").read_text("utf-8").splitlines()]
    letters = [x.split()[-1] for x in (folder / f"letters-{name}.txt").read_text("utf-8").splitlines()]
    if not set(letters) <= set(allowed):
        raise ValueError(f"unknown letters in {name}")
    return dict(zip(keys, letters, strict=True))


def judge(rows: Sequence[Mapping], label: Mapping[tuple[int, str], str], missed: Mapping[tuple, str], senses_: Mapping[tuple, str]) -> dict:
    """``before``: the earlier judgment of the same codes. The letters of both judgments come from one table."""
    each: dict = defaultdict(lambda: defaultdict(list))
    split_of = {r["category"]: r["split"] for r in rows}
    for r in rows:
        each[r["source"]][r["category"]].append(r)
    letter = lambda r, field: label.get((r["category"], teacher.key(r[field]))) if r[field] else None  # noqa: E731
    part = lambda wanted, field="kind": lambda v: statistics.fmean((letter(r, field) or "?") in wanted for r in v)  # noqa: E731
    kinds = lambda field: lambda v: float(len({teacher.key(r[field]) for r in v if letter(r, field) == "V"}))  # noqa: E731
    measures: dict[str, Callable] = {"valid": part("V"), "sibling": part("S"), "contradiction": part("X"), "associated": part(relations.ASSOCIATED), "unrelated": part("U"), "different valid kinds": kinds("kind"), "different kinds": lambda v: float(len({r["kind"] for r in v})), "share of the most frequent kind": lambda v: Counter(r["kind"] for r in v).most_common(1)[0][1] / len(v),
                "trained": lambda v: statistics.fmean(r["trained"] for r in v), "valid and never trained": lambda v: statistics.fmean(letter(r, "kind") == "V" and not r["trained"] for r in v), "valid and clear": lambda v: statistics.fmean(letter(r, "kind") == "V" and (r["ratio"] is None or r["ratio"] <= CLEAR) for r in v), "clear": lambda v: statistics.fmean(r["ratio"] is None or r["ratio"] <= CLEAR for r in v),
                "kind stored after several categories": lambda v: statistics.fmean(r["prompts of kind"] > 1 for r in v), "before: valid": part("V", "before"), "before: unrelated": part("U", "before"), "before: different valid kinds": kinds("before"), "before: kind stored after several categories": lambda v: statistics.fmean((r["prompts of before"] or 0) > 1 for r in v), "same kind as before": lambda v: statistics.fmean(r["kind"] == teacher.key(r["before"] or "") for r in v)}  # fmt: skip
    out: dict = {"sources": {}, "differences": {}, "ranking": {}}
    for name in ("all", "near", "far"):
        cats = [c for c in sorted(split_of) if name in ("all", split_of[c])]
        out["sources"][name] = {s: {n: relations.interval([f(each[s][c]) for c in cats]) for n, f in measures.items()} for s in SOURCES if s in each}
        gap = lambda a, b, n: relations.interval([measures[n](each[a][c]) - measures[n](each[b][c]) for c in cats])  # noqa: B023, E731
        half = f"{RESIDUAL}, strength 0.5"
        pairs = ((RESIDUAL, FLOW), (RESIDUAL, RANDOM), (RESIDUAL, SIMILAR), (FLOW, SIMILAR), (RESIDUAL, POINT), (half, SIMILAR), (half, RESIDUAL), (EXACT, RESIDUAL), (EXACT, FLOW), (EXACT, SIMILAR), (EXACT, POINT))
        out["differences"][name] = {f"{a} - {b}": {n: gap(a, b, n) for n in ("valid", "before: valid", "different valid kinds", "before: different valid kinds", "unrelated", "clear")} for a, b in pairs if a in each and b in each}
        order = lambda n: sorted((s for s in SOURCES if s in each), key=lambda s: -out["sources"][name][s][n][0])  # noqa: B023, E731
        out["ranking"][name] = {n: order(n) for n in ("before: valid", "valid", "before: different valid kinds", "different valid kinds")}
    out["change of the valid share, after minus before"] = {s: relations.interval([measures["valid"](by[c]) - measures["before: valid"](by[c]) for c in sorted(by)]) for s, by in each.items()}
    exact = [r for by in [each[EXACT]] for v in by.values() for r in v]
    fate = lambda r: "same kind" if r["kind"] == r["intended"] else "synonym or alias" if missed[r["category"], r["intended"], r["kind"]] == "Y" else {"V": "other valid kind", "S": "sibling", "X": "contradiction", "U": "unrelated"}.get(letter(r, "kind"), "associated")  # noqa: E731
    table = lambda v: {"codes": len(v)} | {k: round(n / len(v), 4) for k, n in Counter(map(fate, v)).most_common()} | {"clear": round(statistics.fmean(r["ratio"] <= CLEAR for r in v), 4)} if v else {}  # noqa: E731
    several = lambda r: senses_[r["category"], r["intended"]] == "P"  # noqa: E731
    out["exact codes"] = {"all": table(exact), "near": table([r for r in exact if r["split"] == "near"]), "far": table([r for r in exact if r["split"] == "far"]), "trained kinds": table([r for r in exact if r["intended trained"]]), "kinds that never trained": table([r for r in exact if not r["intended trained"]]), "names with several senses": table([r for r in exact if several(r)]), "names with one sense": table([r for r in exact if not several(r)])}
    out["exact codes"] |= {f"{n} tokens" if n < 5 else "5 or more tokens": table([r for r in exact if min(r["tokens"], 5) == n]) for n in range(1, 6)}
    first = lambda v: round(statistics.fmean(r["rank of the own category"] == 0 for r in v), 4) if v else None  # noqa: E731
    out["own category is the nearest one for the neutral code"] = {"names with several senses": first([r for r in exact if several(r)]), "names with one sense": first([r for r in exact if not several(r)])}
    out["same kind, interval over categories"] = relations.interval([statistics.fmean(r["kind"] == r["intended"] for r in v) for v in each[EXACT].values()])
    out["verdict"] = conclude(statistics.fmean(r["kind"] == r["intended"] for r in exact), {s: (out["sources"]["all"][s]["clear"][0], out["differences"]["all"][f"{s} - {SIMILAR}"]["valid"][1] > 0) for s in (FLOW, RESIDUAL)}, out["sources"]["all"][EXACT]["clear"][0])
    return out


def conclude(right: float, flows: Mapping[str, tuple[float, bool]], clear: float) -> str:
    if right < GATE:
        return "the neutral references miss the limit"
    if all(v[0] < 0.5 * clear for v in flows.values()):
        return "the references pass, and the flows lie between kinds"
    if any(v[0] >= 0.5 * clear and v[1] for v in flows.values()):
        return "the references pass, and a flow chooses better than draws around the point"
    return "the references pass, and a flow settles on kinds, but not better than draws around the point"


def letters_so_far() -> dict[tuple[int, str], str]:
    earlier = relations.FOLDER.parent
    parts = ((relations.FOLDER, "blind.txt", "letters.txt"), (earlier / "krea2-teacher-selector", "blind-choices.txt", "letters-choices.txt"), (whole_name.FOLDER, "blind.txt", "letters.txt"), (residual.FOLDER, "blind-exact.txt", "letters-exact.txt"), (residual.FOLDER, "blind.txt", "letters.txt"))
    return {k: v for p in parts for k, v in residual.read(*p).items()}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("encode", "evaluate", "manifest", "draw", "judge"))
    for name in ("base", "widths", "flows", "weights", "text-encoder", "tokenizer"):
        parser.add_argument(f"--{name}", type=Path)
    parser.add_argument("--control", type=Path, default=residual.FOLDER / "exact.json", help="the exact codes of the earlier control")
    parser.add_argument("--earlier", type=Path, default=residual.FOLDER / "answers.json")
    parser.add_argument("--out", type=Path, default=FOLDER)
    parser.add_argument("--minutes", type=float, default=4.6, help="limit of the step, loading included")
    parser.add_argument("--template", default=TEMPLATE)
    parser.add_argument("--second", default=SECOND)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args(argv)
    args.hidden, args.sizes = None, (192, 320)
    args.reader = lambda a: loop.SecondPass(learned_feedback.load_encoder(a))
    args.out.mkdir(parents=True, exist_ok=True)
    if args.command in ("encode", "evaluate"):
        return run(args, choice.load_plan())
    if args.command == "manifest":
        return manifest(args)
    entries, known = relations.load(relations.ENTRIES), letters_so_far()
    if args.command == "draw":
        places = {p["category"] for p in relations.load(whole_name.FOLDER / "pools.json")["pools"]}
        rows, lists = draw(relations.load(args.out / "answers.json"), places, entries, known, residual.reserved(entries))
        (args.out / "key.json").write_text(json.dumps(rows, ensure_ascii=False) + "\n", "utf-8")
        for name, lines in lists.items():
            (args.out / f"{name.replace('key of ', 'key-') if 'key' in name else 'blind-' + name}.txt").write_text("\n".join(lines) + "\n", "utf-8")
        return 0
    fresh = residual.read(args.out, "blind-kinds.txt", "letters-kinds.txt")
    found = judge(relations.load(args.out / "key.json"), fresh | known, lettered(args.out, "missed", "YBN"), lettered(args.out, "senses", "PO"))
    twice = [p for p in fresh if p in known]
    found["pairs that were read before, same verdict on valid"] = [sum((fresh[p] == "V") == (known[p] == "V") for p in twice), len(twice)]
    (args.out / "score.json").write_text(json.dumps(found, indent=1, ensure_ascii=False) + "\n", "utf-8")
    print(json.dumps(found, indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
