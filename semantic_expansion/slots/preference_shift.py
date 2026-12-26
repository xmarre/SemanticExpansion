"""Can the change of preference behind a wider request be moved to other categories without the excluded name?

``measure``: the only step with the encoder, on the GPU. ``analyze``: geometry of the saved states, CPU. ``ask``: answers to label, without their source. ``judge``: values from the labels, CPU.
Protocol: ``docs/experiments/krea2-preference-shift.md``.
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
from safetensors.torch import load_file, save_file

from semantic_expansion import contract, generate
from semantic_expansion.slots import encoder_choice as choice
from semantic_expansion.slots import encoder_sites as sites
from semantic_expansion.slots import (
    enumeration,
    knowledge,
    learned_feedback,
    relations,
    residual,
)
from semantic_expansion.slots import every_token as single
from semantic_expansion.slots import first_choice as last

PLAN = contract.ROOT / "experiments" / "preference-shift.json"
FOLDER = contract.ROOT / "results" / "krea2-preference-shift"
PARTS = enumeration.PARTS
DONOR, RELATED = "donor", "related donor"
CELLS = PLAIN, WIDE, NOT, BOTH, OTHER = ("ordinary", "diverse", "default excluded", "diverse, default excluded", "diverse, unrelated default excluded")
OWN, SHARED, RANDOM = "own change", "shared change", "random change"
STATES = "states.safetensors"


def components(h: torch.Tensor) -> dict[str, torch.Tensor]:
    """``h``: ``(categories, cells, ...)``."""
    a, b, c, d = (h[:, i] for i in range(4))
    return {"D": b - a, "E": c - a, "C": d - a, "I": d - b - c + a}


def request(plan: Mapping, prompt: str, cell: str, wide: str, default: str = "", other: str = "") -> str:
    added = " " + wide if cell in (WIDE, BOTH, OTHER) else ""
    if cell in (NOT, BOTH, OTHER):
        added += " " + plan["exclusion"].format(other if cell == OTHER else default)
    return knowledge.KREA + plan["request"].format(prompt, added) + knowledge.TURN


class Shifter(enumeration.Writer):
    """Answers under a change of one state: that of the last request token after one block. Later tokens are never changed."""

    def lines(self, tokens, logs, tops, done, stop, breaks) -> dict:
        own = [t for t in tokens if t >= 0]
        r = super().lines(tokens, logs, tops, done, stop, breaks)
        raw = self.tokenizer.decode([t for t in own if t not in stop]).strip()
        name = r["items"][0] if r["items"] else {"text": last.UNFINISHED, "tokens": 0, "log chance": 0.0}
        return {"text": name["text"], "tokens": name["tokens"], "log chance": name["log chance"], "first token": own[0], "list mark or line break": raw != name["text"] and name["text"] != last.UNFINISHED or (bool(own) and own[-1] in breaks)}

    def changed(self, change: tuple[int, torch.Tensor] | None) -> list:
        if change is None:
            return []
        call = lambda p, x: torch.cat([x[:, :-1], (x[:, -1:].float() + change[1][:, None]).to(x.dtype)], 1) if x.shape[1] > 1 else None
        return self._points([change[0]], call)

    def under(self, change, run):
        hooks = self.changed(change)
        try:
            return run()
        finally:
            for h in hooks:
                h.remove()

    def answers(self, texts, keys, gumbel, plan, change=None) -> list[list[dict]]:
        size, out = max(1, plan["rows_in_a_batch"] // plan["seeds"]), []
        for i in range(0, len(texts), size):
            part = slice(i, i + size)
            own = None if change is None else (change[0], change[1][part])
            out += self.under(own, lambda part=part: self.write(texts[part], keys[part], range(plan["seeds"]), plan["heat"], 1, plan["answer_tokens"] + 1, gumbel, plan))["rows"]
        return out

    def strongest(self, texts, plan) -> list[str]:
        size = plan["rows_in_a_batch"] // 4
        rows = [r for i in range(0, len(texts), size) for r in self.write(texts[i : i + size], texts[i : i + size], [0], 0, 1, plan["answer_tokens"] + 1, None, plan)["rows"]]
        return [r[0]["text"] for r in rows]

    @torch.no_grad()
    def look(self, texts, plan, change=None, keep: bool = False) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Log probabilities of the first token, and on request the last request token after every block, ``(texts, blocks + 1, width)``. Batches as in ``answers``."""
        size, logs, states = max(1, plan["rows_in_a_batch"] // plan["seeds"]), [], []
        for i in range(0, len(texts), size):
            ids = [self.ids(t) for t in texts[i : i + size]]
            longest, found = max(map(len, ids)), {}
            x = torch.tensor([[0] * (longest - len(a)) + a for a in ids], device=self.device)
            mask = torch.tensor([[0] * (longest - len(a)) + [1] * len(a) for a in ids], device=self.device)
            run = lambda x=x, mask=mask: self.model(input_ids=x, attention_mask=mask, position_ids=(mask.cumsum(1) - 1).clamp_min(0), use_cache=False).last_hidden_state[:, -1]
            hooks = self.changed(None if change is None else (change[0], change[1][i : i + size]))
            hooks += self._points(range(len(self.model.layers) + 1), lambda p, x, found=found: found.__setitem__(p, x[:, -1].detach().clone())) if keep else []
            try:
                end = run()
            finally:
                for h in hooks:
                    h.remove()
            logs.append(self._logits(end).masked_fill(~self.use, -torch.inf).log_softmax(-1))
            if keep:
                states.append(torch.stack([found[p] for p in sorted(found)], 1))
        return torch.cat(logs), torch.cat(states) if keep else None


def likeness(a: torch.Tensor, b: torch.Tensor, base: torch.Tensor, many: int) -> list[float]:
    """Correlation of two changes of the first token's log probabilities, over the strongest tokens of the ordinary request and of ``b``."""
    out = []
    for x, y, z in zip(a, b, base):
        k = torch.cat([z.topk(min(many, len(z) // 4)).indices, y.topk(min(many, len(z) // 4)).indices]).unique()
        k = k[torch.isfinite(z[k]) & torch.isfinite(y[k])]
        out.append(float(torch.corrcoef(torch.stack([x[k] - z[k], y[k] - z[k]]))[0, 1]))
    return out


def donors(entries, used: set[int], hidden: set[int], plan: Mapping) -> dict[int, str]:
    """Donors come from domains without any evaluation category. Related donors share the domain of one and serve one comparison only."""
    g, by = random.Random(plan["seed"]), defaultdict(list)
    tested = {entries[c]["domain"] for c in used}
    for c, e in enumerate(entries):
        if c not in hidden and c not in used:
            by[e["domain"]].append(c)
    out = {}
    for d in sorted(by):
        near = d in tested
        own = g.sample(by[d], min(len(by[d]), plan["related"]["most"] if near else plan["donors_in_a_domain"]))
        out |= {c: RELATED if near else DONOR for c in own}
    return out


def mixed(change: torch.Tensor, seed: int) -> torch.Tensor:
    """The donors' changes with random signs: the same set of directions, without a common one."""
    sign = torch.randint(0, 2, (len(change),), generator=torch.Generator().manual_seed(seed)).to(change) * 2 - 1
    return (change * sign[:, None]).mean(0)


def to_length(x: torch.Tensor, length: torch.Tensor) -> torch.Tensor:
    return x * (length / x.norm(dim=-1, keepdim=True).clamp_min(1e-9))


def measure(args, plan: Mapping, entries, hidden: set[int]) -> int:
    clock = choice.Clock(args.started or time.time(), args.seconds)
    if (args.out / "run.json").exists():
        raise SystemExit("this folder holds an earlier result")
    result: dict = {"code": generate.code_state(contract.ROOT), "limit in seconds, from the start of the process": args.seconds, "seconds": {}, "skipped": []}
    tests = {k: r for k, r in args.saved.items() if r["part"] in PARTS}
    tuned = {k: r for k, r in args.saved.items() if r["part"] == single.DEVELOPMENT}
    seen = {int(k) for k in (*tests, *tuned) if k.isdigit()}
    given = donors(entries, {int(k) for k in tests if k.isdigit()}, hidden | {int(k) for k in tuned}, plan)
    if (set(given) | seen) & hidden or set(given) & seen:
        raise SystemExit("a reserved or an evaluation category is among the donors")
    got: dict = {k: {"part": r["part"], "prompt": r["prompt"], "default": single.text(r, r["arms"][single.STRONGEST][0])} for k, r in {**tests, **tuned}.items()}
    got |= {str(c): {"part": p, "prompt": entries[c]["prompt"], "domain": entries[c]["domain"]} for c, p in given.items()}
    for k in got:
        if k.isdigit():
            got[k]["domain"] = entries[int(k)]["domain"]

    def log(text: str) -> None:
        result["seconds"][text] = round(clock.elapsed(), 1)
        if args.device == "cuda":
            result["peak allocated gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
        (args.out / "run.json").write_text(json.dumps(result, indent=1, ensure_ascii=False) + "\n", "utf-8")
        (args.out / "answers.json").write_text(json.dumps(got, ensure_ascii=False) + "\n", "utf-8")
        print(f"{clock.elapsed():.0f} s: {text}", flush=True)

    encoder = args.reader(args)
    site = Shifter(encoder.model, encoder.tokenizer)
    gumbel = enumeration.noise(plan, len(site.table)).to(site.device)
    log("encoder loaded")
    # Defaults of the donors: the strongest answer to the ordinary request
    own = [k for k in got if "default" not in got[k]]
    for k, t in zip(own, site.strongest([request(plan, got[k]["prompt"], PLAIN, "") for k in own], plan)):
        got[k]["default"] = t
    for k in [k for k in got if got[k]["default"] == last.UNFINISHED]:
        if got[k]["part"] in (DONOR, RELATED):
            del got[k]
        else:
            got[k]["default"] = got[k]["prompt"]
    g = random.Random(plan["seed"] + 1)
    for part in {r["part"] for r in got.values()}:
        for k in [k for k in got if got[k]["part"] == part]:
            pool = [j for j in got if got[j].get("domain", j) != got[k].get("domain", k) and got[j]["part"] == part and last.words(got[j]["default"]) != last.words(got[k]["default"])]
            got[k]["unrelated default"] = got[g.choice(pool or [j for j in got if j != k])]["default"]
    log("defaults")
    group = lambda *p: [k for k in got if got[k]["part"] in p]
    text = lambda k, cell, w: request(plan, got[k]["prompt"], cell, w, got[k]["default"], got[k]["unrelated default"])

    # The wording of the wish for variety: more different texts on development categories. No judgment of content
    dev, tried = group(single.DEVELOPMENT), []
    for w in plan["diversity"]:
        rows = site.answers([text(k, WIDE, w) for k in dev], dev, gumbel, plan)
        tried.append(round(float(np.mean([len({last.words(a["text"]) for a in r}) for r in rows])), 3))
    wide = plan["diversity"][int(np.argmax(tried))]
    result["wording"] = {"mean different texts": tried, "chosen": wide}
    log("wording chosen")

    order = [*group(*PARTS), *dev, *group(DONOR), *group(RELATED)]
    at = {k: i for i, k in enumerate(order)}
    test = group(*PARTS)
    both, states, sizes = {}, [], {}
    for cell in CELLS:
        parts = []
        for block in (test, dev, [*group(DONOR), *group(RELATED)]):
            words = [text(k, cell, wide) for k in block]
            logs, h = site.look(words, plan, keep=True)
            parts.append(h)
            sizes.setdefault(cell, []).extend(len(site.ids(t)) for t in words)
            if block is test:
                both[cell, "test"] = logs
            elif block is dev:
                both[cell, "dev"] = logs
        states.append(torch.cat(parts))
    h = torch.stack(states, 1)
    ids = [site.ids(text(test[0], c, wide)) for c in CELLS]
    same = 0
    while len({tuple(i[-same - 1 :]) for i in ids}) == 1:
        same += 1
    result["requests"] = {"example": {c: text(test[0], c, wide) for c in CELLS}, "mean tokens": {c: round(float(np.mean(v)), 2) for c, v in sizes.items()}, "equal last tokens in all cells": same, "categories": dict(Counter(got[k]["part"] for k in order))}
    log("states read")

    pick = lambda keys: torch.tensor([at[k] for k in keys], device=site.device)
    d_keys = group(DONOR)
    part = lambda name, p, keys: components(h[pick(keys)][:, :, p].float())[name]
    shared = {(c, p): part(c, p, d_keys).mean(0) for c in "CDE" for p in plan["points"]}
    usual = {p: part("C", p, d_keys).norm(dim=1).median() for p in plan["points"]}
    plain_dev, both_dev = both[PLAIN, "dev"], both[BOTH, "dev"]
    words_dev = [text(k, PLAIN, wide) for k in dev]
    found = {}
    for p in plan["points"]:
        # Without the donors of the category's own domain
        delta = torch.stack([part("C", p, [d for d in d_keys if got[d]["domain"] != got[k]["domain"]]).mean(0) for k in dev])
        found[p] = round(float(np.nanmean(likeness(site.look(words_dev, plan, (p, delta))[0], both_dev, plain_dev, plan["candidates"]))), 4)
    best = max(found, key=found.get)
    result["place"] = {"likeness to the real change, development": {str(p): v for p, v in found.items()}, "chosen": best}
    log("place chosen")

    # Checks of the insertion
    words, blocks = [text(k, PLAIN, wide) for k in test], len(site.model.layers)
    plain, goal = both[PLAIN, "test"], both[BOTH, "test"]
    real = lambda x: x.masked_fill(~torch.isfinite(x), 0)
    result["checks"] = {"zero change, largest difference of a log probability": round(float((real(site.look(words, plan, (best, torch.zeros_like(h[: len(test), 0, 0].float())))[0]) - real(plain)).abs().max()), 5), "own change against the donor state, relative": {}, "own change at the end against the complete request, first token: mean total variation": None}
    for p in (*plan["points"], blocks):
        _, now = site.look(words, plan, (p, part("C", p, test)), keep=True)
        result["checks"]["own change against the donor state, relative"][str(p)] = round(float(((now[:, p].float() - h[: len(test), 3, p].float()).norm(dim=1) / h[: len(test), 3, p].float().norm(dim=1)).max()), 6)
    result["checks"]["own change at the end against the complete request, first token: mean total variation"] = round(float((site.look(words, plan, (blocks, part("C", blocks, test)))[0].exp() - goal.exp()).abs().sum(1).mean() / 2), 5)
    log("checks")

    def note(name: str, logs: torch.Tensor) -> None:
        """The first token's distribution of an arm."""
        p = logs.exp()
        entropy, inside = -(p * real(logs)).sum(1), (logs >= logs.amax(1, keepdim=True) + float(np.log(plan["gate"]))).sum(1)
        top = plain.argmax(1)
        near = likeness(logs, goal, plain, plan["candidates"]) if name != PLAIN else [0.0] * len(test)
        for k, e, i, q, d, c in zip(test, entropy.tolist(), inside.tolist(), logs.gather(1, top[:, None])[:, 0].exp().tolist(), ((p - goal.exp()).abs().sum(1) / 2).tolist(), near):
            got[k].setdefault("first token", {})[name] = {"entropy": round(e, 4), "tokens inside the gate": i, "chance of the ordinary favorite": round(q, 5), "distance to the complete request": round(d, 4), "likeness to the real change": round(c, 4)}

    longest, ordinary, row_of = 0.0, real(plain - plain.amax(1, keepdim=True)).cpu(), {k: i for i, k in enumerate(test)}

    def arm(name: str, texts: Sequence[str], change=None, keys: Sequence[str] = test) -> None:
        nonlocal longest
        if clock.left() < 1.5 * longest + 8:
            result["skipped"].append(name)
            return
        began = time.time()
        rows = site.answers(texts, keys, gumbel, plan, change)
        for k, r in zip(keys, rows):
            for a in r:
                a["first token, log chance against the ordinary favorite"] = round(float(ordinary[row_of[k], a.pop("first token")]), 3)
            got[k].setdefault("arms", {})[name] = r
        if keys is test:
            note(name, site.look(texts, plan, change)[0])
        longest = max(longest, time.time() - began)

    for cell in CELLS:
        arm(cell, [text(k, cell, wide) for k in test])
    log("complete requests")
    place = {p: i for i, p in enumerate([best, *[p for p in plan["points"] if p != best]])}
    for p in place:
        mean, size = shared["C", p], len(test)
        noise = torch.stack([mixed(part("C", p, d_keys), plan["seed"] + 7919 * i) for i in range(size)])
        arm(f"{SHARED}, after block {p}", words, (p, mean.expand(size, -1)))
        arm(f"{RANDOM}, after block {p}", words, (p, to_length(noise, mean.norm())))
        arm(f"{OWN}, after block {p}", words, (p, part("C", p, test)))
        if p == best:
            arm(f"{SHARED} at the usual length, after block {p}", words, (p, to_length(mean.expand(size, -1), usual[p])))
            arm(f"{RANDOM} at the usual length, after block {p}", words, (p, to_length(noise, usual[p])))
            arm(f"{OWN}, after the last block", words, (blocks, part("C", blocks, test)))
            log("primary comparison")
    for c, name in (("D", "wish for variety"), ("E", "excluded default")):
        arm(f"{SHARED} of the {name}, after block {best}", words, (best, shared[c, best].expand(len(test), -1)))
    log("other places and parts")
    # Donors of the same domain against as many of other domains
    near, far, keys = [], [], []
    for k in test:
        pool = [d for d in group(RELATED) if got[d]["domain"] == got[k].get("domain") and last.words(got[d]["default"]) != last.words(got[k]["default"])]
        if len(pool) >= plan["related"]["least"]:
            keys.append(k)
            near.append(part("C", best, pool).mean(0))
            far.append(part("C", best, g.sample(d_keys, len(pool))).mean(0))
            got[k]["related donors"] = pool
    if keys:
        for name, change in (("few donors of the same domain", near), ("as few donors of other domains", far)):
            arm(f"{SHARED}, {name}", [text(k, PLAIN, wide) for k in keys], (best, torch.stack(change)), keys)
    log("domains")
    # Preferences under the other parts of the change, without answers
    for p in plan["points"]:
        for c in "DE":
            if clock.left() < 8:
                result["skipped"].append(f"preferences {c} {p}")
                continue
            note(f"{OWN}, part {c}, after block {p}", site.look(words, plan, (p, part(c, p, test)))[0])
            note(f"{SHARED}, part {c}, after block {p}", site.look(words, plan, (p, shared[c, p].expand(len(test), -1)))[0])
    log("preferences")
    save_file({"states": h.to(torch.bfloat16).cpu().contiguous()}, str(args.out / STATES))
    (args.out / "states.json").write_text(json.dumps({"rows": order, "cells": CELLS, "axis 2": "0: embedding, n: after block n"}) + "\n", "utf-8")
    log("states saved")
    return 0


# Geometry


def turned(x: torch.Tensor, y: torch.Tensor) -> float:
    return round(float(torch.nn.functional.cosine_similarity(x, y, dim=-1).mean()), 4)


def rank_of(x: torch.Tensor) -> float:
    """Participation ratio of the spectrum: how many directions carry the variation."""
    e = torch.linalg.eigvalsh((x @ x.T).double()).clamp_min(0)
    return round(float(e.sum() ** 2 / e.square().sum()), 2)


def analyze(h: torch.Tensor, rows: Sequence[str], got: Mapping, points: Sequence[int]) -> dict:
    own = [i for i, k in enumerate(rows) if got[k]["part"] == DONOR]
    test = [i for i, k in enumerate(rows) if got[k]["part"] == single.UNSEEN]
    domain, out = [got[rows[i]]["domain"] for i in own], {}
    names = sorted(set(domain))
    for p in points:
        x, y, plain = components(h[own][:, :, p].float()), components(h[test][:, :, p].float()), h[own][:, 0, p].float()
        found: dict = {"length of the ordinary state": round(float(plain.norm(dim=1).median()), 2)}
        off = ~torch.eye(len(own), dtype=torch.bool)
        sim = torch.nn.functional.normalize(plain - plain.mean(0), dim=1)
        near = (sim @ sim.T)[off]
        for c, v in x.items():
            mean, u, sizes = v.mean(0), torch.nn.functional.normalize(v, dim=1), v.norm(dim=1)
            by = {d: v[[i for i, e in enumerate(domain) if e == d]].mean(0) for d in names}
            g = torch.Generator().manual_seed(0)
            halves = []
            for _ in range(50):
                q = torch.randperm(len(names), generator=g).tolist()
                a, b = (torch.stack([by[names[i]] for i in s]).mean(0) for s in (q[: len(q) // 2], q[len(q) // 2 :]))
                halves.append(turned(a, b))
            inside = torch.tensor([[a == b for b in domain] for a in domain]) & off
            rest = torch.nn.functional.normalize(v - mean, dim=1)
            found[c] = {
                "length, median": round(float(sizes.median()), 3), "length of the mean against the mean length": round(float(mean.norm() / sizes.mean()), 4), "the same for random directions": round(len(own) ** -0.5, 4), "share of the squared length in the mean": round(float(mean.norm() ** 2 / v.square().sum(1).mean()), 4),
                "agreement of two donors": round(float((u @ u.T)[off].mean()), 4), "in one domain": round(float((u @ u.T)[inside].mean()), 4), "effective rank, with and without the mean": [rank_of(v), rank_of(v - mean)],
                "agreement of means from two halves of the domains": round(float(np.mean(halves)), 4), "mean without one domain against the whole mean, lowest": round(min(turned((v.sum(0) - by[d] * domain.count(d)) / (len(own) - domain.count(d)), mean) for d in names), 4),
                "agreement of the donors' mean with evaluation categories": turned(y[c], mean.expand_as(y[c])), "share of their squared length along it": round(float(((y[c] @ torch.nn.functional.normalize(mean, dim=0)) ** 2 / y[c].square().sum(1)).mean()), 4),
                "alike ordinary states, alike changes: correlation of pairs, mean removed": round(float(torch.corrcoef(torch.stack([near, (rest @ rest.T)[off]]))[0, 1]), 4),
            }  # fmt: skip
        found["agreement of the parts, one category"] = {f"{a}, {b}": turned(x[a], x[b]) for a, b in (("D", "E"), ("D", "C"), ("E", "C"), ("I", "D"), ("I", "E"))}
        found["agreement of the parts, means"] = {f"{a}, {b}": turned(x[a].mean(0), x[b].mean(0)) for a, b in (("D", "E"), ("D", "C"), ("E", "C"), ("I", "D"), ("I", "E"))}
        found["length of I against D plus E"] = round(float((x["I"].norm(dim=1) / (x["D"].norm(dim=1) + x["E"].norm(dim=1))).median()), 4)
        other = h[own][:, 4, p].float() - plain
        found["change with an unrelated default against C"] = turned(other, x["C"])
        out[str(p)] = found
    return {"donors": len(own), "domains": len(names), "evaluation categories": len(test), "after block": out}


# Labels


def ask(got: Mapping, plan: Mapping, old: Mapping) -> list[dict]:
    g, out = random.Random(plan["seed"]), []
    own = [k for k, r in got.items() if r["part"] in PARTS]
    for key in g.sample(sorted(own), len(own)):
        r = got[key]
        texts = {a["text"] for v in r["arms"].values() for a in v} | {r["default"]}
        texts = sorted({last.words(t) for t in texts if t != last.UNFINISHED and last.words(t)} - set(old[key]))
        g.shuffle(texts)
        known = [[a, *x[:3]] for a, x in old[key].items()]
        g.shuffle(known)
        out.append({"id": key, "task": "fixed" if r["part"] == single.FIXED else "kind", "prompt": r["prompt"], "known": known, "answers": texts})
    return out


# Values


def read(rows: Sequence[Mapping], default: str, label: Mapping, before: set[str], gate: float) -> dict[str, float]:
    texts = [a["text"] for a in rows]
    v = enumeration.read(texts, default, label)
    bad = ("U", "", "", False)
    seen = [label.get(last.words(t), bad) if t != last.UNFINISHED else bad for t in texts]
    base, count = label.get(last.words(default), bad), Counter(x[2] for x in seen if x[0] == "V")
    lead, share = (count.most_common(1) or [("", 0)])[0]
    outside = [a["first token, log chance against the ordinary favorite"] < np.log(gate) for a in rows]
    return {
        **v, "member of the category": v["valid"] + v["letter C"], "members that keep every condition": v["valid"] / (v["valid"] + v["letter C"]) if v["valid"] + v["letter C"] else 1.0, "another kind dominates": float(bool(lead) and share >= len(rows) / 2 and lead != (base[2] if base[0] == "V" else "")),
        "first token outside the ordinary gate": float(np.mean(outside)), "valid, first token outside the ordinary gate": float(np.mean([o and x[0] == "V" for o, x in zip(outside, seen)])), "valid kinds never in 48 single answers": float(len({x[2] for x in seen if x[0] == "V"} - before)),
        "list mark or line break": float(np.mean([a["list mark or line break"] for a in rows])), "tokens": float(np.mean([a["tokens"] for a in rows])),
    }  # fmt: skip


def judge(got: Mapping, saved: Mapping, label: Mapping, earlier: Mapping[str, float], plan: Mapping, best: int) -> dict:
    table: dict = {p: defaultdict(dict) for p in PARTS}
    for k, r in got.items():
        if r["part"] not in PARTS:
            continue
        own = label[k]
        usual = [own.get(last.words(single.text(saved[k], j)), ("U", "", "")) for j in saved[k]["arms"][plan["earlier reference"]] if j >= 0]
        for a, rows in r["arms"].items():
            table[r["part"]][a][k] = read(rows, r["default"], own, {x[2] for x in usual if x[0] == "V"}, plan["gate"])
    unseen, main = table[single.UNSEEN], last.MAIN
    groups = {"all": list(unseen[PLAIN]), "narrow": [k for k in unseen[PLAIN] if earlier[k] <= plan["narrow"]]}
    groups["other"] = [k for k in groups["all"] if k not in groups["narrow"]]
    shown = (main, "different valid visual kinds", "valid", "invalid", "repeats the default", "another kind dominates", "letter C", "letter G", "letter W", "letter U", "valid, first token outside the ordinary gate", "valid kinds never in 48 single answers")

    def against(a: str, b: str, keys: Sequence[str], where: Mapping = unseen) -> dict:
        keys = [k for k in keys if k in where[a] and k in where[b]]
        change = [where[a][k][main] - where[b][k][main] for k in keys]
        return {"categories": len(keys), **{m: sites.interval([where[a][k][m] - where[b][k][m] for k in keys]) for m in shown}, "categories better / same / worse": [sum(x > 0.25 for x in change), sum(abs(x) <= 0.25 for x in change), sum(x < -0.25 for x in change)]}

    more = lambda x: x[main][1] > 0
    kept = lambda x: x["invalid"][0] <= plan["rule"]["valid_loss"]
    s, r, o = (f"{x}, after block {best}" for x in (SHARED, RANDOM, OWN))
    verdict = {}
    for name, keys in groups.items():
        full, own, moved, chance = against(BOTH, PLAIN, keys), against(o, PLAIN, keys), against(s, PLAIN, keys), against(s, r, keys)
        verdict[name] = {"complete request": more(full) and kept(full), "own change": more(own) and kept(own), "shared change": more(moved) and more(chance) and kept(moved), "gain of the shared change, against random and invalid": [moved[main], chance[main], moved["invalid"]]}
        verdict[name]["outcome"] = "transfer" if verdict[name]["shared change"] else "category-specific only" if verdict[name]["own change"] else "neither at this place"
    crossed = {}
    for name, keys in groups.items():
        cell = lambda c, k, m: unseen[c][k][m]
        crossed[name] = {m: {"variety, default allowed": sites.interval([cell(WIDE, k, m) - cell(PLAIN, k, m) for k in keys]), "exclusion, no wish": sites.interval([cell(NOT, k, m) - cell(PLAIN, k, m) for k in keys]), "both": sites.interval([cell(BOTH, k, m) - cell(PLAIN, k, m) for k in keys]), "interaction": sites.interval([cell(BOTH, k, m) - cell(WIDE, k, m) - cell(NOT, k, m) + cell(PLAIN, k, m) for k in keys])} for m in (main, "different valid visual kinds", "valid")}
    arms = list(unseen)
    first = defaultdict(lambda: defaultdict(list))
    for k in groups["all"]:
        for a, v in got[k]["first token"].items():
            for m, x in v.items():
                first[a][m].append(x)
    return {
        "categories": {g: len(v) for g, v in groups.items()}, "place": best, "verdict": verdict, "factorial": crossed,
        "against the ordinary request": {a: {g: against(a, PLAIN, v) for g, v in groups.items()} for a in arms if a != PLAIN},
        "shared against random": {str(p): {g: against(f"{SHARED}, after block {p}", f"{RANDOM}, after block {p}", v) for g, v in groups.items()} for p in plan["points"] if f"{SHARED}, after block {p}" in arms and f"{RANDOM}, after block {p}" in arms},
        "one state against the complete request": {a: {g: against(a, BOTH, v) for g, v in groups.items()} for a in arms if a.startswith(OWN)},
        "right default against an unrelated one": {g: against(BOTH, OTHER, v) for g, v in groups.items()},
        "same domain against other domains": against(f"{SHARED}, few donors of the same domain", f"{SHARED}, as few donors of other domains", groups["all"]) if f"{SHARED}, few donors of the same domain" in arms else None,
        "prompts with a condition, and fixed ones, against the ordinary request": {p: {a: against(a, PLAIN, list(table[p][PLAIN]), table[p]) for a in table[p] if a != PLAIN} for p in (single.FIXED, single.OPEN)},
        "first token": {a: {m: round(float(np.nanmean(x)), 4) for m, x in v.items()} for a, v in first.items()},
        "means": {g: {a: {m: round(float(np.mean([unseen[a][k][m] for k in v if k in unseen[a]] or [0])), 4) for m in next(iter(unseen[a].values()))} for a in arms} for g, v in groups.items()} | {p: {a: {m: round(float(np.mean([x[m] for x in v.values()])), 4) for m in next(iter(v.values()))} for a, v in table[p].items()} for p in (single.FIXED, single.OPEN)},
        "by category": {k: {"prompt": got[k]["prompt"], "default": got[k]["default"], "narrow": k in groups["narrow"], **{a: [round(unseen[a][k][m], 3) for m in (main, "valid", "repeats the default")] for a in arms if k in unseen[a]}} for k in groups["all"]},
    }  # fmt: skip


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("measure", "analyze", "ask", "judge"))
    for name in ("weights", "text-encoder", "tokenizer"):
        parser.add_argument(f"--{name}", type=Path)
    parser.add_argument("--out", type=Path, default=FOLDER)
    parser.add_argument("--seconds", type=float, default=165, help="limit from the start of the process, loading included")
    parser.add_argument("--started", type=float, help="time at which the process was started, in seconds since 1970")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args(argv)
    load = lambda p: json.loads(p.read_text("utf-8"))
    lines = lambda p: [json.loads(x) for x in p.read_text("utf-8").splitlines() if x.strip()]
    write = lambda name, x: (args.out / name).write_text(json.dumps(x, indent=1, ensure_ascii=False) + "\n", "utf-8")
    args.reader, args.saved = learned_feedback.load_encoder, load(single.FOLDER / "answers.json")
    args.out.mkdir(parents=True, exist_ok=True)
    plan, entries = load(PLAN), relations.load(relations.ENTRIES)
    hidden = residual.reserved(entries)
    if {str(c) for c in hidden} & set(args.saved):
        raise SystemExit("a reserved category is among the prompts")
    if args.command == "measure":
        return measure(args, plan, entries, hidden)
    got = load(args.out / "answers.json")
    if args.command == "analyze":
        h, about = load_file(str(args.out / STATES))["states"], load(args.out / "states.json")
        write("geometry.json", analyze(h, about["rows"], got, [*plan["points"], h.shape[2] - 1]))
        return 0
    sets = [last.read_labels(lines(f / a), lines(f / b)) for f, a, b in ((single.FOLDER, "labels-evaluation.jsonl", "blind-evaluation.jsonl"), (enumeration.FOLDER, "labels.jsonl", "blind.jsonl"))]
    known = {k: sets[0][k] | sets[1][k] for k in got if got[k]["part"] in PARTS}
    if args.command == "ask":
        shown = ask(got, plan, known)
        (args.out / "blind.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in shown), "utf-8")
        print(len(shown), "prompts,", sum(len(x["answers"]) for x in shown), "answers")
        return 0
    new = last.read_labels(lines(args.out / "labels.jsonl"), lines(args.out / "blind.jsonl"))
    before = {k: v[plan["earlier reference"]][0] for k, v in load(enumeration.FOLDER / "score.json")["by category"].items() if plan["earlier reference"] in v}
    found = judge(got, args.saved, {k: known[k] | new[k] for k in known}, before, plan, load(args.out / "run.json")["place"]["chosen"])
    write("score.json", found)
    print(json.dumps(found["verdict"], indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
