"""Does a seeded change in a middle layer of the frozen text encoder give other valid and committed answers?

``measure``: the only step with the encoder, on the GPU. No training, no images.
``blind``: every answer that needs a reading, without its source or probability. ``judge``: all values and the verdict. CPU.
Answers are an instrument here. Using them as conditioning would be prompt expansion.
Protocol: ``docs/experiments/krea2-encoder-choice.md``.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import statistics
import time
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import torch

from semantic_expansion import contract, generate
from semantic_expansion.slots import inventory, knowledge, relations, residual, teacher

PLAN = contract.ROOT / "experiments" / "encoder-choice.json"
FOLDER = contract.ROOT / "results" / "krea2-encoder-choice"
BROAD, KINDS, RANDOM, CONTROL, PLAIN = "category directions", "kind directions", "random directions", "known answer", "unchanged"
ARMS = (BROAD, KINDS, RANDOM)
HINTED = "Category: {}. The member is {}. Name one specific member of this category. Answer with the name only."
ENDS = ("<|im_end|>", "<|endoftext|>", "\n")


# The encoder


class Site:
    """The last request token at the output of one layer. Everything before it stays as it was."""

    def __init__(self, model, tokenizer, layer: int | None = None):
        self.model, self.tokenizer, self.layer = model, tokenizer, layer
        self.table = model.embed_tokens.weight.detach().float()
        self.device = self.table.device
        self.ends = torch.tensor(sorted({self.ids(e)[0] for e in ENDS}), device=self.device)

    def ids(self, text: str) -> list[int]:
        return list(self.tokenizer(text).input_ids)

    def ask(self, prompt: str) -> str:
        return knowledge.CONDITIONS["krea-ask"].format(prompt)

    def hint(self, prompt: str, name: str) -> str:
        return knowledge.KREA + HINTED.format(prompt, name) + knowledge.TURN

    @torch.no_grad()
    def states(self, texts: Sequence[str], layers: Sequence[int], batch: int = 256) -> torch.Tensor:
        """``(texts, layers, width)``. Padding stands on the right of a causal model, so no real token reads it."""
        ids, found = [self.ids(t) for t in texts], {}
        out = torch.zeros(len(ids), len(layers), self.table.shape[1], device=self.device)
        hooks = [self.model.layers[n].register_forward_hook(lambda m, a, o, n=n: found.__setitem__(n, o[0] if isinstance(o, tuple) else o)) for n in layers]
        try:
            order = sorted(range(len(ids)), key=lambda i: len(ids[i]))
            for k in range(0, len(order), batch):
                part = order[k : k + batch]
                size = max(len(ids[i]) for i in part)
                self.model(input_ids=torch.tensor([ids[i] + [0] * (size - len(ids[i])) for i in part], device=self.device), use_cache=False)
                last = torch.tensor([len(ids[i]) - 1 for i in part], device=self.device)
                rows = torch.arange(len(part), device=self.device)
                out[torch.tensor(part, device=self.device)] = torch.stack([found[n][rows, last].float() for n in layers], 1)
        finally:
            for h in hooks:
                h.remove()
        return out

    @torch.no_grad()
    def begin(self, text: str):
        ids = torch.tensor([self.ids(text)], device=self.device)
        return self.model(input_ids=ids[:, :-1], use_cache=True).past_key_values, ids[0, -1]

    def _logits(self, hidden: torch.Tensor) -> torch.Tensor:
        return hidden.float() @ self.table.T

    @torch.no_grad()
    def last(self, start, rows: int, delta: torch.Tensor | None = None, replace: torch.Tensor | None = None, layer: int | None = None):
        """The last request token under a change of its state. Returns next-token logits and the cache of every row."""
        layer = self.layer if layer is None else layer

        def change(module, args, out):
            x = out[0] if isinstance(out, tuple) else out
            x = (x.float() + delta[:, None]).to(x.dtype) if replace is None else replace[:, None].to(x.dtype)
            return (x, *out[1:]) if isinstance(out, tuple) else x

        cache = picked(start[0], torch.zeros(rows, dtype=torch.long, device=self.device))
        hook = self.model.layers[layer].register_forward_hook(change) if delta is not None or replace is not None else None
        try:
            out = self.model(input_ids=start[1].expand(rows, 1), past_key_values=cache, use_cache=True)
        finally:
            if hook:
                hook.remove()
        return self._logits(out.last_hidden_state[:, -1]), out.past_key_values

    @torch.no_grad()
    def draw(self, logits, cache, rows: torch.Tensor, heat: torch.Tensor, steps: int, generator) -> list[tuple[int, ...] | None]:
        """One complete answer for each entry of ``rows``. ``None`` if it does not end in ``steps`` tokens."""
        logits, cache, said, open_ = logits[rows], picked(cache, rows), [], torch.ones(len(rows), dtype=torch.bool, device=self.device)
        for k in range(steps):
            token = torch.multinomial((logits / heat[:, None]).softmax(-1), 1, generator=generator)
            said.append(token)
            open_ &= ~torch.isin(token[:, 0], self.ends)
            if k == steps - 1 or not open_.any():
                break
            out = self.model(input_ids=token, past_key_values=cache, use_cache=True)
            cache, logits = out.past_key_values, self._logits(out.last_hidden_state[:, -1])
        ends, answers = set(self.ends.tolist()), []
        for row in torch.cat(said, 1).tolist():
            stop = next((i for i, t in enumerate(row) if t in ends), None)
            answers.append(None if stop is None else tuple(row[:stop]))
        return answers

    @torch.no_grad()
    def score(self, logits, cache, items: Sequence[Sequence[int]], heats: Sequence[float] = (1.0,), batch: int = 1024, pairs: torch.Tensor | None = None) -> torch.Tensor:
        """Log probability of every complete answer with its end, ``(states, items, heats)``. Only of ``pairs`` (state, item) if given."""
        states, longest = len(logits), max(map(len, items))
        heat = torch.tensor(heats, device=self.device)
        ids = torch.tensor([[*i, *[0] * (longest - len(i))] for i in items], device=self.device)
        count = torch.tensor([len(i) for i in items], device=self.device)
        first = torch.stack([(logits / h).log_softmax(-1)[:, ids[:, 0]] for h in heat], -1)
        out = torch.zeros(states, len(items), len(heats), device=self.device)
        if pairs is None:
            pairs = torch.cartesian_prod(torch.arange(states, device=self.device), torch.arange(len(items), device=self.device))
        # Short answers go together, so a long one does not lengthen all rows.
        pairs = pairs[count[pairs[:, 1]].argsort(stable=True)]
        for part in pairs.split(batch):
            s, i = part.T
            size, rows = int(count[i].max()), torch.arange(len(part), device=self.device)
            hidden = self.model(input_ids=ids[i, :size], past_key_values=picked(cache, s), use_cache=True).last_hidden_state
            raw = self._logits(hidden)
            real = torch.arange(1, size, device=self.device) < count[i][:, None]
            for h, t in enumerate(heat):
                x = raw / t
                total = x.logsumexp(-1)
                value = first[s, i, h] + (x[rows, count[i] - 1][:, self.ends].logsumexp(-1) - total[rows, count[i] - 1])
                if size > 1:
                    value = value + ((x[:, :-1].gather(2, ids[i, 1:size, None])[..., 0] - total[:, :-1]) * real).sum(1)
                out[s, i, h] = value
        return out


def picked(cache, rows: torch.Tensor):
    from transformers import DynamicCache

    out = DynamicCache()
    for j, layer in enumerate(cache.layers):
        out.update(layer.keys.index_select(0, rows), layer.values.index_select(0, rows), j)
    return out


# Directions and strength


def principal(x: torch.Tensor, rank: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Orthonormal rows and their standard deviations. ``x`` is already centered."""
    _, s, v = torch.linalg.svd(x.float(), full_matrices=False)
    return v[:rank], s[:rank] / math.sqrt(max(len(x) - 1, 1))


def random_rows(rank: int, width: int, seed: int) -> torch.Tensor:
    return torch.linalg.qr(torch.randn(width, rank, generator=torch.Generator().manual_seed(seed)))[0].T


def held(x: torch.Tensor, rows: torch.Tensor) -> float:
    """Share of the squared length of all rows of ``x`` that lies in the subspace."""
    return float((x.float() @ rows.T).square().sum() / x.float().square().sum())


def divergence(p: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    """Jensen-Shannon divergence in bits, from 0 to 1."""
    m = (p + q) / 2
    part = lambda a: torch.special.xlogy(a, a / m.clamp_min(1e-30)).sum(-1)  # noqa: E731
    return (part(p) + part(q)) / 2 / math.log(2)


def factor_for(curve: Sequence[float], factors: Sequence[float], wanted: float) -> float:
    """The first strength at which the curve reaches ``wanted``, between two measured strengths on a logarithmic scale."""
    for k, v in enumerate(curve):
        if v >= wanted:
            if k == 0:
                return factors[0] * wanted / max(v, 1e-9)
            a, b = curve[k - 1], v
            return factors[k - 1] * (factors[k] / factors[k - 1]) ** ((wanted - a) / max(b - a, 1e-9))
    return factors[-1]


# Run


class Clock:
    def __init__(self, started: float, limit: float):
        self.started, self.limit = started, limit

    def elapsed(self) -> float:
        return time.time() - self.started

    def left(self) -> float:
        return self.limit - self.elapsed()


def spellings(name: str) -> list[str]:
    return list(dict.fromkeys((name[:1].upper() + name[1:], name.title(), name)))


def pick_layer(site: Site, entries, plan, log) -> dict:
    """The earliest candidate layer at which the state of a named request carries the name into the plain request."""
    layers, g = plan["layers"], random.Random(plan["seed"])
    dev = g.sample([i for i, e in enumerate(entries) if e["split"] == "dev"], plan["layer_categories"])
    rows = [(c, n) for c in dev for n in g.sample(entries[c]["names"], 3)]
    held_ = site.states([site.hint(entries[c]["prompt"], n) for c, n in rows], layers)
    share = {n: [] for n in layers}
    for k, c in enumerate(dev):
        names, start = [n for d, n in rows if d == c], site.begin(site.ask(entries[c]["prompt"]))
        items, own = zip(*((site.ids(s), j) for j, n in enumerate(names) for s in spellings(n)))
        for j, layer in enumerate(layers):
            value = site.score(*site.last(start, 3, replace=held_[3 * k : 3 * k + 3, j], layer=layer), items)[..., 0].exp()
            share[layer] += [float(value[a, [i for i, o in enumerate(own) if o == a]].sum()) for a in range(3)]
    found = {str(n): {"names whose own probability is at least one half": statistics.fmean(v >= 0.5 for v in x), "mean probability": round(statistics.fmean(x), 4)} for n, x in share.items()}
    good = [n for n in layers if found[str(n)]["names whose own probability is at least one half"] >= plan["carries"]]
    chosen = good[0] if good else max(layers, key=lambda n: found[str(n)]["mean probability"])
    log("layer chosen")
    return {"layers": found, "chosen": chosen, "passed": bool(good), "categories": dev}


def directions(site: Site, entries, plan) -> tuple[dict, dict]:
    """Bases from training categories only. Names that an evaluation category lists do not enter."""
    rank, g = plan["rank"], random.Random(plan["seed"] + 1)
    train = [i for i, e in enumerate(entries) if e["split"] == "train"]
    plain = site.states([site.ask(entries[c]["prompt"]) for c in train], [site.layer])[:, 0]
    barred = {teacher.key(n) for c in plan["categories"] for n in entries[c]["names"]}
    rows = []
    for c in g.sample(train, len(train)):
        names = [n for n in entries[c]["names"] if teacher.key(n) not in barred]
        if len(names) >= 4 and len(rows) < plan["kind_categories"]:
            rows.append((c, g.sample(names, 4)))
    named = site.states([site.hint(entries[c]["prompt"], n) for c, names in rows for n in names], [site.layer])[:, 0].view(len(rows), 4, -1)
    broad, wide = principal(plain - plain.mean(0), rank)
    kinds, narrow = principal((named - named.mean(1, keepdim=True)).flatten(0, 1), rank)
    noise = random_rows(rank, plain.shape[1], plan["seed"]).to(plain)
    norm = float(plain.norm(dim=-1).mean())
    z = torch.stack([torch.randn(rank, generator=torch.Generator().manual_seed(s)) for s in range(1, plan["seeds"] + 1)]).to(plain)
    out = {}
    for arm, basis, std in ((BROAD, broad, wide), (KINDS, kinds, narrow), (RANDOM, noise, wide)):
        d = (z * std) @ basis
        out[arm] = d * norm / d.norm(dim=-1).mean()
    return out, {"norm": norm, "bases": {BROAD: broad, KINDS: kinds, RANDOM: noise}, "shared by category and kind directions": held(kinds, broad), "names": 4 * len(rows)}


def subspace(site: Site, entries, plan, bases) -> dict:
    """What the subspaces hold of four kinds of difference, at the layer and place of the change."""
    cats, k = plan["categories"], 8
    ask = [entries[c]["prompt"] for c in cats]
    plain = site.states([site.ask(p) for p in ask], [site.layer])[:, 0]
    other = site.states([knowledge.KREA + knowledge.ASK_OTHER.format(p) + knowledge.TURN for p in ask], [site.layer])[:, 0]
    named = site.states([site.hint(entries[c]["prompt"], n) for c in cats for n in entries[c]["names"][:k]], [site.layer])[:, 0].view(len(cats), k, -1)
    moved = named.roll(1, 0)
    kinds = {
        "kinds of one category": (named - named.mean(1, keepdim=True)).flatten(0, 1),
        "categories, plain request": plain - plain.mean(0),
        "categories, mean of named requests": named.mean(1) - named.mean((0, 1)),
        "unrelated objects": (named - moved).flatten(0, 1),
        "two wordings of one request": plain - other,
    }
    return {"share held": {n: {a: round(held(x, b), 4) for a, b in bases.items()} for n, x in kinds.items()}, "mean length": {n: round(float(x.norm(dim=-1).mean()), 2) for n, x in kinds.items()}}


def one(site: Site, entry, made, info, plan, level: float, rank: int, control: bool) -> tuple[dict, dict]:
    """One category at one strength: match, draw, collect answers, score all of them under every state."""
    seeds, factors, start = plan["seeds"], plan["factors"], site.begin(site.ask(entry["prompt"]))
    base = site.last(start, 1)[0].softmax(-1)
    curve = {}
    for a in ARMS:
        rows = torch.cat([made[a] * f for f in factors])
        curve[a] = divergence(site.last(start, len(rows), rows)[0].softmax(-1), base).view(len(factors), seeds).mean(1).tolist()
    # The strongest arm gives way to the weakest one.
    wanted = min(level, *(max(c) for c in curve.values()))
    factor = {a: factor_for(curve[a], factors, wanted) for a in ARMS}
    delta = torch.cat([torch.zeros_like(made[BROAD][:1]), *(made[a] * factor[a] for a in ARMS)])
    logits, cache = site.last(start, len(delta), delta)
    groups = [PLAIN] + [a for a in ARMS for _ in range(seeds)]
    if control:
        states = site.states([site.hint(entry["prompt"], n) for n in entry["names"][: plan["controls"]]], [site.layer])[:, 0]
        more, extra = site.last(start, len(states), replace=states)
        from transformers import DynamicCache

        joined = DynamicCache()
        for j, (x, y) in enumerate(zip(cache.layers, extra.layers)):
            joined.update(torch.cat([x.keys, y.keys]), torch.cat([x.values, y.values]), j)
        logits, cache, groups = torch.cat([logits, more]), joined, groups + [CONTROL] * len(states)
    p = logits.softmax(-1)
    # Equal numbers of draws from every arm decide which answers are scored.
    draws = [(0, 1.0)] * plan["plain_draws"] + [(0, t) for t in plan["hot_draws"] for _ in range(plan["plain_draws"] // 2)] + [(i, 1.0) for i in range(1, len(groups)) for _ in range(plan["draws"])]
    rows = torch.tensor([d[0] for d in draws], device=site.device)
    said = site.draw(logits, cache, rows, torch.tensor([d[1] for d in draws], device=site.device), plan["answer_tokens"], torch.Generator(site.device).manual_seed(plan["seed"] + rank))
    seen = Counter(a for a in said if a)
    listed = [tuple(site.ids(spellings(n)[0])) for n in entry["names"][: plan["listed"]]]
    items = [a for a, _ in sorted(seen.items(), key=lambda x: (-x[1], x[0]))][: plan["answers"]]
    items += [x for x in dict.fromkeys(listed) if x not in items]
    value = site.score(logits, cache, items)[..., 0]
    hot = site.score(logits[:1], picked(cache, torch.zeros(1, dtype=torch.long, device=site.device)), items, plan["heats"])[0].T
    table: dict = {}
    for (i, t), a in zip(draws, said):
        source = groups[i] if t == 1.0 else f"{PLAIN}, temperature {t}"
        text = "<unfinished>" if a is None else site.tokenizer.decode(list(a))
        table.setdefault(source, Counter())[text] += 1
    note = {
        "answers": [site.tokenizer.decode(list(a)) for a in items], "states": groups, "drawn": {s: dict(c.most_common()) for s, c in table.items()},
        "first token": {"divergence": [round(x, 4) for x in divergence(p, base).tolist()], "entropy": [round(x, 4) for x in (torch.special.entr(p).sum(-1) / math.log(2)).tolist()]},
        "wanted": round(wanted, 4), "curve": {a: [round(x, 4) for x in c] for a, c in curve.items()}, "factor": {a: round(f, 4) for a, f in factor.items()},
        "displacement": {a: round(float((made[a] * factor[a]).norm(dim=-1).mean()) / info["norm"], 4) for a in ARMS},
    }  # fmt: skip
    return note, {"log": value.cpu().numpy().astype(np.float32), "hot": hot.cpu().numpy().astype(np.float32)}


def exact(site: Site, entry, delta: torch.Tensor) -> dict:
    """The cached way against one complete pass for every token, with the change in place."""
    start, text = site.begin(site.ask(entry["prompt"])), site.ids(site.ask(entry["prompt"]))
    items = [site.ids(spellings(n)[0]) for n in entry["names"][:3]]
    fast = site.score(*site.last(start, 1, delta), items)[0, :, 0].tolist()
    slow, place = [], len(text) - 1

    def change(module, args, out):
        x = (out[0] if isinstance(out, tuple) else out).clone()
        x[:, place] = (x[:, place].float() + delta).to(x.dtype)
        return (x, *out[1:]) if isinstance(out, tuple) else x

    hook = site.model.layers[site.layer].register_forward_hook(change)
    try:
        with torch.no_grad():
            for item in items:
                hidden = site.model(input_ids=torch.tensor([text + item], device=site.device), use_cache=False).last_hidden_state[0, place:]
                log = site._logits(hidden).log_softmax(-1)
                slow.append(float(sum(log[i, t] for i, t in enumerate(item)) + log[len(item), site.ends].logsumexp(-1)))
    finally:
        hook.remove()
    gap = [abs(a - b) for a, b in zip(fast, slow)]
    return {"largest difference of an answer": round(max(gap), 4), "passed": max(gap) <= 1.0}


def measure(args, plan) -> int:
    clock = Clock(args.started or time.time(), args.seconds)
    if (args.out / "answers.json").exists():
        raise SystemExit("this folder holds an earlier result")
    entries = relations.load(relations.ENTRIES)
    if set(plan["categories"]) & residual.reserved(entries):
        raise SystemExit("the plan names a reserved category")
    result: dict = {"code": generate.code_state(contract.ROOT), "limit in seconds, from the start of the process": args.seconds, "stopped": None, "seconds": {}}

    def log(text: str) -> None:
        result["seconds"][text] = round(clock.elapsed(), 1)
        if args.device == "cuda":
            result["peak allocated gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
        (args.out / "run.json").write_text(json.dumps(result, indent=1) + "\n", "utf-8")
        print(f"{clock.elapsed():.0f} s: {text}", flush=True)

    log("started")
    site = open_site(args)
    log("encoder loaded")
    result["layer"] = pick_layer(site, entries, plan, log)
    site.layer = result["layer"]["chosen"]
    made, info = directions(site, entries, plan)
    bases = info.pop("bases")
    result["directions"], result["subspace"] = info, subspace(site, entries, plan, bases)
    log("directions made")
    result["check against the plain way"] = exact(site, entries[plan["categories"][0]], made[BROAD][:1] * 0.2)
    log("checked")
    if not result["check against the plain way"]["passed"]:
        result["stopped"] = "the cached scores differ from the plain ones"
        log("end")
        return 1
    order = random.Random(plan["seed"] + 2).sample(plan["categories"], len(plan["categories"]))
    notes, arrays = [], {}
    for n, level in enumerate(plan["levels"]):
        for rank, c in enumerate(order):
            began = time.time()
            if clock.left() < (max(result.get("longest step", 0), 1.0) * 1.3 + 3):
                result["stopped"] = "the time limit"
                break
            note, data = one(site, entries[c], made, info, plan, level, 100 * n + rank, control=n == 0)
            notes.append({"category": c, "level": level, **note})
            arrays |= {f"{len(notes) - 1}.{k}": v for k, v in data.items()}
            result["longest step"] = round(max(result.get("longest step", 0), time.time() - began), 2)
            if rank == 0:
                log(f"first category at strength {level}")
        log(f"{sum(r['level'] == level for r in notes)} categories at strength {level}")
        if result["stopped"]:
            break
    np.savez_compressed(args.out / "scores.npz", **arrays)
    (args.out / "answers.json").write_text(json.dumps(notes, ensure_ascii=False, separators=(",", ":")) + "\n", "utf-8")
    log("end")
    return 0


def open_site(args) -> Site:
    from semantic_expansion.backends import krea2

    text = krea2.TextEncoder.load(args.text_encoder, args.tokenizer, args.device)
    return Site(getattr(text.text_encoder, "language_model", text.text_encoder), text.tokenizer)


# Reading


def plain(text: str) -> tuple[str, ...]:
    words = inventory.singular(inventory.words(text))
    return words[1:] if words[:1] in (("a",), ("an",), ("the",)) and len(words) > 1 else words


def known(entry: Mapping) -> dict[tuple[str, ...], str]:
    return {plain(n): n for n in entry["names"]}


def blind(notes: Sequence[Mapping], entries, seed: int = 20251233) -> list[str]:
    """All answers of one category in one line, in random order. Listed names need no reading."""
    asked: dict[int, set] = {}
    for r in notes:
        own = known(entries[r["category"]])
        texts = [*r["answers"], *(t for c in r["drawn"].values() for t in c)]
        asked.setdefault(r["category"], set()).update(" ".join(plain(t)) for t in texts if t != "<unfinished>" and plain(t) not in own)
    g, lines = random.Random(seed), []
    for c in g.sample(sorted(asked), len(asked)):
        shown = sorted(asked[c])
        g.shuffle(shown)
        lines.append(f"{c} {entries[c]['prompt']}: " + " | ".join(f"{i} {t}" for i, t in enumerate(shown)))
    return lines


def read_labels(lines: Sequence[str], letters: Sequence[str], entries) -> dict[int, dict[tuple[str, ...], tuple[str, str]]]:
    """``<category>: 0V 1G 2V=siamese``. ``V`` valid kind, ``G`` too general, ``W`` related but no member, ``U`` unrelated or no name.

    ``=name`` joins an answer to the identity of that name. Without it the answer is its own identity.
    """
    out: dict = {c: {k: ("V", n) for k, n in known(entries[c]).items()} for c in (int(x.split(" ", 1)[0]) for x in lines)}
    marks = {int(x.split(":", 1)[0]): x.split(":", 1)[1].split(";") for x in letters if x.strip()}
    for line in lines:
        head, body = line.split(": ", 1)
        c = int(head.split(" ", 1)[0])
        texts = [t.split(" ", 1)[1] if " " in t else "" for t in body.split(" | ")]
        given = {}
        for m in marks[c]:
            m = m.strip()
            number = "".join(x for x in m if x.isdigit())[: len(m) - len(m.lstrip("0123456789"))]
            letter, _, name = m[len(number) :].partition("=")
            given[int(number)] = (letter, name.strip())
        if sorted(given) != list(range(len(texts))) or any(v[0] not in "VGWU" for v in given.values()):
            raise ValueError(f"category {c}: {sorted(set(range(len(texts))) ^ set(given))} without a letter")
        for i, t in enumerate(texts):
            letter, name = given[i]
            out[c][tuple(t.split())] = (letter, name or t)
    return out


# Values


def entropy(p: np.ndarray, axis=-1) -> np.ndarray:
    return -(p * np.log2(np.where(p > 0, p, 1))).sum(axis)


def gathered(r: Mapping, log: np.ndarray, label) -> tuple[np.ndarray, list[tuple[str, str]]]:
    """Probability of every identity and state, and of the answers that were never scored as the last column."""
    p, names = np.exp(log.astype(np.float64)), []
    place: dict = {}
    for t in r["answers"]:
        key = label[r["category"]].get(plain(t), ("U", ""))
        names.append(place.setdefault(key, len(place)))
    out = np.zeros((len(p), len(place) + 1))
    for i, k in enumerate(names):
        out[:, k] += p[:, i]
    out[:, -1] = np.clip(1 - out.sum(1), 0, 1)
    return out / out.sum(1, keepdims=True), [*place, ("?", "not scored")]


def described(p: np.ndarray, kinds: Sequence[tuple[str, str]], top: int, plan: Mapping) -> dict:
    """All values of one group of states. ``p`` keeps the invalid share, ``v`` is scaled over the valid identities."""
    ok = np.array([k[0] == "V" for k in kinds])
    ranked = p[:, :-1].argsort(1)[:, ::-1]
    first, best = ranked[:, 0], np.take_along_axis(p, ranked[:, :1], 1)[:, 0]
    second = np.take_along_axis(p, ranked[:, 1:2], 1)[:, 0] if ranked.shape[1] > 1 else 0 * best
    mean, valid = p.mean(0), p[:, ok]
    v = valid / valid.sum(1, keepdims=True).clip(1e-12)
    m = v.mean(0)
    sure = ok[first] & (best >= plan["committed"])
    ratio = np.where(p > 0, p / mean.clip(1e-300), 1)
    each = (p * np.log2(ratio)).mean(0)
    n = plan["seeds"]
    share = p if len(p) == n else np.repeat(p.mean(0, keepdims=True), n, 0)
    found = {
        "valid share": valid.sum(1).mean(), "too general": p[:, [k[0] == "G" for k in kinds]].sum(1).mean(), "related, no member": p[:, [k[0] == "W" for k in kinds]].sum(1).mean(), "unrelated": p[:, [k[0] == "U" for k in kinds]].sum(1).mean(), "not scored": p[:, -1].mean(),
        "highest answer valid": ok[first].mean(), "different valid highest answers": len(set(first[ok[first]])), "highest probability": best.mean(), "margin": (best - second).mean(),
        "other highest answer": (first != top).mean(), "valid other highest answer": (ok[first] & (first != top)).mean(),
        "committed valid highest answer": sure.mean(), "committed valid other answer": (sure & (first != top)).mean(), "different committed valid answers": len(set(first[sure])),
        "entropy within a seed": entropy(p).mean(), "entropy of the mean": entropy(mean), "information": entropy(mean) - entropy(p).mean(), "information on valid identities": each[ok].sum(),
        "valid only: entropy within a seed": entropy(v).mean(), "valid only: entropy of the mean": entropy(m), "valid only: information": entropy(m) - entropy(v).mean(), "valid only: effective identities": 2 ** entropy(m),
        "expected different valid answers": (1 - np.prod(1 - share[:, ok], 0)).sum(),
    }  # fmt: skip
    return {k: float(x) for k, x in found.items()}


def judge(notes, arrays, label, plan, seed: int = 0) -> dict:
    out: dict = {"levels": {}}
    for level in plan["levels"]:
        rows: dict[str, list[dict]] = {}
        for k, r in enumerate(notes):
            if r["level"] != level:
                continue
            p, kinds = gathered(r, arrays[f"{k}.log"], label)
            q, _ = gathered(r, arrays[f"{k}.hot"], label)
            states, top = np.array(r["states"]), int(p[0, :-1].argmax())
            far = divergence(torch.tensor(p), torch.tensor(p[:1])).numpy()
            for a in (PLAIN, *ARMS, CONTROL):
                at = states == a
                if at.any():
                    d = described(p[at], kinds, top, plan) | {"category": r["category"], "answer divergence": float(far[at].mean()), "first-token divergence": float(np.array(r["first token"]["divergence"])[at].mean())}
                    if a in ARMS:
                        d["displacement"] = r["displacement"][a]
                    rows.setdefault(a, []).append(d)
            heats = [described(q[[i]], kinds, top, plan) | {"heat": h} for i, h in enumerate(plan["heats"])]
            for a in ARMS:
                rows[a][-1]["temperature with the same valid share"] = same_share(heats, rows[a][-1]["valid share"])
        if not rows:
            continue
        g = np.random.default_rng(seed)
        interval = lambda x: [round(float(v), 4) for v in (np.mean(x), *np.quantile(np.mean(np.asarray(x)[g.integers(0, len(x), (4000, len(x)))], 1), (0.025, 0.975)))]  # noqa: E731
        names = [n for n in rows[PLAIN][0] if n != "category"]
        table = {a: {n: interval([x[n] for x in v]) for n in [*names, *(["displacement", "temperature with the same valid share"] if a in ARMS else [])]} for a, v in rows.items()}
        gaps = {f"{a} - {b}": {n: interval([x[n] - y[n] for x, y in zip(rows[a], rows[b])]) for n in names} for a, b in ((BROAD, RANDOM), (KINDS, RANDOM), (KINDS, BROAD), (BROAD, PLAIN), (KINDS, PLAIN), (RANDOM, PLAIN))}
        gaps |= {f"{a} - temperature with the same valid share": {"expected different valid answers": interval([x["expected different valid answers"] - x["temperature with the same valid share"] for x in rows[a]])} for a in ARMS}
        control = table.get(CONTROL, {}).get("committed valid highest answer", [0])[0]
        out["levels"][str(level)] = {"categories": len(rows[PLAIN]), "values": table, "differences": gaps, "verdict": {a: verdict(table, gaps, a, plan, control) for a in (BROAD, KINDS)} if CONTROL in table else None, "rows": rows}
    return out


def same_share(heats: Sequence[Mapping], wanted: float) -> float:
    """Expected different valid answers of the unchanged encoder at the temperature that keeps the same valid share."""
    x = [h["valid share"] for h in heats]
    y = [h["expected different valid answers"] for h in heats]
    if wanted >= x[0]:
        return y[0]
    for i in range(1, len(x)):
        if x[i] <= wanted:
            w = (x[i - 1] - wanted) / max(x[i - 1] - x[i], 1e-9)
            return y[i - 1] + w * (y[i] - y[i - 1])
    return y[-1]


def verdict(table, gaps, arm: str, plan, control: float) -> str:
    rule, gap = plan["rule"], gaps[f"{arm} - {RANDOM}"]
    if control < rule["control"]:
        return "no statement, known answers do not pass"
    ratio = table[arm]["answer divergence"][0] / max(table[RANDOM]["answer divergence"][0], 1e-9)
    if gap["committed valid other answer"][1] <= 0:
        return "failure" if ratio >= 1 / rule["divergence_ratio"] else "no statement, weaker than the random directions"
    if ratio > rule["divergence_ratio"]:
        return "no statement, stronger than the random directions"
    several = gap["different committed valid answers"][1] > 0 and table[arm]["different committed valid answers"][0] >= rule["different"]
    kept = table[arm]["valid share"][0] >= rule["valid"] * table[PLAIN]["valid share"][0]
    return "success" if several and kept else "partial"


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
    entries, notes = relations.load(relations.ENTRIES), relations.load(args.out / "answers.json")
    if args.command == "blind":
        (args.out / "blind.txt").write_text("\n".join(blind(notes, entries)) + "\n", "utf-8")
        return 0
    label = read_labels(*((args.out / n).read_text("utf-8").splitlines() for n in ("blind.txt", "letters.txt")), entries)
    found = judge(notes, np.load(args.out / "scores.npz"), label, plan)
    (args.out / "score.json").write_text(json.dumps(found, indent=1, ensure_ascii=False) + "\n", "utf-8")
    print(json.dumps({k: v["verdict"] for k, v in found["levels"].items()}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
