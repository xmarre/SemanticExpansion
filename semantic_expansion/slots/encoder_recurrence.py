"""Continuous feedback through the encoder's own embedding matrix: does a weighted mean of token embeddings carry a seeded choice into the conditioning?

``measure``: the only step with the encoder, on the GPU. The seeded request, up to four feedback rows for each temperature, and the reading of these rows behind the prompt in the image template.
``read``: distances to the references and to complete names. CPU.
``blind`` and ``judge``: letters for new nearest kinds, then the values. CPU.
Known answers and codes serve as diagnosis and judgment only. No feedback row depends on them.
Protocol: ``docs/experiments/krea2-encoder-recurrence.md``.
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
from torch.nn import functional as F
from transformers import DynamicCache

from semantic_expansion import contract, generate
from semantic_expansion.slots import encoder_choice as choice
from semantic_expansion.slots import encoder_competition as competition
from semantic_expansion.slots import encoder_decisions as decisions
from semantic_expansion.slots import encoder_sites as sites
from semantic_expansion.slots import encoder_translation as before
from semantic_expansion.slots import learned_feedback, loop, relations, residual
from semantic_expansion.slots.selection import unit

PLAN = contract.ROOT / "experiments" / "encoder-recurrence.json"
FOLDER = contract.ROOT / "results" / "krea2-encoder-recurrence"
HARD, EXACT = "strongest token", "exact code of the answer"
OWN, FOUR, KNOWN = STOPS = ("own stop", "four rows", "length of the answer, oracle")
FORMS = (",", ", ")  # what stands between the prompt and the rows
MEASURES = ("highest weight", "effective tokens, entropy", "effective tokens, inverse participation", "cosine to the strongest token", "length against its tokens", "length against ordinary rows", "chance of the end")


def soft(t: float) -> str:
    return f"T = {t:g}"


def top_of(t: float) -> str:
    return f"T = {t:g}, only its strongest tokens"


# The feedback


class Basis:
    """The input embeddings, which are also the output matrix, without the end tokens and without rows that belong to no token."""

    def __init__(self, table: torch.Tensor, ends: torch.Tensor, known: int):
        self.table = table
        self.use = torch.ones(len(table), dtype=torch.bool, device=table.device)
        self.use[known:] = False
        self.use[ends] = False
        self.length = table.norm(dim=1)
        self.usual = float(self.length[self.use].median())

    def weights(self, logits: torch.Tensor, heat: float) -> torch.Tensor:
        return (logits / heat).masked_fill(~self.use, -torch.inf).softmax(-1)

    def row(self, p: torch.Tensor, scaled: bool = True) -> torch.Tensor:
        """The weighted mean. Scaled to the weighted mean length of its embeddings, because a mean of different directions is shorter."""
        x = p @ self.table
        return x * ((p @ self.length) / x.norm(dim=1).clamp_min(1e-6))[:, None] if scaled else x


class Loop(decisions.Reader):
    """Requests that read their own continuous output."""

    @torch.no_grad()
    def begin(self, ids: torch.Tensor, change: tuple) -> tuple[torch.Tensor, list]:
        """The final state of the last request row under a seeded change, and keys and values of the whole request."""

        def call(p, x):
            return (x.float() + change[1][..., None] * change[2][:, None]).to(x.dtype)

        hooks = self._points([change[0]], call)
        try:
            out = self.model(input_ids=ids, use_cache=True)
        finally:
            for h in hooks:
                h.remove()
        return out.last_hidden_state[:, -1], [(x.keys, x.values) for x in out.past_key_values.layers]

    @torch.no_grad()
    def feed(self, state: torch.Tensor, store: Sequence[tuple], basis: Basis, heat: float | None, rows: int, extra: Mapping[str, Callable] | None = None) -> dict:
        """``heat``: ``None`` feeds the strongest token alone. ``extra``: other rows from the same weights. They are read later and never fed back.
        ``stop``: rows before the end token is the strongest one, at most ``rows``. ``ended``: whether the end came within ``rows`` rows."""
        cache = DynamicCache()
        for i, (k, v) in enumerate(store):
            cache.update(k, v, i)
        size = len(state)
        fed, top, notes, states, others = [], [], [], [], defaultdict(list)
        stop, open_ = torch.full((size,), rows, device=self.device), torch.ones(size, dtype=torch.bool, device=self.device)
        for k in range(rows + 1):
            logits = self._logits(state)
            closing = torch.isin(logits.argmax(-1), self.ends)
            stop = torch.where(open_ & closing, k, stop)
            open_ = open_ & ~closing
            if k == rows:
                break
            end = logits.softmax(-1)[:, self.ends].sum(-1)
            best = logits.masked_fill(~basis.use, -torch.inf).argmax(-1)
            own = basis.table[best]
            if heat is None:
                row, note = own, torch.stack([torch.ones_like(end)] * 5 + [basis.length[best] / basis.usual, end], 1)
            else:
                p = basis.weights(logits, heat)
                row, plain = basis.row(p), basis.row(p, False)
                note = torch.stack([p.amax(-1), torch.exp(-(p * p.clamp_min(1e-20).log()).sum(-1)), 1 / p.square().sum(-1), F.cosine_similarity(plain, own, dim=1), plain.norm(dim=1) / (p @ basis.length), row.norm(dim=1) / basis.usual, end], 1)
                for name, make in (extra or {}).items():
                    others[name].append(make(p, best))
            fed.append(row)
            top.append(best)
            notes.append(note)
            states.append(state)
            out = self.model(inputs_embeds=row[:, None].to(self.model.embed_tokens.weight.dtype), past_key_values=cache, use_cache=True)
            state = out.last_hidden_state[:, -1]
        return {"rows": torch.stack(fed, 1), "top": torch.stack(top, 1), "notes": torch.stack(notes, 1), "states": torch.stack(states, 1).half(), "stop": stop, "ended": ~open_, **{k: torch.stack(v, 1) for k, v in others.items()}}


def without_strongest(basis: Basis) -> Callable:
    def make(p, best):
        rest = p.scatter(1, best[:, None], 0)
        return basis.row(rest / rest.sum(1, keepdim=True).clamp_min(1e-12))

    return make


def scrambled_rest(basis: Basis, seed: int) -> Callable:
    """The strongest token keeps its weight. All other weights move to random tokens, so the concentration stays the same."""
    use = basis.use.nonzero()[:, 0]
    target = use[torch.randperm(len(use), generator=torch.Generator().manual_seed(seed)).to(use.device)]

    def make(p, best):
        rest = p.scatter(1, best[:, None], 0)
        moved = torch.zeros_like(p)
        moved[:, target] = rest[:, use]
        # A weight that lands on the strongest token would make the row more concentrated
        lost = moved.gather(1, best[:, None])
        moved.scatter_(1, best[:, None], p.gather(1, best[:, None]))
        moved.scatter_add_(1, target[(torch.searchsorted(use, best) + 1) % len(use)][:, None], lost)
        return basis.row(moved)

    return make


class Reading:
    """Rows behind a prompt in the image template: 12 layers, fused states, codes for several numbers of rows."""

    def __init__(self, second: loop.SecondPass, code: decisions.Coder, form: str, batch: int):
        self.second, self.code, self.form, self.batch = second, code, form, batch

    @torch.no_grad()
    def __call__(self, prompts: Sequence[str], rows: torch.Tensor, counts: Mapping[str, torch.Tensor], keep: bool = False) -> dict:
        codes, pooled, taps = {k: [] for k in counts}, {k: [] for k in counts}, []
        for at in range(0, len(rows), self.batch):
            part = slice(at, at + self.batch)
            found = self.second.taps([p + self.form for p in prompts[part]], rows[part])
            state = self.second.fuse(found)
            for k, n in counts.items():
                n = n[part].clamp_min(1)
                real = (torch.arange(state.shape[1], device=state.device) < n.to(state.device)[:, None])[..., None]
                codes[k].append(self.code(state * real, n.cpu()))
                pooled[k].append(loop.Codes.pool((state - self.code.mean) / self.code.std * real, n.cpu()).half())
            if keep:
                taps.append(found.half())
        return {"codes": {k: torch.cat(v) for k, v in codes.items()}, "pooled": {k: torch.cat(v) for k, v in pooled.items()}, "taps": torch.cat(taps) if keep else None}


def calibrate(args, plan, second, code, basis, entries, refs, made, goal, names) -> tuple[str, dict]:
    """The better of two fixed places for the rows, on the encoder's own answers in training categories. The right codes are those of the usual spelling."""
    at = {(c, n): i for i, (c, n) in enumerate(goal["pairs"]) if int(goal["counts"][i]) > 0}
    all_ = [(c, tuple(t for t in row if t >= 0), at[c, decisions.spelled(a, names)]) for c, own, toks in zip(made["categories"], made["answers"], made["tokens"].tolist()) for a, row in zip(own, toks) if a and choice.plain(a) and (c, decisions.spelled(a, names)) in at]
    all_ = [x for x in dict.fromkeys(all_) if 0 < len(x[1]) <= plan["rows"]]
    some = random.Random(plan["seed"]).sample(all_, min(plan["check_answers"], len(all_)))
    rows, n = torch.zeros(len(some), plan["rows"], basis.table.shape[1], device=basis.table.device), torch.tensor([len(x[1]) for x in some])
    for i, x in enumerate(some):
        rows[i, : len(x[1])] = basis.table[list(x[1])]
    want = goal["codes"][torch.tensor([x[2] for x in some])].float().to(rows.device)
    kind = competition.nearest(want, refs)[0]
    table = {}
    for form in FORMS:
        y = Reading(second, code, form, plan["reading_batch"])([learned_feedback.wordings(entries[x[0]]["prompt"])[0] for x in some], rows, {OWN: n})["codes"][OWN]
        near, ratio = competition.nearest(y, refs)
        right = near == kind
        table[form] = {"answers": len(some), "nearest kind as for the usual spelling": round(float(right.float().mean()), 4), "and clear": round(float((right & (ratio <= args.old_plan["clear"])).float().mean()), 4), "cosine to the usual spelling": round(float((y * want).sum(1).mean()), 4)}
    return max(FORMS, key=lambda f: (table[f]["nearest kind as for the usual spelling"] + table[f]["and clear"], table[f]["cosine to the usual spelling"])), table


def measure(args, plan, entries, hidden: set[int]) -> int:
    clock, old_plan = choice.Clock(args.started or time.time(), args.seconds), args.old_plan
    if (args.out / "run.json").exists():
        raise SystemExit("this folder holds an earlier result")
    load = lambda folder, n: torch.load(folder / f"{n}.pt", weights_only=True, map_location="cpu")  # noqa: E731
    stored, saved, compression, made, goal = load(args.before, "prepared"), load(args.before, "seeded"), load(args.run, "compression"), load(args.run, "decisions"), load(args.run, "targets")
    judged = sorted(c for c in saved if c in set(before.groups_of(stored, entries, old_plan)[before.UNSEEN]))
    if (set(judged) | set(made["categories"])) & hidden:
        raise SystemExit("a reserved category would be read")
    result: dict = {"code": generate.code_state(contract.ROOT), "limit in seconds, from the start of the process": args.seconds, "stopped": None, "seconds": {}}

    def log(text: str) -> None:
        result["seconds"][text] = round(clock.elapsed(), 1)
        if args.device == "cuda":
            result["peak allocated gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
        (args.out / "run.json").write_text(json.dumps(result, indent=1) + "\n", "utf-8")
        print(f"{clock.elapsed():.0f} s: {text}", flush=True)

    log("started")
    encoder = args.reader(args)
    site, second, code = Loop(encoder.model, encoder.tokenizer), loop.SecondPass(encoder), decisions.Coder(compression, encoder.device)
    site.wording = sites.WORDINGS[old_plan["wording"]]
    table = site.table.float()
    known = len(encoder.tokenizer) if hasattr(encoder.tokenizer, "__len__") else len(table)
    basis, refs = Basis(table, site.ends, min(known, len(table))), stored["references"].float().to(table.device)
    result["embedding matrix"] = {"rows": len(table), "width": table.shape[1], "precision": str(encoder.model.embed_tokens.weight.dtype), "rows that belong to a token": min(known, len(table)), "end tokens, never part of a row": site.ends.tolist(), "median length of a row": round(basis.usual, 4), "setting for one shared matrix": getattr(encoder.model.config, "tie_word_embeddings", None), "own output matrix loaded": any("lm_head" in n for n, _ in encoder.model.named_parameters())}
    log("encoder loaded")
    names = {choice.plain(n): n for n in stored["kind names"][::-1]}
    form, result["place of the rows"] = calibrate(args, plan, second, code, basis, entries, refs, made, goal, names)
    result["chosen place"] = form
    log("place of the rows chosen on training categories")

    subset = set(random.Random(plan["seed"]).sample(judged, min(plan["subset_categories"], len(judged))))
    result["subset"] = sorted(subset)
    fixed, width, size = before.pushes(old_plan, table.shape[1]), table.shape[1], old_plan["seeds"] + 1
    zero = torch.zeros(1, width)
    extra = {"without the strongest token": without_strongest(basis), "other tokens replaced at random": scrambled_rest(basis, plan["seed"])}
    heats: list = [None, *plan["temperatures"]]
    got: dict = {h: {} for h in heats}
    for part in decisions.batches(site, judged, entries, size, plan["rows_in_a_batch"], plan["seed"]):
        ids, at = site.place([entries[c]["prompt"] for c in part])
        norm = site.norms(ids, at, old_plan["site"])
        delta = torch.cat([torch.cat([zero, fixed * saved[c]["strength"]]).to(site.device) * n for c, n in zip(part, norm)])
        state, store = site.begin(ids.repeat_interleave(size, 0), (old_plan["site"], at.repeat_interleave(size, 0), delta))
        inside = subset & set(part)
        for h in heats:
            more = {**(extra if h in plan["subset_temperatures"] else {}), **({"not scaled": lambda p, best: basis.row(p, False)} if h == plan["unscaled_temperature"] else {})} if h is not None and inside else None
            found = site.feed(state, store, basis, h, plan["rows"], more)
            for i, c in enumerate(part):
                got[h][c] = {k: v[i * size : (i + 1) * size].clone() for k, v in found.items() if c in inside or k not in (*extra, "not scaled")}
        del store, state
    log(f"feedback rows of {len(judged)} categories at {len(plan['temperatures'])} temperatures")
    whole = {h: {k: torch.cat([got[h][c][k] for c in judged]) for k in ("rows", "top", "notes", "states", "stop", "ended")} for h in heats}
    first = [learned_feedback.wordings(entries[c]["prompt"])[0] for c in judged for _ in range(size)]
    length = whole[None]["stop"]
    raw, save = {}, {}

    # Real tokens repeat often, so every different sequence of a category is read once
    reading = Reading(second, code, form, plan["reading_batch"])
    where, order, prompts, tokens = {}, {}, [], []
    for h in heats:
        spots = []
        for i, t in enumerate(whole[h]["top"].tolist()):
            key = (i // size, *t)
            if key not in order:
                order[key] = len(order)
                prompts.append(first[i])
                tokens.append(t)
            spots.append(order[key])
        where[h] = torch.tensor(spots, device=site.device)
    every = {str(n): torch.full((len(tokens),), n) for n in range(1, plan["rows"] + 1)}
    real = reading(prompts, table[torch.tensor(tokens, device=site.device)], every, keep=True)
    pick = lambda kind, h, n: torch.stack([real[kind][str(k)] for k in range(1, plan["rows"] + 1)])[n.clamp_min(1) - 1, where[h]]  # noqa: E731
    counts = lambda h: {OWN: whole[h]["stop"], FOUR: torch.full_like(length, plan["rows"]), KNOWN: length}  # noqa: E731
    for h in heats:
        for stop, n in counts(h).items():
            if h is None and stop == KNOWN:
                continue
            title = f"{HARD if h is None else top_of(h)}, {stop}"
            raw[title] = pick("codes", h, n).half().cpu()
            if stop == OWN:
                save[title] = pick("pooled", h, n).cpu()
    log(f"{len(tokens)} sequences of real tokens read behind the prompt")
    hard = real["taps"][where[None]]
    plain = real["taps"][where[None]].view(len(judged), size, *real["taps"].shape[1:])[:, :1].expand(-1, size, -1, -1, -1).flatten(0, 1)
    layers: dict = {}

    def compare(x: torch.Tensor, y: torch.Tensor, n: torch.Tensor) -> torch.Tensor:
        """Cosine at each of the 12 layers, mean over the rows of the answer."""
        real_ = (torch.arange(x.shape[1], device=x.device) < n.clamp_min(1)[:, None])[..., None]
        cos = torch.cat([F.cosine_similarity(a.float(), b.float(), dim=-1) for a, b in zip(x.split(512), y.split(512))])
        return ((cos * real_).sum(1) / real_.sum(1)).cpu()

    layers["code of the unchanged request against the seeded one, strongest tokens"] = compare(plain, hard, length)
    del plain
    for h in plan["temperatures"]:
        if clock.left() < 20:
            result["stopped"] = f"the time limit, before the reading at {soft(h)}"
            break
        found = reading(first, whole[h]["rows"], counts(h), keep=True)
        for stop in STOPS:
            raw[f"{soft(h)}, {stop}"] = found["codes"][stop].half().cpu()
        save[f"{soft(h)}, {OWN}"] = found["pooled"][OWN].cpu()
        layers[soft(h)] = compare(found["taps"], hard, length)
        del found
        log(f"rows at {soft(h)} read behind the prompt")
    del hard, real
    few = [c for c in judged if c in subset]
    at_few = torch.tensor([i for n, c in enumerate(judged) if c in subset for i in range(n * size, (n + 1) * size)])
    for h in plan["subset_temperatures"]:
        for name in (*extra, *(["not scaled"] if h == plan["unscaled_temperature"] else [])):
            if clock.left() < 14 or result["stopped"]:
                result["stopped"] = result["stopped"] or "the time limit, in the interventions"
                break
            y = reading([first[i] for i in at_few.tolist()], torch.cat([got[h][c][name] for c in few]), {OWN: whole[h]["stop"][at_few.to(site.device)]})["codes"][OWN]
            full = torch.zeros(len(first), y.shape[1], dtype=torch.float16)
            full[at_few] = y.half().cpu()
            raw[f"{soft(h)}, {name}"] = full
    log("interventions on the subset")
    torch.save({"categories": judged, "size": size, "codes": raw, "layers": layers, **{k: {HARD if h is None else soft(h): whole[h][k].cpu() for h in heats} for k in ("top", "notes", "stop", "ended")}}, args.out / "codes.pt")
    log("codes saved")
    if clock.left() > 8:
        torch.save(save, args.out / "pooled.pt")
    if clock.left() > 8:
        torch.save({k: {HARD if h is None else soft(h): whole[h][k].half().cpu() for h in heats} for k in ("rows", "states")}, args.out / "rows.pt")
    log("end")
    return 0


# From raw codes to small files


def read(args, plan, entries) -> dict:
    load = lambda folder, n: torch.load(folder / f"{n}.pt", weights_only=True, map_location="cpu")  # noqa: E731
    stored, saved, goal, got, compression = load(args.before, "prepared"), load(args.before, "seeded"), load(args.run, "targets"), load(args.out, "codes"), load(args.run, "compression")
    known, names, refs = before.Known(stored, entries), {choice.plain(n): n for n in stored["kind names"][::-1]}, stored["references"].float()
    at = {(c, n): i for i, (c, n) in enumerate(goal["pairs"]) if int(goal["counts"][i]) > 0}
    judged, size = got["categories"], got["size"]
    text = args.words(args)
    truth = [[at.get((c, decisions.spelled(a, names))) if a != "<unfinished>" else None for a, _ in saved[c]["answers"]] for c in judged]
    flat = torch.tensor([-1 if t is None else t for row in truth for t in row])
    aim = torch.where(flat[:, None] >= 0, goal["codes"][flat.clamp_min(0)].float(), torch.zeros(()))
    answers = [known.find(a, c) for c in judged for a, _ in saved[c]["answers"]]
    notes, sims = {}, {}
    for title, y in {EXACT: aim, **got["codes"]}.items():
        y = y.float()
        there = y.norm(dim=1) > 0
        where, ratio = competition.nearest(y, refs)
        near, cos = unit(y) @ refs.T, F.cosine_similarity(y, aim, dim=1)
        for n, c in enumerate(judged):
            part = slice(n * size, (n + 1) * size)
            if title != EXACT and not bool(there[part].any()):
                continue
            some = sorted({k for k in answers[part] if k is not None} | known.stored[c])
            notes.setdefault(str(c), {})[title] = {"nearest": where[part].tolist(), "ratio": [round(v, 4) for v in ratio[part].tolist()], "rank": [None if k is None else int((v > v[k]).sum()) for v, k in zip(near[part], answers[part])], "cosine": [round(v, 4) if t is not None else None for v, t in zip(cos[part].tolist(), truth[n])], "length": [round(v, 3) for v in y[part].norm(dim=1).tolist()]}
            sims[f"{c}/{title}"] = near[part][:, some].half().numpy()
    (args.out / "read.json").write_text(json.dumps(notes, separators=(",", ":")) + "\n", "utf-8")
    np.savez_compressed(args.out / "near.npz", **sims)

    # The rows themselves
    said = {}
    for form in got["top"]:
        rows = [[t for t in row[:n]] for row, n in zip(got["top"][form].tolist(), got["stop"][form].tolist())]
        said[form] = [text.decode(r) for r in rows]
    hard = [choice.plain(x) for x in said[HARD]]
    own = [choice.plain(a) for c in judged for a, _ in saved[c]["answers"]]
    lengths = [len(text(a).input_ids) if a != "<unfinished>" else 99 for c in judged for a, _ in saved[c]["answers"]]
    result = {"the strongest tokens repeat the saved answer": round(float(np.mean([a == b for a, b, n in zip(hard, own, lengths) if n <= plan["rows"]])), 4), "forms": {}}
    for form in got["top"]:
        v, stop = got["notes"][form].float(), got["stop"][form]
        table = {}
        for k in range(plan["rows"]):
            use = stop > k
            table[f"row {k + 1}"] = {"rows": int(use.sum()), **{m: [round(float(q), 4) for q in torch.quantile(v[use, k, i], torch.tensor([0.1, 0.5, 0.9]))] for i, m in enumerate(MEASURES)}} if int(use.sum()) else {"rows": 0}
        result["forms"][form] = {"strongest tokens spell the same answer as the strongest-token loop": round(float(np.mean([choice.plain(a) == b for a, b in zip(said[form], hard)])), 4), "no row at all, the end is first": round(float((stop == 0).float().mean()), 4), "stopped by itself within four rows": round(float(got["ended"][form].float().mean()), 4), "rows used, share of 1 / 2 / 3 / 4": [round(float((stop == n).float().mean()), 4) for n in range(1, 5)], "same number of rows as the strongest-token loop": round(float((stop == got["stop"][HARD]).float().mean()), 4), "rows, quantiles 10 / 50 / 90%": table}
    changed = torch.tensor([a != b for a, b in zip(own, [own[i // size * size] for i in range(len(own))])])
    result["cosine to the rows of the strongest tokens at the 12 layers"] = {k: {"answer changed": [round(float(x), 4) for x in v[changed].mean(0)], "answer kept": [round(float(x), 4) for x in v[~changed].mean(0)]} for k, v in got["layers"].items()}

    # Before and after the 512 values: is the own answer the nearest among all answers of the category?
    if (args.out / "pooled.pt").exists():
        pooled, ends = load(args.out, "pooled"), torch.cumsum(torch.tensor([int(n) for n in goal["counts"] if int(n) > 0]), 0)
        start = dict(zip([i for i, n in enumerate(goal["counts"].tolist()) if n > 0], [0, *ends.tolist()[:-1]]))
        table = {}
        for title, x in pooled.items():
            by = {"before": defaultdict(list), "after": defaultdict(list), "chance": defaultdict(list)}
            for n, c in enumerate(judged):
                mine = sorted({t for t in truth[n] if t is not None})
                rows = [i for i, t in enumerate(truth[n]) if i and t is not None and t != truth[n][0]]
                if len(mine) < 2 or not rows:
                    continue
                count = goal["counts"][mine]
                full = torch.zeros(len(mine), int(count.max()), goal["states"].shape[1])
                for j, t in enumerate(mine):
                    full[j, : count[j]] = goal["states"][start[t] : start[t] + int(count[j])].float()
                real = (torch.arange(full.shape[1]) < count[:, None])[..., None]
                aims = loop.Codes.pool((full - compression["state mean"].cpu()) / compression["state std"].cpu() * real, count)
                there, code = x[[n * size + i for i in rows]].float(), got["codes"][title][[n * size + i for i in rows]].float()
                right = torch.tensor([mine.index(truth[n][i]) for i in rows])
                by["before"][c] = (torch.cdist(there, aims).argmin(1) == right).float().tolist()
                by["after"][c] = ((code @ goal["codes"][mine].float().T).argmax(1) == right).float().tolist()
                by["chance"][c] = [1 / len(mine)]
            table[title] = {k: [*sites.interval([float(np.mean(v)) for v in d.values()]), len(d)] for k, d in by.items()}
        result["own changed answer is the nearest of all answers of its category, before and after the 512 values"] = table
    (args.out / "lengths.json").write_text(json.dumps({"tokens of the answer": lengths, "stop": {k: v.tolist() for k, v in got["stop"].items()}, "highest weight of the first row": {k: [round(x, 3) for x in v[:, 0, 0].tolist()] for k, v in got["notes"].items()}, "effective tokens of the first row": {k: [round(x, 2) for x in v[:, 0, 1].tolist()] for k, v in got["notes"].items()}}) + "\n", "utf-8")
    (args.out / "said.json").write_text(json.dumps(said, ensure_ascii=False) + "\n", "utf-8")
    (args.out / "rows.json").write_text(json.dumps(result, indent=1) + "\n", "utf-8")
    return result


# Judgment


def label_of(out: Path, entries) -> Callable:
    old, names, new, at = competition.label_of(competition.FOLDER, entries), json.loads((before.FOLDER / "kinds.json").read_text("utf-8")), {}, {}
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


def primary(plan) -> list[str]:
    return [f"{HARD}, {OWN}", *(f"{soft(t)}, {OWN}" for t in plan["temperatures"])]


def blind(out: Path, plan, entries) -> list[str]:
    names, codes = json.loads((before.FOLDER / "kinds.json").read_text("utf-8")), json.loads((out / "read.json").read_text("utf-8"))
    valid, texts = label_of(out, entries), defaultdict(set)
    for c in map(int, codes):
        for a in primary(plan):
            texts[c] |= {names[k] for k in codes[str(c)].get(a, {"nearest": []})["nearest"] if valid(c, names[k], None)[0] == "?"}
    return choice.blind([{"category": c, "answers": sorted(v), "drawn": {}} for c, v in texts.items() if v], entries, plan["seed"])


def groups(notes, arms: Sequence[str], valid, lengths: Mapping, size: int, names, clear: float, rows: int) -> dict:
    """All seeds with a valid answer and a reference: exact, and exact and clear, by the length of the answer, its first token and the mixing of the first row."""
    out = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for n, r in enumerate(notes):
        c = r["category"]
        kind = [valid(c, a, k) for (a, _), k in zip(r["answers"], r["kinds"])]
        own = [i for i in range(1, size) if kind[i][0] == "V" and kind[i][1] is not None]
        shared = {i for i in own if any(r["first"][i] == r["first"][j] and kind[i][1] != kind[j][1] for j in own)}
        for a in arms:
            e, form = r["codes"][a], a.split(", ")[0]
            for i in own:
                spot, count = n * size + i, lengths["tokens of the answer"][n * size + i]
                exact = e["nearest"][i] == kind[i][1]
                value = (exact, exact and e["ratio"][i] <= clear)
                mix = lengths["effective tokens of the first row"].get(form, [1] * (spot + 1))[spot]
                for g in ("all", "one token" if count == 1 else f"two to {rows} tokens" if count <= rows else "more tokens than rows", *(["shares its first token with another answer"] if i in shared else []), "first row mixes " + ("under 1.5" if mix < 1.5 else "1.5 to 4" if mix < 4 else "4 to 20" if mix < 20 else "over 20") + " tokens"):
                    out[a][g][c].append(value)
    return {a: {g: {"exact": sites.interval([float(np.mean([x[0] for x in v])) for v in by.values()]), "exact and clear": sites.interval([float(np.mean([x[1] for x in v])) for v in by.values()]), "seeds": sum(map(len, by.values())), "categories": len(by)} for g, by in d.items()} for a, d in out.items()}


def verdict(value: Mapping, gap: Callable, mixing: Mapping[str, float], plan) -> dict:
    """``mixing``: median effective tokens of the first row, for changed confident choices."""
    rule, key = plan["rule"], "exact and clear, all"
    hard = value[f"{HARD}, {OWN}"][key][0]
    works = {t: value[f"{soft(t)}, {OWN}"][key][0] >= max(rule["exact_and_clear"], rule["share_of_strongest"] * hard) for t in plan["temperatures"]}
    wide = {t: mixing[soft(t)] >= rule["mixing"] for t in plan["temperatures"]}
    if any(works[t] and wide[t] for t in works):
        found = "distributed feedback gives clear and exact codes"
    elif any(works.values()):
        found = "only feedback near one token gives clear and exact codes"
    else:
        found = "no temperature gives clear and exact codes" + (", the strongest token does" if hard >= rule["exact_and_clear"] else ", nor does the strongest token")
    adds = {soft(t): "yes" if any(gap(f"{soft(t)}, {OWN}", f"{top_of(t)}, {OWN}").get(k, [0, 0])[1] > 0 for k in (key, "exact, all", "both followed, all")) else "not shown" for t in plan["temperatures"]}
    return {"feedback": found, "works": {soft(t): v for t, v in works.items()}, "median effective tokens of the first row, changed confident choices": mixing, "secondary tokens add something beyond the strongest": adds}


def judge(out: Path, plan, entries, old_plan) -> dict:
    load = lambda folder, n: json.loads((folder / n).read_text("utf-8"))  # noqa: E731
    names, old, codes, lengths, run, seen, last = load(before.FOLDER, "kinds.json"), load(before.FOLDER, "seeded.json"), load(out, "read.json"), load(out, "lengths.json"), load(out, "run.json"), load(competition.FOLDER, "seen.json"), load(competition.FOLDER, "codes.json")
    old_run = competition.chosen(load(competition.FOLDER, "run.json"))[competition.TOKEN]
    near, valid = dict(np.load(competition.FOLDER / "near.npz")) | dict(np.load(out / "near.npz")), label_of(out, entries)
    by, size = {r["category"]: r for r in old}, old_plan["seeds"] + 1
    trained, looked = ({tuple(x.split(" ")) for x in seen[k]} for k in ("training", "development"))
    order = sorted(map(int, codes))
    everywhere = [a for a in codes[str(order[0])] if all(a in codes[str(c)] for c in order)]
    notes = [{**by[c], "codes": {old_run: last[str(c)][old_run]} | {a: codes[str(c)][a] for a in everywhere}} for c in order]
    parts = competition.strata(notes, near, valid, trained, looked, names, old_plan)
    gap, value = parts.pop("gap"), parts["values, last number: categories"]
    full = before.judge_seeded([{**r, "codes": {a: r["codes"][a] for a in (*primary(plan), EXACT)}} for r in notes], near, names, old_plan, f"{HARD}, {OWN}", valid)
    mixing = {}
    for t in plan["temperatures"]:
        v = []
        for n, r in enumerate(notes):
            v += [lengths["effective tokens of the first row"][soft(t)][n * size + i] for i in range(1, size) if r["answers"][i][1] >= old_plan["committed"] and choice.plain(r["answers"][i][0]) != choice.plain(r["answers"][0][0])]
        mixing[soft(t)] = round(float(np.median(v)), 2)
    few = [{**by[c], "codes": codes[str(c)]} for c in run["subset"] if str(c) in codes]
    spots = [i for n, c in enumerate(order) if c in set(run["subset"]) for i in range(n * size, (n + 1) * size)]
    cut = {k: [v[i] for i in spots] if isinstance(v, list) else {f: [x[i] for i in spots] for f, x in v.items()} for k, v in lengths.items()}
    tested = [a for a in few[0]["codes"] if all(a in r["codes"] for r in few) and (a in primary(plan) or a.endswith((f"strongest tokens, {OWN}", "strongest token", "at random", "not scaled")))]
    pairs = [(f"{soft(t)}, {OWN}", f"{top_of(t)}, {OWN}") for t in plan["temperatures"]] + [(f"{soft(t)}, {OWN}", f"{HARD}, {OWN}") for t in plan["temperatures"]] + [(f"{f}, {FOUR}", f"{f}, {OWN}") for f in (HARD, *map(soft, plan["temperatures"]))] + [(f"{HARD}, {OWN}", EXACT)]
    return {
        "verdict": verdict(value, gap, mixing, plan), "strata": parts, "differences": {f"{a} minus {b}": gap(a, b) for a, b in pairs}, "main": full,
        "all valid answers": groups(notes, everywhere, valid, lengths, size, names, old_plan["clear"], plan["rows"]), "interventions, subset": {"categories": len(few), "values": groups(few, tested, valid, cut, size, names, old_plan["clear"], plan["rows"])},
    }  # fmt: skip


def words(args):
    """The tokenizer alone, for the CPU steps."""
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("measure", "read", "blind", "judge"))
    parser.add_argument("--before", type=Path, help="run folder of the translation test")
    parser.add_argument("--run", type=Path, help="run folder with the encoder's own choices")
    for name in ("weights", "text-encoder", "tokenizer"):
        parser.add_argument(f"--{name}", type=Path)
    parser.add_argument("--out", type=Path, default=FOLDER)
    parser.add_argument("--seconds", type=float, default=110, help="limit from the start of the process, loading included")
    parser.add_argument("--started", type=float, help="time at which the process was started, in seconds since 1970")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args(argv)
    args.reader, args.words, args.old_plan = learned_feedback.load_encoder, words, json.loads(before.PLAN.read_text("utf-8"))
    args.out.mkdir(parents=True, exist_ok=True)
    plan, entries = json.loads(PLAN.read_text("utf-8")), relations.load(relations.ENTRIES)
    if args.command == "measure":
        return measure(args, plan, entries, residual.reserved(entries))
    if args.command == "read":
        read(args, plan, entries)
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
