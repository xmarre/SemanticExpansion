"""Feed the frozen text encoder's own choice back as a continuous input vector, and read what the second pass makes of it.

The state before a choice holds a distribution over kinds. Several forms turn it into one or more input vectors. The
encoder reads these vectors as new rows. The rows are then judged as conditioning for Krea 2, and by questions to the
encoder itself. No image is generated and nothing is trained by gradients.

``hard`` feeds sampled tokens. That is prompt expansion and serves as the reference. The ``map`` forms never use the
vocabulary to build a vector. Names, questions and nearest tokens are diagnostics only.
Order: ``prepare`` (no GPU), ``run``, ``judge`` with labels. Protocol: ``docs/experiments/krea2-continuous-feedback.md``.
"""

from __future__ import annotations

import time

STARTED = time.monotonic()

import argparse  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import re  # noqa: E402
import sys  # noqa: E402
from collections import Counter, defaultdict  # noqa: E402
from collections.abc import Callable, Mapping, Sequence  # noqa: E402
from dataclasses import dataclass, field  # noqa: E402
from pathlib import Path  # noqa: E402

import torch  # noqa: E402

from semantic_expansion import contract, generate  # noqa: E402
from semantic_expansion.backends import krea2  # noqa: E402
from semantic_expansion.slots import inventory, knowledge, train, transfer  # noqa: E402
from semantic_expansion.slots.evaluate import sign_test  # noqa: E402
from semantic_expansion.slots.objective import cosine_cost  # noqa: E402

SEEDS, ROWS, ANSWER_TOKENS, LINKS, CHAIN_SEEDS = 16, 4, 8, 4, 8
# Random numbers for each draw. More than the rows of any fitted matrix.
WIDTH = 20_000
KREA, TURN, USER = krea2.TextEncoder.PREFIX, krea2.TextEncoder.SUFFIX, "<|im_end|>\n<|im_start|>user\n"
# The layer whose input is shifted, and the state that the output matrix reads.
EARLIER, LAST = 26, "last"


@dataclass(frozen=True)
class Request:
    """``head`` stands before the rows. ``announced`` names a kind first, so that the next words are known."""

    head: str
    announced: str
    joint: str
    close: str
    capital: bool = False


REQUESTS = {
    "place": Request(KREA + "{p}, specifically a", KREA + "One kind is {n}. {p}, specifically a", " ", ". "),
    "ask": Request(KREA + knowledge.ASK.replace("{}", "{p}") + TURN, KREA + "The right answer is {n}. " + knowledge.ASK.replace("{}", "{p}") + TURN,
                   "", USER, True),
}  # fmt: skip
QUESTIONS = {
    "kind": 'Which specific kind is named directly before this question? Answer with the name only, or with "none" if no specific kind is named.',
    "repeat": "Repeat the last words before this sentence. Answer with these words only.",
    "member": 'Category: {p}. Which member of this category was mentioned last? Answer with the name only, or with "none".',
}
MEMBER = "Is the thing mentioned last a specific member of this category: {p}? Answer yes or no."
END = re.compile(r"\s*([,.;:()]|<\|)|\s*\n")
# Form, and the strength of its noise: temperature for ``soft``, multiple of the natural deviation for ``map``.
FORMS = {
    "hard": ("hard", None, None), "mean": ("mean", None, None),
    **{f"soft-{t}": ("soft", None, t) for t in (0.25, 0.5, 1.0)},
    "map": ("map", None, 0.0), **{f"map-{site}-{a}": ("map", site, a) for site in (LAST, EARLIER) for a in (1.0, 2.0)},
    "random": ("random", None, None),
}  # fmt: skip
CHAINS = ("hard", "soft-0.5", "map", f"map-{LAST}-1.0")
SINGLE = ("mean", "map")
LIMITS = {"rate": 0.25, "identities": 3, "alpha": 0.05, "share_of_reference": 0.5, "token_like": 0.8, "reads": 0.8, "rejects": 0.8}


def vocabulary(tokenizer, size: int) -> list[str]:
    """Text of every row of the input table. Rows without a token are empty."""
    return [tokenizer.decode([i]) or "" for i in range(size)]


def groups_of(lengths: Sequence[int], tokens: int = 16384) -> list[list[int]]:
    """Positions with equal length, in batches of limited size. Padding would change the states."""
    found = defaultdict(list)
    for i, n in enumerate(lengths):
        found[n].append(i)
    return [ids[k : k + size] for n, ids in sorted(found.items()) for size in [max(tokens // max(n, 1), 1)] for k in range(0, len(ids), size)]


class Reader:
    """The frozen encoder, driven by input vectors."""

    def __init__(self, encoder: train.Encoder):
        self.encoder, self.model, self.tokenizer = encoder, encoder.model, encoder.tokenizer
        self.weight = self.model.embed_tokens.weight.detach()
        self.table = self.weight.float()
        self.unit = torch.nn.functional.normalize(self.table, dim=-1)
        words = vocabulary(self.tokenizer, len(self.table))
        self.words, device = words, self.table.device
        self.ends = torch.tensor([bool(END.match(w)) for w in words], device=device)
        self.usable = torch.tensor([bool(w.strip()) for w in words], device=device)
        self.lengths = self.table[self.usable].norm(dim=-1).sort().values

    def ids(self, text: str) -> list[int]:
        return list(self.tokenizer(text).input_ids)

    def embed(self, text: str) -> torch.Tensor:
        return self.weight[self.ids(text)].float() if text else self.table[:0]

    def after(self, head: str, tail: str) -> list[int]:
        """Token ids of ``tail`` after ``head``."""
        before, full = self.ids(head), self.ids(head + tail)
        if full[: len(before)] != before:
            raise ValueError(f"{tail!r} changes the tokens before it")
        return full[len(before) :]

    @torch.no_grad()
    def _batches(self, rows: Sequence[torch.Tensor], keep: int = 1):
        """Batches of equal length. The rows that all sequences share are read once, but never the last ``keep`` rows."""
        from transformers import DynamicCache

        shared = max(min(len(r) for r in rows) - keep, 0) if len(rows) > 1 else 0
        for k in range(0, len(rows), 256):
            if shared:
                equal = (torch.stack([r[:shared] for r in rows[k : k + 256]]) == rows[0][:shared]).flatten(2).all(-1).all(0)
                shared = shared if equal.all() else int((~equal).nonzero()[0])
        start = self.model(inputs_embeds=rows[0][None, :shared].to(self.weight.dtype), use_cache=True).past_key_values.layers if shared else ()
        for ids in groups_of([len(r) - shared for r in rows]):
            cache = DynamicCache()
            for i, layer in enumerate(start):
                cache.update(layer.keys.expand(len(ids), -1, -1, -1), layer.values.expand(len(ids), -1, -1, -1), i)
            yield ids, torch.stack([rows[i][shared:] for i in ids]).to(self.weight.dtype), cache

    @torch.no_grad()
    def before(self, rows: Sequence[torch.Tensor], shift: torch.Tensor | None = None, layer: int | None = None) -> torch.Tensor:
        """State at the last position, as the output matrix reads it. ``shift`` is added to the input of ``layer`` there."""
        out = torch.empty(len(rows), self.table.shape[1], device=self.table.device)
        for ids, x, cache in self._batches(rows):

            def moved(_module, args, ids=ids):
                state = args[0].clone()
                state[:, -1] += shift[ids].to(state)
                return (state, *args[1:])

            hook = self.model.layers[layer].register_forward_pre_hook(moved) if layer is not None else None
            try:
                out[ids] = self.model(inputs_embeds=x, past_key_values=cache, use_cache=True).last_hidden_state[:, -1].float()
            finally:
                if hook:
                    hook.remove()
        return out

    @torch.no_grad()
    def states(self, rows: Sequence[torch.Tensor], count: Sequence[int]) -> list[torch.Tensor]:
        """The 12 taps of the last ``count`` rows of each sequence."""
        return [taps for taps, _ in self.tail(rows, count)]

    @torch.no_grad()
    def tail(self, rows: Sequence[torch.Tensor], count: Sequence[int]) -> list[tuple[torch.Tensor, torch.Tensor]]:
        """The 12 taps of the last ``count`` rows, and their states as the output matrix reads them."""
        out: list = [None] * len(rows)
        for ids, x, cache in self._batches(rows, max(count)):
            result = self.model(inputs_embeds=x, past_key_values=cache, use_cache=True, output_hidden_states=True)
            most = max(count[i] for i in ids)
            taps = torch.stack([result.hidden_states[i][:, -most:] for i in krea2.TAP_LAYERS], 2)
            for i, t, last in zip(ids, taps, result.last_hidden_state[:, -most:]):
                out[i] = t[most - count[i] :].clone(), last[most - count[i] :].float()
        return out

    def logits(self, state: torch.Tensor) -> torch.Tensor:
        return state.float() @ self.table.T

    @torch.no_grad()
    def answers(self, rows: Sequence[torch.Tensor], steps: int = ANSWER_TOKENS) -> list[dict]:
        """The most likely answer, its probability up to its end, and the entropy of its first token."""
        out: list = [None] * len(rows)
        for ids, x, cache in self._batches(rows):
            feed, chosen, logs, entropy = {"inputs_embeds": x}, [], [], None
            ended = torch.zeros(len(ids), dtype=torch.bool, device=x.device)
            for _ in range(steps):
                result = self.model(**feed, past_key_values=cache, use_cache=True)
                cache = result.past_key_values
                log = self.logits(result.last_hidden_state[:, -1]).log_softmax(-1)
                if entropy is None:
                    entropy = -(log.exp() * log).sum(-1)
                best, token = log.max(-1)
                chosen.append(token)
                logs.append(torch.where(ended, 0.0, best))
                ended |= self.ends[token]
                if ended.all():
                    break
                feed = {"input_ids": token[:, None]}
            tokens, total = torch.stack(chosen, 1).tolist(), torch.stack(logs, 1).sum(1).exp().tolist()
            for i, row, p, h in zip(ids, tokens, total, entropy.tolist()):
                out[i] = {"text": self.tokenizer.decode(row), "p": p, "entropy": h}
        return out

    def ask(self, rows: Sequence[torch.Tensor], request: Request, prompt: str, questions: Sequence[str]) -> list[dict]:
        """Ask about the rows at the end of each sequence. The states of the rows do not change, by causality."""
        found: list[dict] = [{} for _ in rows]
        for q in questions:
            tail = self.embed(request.close + QUESTIONS[q].format(p=prompt) + TURN)
            for one, a in zip(found, self.answers([torch.cat([r, tail]) for r in rows])):
                one[q] = {**a, "text": clean(a["text"])}
        return found

    def member(self, rows: Sequence[torch.Tensor], request: Request, prompt: str) -> list[float]:
        """Probability of ``yes`` against ``no``."""
        tail = self.embed(request.close + MEMBER.format(p=prompt) + TURN)
        p = self.logits(self.before([torch.cat([r, tail]) for r in rows])).softmax(-1)
        yes, no = (p[:, sorted({self.ids(w)[0] for w in words})].sum(-1) for words in (("Yes", "yes"), ("No", "no")))
        return (yes / (yes + no).clamp_min(1e-12)).tolist()

    def nearest(self, vectors: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Nearest vocabulary entry by cosine, and the cosine."""
        found = [(torch.nn.functional.normalize(v.float(), dim=-1) @ self.unit.T).masked_fill(~self.usable, -2).max(-1) for v in vectors.split(512)]
        return torch.cat([f.indices for f in found]), torch.cat([f.values for f in found])

    def length_rank(self, vectors: torch.Tensor) -> torch.Tensor:
        return torch.searchsorted(self.lengths, vectors.float().norm(dim=-1).contiguous()) / len(self.lengths)


def clean(answer: str) -> str:
    """The first phrase of an answer. A repeated request is removed, and ``none`` counts as no answer."""
    text = answer.split("<|", 1)[0]
    text = re.split(r"\bspecifically\b", text)[-1]
    found = knowledge.phrase(text)
    return "" if found in ("none", "no specific kind") else found


def same(a: str, b: str) -> bool:
    return bool(a) and inventory.singular(inventory.words(a)) == inventory.singular(inventory.words(b))


# The linear map


@dataclass
class Map:
    """``vector = target_mean + W (state - state_mean)``, brought to the usual length of a name token."""

    state_mean: torch.Tensor
    target_mean: torch.Tensor
    weight: torch.Tensor
    length: float
    # Centered states before the first word of a known name, and the same at the input of ``EARLIER``. One matrix for each request.
    deviations: dict[tuple[str, object], torch.Tensor] = field(default_factory=dict)
    targets: torch.Tensor | None = None

    def __call__(self, state: torch.Tensor) -> torch.Tensor:
        y = self.target_mean + (state.float() - self.state_mean) @ self.weight
        return y / y.norm(dim=-1, keepdim=True).clamp_min(1e-9) * self.length

    def shift(self, request: str, site, noise: torch.Tensor) -> torch.Tensor:
        """Gaussian shifts with the covariance of the training deviations. ``noise`` is ``(draws, any fixed width)``."""
        d = self.deviations[request, site]
        if noise.shape[1] < len(d):
            raise ValueError(f"{len(d)} deviations need as many random numbers, got {noise.shape[1]}")
        return noise[:, : len(d)].to(d) @ d / math.sqrt(len(d))

    def random(self, noise: torch.Tensor) -> torch.Tensor:
        """Vectors with mean, covariance and length of the training targets, without any relation to the prompt."""
        d = self.targets - self.target_mean
        if noise.shape[1] < len(d):
            raise ValueError(f"{len(d)} targets need as many random numbers, got {noise.shape[1]}")
        y = self.target_mean + noise[:, : len(d)].to(d) @ d / math.sqrt(len(d))
        return y / y.norm(dim=-1, keepdim=True) * self.length


def ridge(x: torch.Tensor, y: torch.Tensor, weight: float) -> tuple[torch.Tensor, dict]:
    """Solve for centered data. ``weight`` is relative to the mean diagonal of the covariance."""
    gram = x.double().T @ x.double()
    values, vectors = torch.linalg.eigh(gram)
    values = values.clamp_min(0)
    add = weight * float(gram.diagonal().mean())
    solution = vectors @ ((vectors.T @ (x.double().T @ y.double())) / (values + add)[:, None])
    return solution.float(), {
        "weight": weight, "rows": len(x), "effective_rank": float((values / (values + add)).sum()),
        "condition": float((values.max() + add) / (values.min() + add)), "condition_without_ridge": float(values.max() / values.min().clamp_min(1e-30)),
        "participation_ratio": float(values.sum().square() / values.square().sum()),
    }  # fmt: skip


def known_pairs(reader: Reader, categories: Sequence[tuple[str, Sequence[str]]], request: Request) -> dict:
    """States before each token of an announced name, with the input vector of that token as the target."""
    sequences, tokens, where = [], [], []
    for c, (prompt, names) in enumerate(categories):
        for name in names:
            head = request.announced.format(p=prompt, n=name)
            ids = reader.after(head, request.joint + (name[0].upper() + name[1:] if request.capital else name))
            sequences.append(torch.cat([reader.embed(head), reader.table[ids]]))
            tokens.append(ids)
            where += [(c, name, k, len(ids)) for k in range(len(ids))]
    # The state before a token stands one row earlier. The last token itself needs no pass.
    found = reader.tail([x[:-1] for x in sequences], [len(ids) for ids in tokens])
    states, early = torch.cat([last for _, last in found]), torch.cat([taps[:, krea2.TAP_LAYERS.index(EARLIER)] for taps, _ in found]).float()
    token = torch.tensor([t for ids in tokens for t in ids], device=states.device)
    p = [reader.logits(s).softmax(-1).gather(1, t[:, None]) for s, t in zip(states.split(256), token.split(256))]
    return {"states": states, "earlier": early, "targets": reader.table[token], "tokens": token, "where": where, "announced_probability": float(torch.cat(p).mean())}


def quality(reader: Reader, fitted: Map, pairs: Mapping, seen: set[int] | None = None) -> dict:
    """Does the map give the vector of the right token when the next token is known?"""
    made = fitted(pairs["states"])
    centered = torch.nn.functional.cosine_similarity(made - fitted.target_mean, pairs["targets"] - fitted.target_mean)
    right = reader.nearest(made)[0] == pairs["tokens"]
    out = {"cosine": float(centered.mean()), "nearest_token_is_right": float(right.float().mean()), "rows": len(made)}
    if seen is not None:
        known = torch.tensor([int(t) in seen for t in pairs["tokens"]], device=right.device)
        out |= {f"nearest_token_is_right_{k}": float(right[m].float().mean()) if m.any() else None for k, m in (("seen", known), ("unseen", ~known))}
        out["tokens_seen_in_fit"] = float(known.float().mean())
    return out


def fit(reader: Reader, training: Sequence[tuple[str, Sequence[str]]], grid: Sequence[float] = (1e-4, 1e-3, 1e-2, 1e-1, 1.0)) -> tuple[Map, dict]:
    """Fit on announced names of training categories. Every fifth category selects the ridge weight."""
    pairs = {r: known_pairs(reader, training, request) for r, request in REQUESTS.items()}
    x, y, token = (torch.cat([p[k] for p in pairs.values()]) for k in ("states", "targets", "tokens"))
    category = torch.tensor([w[0] for p in pairs.values() for w in p["where"]], device=x.device)
    held = category % 5 == 0

    def solve(chosen: torch.Tensor, weight: float) -> tuple[Map, dict]:
        mx, my = x[chosen].mean(0), y[chosen].mean(0)
        w, facts = ridge(x[chosen] - mx, y[chosen] - my, weight)
        return Map(mx, my, w, float(y[chosen].norm(dim=-1).median())), facts

    report: dict = {"grid": {}, "announced_probability": {r: p["announced_probability"] for r, p in pairs.items()}, "different_tokens": len(token.unique())}
    for weight in grid:
        fitted, _ = solve(~held, weight)
        report["grid"][str(weight)] = quality(reader, fitted, {"states": x[held], "targets": y[held], "tokens": token[held]})
    best = max(grid, key=lambda w: report["grid"][str(w)]["cosine"])
    fitted, report["solution"] = solve(torch.ones_like(held), best)
    fitted.targets = y
    report["training"] = quality(reader, fitted, {"states": x, "targets": y, "tokens": token})
    for r, p in pairs.items():
        first = [i for i, w in enumerate(p["where"]) if w[2] == 0]
        own = torch.tensor([p["where"][i][0] for i in first], device=x.device)
        for site, states in ((LAST, p["states"][first]), (EARLIER, p["earlier"][first])):
            centered = torch.cat([states[own == c] - states[own == c].mean(0) for c in own.unique()])
            fitted.deviations[r, site] = centered
            report.setdefault("deviation_length", {})[f"{r}.{site}"] = float(centered.norm(dim=-1).mean() / states.norm(dim=-1).mean())
    return fitted, report


# Feedback


def weights_of(logits: torch.Tensor, kind: str, strength: float | None, noise: torch.Tensor | None) -> torch.Tensor:
    if kind == "mean":
        return logits.softmax(-1)
    return ((logits.log_softmax(-1) + noise) / strength).softmax(-1)


def gumbel(shape, generator: torch.Generator) -> torch.Tensor:
    return -torch.empty(shape, device=generator.device).exponential_(generator=generator).log()


@dataclass
class Draw:
    form: str
    seed: int
    head: torch.Tensor
    rows: list[torch.Tensor] = field(default_factory=list)
    tokens: list[int] = field(default_factory=list)  # the reference token of each row
    contributing: list[float] = field(default_factory=list)
    done: bool = False


def feed_back(reader: Reader, fitted: Map, request: str, draws: list[Draw], seed: int) -> None:
    """Add up to ``ROWS`` rows to every draw. Each row is computed from the state after the rows before it."""
    device = reader.table.device
    g = torch.Generator(device).manual_seed(seed)
    count = max(d.seed for d in draws) + 1
    # Equal seeds give equal noise in all forms.
    selection = torch.randn(count, WIDTH, generator=g, device=device)
    for step in range(ROWS):
        noise, spare = gumbel((count, len(reader.table)), g), torch.randn(count, WIDTH, generator=g, device=device)
        active = [d for d in draws if not d.done]
        if not active:
            return
        sequences = [torch.cat([d.head, *(r[None] for r in d.rows)]) for d in active]
        states = torch.empty(len(active), reader.table.shape[1], device=device)
        inside = [i for i, d in enumerate(active) if step == 0 and FORMS[d.form][1] == EARLIER]
        plain = [i for i in range(len(active)) if i not in set(inside)]
        if plain:
            states[plain] = reader.before([sequences[i] for i in plain])
        shift = {s: fitted.shift(request, s, selection) for s in (LAST, EARLIER)} if step == 0 else {}
        if inside:
            moves = torch.stack([shift[EARLIER][active[i].seed] * FORMS[active[i].form][2] for i in inside])
            states[inside] = reader.before([sequences[i] for i in inside], moves, EARLIER)
        for d, state in zip(active, states):
            kind, site, strength = FORMS[d.form]
            if site == LAST and step == 0:
                state = state + strength * shift[LAST][d.seed]
            logits = reader.logits(state[None])[0]
            p = logits.softmax(-1)
            if kind in ("hard", "soft", "mean"):
                w = weights_of(logits, "soft" if kind == "hard" else kind, 1.0 if kind == "hard" else strength, noise[d.seed])
                token = int(w.argmax())
                ended = bool(reader.ends[token]) if kind != "mean" else float(p[reader.ends].sum()) >= 0.5
                vector = reader.table[token] if kind == "hard" else w @ reader.table
                entropy = 0.0 if kind == "hard" else float(-(w * w.clamp_min(1e-30).log()).sum())
            else:
                ended = float(p[reader.ends].sum()) >= 0.5
                vector = fitted.random(spare[d.seed][None])[0] if kind == "random" else fitted(state[None])[0]
                token = int(reader.nearest(vector[None])[0])
                # For a map, this describes the state and not the vector.
                entropy = float(-(p * p.clamp_min(1e-30).log()).sum())
            # An end before the first row cannot give a kind. The row is kept, so that every draw has a state.
            if ended and step:
                d.done = True
                continue
            d.rows.append(vector)
            d.tokens.append(token)
            d.contributing.append(math.exp(entropy))


# What a row carries


class Bench:
    """Judge rows as conditioning and by questions."""

    def __init__(self, reader: Reader, judge: train.Judge, natural: Sequence[tuple[str, str]], late: Sequence[int]):
        device = reader.table.device
        self.reader, self.margin, self.mean, self.std = reader, judge.limits.margin, judge.mean.to(device), judge.std.to(device)
        self.banks = {n: (list(b.names), list(b.categories), b.states.to(device)) for n, b in judge.banks.items()}
        self.others: dict[tuple[int, str], torch.Tensor] = {}
        self.names = self.named(natural)
        rows = torch.cat(self.names).float()
        self.centre, self.lengths = rows.mean(0), rows.norm(dim=-1)
        self.consistency = transfer.Consistency(self.names, late)
        self.fused_lengths = torch.cat(self.fuse(self.names)).norm(dim=-1)
        self.known: dict[tuple[str, str], torch.Tensor | None] = {}

    def named(self, pairs: Sequence[tuple[str, str]]) -> list[torch.Tensor]:
        """Taps of ``<prompt>, <name>``, the form that works in images."""
        ids = [self.reader.after(f"{KREA}{p},", f" {n}") for p, n in pairs]
        return self.reader.states([torch.cat([self.reader.embed(f"{KREA}{p},"), self.reader.table[i]]) for (p, _), i in zip(pairs, ids)], [len(i) for i in ids])

    def fuse(self, taps: Sequence[torch.Tensor]) -> list[torch.Tensor]:
        """Standardized states behind the fusion projector. This part treats every token alone, so rows can share a batch."""
        if not taps:
            return []
        rows = [self.reader.encoder.fuse(x).to(self.mean) for x in torch.cat(list(taps)).split(1024)]
        return list(((torch.cat(rows) - self.mean) / self.std).split([len(t) for t in taps]))

    def natural(self, prompt: str, names: Sequence[str]) -> None:
        """Read the ordinary states of answers once."""
        new = [n for n in dict.fromkeys(names) if n and (prompt, n) not in self.known]
        for name in new:
            self.known[prompt, name] = None
        fitting = []
        for name in new:
            try:
                self.reader.after(f"{KREA}{prompt},", f" {name}")
                fitting.append((prompt, name))
            except ValueError:
                continue
        if fitting:
            self.known.update(zip(fitting, self.fuse(self.named(fitting))))

    def matches(self, state: torch.Tensor, prompt: str, answer: str) -> dict:
        """Is the ordinary state of ``answer`` clearly the nearest one? Only possible for equal token counts."""
        usual, bank = self.known.get((prompt, answer)), self.banks.get(len(state))
        if usual is None or usual.shape != state.shape or bank is None:
            return {"comparable": False, "matches": False}
        key = len(state), answer
        if key not in self.others:
            self.others[key] = torch.tensor([i for i, n in enumerate(bank[0]) if not same(n, answer)], device=state.device)
        distance = float(cosine_cost(state[None], usual[None]))
        nearest = float(cosine_cost(state[None], bank[2])[0, self.others[key]].min())
        return {"comparable": True, "matches": distance <= self.margin * nearest, "distance_to_answer": distance}

    def listed(self, state: torch.Tensor) -> tuple[str, str] | None:
        """The listed name and its category, if one name is clearly the nearest."""
        bank = self.banks.get(len(state))
        if bank is None:
            return None
        value, index = cosine_cost(state[None], bank[2])[0].topk(2, largest=False)
        i = int(index[0])
        return (bank[0][i], bank[1][i]) if bool(value[0] <= self.margin * value[1]) else None

    def nature(self, taps: torch.Tensor, state: torch.Tensor) -> dict:
        rank = lambda v, n: (n[None] < v[:, None]).float().mean(1).mean(0)  # noqa: E731
        return {
            "consistency_rank": float(rank(self.consistency.error(taps), self.consistency.natural)),
            "fused_length_rank": float(rank(state.norm(dim=-1), self.fused_lengths)),
            "tap_length_rank": rank(taps.float().norm(dim=-1), self.lengths).tolist(),
        }

    def compare(self, a: torch.Tensor, b: torch.Tensor) -> list[float]:
        """Similarity of two rows of taps at each tap, relative to the average name."""
        a, b = a.float() - self.centre, b.float() - self.centre
        return torch.nn.functional.cosine_similarity(a, b, dim=-1).mean(0).tolist()

    def look(self, request: str, prompt: str, sequences: Sequence[torch.Tensor], counts: Sequence[int], twins: Sequence[Sequence[int]] | None = None,
             short: bool = False) -> list[dict]:
        """Judge the last rows of each sequence. ``twins`` are vocabulary entries that replace the same rows.

        ``short`` leaves out the questions about the category.
        """
        r, form = self.reader, REQUESTS[request]
        taps = r.states(sequences, counts)
        fused = self.fuse(taps)
        said = r.ask(sequences, form, prompt, list(QUESTIONS)[: 2 if short else 3])
        yes = [None] * len(said) if short else r.member(sequences, form, prompt)
        self.natural(prompt, [s["kind"]["text"] for s in said])
        out = []
        for t, state, s, y, x, n in zip(taps, fused, said, yes, sequences, counts):
            vectors = x[-n:]
            token, near = r.nearest(vectors)
            agree = same(s["kind"]["text"], s["repeat"]["text"])
            row = {"rows": n, "answers": {q: a["text"] for q, a in s.items()}, "p": s["kind"]["p"], "entropy": s["kind"]["entropy"], "member": y,
                   "agree": agree, "agree_all": None if short else agree and same(s["kind"]["text"], s["member"]["text"]), **self.matches(state, prompt, s["kind"]["text"]),
                   "listed": self.listed(state), "nearest_tokens": [r.words[i] for i in token.tolist()], "nearest_cosine": float(near.mean()),
                   "length_rank": float(r.length_rank(vectors).mean()), **self.nature(t, state)}  # fmt: skip
            row["carried"] = agree and row["matches"]
            out.append(row)
        if twins is not None:
            other = [torch.cat([x[: len(x) - n], r.table[list(ids)]]) for x, n, ids in zip(sequences, counts, twins)]
            other_taps = r.states(other, counts)
            for row, t, state, o, f, a in zip(out, taps, fused, other_taps, self.fuse(other_taps), r.ask(other, form, prompt, ["kind"])):
                row["twin"] = {"tokens": None, "same_answer": same(a["kind"]["text"], row["answers"]["kind"]), "answer": a["kind"]["text"],
                               "distance": float(cosine_cost(state[None], f[None])), "taps": self.compare(t, o)}  # fmt: skip
            for row, ids in zip(out, twins):
                row["twin"]["tokens"] = [r.words[i] for i in ids]
        return out


def known_answers(bench: Bench, fitted: Map, prompts: Mapping[str, Sequence[str]], request: str, seed: int = 0, least: int = 3) -> list[dict]:
    """Rows whose content is known. A useful reader accepts ``real`` and ``rebuilt`` rows and rejects the others.

    ``rebuilt`` comes from the map, applied where an announced name makes the next token known. It tests the
    construction of a vector without any selection.
    """
    reader, form, out = bench.reader, REQUESTS[request], []
    g = torch.Generator(reader.table.device).manual_seed(seed)
    listed = list(prompts)
    capital = lambda n: n[0].upper() + n[1:] if form.capital else n  # noqa: E731
    for c, prompt in enumerate(listed):
        head = form.head.format(p=prompt)
        ids = lambda n, h=head: reader.after(h, form.joint + capital(n))  # noqa: E731
        names = [n for n in prompts[prompt] if len(ids(n)) <= ROWS]
        strangers = [n for n in prompts[listed[(c + 1) % len(listed)]] if len(ids(n)) <= ROWS]
        jobs = [("real", n, reader.table[ids(n)]) for n in names] + [("wrong_category", n, reader.table[ids(n)]) for n in strangers]
        pairs = known_pairs(reader, [(prompt, names)], form)
        made = fitted(pairs["states"])
        jobs += [("rebuilt", n, made[[i for i, w in enumerate(pairs["where"]) if w[1] == n]]) for n in names]
        by_length = defaultdict(list)
        for n in names:
            by_length[len(ids(n))].append(n)
        for length, group in by_length.items():
            rows = torch.stack([reader.table[ids(n)] for n in group])
            if len(group) >= least:
                jobs.append(("average", None, rows.mean(0)))
            jobs += [("blend", f"{a}|{b}", (rows[i] + rows[i + 1]) / 2) for i, (a, b) in enumerate(zip(group, group[1:]))]
            jobs += [("random", None, fitted.random(torch.randn(length, WIDTH, generator=g, device=g.device))) for _ in group]
        base = reader.embed(head)
        found = bench.look(request, prompt, [torch.cat([base, v]) for _, _, v in jobs], [len(v) for _, _, v in jobs])
        for (kind, name, v), row in zip(jobs, found):
            truth = {"right": any(same(row["answers"]["kind"], n) for n in (name or "").split("|")), "right_state": bool(row["listed"]) and row["listed"][0] == name}
            out.append({"kind": kind, "category": prompt, "name": name, **truth, **row})
    return out


def generic(bench: Bench, fitted: Map, request: str, prompt: str, seed: int, forms: Sequence[str] = tuple(FORMS), seeds: int = SEEDS) -> list[dict]:
    """All forms of feedback for one generic prompt, with all rows and with the first row alone."""
    head = bench.reader.embed(REQUESTS[request].head.format(p=prompt))
    draws = [Draw(f, s, head) for f in forms for s in range(1 if f in SINGLE else seeds)]
    feed_back(bench.reader, fitted, request, draws, seed)
    several, out = [d for d in draws if len(d.rows) > 1], []
    for part, chosen in (("all", draws), ("first", several)):
        counts = [len(d.rows) if part == "all" else 1 for d in chosen]
        found = bench.look(request, prompt, [torch.cat([head, *(r[None] for r in d.rows[:n])]) for d, n in zip(chosen, counts)], counts,
                           [d.tokens[:n] for d, n in zip(chosen, counts)], short=part == "first") if chosen else []  # fmt: skip
        out += [{"category": prompt, "form": d.form, "seed": d.seed, "part": part, "contributing": sum(d.contributing[:n]) / n, **row}
                for d, n, row in zip(chosen, counts, found)]  # fmt: skip
    return out


def chains(bench: Bench, fitted: Map, prompt: str, seed: int, request: str = "place") -> list[dict]:
    """Ask for one more kind several times. Each kind stays in the context as its fed-back rows, so later ones can avoid it."""
    reader, out = bench.reader, []
    joint = reader.embed(", a")
    heads = {(f, s): reader.embed(REQUESTS[request].head.format(p=prompt)) for f in CHAINS for s in range(1 if f in SINGLE else CHAIN_SEEDS)}
    for link in range(LINKS):
        draws = [Draw(f, s, head) for (f, s), head in heads.items()]
        feed_back(reader, fitted, request, draws, seed + link)
        full = [torch.cat([d.head, *(r[None] for r in d.rows)]) for d in draws]
        for d, x, row in zip(draws, full, bench.look(request, prompt, full, [len(d.rows) for d in draws])):
            out.append({"category": prompt, "form": d.form, "seed": d.seed, "link": link, **row})
            heads[d.form, d.seed] = torch.cat([x, joint])
    return out


def averaging(reader: Reader, fitted: Map, prompts: Mapping[str, Sequence[str]], request: str) -> dict:
    """Does the map give the average of the kinds for a generic prompt? Similarities after subtracting the mean target."""
    form, rows = REQUESTS[request], []
    unit = lambda v: torch.nn.functional.normalize(v - fitted.target_mean, dim=-1)  # noqa: E731
    for prompt, names in prompts.items():
        head = form.head.format(p=prompt)
        state = reader.before([reader.embed(head)])
        made, expected = unit(fitted(state))[0], unit(reader.logits(state).softmax(-1) @ reader.table)[0]
        first = unit(reader.table[[reader.after(head, form.joint + (n[0].upper() + n[1:] if form.capital else n))[0] for n in names]])
        rows.append({"to_expected_vector": float(made @ expected), "to_average_name": float(made @ torch.nn.functional.normalize(first.mean(0), dim=0)),
                     "to_nearest_name": float((first @ made).max())})  # fmt: skip
    return {k: sum(r[k] for r in rows) / len(rows) for k in rows[0]}


# Result


def compact(row: Mapping) -> dict:
    """Short numbers for the stored rows."""
    short = lambda v: round(v, 4) if isinstance(v, float) else [short(x) for x in v] if isinstance(v, list) else {k: short(x) for k, x in v.items()} if isinstance(v, dict) else v  # noqa: E731
    return short(dict(row))


def unlisted(result: Mapping, prompts: Mapping[str, Mapping], labels: Mapping[str, Mapping]) -> list[dict]:
    """Answers that two questions agree on and that no list or earlier label knows. In sorted order, without form or count."""
    rows = [r for part in ("generic", "chains") for found in result[part].values() for r in found]
    asked = {(r["category"], r["answers"]["kind"]) for r in rows if r["agree"]}
    return [{"category": c, "answer": a} for c, a in sorted(asked) if a not in labels.get(c, {}) and not knowledge.find(a, prompts[c])]


def mean(values) -> float | None:
    found = [float(v) for v in values if v is not None]
    return sum(found) / len(found) if found else None


def describe(rows: Sequence[Mapping]) -> dict:
    """Mean of all measures, first inside each category."""
    if not rows:
        return {}
    out = {"draws": len(rows), "natural_rows": mean(r["rows"] for r in rows)}
    keys = ("agree", "agree_all", "comparable", "matches", "carried", "p", "entropy", "member", "nearest_cosine", "length_rank", "consistency_rank",
            "fused_length_rank", "distance_to_answer", "contributing", "right", "right_state")  # fmt: skip
    by = defaultdict(list)
    for r in rows:
        by[r["category"]].append(r)
    average = lambda get: mean(mean(get(r) for r in found) for found in by.values())  # noqa: E731
    out |= {k: average(lambda r, k=k: r.get(k)) for k in keys}
    out |= {"no_kind": average(lambda r: not r["answers"]["kind"]), "listed_in_category": average(lambda r: bool(r["listed"]) and r["listed"][1] == r["category"])}
    out["tap_length_rank"] = [average(lambda r, k=k: r["tap_length_rank"][k]) for k in range(len(rows[0]["tap_length_rank"]))]
    if "twin" in rows[0]:
        out |= {f"twin_{k}": average(lambda r, k=k: r["twin"][k]) for k in ("same_answer", "distance")}
        out["twin_taps"] = [average(lambda r, k=k: r["twin"]["taps"][k]) for k in range(len(rows[0]["twin"]["taps"]))]
        out["twin_same_answer_if_carried"] = mean(r["twin"]["same_answer"] for r in rows if r["carried"])
    return out


def identities(rows: Sequence[Mapping], own: Mapping, labels: Mapping) -> dict:
    """Valid kinds that rows carry. ``read_only`` ignores the states and counts agreeing answers."""
    out = {}
    for name, key in (("carried", "carried"), ("read_only", "agree")):
        found = Counter()
        for r in rows:
            label, identity = knowledge.identify(r["answers"]["kind"], own, labels) if r[key] else ("none", None)
            if label == "valid":
                found[identity] += 1
        out[name] = {"rate": sum(found.values()) / len(rows), **knowledge.spread(found), "counts": dict(found.most_common())}
    return out


def verdict(tables: Mapping[str, Mapping], control: Mapping[str, Mapping]) -> dict:
    """The stop rule of the trained slots, on kinds that rows carry. The control are the random rows of the same prompts."""
    rate = mean(t["carried"]["rate"] for t in tables.values())
    names = knowledge.median([t["carried"]["different"] for t in tables.values()])
    gaps = [t["carried"]["rate"] - control[p]["carried"]["rate"] for p, t in tables.items()]
    p = sign_test(sum(g > 0 for g in gaps), sum(g < 0 for g in gaps))
    share = knowledge.median([t["carried"]["dominant_share"] or 1.0 for t in tables.values()])
    passed = rate >= LIMITS["rate"] and p <= LIMITS["alpha"]
    return {
        "carried_rate": rate, "read_only_rate": mean(t["read_only"]["rate"] for t in tables.values()), "median_identities": names, "median_dominant_share": share,
        "effective_identities": mean(t["carried"]["effective"] for t in tables.values()), "p_value": p,
        "verdict": "varied kinds" if passed and names >= LIMITS["identities"] else "a kind, without variety" if passed else "not shown",
    }  # fmt: skip


def reader_check(rows: Sequence[Mapping]) -> dict:
    """Shares that two questions agree on, and that the state confirms too. ``usable`` needs both sides of the limit."""
    out = {}
    for name, key in (("questions", "agree"), ("questions_and_state", "carried")):
        shares = {k: mean(r[key] for r in rows if r["kind"] == k) for k in ("real", "wrong_category", "rebuilt", "average", "blend", "random")}
        out[name] = {**shares, "right": mean(r[key] and r["right"] for r in rows if r["kind"] == "real"),
                     "usable": shares["real"] >= LIMITS["reads"] and max(shares[k] or 0 for k in ("average", "blend", "random")) <= 1 - LIMITS["rejects"]}  # fmt: skip
    for k in ("real", "wrong_category"):
        out[f"member_{k}"] = mean(r["member"] > 0.5 for r in rows if r["kind"] == k)
    out["by_length"] = {k: {str(n): {"rows": len(x), "agree": mean(r["agree"] for r in x), "right": mean(r["right"] for r in x), "carried_right": mean(r["carried"] and r["right"] for r in x), "right_state": mean(r["right_state"] for r in x)}
                            for n in range(1, ROWS + 1) if (x := [r for r in rows if r["kind"] == k and r["rows"] == n])} for k in ("real", "rebuilt")}  # fmt: skip
    return out


def judge(result: Mapping, prompts: Mapping[str, Mapping], labels: Mapping[str, Mapping], dev: Sequence[str]) -> dict:
    out: dict = {"known": {}, "generic": {}, "target": {}, "chains": {}}
    for request, rows in result["known"].items():
        kinds = dict.fromkeys(r["kind"] for r in rows)
        out["known"][request] = {"check": reader_check(rows), "kinds": {k: describe([r for r in rows if r["kind"] == k]) for k in kinds}}
    for request, rows in result["generic"].items():
        asked = [p for p in dev if any(r["category"] == p for r in rows)]
        out["generic"][request] = {}
        for part in ("all", "first"):
            tables = {}
            for form in FORMS:
                mine = [r for r in rows if r["form"] == form and (r["part"] == part or part == "first" and r["rows"] == 1 and r["part"] == "all")]
                tables[form] = mine, {p: identities(own, prompts[p], labels.get(p, {})) for p in asked if (own := [r for r in mine if r["category"] == p])}
            control = tables["random"][1]
            out["generic"][request][part] = {form: {"verdict": verdict(t, control), "measures": describe([r for r in mine if r["category"] in asked]), "categories": t} for form, (mine, t) in tables.items() if t and set(t) <= set(control)}  # fmt: skip
        out["target"][request] = {p: {f: identities(own, prompts[p], labels.get(p, {})) for f in FORMS if (own := [r for r in rows if r["category"] == p and r["form"] == f and r["part"] == "all"])}
                                  for p in dict.fromkeys(r["category"] for r in rows) if p not in dev}  # fmt: skip
        full = out["generic"][request]["all"]
        if "hard" in full:
            reference = full["hard"]["verdict"]["carried_rate"]
            for table in full.values():
                carried, twin = table["measures"]["carried"], table["measures"]["twin_same_answer_if_carried"]
                table["reading"] = {
                    "reference_valid": reference >= LIMITS["rate"],
                    "communicates_one_kind": carried >= max(LIMITS["rate"], LIMITS["share_of_reference"] * full["hard"]["measures"]["carried"]),
                    "acts_like_its_nearest_token": twin is not None and twin >= LIMITS["token_like"],
                }  # fmt: skip
    for request, rows in result["chains"].items():
        for form in CHAINS:
            per = []
            for key in dict.fromkeys((r["category"], r["seed"]) for r in rows if r["form"] == form and r["category"] in dev):
                links = [r for r in rows if r["form"] == form and (r["category"], r["seed"]) == key]
                kinds = [i for r in links if r["carried"] for c, i in [knowledge.identify(r["answers"]["kind"], prompts[key[0]], labels.get(key[0], {}))] if c == "valid"]
                per.append({"valid": len(kinds) / len(links), "different": len(set(kinds)), "repeated": 1 - len(set(kinds)) / len(kinds) if kinds else None})
            out["chains"].setdefault(request, {})[form] = {"chains": len(per), "links": LINKS, **{k: mean(x[k] for x in per) for k in ("valid", "different", "repeated")}}
    return out


# Reading chosen after the run


# Only these forms have a vocabulary entry that says what was selected.
WEIGHTED = ("hard", "mean", "soft-0.25", "soft-0.5", "soft-1.0")
SAME_KIND = 0.11  # distance between two readings of one name in different contexts, measured in the encoder experiment


def selected(row: Mapping) -> str:
    return knowledge.phrase("".join(row["nearest_tokens"]))


def said(row: Mapping) -> str:
    return row["answers"].get("member", "")


def explore(result: Mapping, prompts: Mapping[str, Mapping], labels: Mapping[str, Mapping], dev: Sequence[str]) -> dict:
    """Read the answers to ``member`` and the selected words, because the two fixed questions failed on real names.

    This reading was chosen after the data were seen. It describes and decides nothing.
    """
    def kind(category: str, text: str) -> str | None:
        label, identity = knowledge.identify(text, prompts[category], labels.get(category, {}))
        return identity if label == "valid" else None

    def table(rows: Sequence[Mapping], read: Callable[[Mapping], str]) -> dict:
        per = {}
        for c in dict.fromkeys(r["category"] for r in rows):
            own = [r for r in rows if r["category"] == c]
            found = Counter(k for r in own if (k := kind(c, read(r))))
            per[c] = {"valid": sum(found.values()) / len(own), **knowledge.spread(found), "counts": dict(found.most_common())}
        chosen = [per[c] for c in per if c in dev]
        return {"valid": mean(x["valid"] for x in chosen), "different_median": knowledge.median([x["different"] for x in chosen]),
                "different_mean": mean(x["different"] for x in chosen), "effective": mean(x["effective"] for x in chosen),
                "categories_with_a_kind": sum(x["different"] > 0 for x in chosen), "categories": per}  # fmt: skip

    out: dict = {"known": {}, "generic": {}, "chains": {}}
    for request, rows in result["known"].items():
        out["known"][request] = {}
        for k in dict.fromkeys(r["kind"] for r in rows):
            mine = [r for r in rows if r["kind"] == k]
            named = lambda r: any(same(said(r), n) for n in (r["name"] or "").split("|"))  # noqa: E731
            out["known"][request][k] = {
                "rows": len(mine), "named": mean(named(r) for r in mine), "none": mean(not said(r) for r in mine),
                "valid": mean(kind(r["category"], said(r)) is not None for r in mine),
                "other_valid": mean(not named(r) and kind(r["category"], said(r)) is not None for r in mine),
                "listed_state": mean(bool(r["listed"]) for r in mine), "member_yes": mean(r["member"] > 0.5 for r in mine),
                "named_by_length": {str(n): [mean(named(r) for r in x), len(x)] for n in range(1, ROWS + 1) if (x := [r for r in mine if r["rows"] == n])},
            }  # fmt: skip
    for request, rows in result["generic"].items():
        out["generic"][request] = {}
        for form in FORMS:
            mine = [r for r in rows if r["form"] == form and r["part"] == "all"]
            if not mine:
                continue
            decided = [r for r in mine if r["category"] in dev]
            entry = {"said": table(mine, said), "none": mean(not said(r) for r in decided),
                     "twin_distance": torch.tensor([r["twin"]["distance"] for r in decided]).quantile(torch.tensor([0.1, 0.5, 0.9])).tolist(),
                     "like_the_token": mean(r["twin"]["distance"] <= SAME_KIND for r in decided)}  # fmt: skip
            if form in WEIGHTED:
                entry |= {"selected": table(mine, selected), "said_is_selected": mean(same(said(r), selected(r)) for r in decided)}
                valid = [r for r in decided if kind(r["category"], selected(r))]
                entry["said_is_selected_if_valid"] = mean(kind(r["category"], said(r)) == kind(r["category"], selected(r)) for r in valid)
            out["generic"][request][form] = entry
    for request, rows in result["chains"].items():
        for form in CHAINS:
            for name, read in (("selected", selected), ("said", said)):
                if name == "selected" and form not in WEIGHTED:
                    continue
                per = []
                for c in dev:
                    # Four single draws from the same prompt are the comparison: how many kinds would they give without a memory?
                    single = [kind(c, read(r)) for r in result["generic"][request] if (r["category"], r["form"], r["part"]) == (c, form, "all")]
                    n, counts = len(single), Counter(k for k in single if k)
                    chance = sum(1 - math.comb(n - k, LINKS) / math.comb(n, LINKS) for k in counts.values()) if n >= LINKS else None
                    for seed in dict.fromkeys(r["seed"] for r in rows if r["form"] == form and r["category"] == c):
                        kinds = [kind(c, read(r)) for r in rows if (r["category"], r["form"], r["seed"]) == (c, form, seed)]
                        found = [k for k in kinds if k]
                        per.append({"category": c, "valid": len(found) / len(kinds), "different": len(set(found)), "single_draws": chance,
                                    "repeated": 1 - len(set(found)) / len(found) if found else None})  # fmt: skip
                if per:
                    out["chains"].setdefault(request, {}).setdefault(form, {})[name] = {"chains": len(per), **{k: mean(x[k] for x in per) for k in ("valid", "different", "single_draws", "repeated")}}
                    out["chains"][request][form][name]["different_by_category"] = {c: mean(x["different"] for x in per if x["category"] == c) for c in dev}
    return out


def unread(result: Mapping, prompts: Mapping[str, Mapping], labels: Mapping[str, Mapping]) -> list[dict]:
    """Answers and selected words that no list or label knows, in sorted order and without their form."""
    asked = set()
    for r in (r for part in ("known", "generic", "chains") for found in result[part].values() for r in found):
        asked |= {(r["category"], said(r))} | ({(r["category"], selected(r))} if r.get("form") in WEIGHTED else set())
    return [{"category": c, "answer": a} for c, a in sorted(asked) if a and a not in labels.get(c, {}) and not knowledge.find(a, prompts[c])]


def load_labels(files: Sequence[Path]) -> dict[str, dict[str, dict]]:
    """Read label files in the short form. An answer without a label stays unlabeled and never counts."""
    labels: dict[str, dict[str, dict]] = {}
    for file in files:
        text, asked, category = file.read_text("utf-8"), [], None
        for line in text.splitlines():
            if line.startswith("## "):
                category = line[3:]
            elif line[:2] in ("v ", "g:", "u:", "w:"):
                asked += [{"category": category, "answer": a.strip()} for a in line.partition(":")[2].split("|") if a.strip()]
        kept = "\n".join(line for line in text.splitlines() if not line.startswith("w:"))
        for category, rows in knowledge.read_labels(knowledge.expand_labels(kept, asked)).items():
            labels.setdefault(category, {}).update(rows)
    return labels


def prepare(args) -> dict:
    """Check every text with the real tokenizer and hash the model files, before any model is loaded."""
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
    ids = lambda text: list(tokenizer(text).input_ids)  # noqa: E731
    splits, changed, lengths = inventory.load()[0], [], Counter()
    for split in ("train", "dev"):
        for c in splits[split]:
            for n in c.names:
                for key, q in REQUESTS.items():
                    word = q.joint + (n[0].upper() + n[1:] if q.capital else n)
                    for head in (q.head.format(p=c.prompt), q.announced.format(p=c.prompt, n=n)):
                        full, before = ids(head + word), ids(head)
                        if full[: len(before)] != before:
                            changed.append([key, c.prompt, n])
                    lengths[f"{split}.{key}.{len(full) - len(before)}"] += 1
    words = vocabulary(tokenizer, krea2.QWEN3_VL_4B_TEXT["vocab_size"])
    texts = {r: q.head.format(p="tropical plants") + q.close + QUESTIONS["kind"] + TURN for r, q in REQUESTS.items()}
    return {"code": generate.code_state(contract.ROOT), "changed_tokens": changed, "name_lengths": dict(sorted(lengths.items())),
            "ends": sum(bool(END.match(w)) for w in words), "empty": sum(not w.strip() for w in words), "article": [tokenizer.decode([i]) for i in ids(texts["place"])[-45:]],
            "yes_no": [[tokenizer.decode([ids(w)[0]]) for w in ("Yes", "yes", "No", "no")]],
            "sha256": {n: krea2.sha256_file(f) for n in ("weights", "text_encoder") for f in krea2.resolve_weight_files(getattr(args, n))}}  # fmt: skip


def run(args) -> int:
    budget, out = transfer.Budget(args.minutes), args.out
    if out.exists():
        raise FileExistsError(f"{out.name} exists; use another folder for another run")
    out.mkdir(parents=True)
    write = lambda name, data: (out / name).write_text(json.dumps(data, indent=None if name == "rows.json" else 1))  # noqa: E731
    commit, changed = generate.code_state(contract.ROOT)
    timing: dict = {"commit": commit, "uncommitted_changes": changed, "torch": torch.__version__, "limit_minutes": args.minutes}

    def log(text: str) -> None:
        line = f"{budget.elapsed():.0f} s: {text}"
        print(line, flush=True)
        (out / "progress.txt").write_text(line + "\n")

    def mark(name: str) -> None:
        timing[name] = round(budget.elapsed(), 1)
        write("run.json", timing)

    log("loading")
    text = krea2.TextEncoder.load(args.text_encoder, args.tokenizer, args.device)
    encoder = train.Encoder(text, train.load_fusion(args.weights, args.device))
    judge_ = train.Judge(torch.load(args.slots / "states.pt", weights_only=True, map_location="cpu"), train.Settings.slots)
    reader = Reader(encoder)
    mark("loaded")
    splits = inventory.load()[0]
    training = [(c.prompt, [n for n in c.names if n not in inventory.withheld_names(c)]) for c in splits["train"]]
    dev = {c.prompt: list(c.names) for c in splits["dev"]}
    fitted, report = fit(reader, training)
    seen = set(reader.nearest(fitted.targets)[0].tolist())
    report["development"] = {r: quality(reader, fitted, known_pairs(reader, list(dev.items()), q), seen) for r, q in REQUESTS.items()}
    report["averaging"] = {r: averaging(reader, fitted, dev, r) for r in REQUESTS}
    write("map.json", report)
    log("map fitted")
    mark("fitted")
    pairs = [(p, n) for p, names in training for n in names]
    pairs = [x for x in pairs if len(reader.after(f"{KREA}{x[0]},", f" {x[1]}")) <= ROWS]
    bench = Bench(reader, judge_, pairs[:: max(len(pairs) // 600, 1)][:600], transfer.positions((26, 29, 32, 35)))
    result: dict = {"margin": judge_.limits.margin, "known": {}, "generic": {r: [] for r in REQUESTS}, "chains": {"place": []}, "stopped": None}
    asked = [*dev, *knowledge.groups(splits)["target"]]
    jobs = [("known", r, None) for r in REQUESTS] + [("generic", "place", p) for p in asked] + [("generic", "ask", p) for p in asked]
    jobs += [("chains", "place", p) for p in asked]
    # ``known`` measures the reader for both requests, and chains come last, because the five conditions decide.
    for i, (part, request, prompt) in enumerate(jobs):
        if not budget.allows_batch():
            result["stopped"] = f"before {part} {request} {prompt}, job {i + 1} of {len(jobs)}"
            log(f"stopped {result['stopped']}: the time limit is near")
            break
        began = time.monotonic()
        if part == "known":
            result["known"][request] = [compact(r) for r in known_answers(bench, fitted, dev, request)]
        else:
            seed = 1000 * (1 + ["generic", "chains"].index(part)) + 100 * list(REQUESTS).index(request) + 10_000 * asked.index(prompt)
            found = generic(bench, fitted, request, prompt, seed) if part == "generic" else chains(bench, fitted, prompt, seed)
            result[part][request] += [compact(r) for r in found]
        budget.note(time.monotonic() - began)
        write("rows.json", result)
        log(f"{part} {request} {prompt or ''}, {i + 1}/{len(jobs)}")
    mark("measured")
    write("rows.json", result)
    if args.device == "cuda":
        timing["peak_allocated_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
    mark("end")
    log("done")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("prepare", "run", "judge"))
    for name in ("text-encoder", "tokenizer", "weights", "slots"):
        parser.add_argument(f"--{name}", type=Path)
    parser.add_argument("--labels", type=Path, nargs="*", default=[contract.ROOT / "results" / "krea2-encoder-knowledge" / "labels.txt"])
    parser.add_argument("--out", type=Path, default=Path("runs/krea2-continuous-feedback"))
    parser.add_argument("--minutes", type=float, default=13.0, help="limit for the whole process, loading included")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    contract.check_files()
    if args.command != "judge":
        if None in (args.text_encoder, args.tokenizer, args.weights, args.slots):
            parser.error(f"{args.command} needs --text-encoder, --tokenizer, --weights and --slots")
        if args.command == "prepare":
            print(json.dumps(prepare(args), indent=1))
            return 0
        run(args)
    result, groups = json.loads((args.out / "rows.json").read_text()), knowledge.groups(inventory.load()[0])
    prompts, labels = {**groups["dev"], **groups["target"]}, load_labels(args.labels)
    missing = unlisted(result, prompts, labels)
    (args.out / "unlisted.json").write_text(json.dumps(missing, indent=1))
    (args.out / "judged.json").write_text(json.dumps({"unlabeled_answers": len(missing), **judge(result, prompts, labels, list(groups["dev"]))}, indent=1))
    (args.out / "unread.json").write_text(json.dumps(unread(result, prompts, labels), indent=1))
    (args.out / "explored.json").write_text(json.dumps(explore(result, prompts, labels, list(groups["dev"])), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
