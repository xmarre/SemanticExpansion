"""Rebuild the input vector of an announced word from the state before it, with broad data and strict splits.

The encoder already knows the next word here, so nothing is selected. The question is whether one general rule turns a
predictive state into an input vector, also for tokens that the fit never saw. No image is generated and nothing is
trained by gradients.

Order: ``prepare`` (tokenizer only), ``run`` (the reader check comes first), ``offline`` (CPU, embedding geometry), ``judge``.
Protocol: ``docs/experiments/krea2-reconstruction.md``.
"""

from __future__ import annotations

import time

STARTED = time.monotonic()

import argparse  # noqa: E402
import hashlib  # noqa: E402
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
from semantic_expansion.slots import feedback, inventory, train, transfer  # noqa: E402
from semantic_expansion.slots.evaluate import sign_test  # noqa: E402
from semantic_expansion.slots.objective import cosine_cost  # noqa: E402

KREA, TURN, USER = feedback.KREA, feedback.TURN, feedback.USER
FIT_WORDS, HELD_WORDS, CALIBRATION, JUDGED_WORDS, ROWS = 20_000, 1_000, 48, 200, feedback.ROWS


@dataclass(frozen=True)
class Context:
    """``announced`` names the target before the place where it is predicted. ``head`` is the same place without the name."""

    head: str
    announced: str
    joint: str = " "
    close: str = ". "
    capital: bool = False

    def write(self, name: str) -> str:
        return self.joint + (name[0].upper() + name[1:] if self.capital else name)


CONTEXTS = {
    **{k: Context(r.head, r.announced, r.joint, r.close, r.capital) for k, r in feedback.REQUESTS.items()},
    "plain": Context(KREA + "A picture of a", KREA + "The word is {n}. A picture of a"),
    # Never used in a fit.
    "new": Context(KREA + "The sign on the wall says", KREA + "Remember this word: {n}. The sign on the wall says"),
}  # fmt: skip
FITTED = ("place", "ask", "plain")
ENDS = 'Category: {p}. The text above ends with the name of one member of this category. Write this name again. If it ends without a name, answer "none".'
QUESTIONS = {
    "place": {
        "member": feedback.QUESTIONS["member"],
        "after": 'Which words come directly after "specifically a" in the text above? Answer with these words only, or with "none".',
        "ends": ENDS,
    },
    "ask": {
        "member": feedback.QUESTIONS["member"],
        "said": 'Which name did you just give as your answer? Repeat this name only, or answer with "none".',
        "ends": ENDS,
    },
    "plain": {
        "after": 'Which word comes directly after "picture of a" in the text above? Answer with this word only, or with "none".',
        "last": 'What is the last word of the text above? Answer with this word only, or with "none".',
        "again": 'The text above ends with one word. Write this word again. If it ends without a word, answer "none".',
    },
}  # fmt: skip
CONTROLS = ("other", "wrong_category", "average", "random", "empty")
LIMITS = {"reads": 0.8, "false_target": 0.1, "false_member": 0.2, "rebuilt": 0.5, "partly": 0.25, "alpha": 0.05}
WEIGHTS = tuple(10.0**k for k in range(-4, 4))
FEATURES = 8192
# Fixed random features: cosine with three inverse widths, or a rectifier.
KINDS = (("cos", 0.5), ("cos", 1.0), ("cos", 2.0), ("relu", 1.0))
DOSES = (0.9, 0.8, 0.7, 0.5, 0.3)


# Words and splits


def key(text: str) -> str:
    """All spellings of one token share a key: leading space, capital letters and a simple plural do not matter."""
    return " ".join(inventory.singular([re.sub(r"\W", "", text).casefold()]))


def vocabulary_words(words: Sequence[str]) -> list[str]:
    """Lower-case Latin words that are one token after a space, in vocabulary order. That order follows frequency roughly."""
    return [w[1:] for w in words if re.fullmatch(r" [a-z]{3,}", w)]


def share(text: str) -> float:
    return int(hashlib.sha256(f"reconstruct/{text}".encode()).hexdigest()[:12], 16) / 16**12


@dataclass
class Splits:
    fit: list[str]
    val: list[str]
    test: list[str]
    fit_names: list[tuple[str, str]]
    held_names: list[tuple[str, str]]
    dev_names: list[tuple[str, str]]
    closed: set[str]  # keys that no fitted row may have as its target


def split_words(words: Sequence[str], splits: Mapping[str, Sequence[inventory.Category]], pieces: Callable[[str], list[str]]) -> Splits:
    """``pieces`` gives the token texts of a name in all its spellings. Keys, not spellings, are held out."""
    dev = [(c.prompt, n) for c in splits["dev"] for n in c.names]
    dev_keys = {key(t) for _, n in dev for t in pieces(n)}
    free = [w for w in dict.fromkeys(words) if key(w) not in dev_keys]
    ranked = sorted(dict.fromkeys(key(w) for w in free), key=share)
    count = min(HELD_WORDS, len(ranked) // 10)
    val, test = set(ranked[:count]), set(ranked[count : 2 * count])
    names = [(c.prompt, n) for c in splits["train"] for n in c.names]
    first = lambda chosen: list({key(w): w for w in reversed(free) if key(w) in chosen}.values())  # noqa: E731
    return Splits(
        [w for w in free if key(w) not in val | test][:FIT_WORDS], sorted(first(val), key=share), sorted(first(test), key=share),
        [x for x in names if share("/".join(x)) < 0.5], [x for x in names if share("/".join(x)) >= 0.5], dev, val | test | dev_keys,
    )  # fmt: skip


# States and targets


@dataclass
class Pairs:
    """One row for each predicted token. ``p`` and ``top`` come from the encoder's own output projection."""

    states: torch.Tensor
    tokens: torch.Tensor
    p: torch.Tensor
    top: torch.Tensor
    item: torch.Tensor
    place: torch.Tensor  # position of the token in the name
    names: list[tuple[str, str]]
    context: str

    def take(self, mask: torch.Tensor) -> Pairs:
        return Pairs(*(getattr(self, k)[mask] for k in ("states", "tokens", "p", "top", "item", "place")), self.names, self.context)

    def rows(self, item: int) -> torch.Tensor:
        return (self.item == item).nonzero()[:, 0]


class Source(feedback.Reader):
    """The frozen encoder. Whole tokens are read by id, which saves the memory of their vectors."""

    @torch.no_grad()
    def last(self, ids: Sequence[Sequence[int]], count: Sequence[int]) -> list[torch.Tensor]:
        """States of the last ``count`` positions, as the output matrix reads them."""
        from transformers import DynamicCache

        device, first = self.table.device, ids[0]
        shared = min(len(x) - n for x, n in zip(ids, count))
        while shared and any(list(x[:shared]) != list(first[:shared]) for x in ids):
            shared -= 1
        start = self.model(input_ids=torch.tensor([first[:shared]], device=device), use_cache=True).past_key_values.layers if shared else ()
        out: list = [None] * len(ids)
        for group in feedback.groups_of([len(x) - shared for x in ids]):
            cache = DynamicCache()
            for i, layer in enumerate(start):
                cache.update(layer.keys.expand(len(group), -1, -1, -1), layer.values.expand(len(group), -1, -1, -1), i)
            x = torch.tensor([list(ids[i][shared:]) for i in group], device=device)
            found = self.model(input_ids=x, past_key_values=cache, use_cache=True).last_hidden_state
            for i, state in zip(group, found):
                out[i] = state[-count[i] :].float()
        return out

    def pairs(self, names: Sequence[tuple[str, str]], context: str) -> Pairs:
        """The target is announced earlier in the text, so its token is known in principle at the place of prediction."""
        form, sequences, targets = CONTEXTS[context], [], []
        for prompt, name in names:
            head = form.announced.format(p=prompt, n=name)
            ids = self.after(head, form.write(name))
            sequences.append(self.ids(head) + ids[:-1])
            targets.append(ids)
        states = torch.cat(self.last(sequences, [len(t) for t in targets]))
        flat = lambda rows: torch.tensor([x for row in rows for x in row], device=states.device)  # noqa: E731
        tokens, p, top = flat(targets), [], []
        for s, t in zip(states.split(512), tokens.split(512)):
            q = self.logits(s).softmax(-1)
            p.append(q.gather(1, t[:, None])[:, 0])
            top.append(q.argmax(-1))
        return Pairs(states, tokens, torch.cat(p), torch.cat(top), flat([[i] * len(t) for i, t in enumerate(targets)]),
                     flat([range(len(t)) for t in targets]), list(names), context)  # fmt: skip


def merge(parts: Sequence[Pairs]) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.cat([p.states for p in parts]), torch.cat([p.tokens for p in parts])


# Closed-form rules


@dataclass
class Scale:
    """Center states, optionally divide by the deviation of each dimension, and divide by the usual length."""

    mean: torch.Tensor
    std: torch.Tensor
    length: float

    @classmethod
    def of(cls, x: torch.Tensor, standard: bool) -> Scale:
        mean = x.mean(0)
        std = x.std(0).clamp_min(1e-6) if standard else torch.ones_like(mean)
        return cls(mean, std, float(((x - mean) / std).square().sum(1).mean().sqrt()))

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        return (x.float() - self.mean) / self.std / self.length


@dataclass
class Rule:
    """``vector = mean + features(state) W``, brought to the usual length of a word vector."""

    features: Callable[[torch.Tensor], torch.Tensor]
    weight: torch.Tensor
    mean: torch.Tensor
    length: float

    def __call__(self, states: torch.Tensor) -> torch.Tensor:
        y = torch.cat([self.mean + self.features(s) @ self.weight for s in states.split(4096)])
        return y / y.norm(dim=-1, keepdim=True).clamp_min(1e-9) * self.length


@dataclass
class Random:
    """Fixed random features beside the scaled state. Both parts get the same total variance."""

    scale: Scale
    kind: str
    width: float
    count: int
    seed: int = 0
    mean: torch.Tensor | None = None
    ratio: float = 1.0

    def __post_init__(self):
        device, dim = self.scale.mean.device, len(self.scale.mean)
        g = torch.Generator().manual_seed(self.seed)
        self.matrix = torch.randn(dim, self.count, generator=g).to(device)
        self.offset = (torch.rand(self.count, generator=g) * 2 * math.pi).to(device)

    def raw(self, z: torch.Tensor) -> torch.Tensor:
        u = z @ self.matrix * self.width
        return torch.cos(u + self.offset) if self.kind == "cos" else u.relu()

    def fit(self, x: torch.Tensor) -> Random:
        total = torch.zeros(self.count, device=x.device, dtype=torch.float64)
        square = 0.0
        for part in x.split(4096):
            f = self.raw(self.scale(part))
            total += f.sum(0)
            square += float(f.double().square().sum())
        self.mean = (total / len(x)).float()
        variance = square / len(x) - float(self.mean.double().square().sum())
        self.ratio = max(variance, 1e-12) ** -0.5
        return self

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        z = self.scale(x)
        return torch.cat([z, (self.raw(z) - self.mean) * self.ratio], 1)


def moments(features: Callable, x: torch.Tensor, y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Sums of products in double precision, over parts, so that the features never need to exist at once."""
    gram, cross = 0.0, 0.0
    for a, b in zip(x.split(4096), y.split(4096)):
        f = features(a)
        gram, cross = gram + (f.T @ f).double(), cross + (f.T @ b).double()
    return gram, cross


def solve(gram: torch.Tensor, cross: torch.Tensor, weights: Sequence[float]) -> dict[float, torch.Tensor]:
    """Ridge solutions. A weight is relative to the mean diagonal of ``gram``."""
    level, out = float(gram.diagonal().mean()), {}
    for w in weights:
        full = gram.clone()
        full.diagonal().add_(w * level)
        factor, bad = torch.linalg.cholesky_ex(full)
        if not int(bad):
            out[w] = torch.cholesky_solve(cross, factor).float()
    return out


def spectrum(gram: torch.Tensor, weight: float | None = None) -> dict:
    values = torch.linalg.eigvalsh(gram).clamp_min(0).flip(0)
    part = values.cumsum(0) / values.sum()
    out = {"participation_ratio": float(values.sum().square() / values.square().sum()), "largest_share": float(part[0]), "condition": float(values[0] / values[-1].clamp_min(1e-300)),
           "directions_for": {str(q): int((part < q).sum()) + 1 for q in (0.5, 0.9, 0.99)}}  # fmt: skip
    if weight is not None:
        add = weight * float(values.mean())
        out |= {"effective_rank": float((values / (values + add)).sum()), "condition_with_ridge": float((values[0] + add) / (values[-1] + add))}
    return out


def score(source: feedback.Reader, made: torch.Tensor, tokens: torch.Tensor, centre: torch.Tensor) -> dict[str, torch.Tensor]:
    target = source.table[tokens]
    return {"right": (source.nearest(made)[0] == tokens).float(), "cosine": torch.nn.functional.cosine_similarity(made, target),
            "centered": torch.nn.functional.cosine_similarity(made - centre, target - centre)}  # fmt: skip


def averages(found: Mapping[str, torch.Tensor]) -> dict:
    return {k: round(float(v.mean()), 4) for k, v in found.items()}


def choose(source: feedback.Reader, x: torch.Tensor, y: torch.Tensor, val: tuple[torch.Tensor, torch.Tensor], kinds: Sequence, weights: Sequence[float] = WEIGHTS) -> tuple[Rule, dict]:
    """Fit all settings and keep the one with the most right tokens on validation words. The cosine breaks ties."""
    centre, length = y.mean(0), float(y.norm(dim=-1).median())
    best, table = None, {}
    for kind in kinds:
        features = Scale.of(x, kind == "standard") if isinstance(kind, str) else Random(Scale.of(x, True), *kind, FEATURES).fit(x)
        gram, cross = moments(features, x, y - centre)
        for w, solution in solve(gram, cross, weights).items():
            rule = Rule(features, solution, centre, length)
            found = averages(score(source, rule(val[0]), val[1], centre))
            name = f"{kind if isinstance(kind, str) else '-'.join(map(str, kind))}/{w:g}"
            table[name] = found
            rank = found["right"], found["centered"]
            if best is None or rank > best[0]:
                best = rank, rule, name, gram, w
    if best is None:
        raise ArithmeticError("no setting could be solved")
    return best[1], {"chosen": best[2], "rows": len(x), "grid": table, "spectrum": spectrum(best[3], best[4])}


BINS = ((0.0, 0.1), (0.1, 0.5), (0.5, 0.9), (0.9, 1.01))


def table_of(source: Source, rule: Callable, pairs: Pairs) -> dict:
    """Vector measures, also apart for tokens that the encoder itself predicts, and by its confidence."""
    found = score(source, rule(pairs.states), pairs.tokens, getattr(rule, "mean", source.table.mean(0)))
    predicted = pairs.top == pairs.tokens
    part = lambda mask: {"rows": int(mask.sum()), **averages({k: v[mask] for k, v in found.items()})} if mask.any() else {"rows": 0}  # noqa: E731
    return {"all": part(torch.ones_like(predicted)), "encoder_right": part(predicted), "encoder_wrong": part(~predicted), "encoder_predicts": round(float(predicted.float().mean()), 4),
            "first_token": part(pairs.place == 0), "later_tokens": part(pairs.place > 0), "by_confidence": {f"{a}-{min(b, 1.0)}": part((pairs.p >= a) & (pairs.p < b)) for a, b in BINS}}  # fmt: skip


# Function: what the second pass makes of a vector


@dataclass
class Item:
    category: str
    name: str
    ids: list[int]
    vectors: dict[str, torch.Tensor] = field(default_factory=dict)


def noise_like(targets: torch.Tensor, count: int, generator: torch.Generator) -> torch.Tensor:
    """Gaussian vectors with the covariance of the targets, without their mean."""
    d = targets[:: max(len(targets) // 5000, 1)]
    d = d - d.mean(0)
    return torch.randn(count, len(d), generator=generator, device=d.device) @ d / math.sqrt(len(d))


def at_length(v: torch.Tensor, length: float) -> torch.Tensor:
    return v / v.norm(dim=-1, keepdim=True).clamp_min(1e-9) * length


def disturbed(target: torch.Tensor, noise: torch.Tensor, centre: torch.Tensor, cosine: float) -> torch.Tensor:
    """A vector with this centered cosine to the target. The error has the usual directions of word vectors."""
    d = target - centre
    unit = torch.nn.functional.normalize(d, dim=-1)
    side = torch.nn.functional.normalize(noise - (noise * unit).sum(-1, keepdim=True) * unit, dim=-1)
    return centre + d.norm(dim=-1, keepdim=True) * (cosine * unit + math.sqrt(1 - cosine**2) * side)


class Function:
    """Read rows in a context that never names the target."""

    def __init__(self, bench: feedback.Bench, targets: torch.Tensor, listed: Mapping[str, Sequence[str]]):
        self.bench, self.source, self.targets, self.listed = bench, bench.reader, targets, listed
        self.centre, self.length = targets.mean(0), float(targets.norm(dim=-1).median())

    def items(self, names: Sequence[tuple[str, str]], context: str, pairs: Pairs | None = None, rules: Mapping[str, Callable] | None = None) -> list[Item]:
        form, out = CONTEXTS[context], []
        for i, (category, name) in enumerate(names):
            ids = self.source.after(form.head.format(p=category), form.write(name))
            if len(ids) > ROWS:
                continue
            item = Item(category, name, ids, {"real": self.source.table[ids]})
            if pairs is not None:
                rows = pairs.rows(i)
                if pairs.tokens[rows].tolist() != ids:
                    raise ValueError(f"{name!r} has other tokens after its announcement")
                item.vectors |= {k: rule(pairs.states[rows]) for k, rule in (rules or {}).items()}
                item.vectors["predicted"] = self.source.table[pairs.top[rows]]
            out.append(item)
        return out

    def controls(self, items: Sequence[Item], seed: int, forms: Sequence[str] = CONTROLS) -> None:
        """Rows that do not hold the target. ``average`` holds a share of it."""
        g = torch.Generator(self.targets.device).manual_seed(seed)
        many = len({x.category for x in items}) > 1
        for i, item in enumerate(items):
            same = [x for x in items if len(x.ids) == len(item.ids) and x.name != item.name]
            own = [x for x in same if x.category == item.category]
            away = [x for x in same if x.category != item.category]
            rows = {"empty": self.targets[:0], "random": at_length(self.centre + noise_like(self.targets, len(item.ids), g), self.length)}
            if own:
                rows["other"] = own[i % len(own)].vectors["real"]
                group = [x.vectors["real"] for x in own[: 7 if not many else None]]
                rows["average"] = at_length(torch.stack([item.vectors["real"], *group]).mean(0), self.length)
            if away:
                rows["wrong_category"] = away[i % len(away)].vectors["real"]
            item.vectors |= {k: v for k, v in rows.items() if k in forms}

    def ask(self, items: Sequence[tuple[Item, str]], context: str, question: str) -> list[str]:
        """Answer a question about the rows of each item and form."""
        form = CONTEXTS[context]
        text = {c: (self.source.embed(form.head.format(p=c)), self.source.embed(form.close + question.format(p=c) + TURN)) for c in {x.category for x, _ in items}}
        rows = [torch.cat([text[x.category][0], x.vectors[f], text[x.category][1]]) for x, f in items]
        return [feedback.clean(a["text"]) for a in self.source.answers(rows)]

    def member(self, category: str, answer: str) -> bool:
        return any(feedback.same(answer, n) for n in self.listed.get(category, ()))

    def calibrate(self, items: Sequence[Item], context: str) -> dict:
        """Test every question on rows with known content. The first question with the best margin is kept."""
        jobs = [(x, f) for x in items for f in x.vectors]
        out: dict = {"questions": {}, "chosen": None, "context": context}
        best = None
        for name, question in QUESTIONS[context].items():
            answers, by = self.ask(jobs, context, question), defaultdict(list)
            for (item, form), a in zip(jobs, answers):
                by[form].append((feedback.same(a, item.name), self.member(item.category, a), not a, a))
            rates = {f: {"rows": len(r), "names_target": feedback.mean(x[0] for x in r), "names_a_member": feedback.mean(x[1] for x in r), "none": feedback.mean(x[2] for x in r),
                         "examples": [x[3] for x in r[:6]]} for f, r in by.items()}  # fmt: skip
            false = max(rates[f]["names_target"] for f in rates if f != "real")
            vague = max(rates[f]["names_a_member"] for f in ("average", "random", "empty") if f in rates)
            real = rates["real"]["names_target"]
            exact = real >= LIMITS["reads"] and false <= LIMITS["false_target"]
            out["questions"][name] = {"rates": rates, "exact_target": exact, "valid_member": exact and vague <= LIMITS["false_member"]}
            if exact and (best is None or real - false > best):
                best, out["chosen"] = real - false, name
        return out

    def measure(self, items: Sequence[Item], context: str, question: str | None) -> list[dict]:
        """Compare all forms with the tokens themselves at the same place."""
        heads = {c: self.source.embed(CONTEXTS[context].head.format(p=c)) for c in {x.category for x in items}}
        jobs = [(x, f) for x in items for f, v in x.vectors.items() if len(v)]
        taps = self.source.states([torch.cat([heads[x.category], x.vectors[f]]) for x, f in jobs], [len(x.ids) for x, _ in jobs])
        fused = self.bench.fuse(taps)
        answers = self.ask(jobs, context, QUESTIONS[context][question]) if question else [None] * len(jobs)
        real = {id(x): i for i, (x, f) in enumerate(jobs) if f == "real"}
        banks = {n: ([x for x in items if len(x.ids) == n], None) for n in {len(x.ids) for x in items}}
        banks = {n: (found, torch.stack([fused[real[id(x)]] for x in found])) for n, (found, _) in banks.items()}
        out = []
        for i, (item, form) in enumerate(jobs):
            others, bank = banks[len(item.ids)]
            cost = cosine_cost(fused[i][None], bank)[0]
            own = next(k for k, x in enumerate(others) if x is item)
            rest = torch.tensor([k for k, x in enumerate(others) if not feedback.same(x.name, item.name)], device=cost.device, dtype=torch.long)
            nearest = float(cost[rest].min()) if len(rest) else None
            vectors, target = item.vectors[form], item.vectors["real"]
            token, _ = self.source.nearest(vectors)
            listed, answer = self.bench.listed(fused[i]), answers[i]
            row = {
                "category": item.category, "name": item.name, "rows": len(item.ids), "form": form,
                "tokens_right": bool((token == torch.tensor(item.ids, device=token.device)).all()),
                "cosine": float(torch.nn.functional.cosine_similarity(vectors, target).mean()),
                "centered": float(torch.nn.functional.cosine_similarity(vectors - self.centre, target - self.centre).mean()),
                "answer": answer, "named": None if answer is None else feedback.same(answer, item.name),
                "other_member": None if answer is None else not feedback.same(answer, item.name) and self.member(item.category, answer),
                "taps": self.bench.compare(taps[i], taps[real[id(item)]]), "distance": float(cost[own]), "distance_to_other": nearest,
                "identified": None if nearest is None else float(cost[own]) <= self.bench.margin * nearest,
                "natural_name": bool(listed) and listed[0] == item.name,
                "consistency_rank": self.bench.nature(taps[i], fused[i])["consistency_rank"],
            }  # fmt: skip
            row["rebuilt"] = None if answer is None or nearest is None else row["named"] and row["identified"]
            out.append(feedback.compact(row))
        return out


# Result


def summarize(rows: Sequence[Mapping]) -> dict:
    """Means of all measures, first inside each category."""
    out: dict = {}
    keys = ("tokens_right", "cosine", "centered", "named", "other_member", "identified", "rebuilt", "natural_name", "distance", "distance_to_other", "consistency_rank")
    for form in dict.fromkeys(r["form"] for r in rows):
        by = defaultdict(list)
        for r in rows:
            if r["form"] == form:
                by[r["category"]].append(r)
        mean = lambda get, by=by: feedback.mean(feedback.mean(get(r) for r in found) for found in by.values())  # noqa: E731
        entry = {"rows": sum(map(len, by.values())), **{k: mean(lambda r, k=k: r[k]) for k in keys}, "taps": [mean(lambda r, k=k: r["taps"][k]) for k in range(len(rows[0]["taps"]))]}
        entry["by_length"] = {str(n): [feedback.mean(r["rebuilt"] for r in x), len(x)] for n in range(1, ROWS + 1) if (x := [r for f in by.values() for r in f if r["rows"] == n])}
        out[form] = entry
    return out


def compare(rows: Sequence[Mapping], a: str, b: str) -> dict:
    """Sign test over categories: does ``a`` rebuild more names than ``b``?"""
    rate = lambda form, c: feedback.mean(r["rebuilt"] for r in rows if r["form"] == form and r["category"] == c)  # noqa: E731
    pairs = [(x, y) for c in dict.fromkeys(r["category"] for r in rows) if None not in (x := rate(a, c), y := rate(b, c))]
    more, less = sum(x > y for x, y in pairs), sum(x < y for x, y in pairs)
    return {"more": more, "less": less, "equal": len(pairs) - more - less, "p_value": sign_test(more, less)}


def judge(result: Mapping) -> dict:
    out: dict = {"reader": {c: {"chosen": r["chosen"]} for c, r in result["reader"].items()}, "function": {}, "verdict": {}}
    for part, rows in result["function"].items():
        if not rows:
            continue
        out["function"][part] = {"forms": summarize(rows)}
        # Names whose every token is the encoder's own first choice. Here only the rule can fail.
        sure = {(r["category"], r["name"]) for r in rows if r["form"] == "predicted" and r["tokens_right"]}
        out["function"][part]["encoder_right"] = {"names": len(sure), "forms": summarize([r for r in rows if (r["category"], r["name"]) in sure])}
        forms = out["function"][part]["forms"]
        rules = [f for f in ("linear", "nonlinear", "embedding") if f in forms]
        out["function"][part]["against_random"] = {f: compare(rows, f, "random") for f in rules if "random" in forms}
        if "nonlinear" in forms and "linear" in forms:
            out["function"][part]["nonlinear_against_linear"] = compare(rows, "nonlinear", "linear")
        for f in rules:
            rate, real = forms[f]["rebuilt"], forms["real"]["named"]
            word = "not readable" if rate is None or real < LIMITS["reads"] else "rebuilt" if rate >= LIMITS["rebuilt"] else "partly" if rate >= LIMITS["partly"] else "not shown"
            out["verdict"].setdefault(part, {})[f] = word
    return out


# Commands


def spellings(tokenizer, prompt: str, name: str) -> list[str]:
    ids = lambda text: list(tokenizer(text).input_ids)  # noqa: E731
    out = []
    for form in CONTEXTS.values():
        head = form.head.format(p=prompt)
        out += [tokenizer.decode([i]) for i in ids(head + form.write(name))[len(ids(head)) :]]
    return out


def load_splits(tokenizer, words: Sequence[str]) -> Splits:
    return split_words(vocabulary_words(words), inventory.load()[0], lambda n: spellings(tokenizer, "a thing", n))


def prompt_for(word: str, prompts: Sequence[str]) -> str:
    return prompts[int(share("prompt/" + word) * len(prompts))]


def prepare(args) -> dict:
    """Count words and tokens and check that no name changes the tokens before it. Loads no model."""
    from safetensors import safe_open
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
    words = feedback.vocabulary(tokenizer, krea2.QWEN3_VL_4B_TEXT["vocab_size"])
    splits, ids = load_splits(tokenizer, words), lambda text: list(tokenizer(text).input_ids)
    prompts = [c.prompt for c in inventory.load()[0]["train"]]
    changed, rows, tokens = Counter(), Counter(), defaultdict(set)
    for part in ("fit", "val", "test", "fit_names", "held_names", "dev_names"):
        for x in getattr(splits, part):
            prompt, name = x if isinstance(x, tuple) else (prompt_for(x, prompts), x)
            for c, form in CONTEXTS.items():
                for text in (form.announced.format(p=prompt, n=name), form.head.format(p=prompt)):
                    head, full = ids(text), ids(text + form.write(name))
                    if full[: len(head)] != head:
                        changed[f"{part}.{c}"] += 1
                own = full[len(head) :]
                rows[f"{part}.{c}.{len(own)}"] += 1
                tokens[f"{part}.{c}"] |= set(own)
    fitted = {t for part in ("fit", "fit_names") for c in FITTED for t in tokens[f"{part}.{c}"] if key(words[t]) not in splits.closed}
    with safe_open(krea2.resolve_weight_files(args.text_encoder)[0], "pt") as f:
        output = [k for k in f.keys() if "lm_head" in k]
    count = {p: len(getattr(splits, p)) for p in ("fit", "val", "test", "fit_names", "held_names", "dev_names")}
    return {"code": generate.code_state(contract.ROOT), "single_token_words": len(vocabulary_words(words)), "count": count, "closed_keys": len(splits.closed), "changed_tokens": dict(changed),
            "names_by_tokens": dict(sorted(rows.items())), "different_tokens": {k: len(v) for k, v in tokens.items()}, "fitted_tokens": len(fitted),
            "held_names_of_fitted_tokens": {c: sum(all(t in fitted for t in ids(CONTEXTS[c].head.format(p=p) + CONTEXTS[c].write(n))[len(ids(CONTEXTS[c].head.format(p=p))) :]) for p, n in splits.held_names) for c in CONTEXTS},
            "examples": {p: getattr(splits, p)[:: max(count[p] // 12, 1)][:12] for p in count}, "separate_output_matrix": output,
            "sha256": {n: krea2.sha256_file(f) for n in ("weights", "text_encoder") for f in krea2.resolve_weight_files(getattr(args, n))}}  # fmt: skip


def spread(names: Sequence[tuple[str, str]], count: int) -> list[tuple[str, str]]:
    """Up to ``count`` names, taken from the categories in turn."""
    by = defaultdict(list)
    for x in names:
        by[x[0]].append(x)
    turns = [group[k] for k in range(max(map(len, by.values()), default=0)) for group in by.values() if k < len(group)]
    return turns[:count]


def setup(args) -> tuple[Source, feedback.Bench, Splits, dict, list[str]]:
    text = krea2.TextEncoder.load(args.text_encoder, args.tokenizer, args.device)
    encoder = train.Encoder(text, train.load_fusion(args.weights, args.device))
    source = Source(encoder)
    data = inventory.load()[0]
    splits, prompts = load_splits(source.tokenizer, source.words), [c.prompt for c in data["train"]]
    judge_ = train.Judge(torch.load(args.slots / "states.pt", weights_only=True, map_location="cpu"), train.Settings.slots)
    natural = [x for x in splits.fit_names if len(source.after(f"{KREA}{x[0]},", f" {x[1]}")) <= ROWS]
    bench = feedback.Bench(source, judge_, natural[:: max(len(natural) // 600, 1)][:600], transfer.positions((26, 29, 32, 35)))
    return source, bench, splits, {c.prompt: list(c.names) for part in ("train", "dev") for c in data[part]}, prompts


def run(args) -> dict:
    budget, out = transfer.Budget(args.minutes, STARTED, reserve=15.0), args.out
    if out.exists():
        raise FileExistsError(f"{out.name} exists; use another folder for another run")
    out.mkdir(parents=True)
    commit, changed = generate.code_state(contract.ROOT)
    timing: dict = {"commit": commit, "uncommitted_changes": changed, "torch": torch.__version__, "limit_minutes": args.minutes, "stopped": None}
    write = lambda name, data: (out / name).write_text(json.dumps(data, indent=None if name == "function.json" else 1))  # noqa: E731

    def log(name: str) -> None:
        timing[name] = round(budget.elapsed(), 1)
        write("run.json", timing)
        print(f"{budget.elapsed():.0f} s: {name}", flush=True)
        (out / "progress.txt").write_text(f"{budget.elapsed():.0f} s: {name}\n")

    source, bench, splits, listed, prompts = setup(args)
    words = lambda chosen: [(prompt_for(w, prompts), w) for w in chosen]  # noqa: E731
    log("loaded")

    # 1. The reader, on names and words that no later part uses. Its question is written before any rule exists.
    start = Function(bench, source.table[[source.after(CONTEXTS["plain"].head, " " + w)[0] for w in splits.fit]], listed)
    result: dict = {"reader": {}, "function": {}}
    for i, context in enumerate(QUESTIONS):
        chosen = [("", w) for w in splits.val[:CALIBRATION]] if context == "plain" else calibration_names(source, splits, context)
        items = start.items(chosen, context)
        start.controls(items, i)
        result["reader"][context] = start.calibrate(items, context)
    write("reader.json", result["reader"])
    log("reader checked")

    # 2. States before announced words.
    fit = [source.pairs(words(splits.fit), c) for c in FITTED] + [source.pairs(splits.fit_names, c) for c in ("place", "ask")]
    open_ = torch.tensor([key(w) not in splits.closed for w in source.words], device=source.table.device)
    fit = [p.take(open_[p.tokens]) for p in fit]
    x, t = merge(fit)
    seen = torch.zeros(len(source.table), dtype=torch.bool, device=t.device)
    seen[t] = True
    closed = lambda p: p.take(~seen[p.tokens])  # noqa: E731
    val = {c: closed(source.pairs(words(splits.val), c)) for c in FITTED}
    test: dict[str, dict[str, Pairs]] = {"unseen words": {c: closed(source.pairs(words(splits.test), c)) for c in CONTEXTS}}
    test["seen words"] = {c: source.pairs(words(splits.fit[:: max(len(splits.fit) // HELD_WORDS, 1)]), c) for c in CONTEXTS}
    known = lambda c, p, n: bool(seen[source.after(CONTEXTS[c].head.format(p=p), CONTEXTS[c].write(n))].all())  # noqa: E731
    composed = {c: [x for x in splits.held_names if known(c, *x)] for c in ("place", "ask", "new")}
    test["unseen names of seen tokens"] = {c: source.pairs(names, c) for c, names in composed.items() if names}
    test["unseen names of unseen tokens"] = {c: source.pairs(splits.dev_names, c) for c in ("place", "ask", "new")}
    pack = lambda p: {**{k: getattr(p, k).cpu() for k in ("tokens", "p", "top", "item", "place")}, "states": p.states.to(torch.bfloat16).cpu(), "names": p.names, "context": p.context}  # noqa: E731
    torch.save({"fit": [pack(p) for p in fit], "val": {k: pack(p) for k, p in val.items()}, "test": {s: {k: pack(p) for k, p in by.items()} for s, by in test.items()}}, out / "pairs.pt")
    log("states read")

    # 3. The two fits. Validation words choose all settings.
    y, held = source.table[t], merge(list(val.values()))
    rules, report = {}, {"fit_rows": len(x), "fit_tokens": int(seen.sum()), "composed_names": {c: len(v) for c, v in composed.items()}}
    for name, kinds in (("linear", ("plain", "standard")), ("nonlinear", KINDS)):
        rules[name], report[name] = choose(source, x, y, held, kinds)
        report[name]["fit"] = averages(score(source, rules[name](x), t, rules[name].mean))
        report[name]["strata"] = {s: {c: table_of(source, rules[name], p) for c, p in by.items()} for s, by in test.items()}
        write("fit.json", report)
        log(f"{name} fitted")

    # 4. Function, only with a reader that passed.
    f = Function(bench, y, listed)
    ask = {c: r["chosen"] for c, r in result["reader"].items()}
    dev, some = test["unseen names of unseen tokens"], spread(composed["place"], JUDGED_WORDS)
    jobs = [("names, place", "place", splits.dev_names, dev["place"], CONTROLS[:4]), ("names, ask", "ask", splits.dev_names, dev["ask"], CONTROLS[:4]), ("dose, place", "place", splits.dev_names, None, ()),
            ("seen tokens, place", "place", some, None, ("random",)), ("words, plain", "plain", [("", w) for w in splits.test[:JUDGED_WORDS]], None, ("random", "other"))]  # fmt: skip
    for i, (part, context, names, pairs, controls) in enumerate(jobs):
        if not names:
            continue
        if not budget.allows_batch():
            timing["stopped"] = f"before {part}"
            break
        began = time.monotonic()
        dose = part.startswith("dose")
        items = f.items(names, context, None if dose else pairs or source.pairs(names, context), rules)
        f.controls(items, 100 + i, controls)
        if dose:
            g = torch.Generator(y.device).manual_seed(7)
            for item in items:
                noise = noise_like(y, len(item.ids), g)
                item.vectors |= {f"cosine {c}": at_length(disturbed(item.vectors["real"], noise, f.centre, c), f.length) for c in DOSES}
        result["function"][part] = f.measure(items, context, ask[context])
        budget.note(time.monotonic() - began)
        write("function.json", result)
        log(part)
    if args.device == "cuda":
        timing["peak_allocated_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
    write("function.json", result)
    log("end")
    return result


def calibration_names(source: Source, splits: Splits, context: str) -> list[tuple[str, str]]:
    """Fit names from 12 categories, four each, so that every name has members and strangers beside it."""
    form = CONTEXTS[context]
    short = [x for x in splits.fit_names if len(source.after(form.head.format(p=x[0]), form.write(x[1]))) <= ROWS]
    by = defaultdict(list)
    for x in short:
        by[x[0]].append(x)
    chosen = sorted((c for c in by if len(by[c]) >= 4), key=share)[: CALIBRATION // 4]
    return [x for c in chosen for x in by[c][:4]]


# Embedding geometry, on the CPU


def powers(second: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    values, vectors = torch.linalg.eigh(second.double())
    return values.clamp_min(0), vectors


def embedding_rules(source: feedback.Reader, x: torch.Tensor, y: torch.Tensor) -> dict[str, Rule]:
    """Rules built from the encoder's own input matrix ``E``. They hold no token list, only a width-by-width matrix.

    ``raw`` has no fitted number. ``gram`` fits one scale, ``diagonal`` one number for each direction. ``prior`` is a
    ridge fit that starts from ``gram`` and not from zero.
    """
    table = source.table[source.usable]
    order = torch.arange(len(source.table), device=table.device)[source.usable].float()
    centre, length, mx = y.mean(0), float(y.norm(dim=-1).median()), x.mean(0)
    same, shifted = (lambda s: s.float()), (lambda s: s.float() - mx)
    d, t = x - mx, y - centre
    out = {"raw": Rule(same, (table.T @ table).float(), torch.zeros_like(centre), length)}
    # The token index follows the merge order and stands in for frequency, which the model files do not hold.
    for name, weight in (("uniform", torch.ones_like(order)), ("frequent", 1 / (order + 1000))):
        weight = weight / weight.sum()
        c = table - weight @ table
        values, vectors = powers((c * weight[:, None]).T @ c)
        turned, aim = (d.double() @ vectors), (t.double() @ vectors)
        for power in (0.5, 1.0, 1.5):
            part = values**power
            alpha = float((turned * part * aim).sum() / (turned * part).square().sum())
            out[f"{name} gram^{power}"] = Rule(shifted, (alpha * (vectors * part) @ vectors.T).float(), centre, length)
        for rank in (64, 256, 1024):
            if rank < len(values):
                part = values.clone()
                part[:-rank] = 0
                alpha = float((turned * part * aim).sum() / (turned * part).square().sum())
                out[f"{name} gram, rank {rank}"] = Rule(shifted, (alpha * (vectors * part) @ vectors.T).float(), centre, length)
        own = (turned * aim).sum(0) / turned.square().sum(0).clamp_min(1e-30)
        out[f"{name} diagonal"] = Rule(shifted, ((vectors * own) @ vectors.T).float(), centre, length)
    start = out["uniform gram^1.0"].weight
    gram, cross = moments(shifted, x, t - d @ start)
    for w, extra in solve(gram, cross, WEIGHTS).items():
        out[f"prior/{w:g}"] = Rule(shifted, start + extra, centre, length)
    return out


def whitened(x: torch.Tensor, y: torch.Tensor, floors: Sequence[float] = (1e-3, 1e-2, 1e-1), weights: Sequence[float] = WEIGHTS) -> dict[str, Rule]:
    """Ridge on whitened states. ``floor`` limits the gain of weak directions."""
    mx, centre, length, out = x.mean(0), y.mean(0), float(y.norm(dim=-1).median()), {}
    values, vectors = powers((x - mx).T @ (x - mx) / len(x))
    for floor in floors:
        matrix = (vectors / (values + floor * values.mean()).sqrt()).float()
        features = lambda s, m=matrix: (s.float() - mx) @ m  # noqa: E731
        gram, cross = moments(features, x, y - centre)
        out |= {f"whitened-{floor:g}/{w:g}": Rule(features, s, centre, length) for w, s in solve(gram, cross, weights).items()}
    return out


def without_leading(x: torch.Tensor, y: torch.Tensor, weight: float, counts: Sequence[int] = (0, 1, 4, 16, 64)) -> dict[str, Rule]:
    """The linear fit after removal of the strongest directions of the states."""
    mx, centre, length, out = x.mean(0), y.mean(0), float(y.norm(dim=-1).median()), {}
    _, vectors = powers((x - mx).T @ (x - mx))
    for k in counts:
        if k >= vectors.shape[1]:
            continue
        lead = vectors[:, vectors.shape[1] - k :].float()
        features = lambda s, v=lead: (d := s.float() - mx) - d @ v @ v.T  # noqa: E731
        gram, cross = moments(features, x, y - centre)
        for w, solution in solve(gram, cross, [weight]).items():
            out[f"without {k}"] = Rule(features, solution, centre, length)
    return out


def nuisance(fit: Sequence[Pairs]) -> dict:
    """How much of the state variance belongs to the word, to the context, and to neither, for words read in all contexts."""
    by: dict = defaultdict(dict)
    for p in fit[: len(FITTED)]:
        first = p.place == 0
        for state, item in zip(p.states[first], p.item[first].tolist()):
            by[item][p.context] = state
    full = [torch.stack([v[c] for c in FITTED]) for v in by.values() if len(v) == len(FITTED)][:4000]
    x = torch.stack(full).float()
    grand, word, context = x.mean((0, 1)), x.mean(1), x.mean(0)
    parts = {"context": (context - grand).square().sum(-1).mean(), "word": (word - grand).square().sum(-1).mean()}
    total = (x - grand).square().sum(-1).mean()
    found = {k: float(v / total) for k, v in parts.items()}
    lead = powers((x - grand).flatten(0, 1).T @ (x - grand).flatten(0, 1))[1][:, -8:].float()
    inside = lambda v: (v @ lead).square().sum(0) / len(v)  # noqa: E731
    all_ = inside((x - grand).flatten(0, 1))
    return {"words": len(x), **found, "neither": 1 - sum(found.values()), "leading_directions": {"share_of_variance": (all_ / total).flip(0).tolist(),
            "part_from_context": (inside(context - grand) / all_).flip(0).tolist(), "part_from_word": (inside(word - grand) / all_).flip(0).tolist()}}  # fmt: skip


def anchored(source: feedback.Reader, states: torch.Tensor, tokens: torch.Tensor, count: int, exclude: bool, seed: int = 0) -> torch.Tensor:
    """Expected input vector over ``count`` random entries. This is a dictionary of entries, also when it is small."""
    usable = source.usable.nonzero()[:, 0]
    chosen = usable[torch.randperm(len(usable), generator=torch.Generator().manual_seed(seed))[:count].to(usable.device)]
    out = []
    for s, t in zip(states.split(512), tokens.split(512)):
        logits = s.float() @ source.table[chosen].T
        if exclude:
            logits = logits.masked_fill(chosen[None] == t[:, None], -torch.inf)
        out.append(logits.softmax(-1) @ source.table[chosen])
    return torch.cat(out)


def load_pairs(file: Path, device) -> tuple[list[Pairs], dict[str, Pairs], dict[str, dict[str, Pairs]]]:
    data = torch.load(file, weights_only=True)
    open_pairs = lambda d: Pairs(*(d[k].to(device) for k in ("states", "tokens", "p", "top", "item", "place")), [tuple(n) for n in d["names"]], d["context"])  # noqa: E731
    fit = [open_pairs(d) for d in data["fit"]]
    val = {k: open_pairs(d) for k, d in data["val"].items()}
    test = {s: {k: open_pairs(d) for k, d in by.items()} for s, by in data["test"].items()}
    for p in (*fit, *val.values(), *(p for by in test.values() for p in by.values())):
        p.states = p.states.float()
    return fit, val, test


def offline(args) -> dict:
    """Analyze the stored states and the input matrix. Then read the best embedding rule with the encoder, on the CPU."""
    out, began = args.out, time.monotonic()
    log = lambda text: print(f"{time.monotonic() - began:.0f} s: {text}", flush=True)  # noqa: E731
    source, bench, splits, listed, _ = setup(args)
    device = source.table.device
    fit, val, test = load_pairs(out / "pairs.pt", device)
    x, t = merge(fit)
    y, held = source.table[t], merge(list(val.values()))
    words, names = merge([test["unseen words"][c] for c in FITTED]), merge([test["unseen names of unseen tokens"][c] for c in ("place", "ask")])
    centre = y.mean(0)
    report: dict = {"rows": len(x), "nuisance": nuisance(fit)}
    write = lambda: (out / "geometry.json").write_text(json.dumps(report, indent=1))  # noqa: E731
    rate = lambda rule: {k: averages(score(source, rule(s), a, centre)) for k, (s, a) in (("validation", held), ("words", words), ("names", names))}  # noqa: E731

    table = source.table[source.usable]
    c = table - table.mean(0)
    linear_x = x - x.mean(0)
    values, vectors = powers(linear_x.T @ linear_x)
    ranked = lambda s: ((s - x.mean(0)).double() @ vectors).flip(1).square()  # noqa: E731
    energy = {k: ranked(s) for k, s in (("fit", x), ("words", words[0]), ("names", names[0]))}
    report["spectra"] = {"states": spectrum(linear_x.double().T @ linear_x.double()), "targets": spectrum(((y - centre).T @ (y - centre)).double()), "input_matrix": spectrum((c.T @ c).double()),
                         "input_matrix_not_centered": spectrum((table.T @ table).double()),
                         "state_energy_in_first": {k: {str(n): float((e[:, :n].sum(1) / e.sum(1)).mean()) for n in (1, 8, 64, 256, 1024)} for k, e in energy.items()},
                         "length_of_mean_shift": {k: float((s.mean(0) - x.mean(0)).norm() / linear_x.norm(dim=1).mean()) for k, (s, _) in (("words", words), ("names", names))}}  # fmt: skip
    write()
    log("spectra")

    rule, chosen = choose(source, x, y, held, ("plain", "standard"))
    weight = float(chosen["chosen"].split("/")[1])
    report["linear"] = {**chosen, **rate(rule)}
    e = rule.weight if isinstance(rule.features, Scale) and bool((rule.features.std == 1).all()) else None
    if e is not None:
        gram = c.T @ c
        report["linear"]["cosine_of_map_and_input_covariance"] = float((e * gram).sum() / e.norm() / gram.norm())
    # Whole words are drawn, with all rows that share their target.
    ranks = torch.tensor([share(key(w)) for w in source.words], device=device)[t]
    report["samples"] = {}
    config = json.loads((out / "fit.json").read_text())["nonlinear"]["chosen"]
    kind, w = config.rsplit("/", 1)
    kind = kind.split("-")[0], float(kind.split("-")[1])
    for part in (1 / 16, 1 / 8, 1 / 4, 1 / 2, 1.0):
        mask = ranks <= ranks.quantile(part) if len(ranks) < 1e6 else ranks <= part
        entry = {"rows": int(mask.sum()), "tokens": len(t[mask].unique())}
        for name, kinds, weights in (("linear", ("plain", "standard"), WEIGHTS), ("nonlinear", (kind,), [float(w) * k for k in (0.1, 1, 10)])):
            entry[name] = rate(choose(source, x[mask], y[mask], held, kinds, weights)[0])
        report["samples"][f"{part:g}"] = entry
        write()
        log(f"samples {part:g}")

    families = {"whitened": whitened(x, y), "without_leading": without_leading(x, y, weight), "embedding": embedding_rules(source, x, y)}
    for name, rules in families.items():
        report[name] = {k: rate(r) for k, r in rules.items()}
        write()
        log(name)
    report["reference"] = {
        "projection": {k: {"right": float((source.logits(s).argmax(-1) == a).float().mean())} for k, (s, a) in (("validation", held), ("words", words), ("names", names))},
        "expected": rate(lambda s: torch.cat([source.logits(q).softmax(-1) @ source.table for q in s.split(512)])),
        "anchors": {f"{n}, target {'out' if ex else 'free'}": {k: averages(score(source, anchored(source, s, a, n, ex), a, centre)) for k, (s, a) in (("words", words), ("names", names))}
                    for n in (1024, 8192, 32768, len(table)) if n <= len(table) for ex in (False, True)},
    }  # fmt: skip
    write()
    log("references")
    # Validation words choose the rule that the encoder then reads. The test words and names play no part in it.
    pick = max(families["embedding"], key=lambda k: (report["embedding"][k]["validation"]["right"], report["embedding"][k]["validation"]["centered"]))
    report["chosen_embedding_rule"] = pick
    reader = json.loads((out / "reader.json").read_text())
    f, function = Function(bench, y, listed), {}
    for context in ("place", "ask"):
        items = f.items(splits.dev_names, context, test["unseen names of unseen tokens"][context], {"linear": rule, "embedding": families["embedding"][pick]})
        f.controls(items, 100, ("random",))
        function[f"names, {context}"] = f.measure(items, context, reader[context]["chosen"])
        (out / "function-offline.json").write_text(json.dumps({"reader": reader, "function": function}))
        log(f"read {context}")
    write()
    return {"reader": reader, "function": function}


# Analysis chosen after the run


def related(word: str, others: Sequence[str]) -> bool:
    """Does another word share the start, as other forms of a word do?"""
    start = word[: max(4, len(word) - 3)]
    return any(o.startswith(start) and o != word for o in others)


def explore(args) -> None:
    """Which fit pairs were useful? This was chosen after the results were seen. It describes and decides nothing.

    Many announced words were not what the encoder expected next. The same fits are repeated on parts of the pairs, and
    with the encoder's own expectation as the target, which needs no announcement.
    """
    out, began = args.out, time.monotonic()
    log = lambda text: print(f"{time.monotonic() - began:.0f} s: {text}", flush=True)  # noqa: E731
    source, bench, splits, listed, _ = setup(args)
    fit, val, test = load_pairs(out / "pairs.pt", source.table.device)
    open_ = torch.tensor([key(w) not in splits.closed for w in source.words], device=source.table.device)
    sure = lambda p: p.take(p.top == p.tokens)  # noqa: E731

    def own(p: Pairs) -> Pairs:
        """The encoder's first choice takes the place of the announced token."""
        return Pairs(p.states, p.top, p.p, p.top, p.item, p.place, p.names, p.context).take(open_[p.top])

    groups = {"all": (fit, list(val.values()))}
    groups |= {c: ([p for p in fit if p.context == c], [val[c]]) for c in FITTED}
    groups |= {"expected tokens": ([sure(p) for p in fit], [sure(p) for p in val.values()]), "own first choice": ([own(p) for p in fit], [sure(p) for p in val.values()])}
    y_all = source.table[merge(fit)[1]]
    report: dict = {"fits": {}, "relatives": {}}
    write = lambda: (out / "explored.json").write_text(json.dumps(report, indent=1))  # noqa: E731
    kept = {}
    for name, (rows, held) in groups.items():
        x, t = merge(rows)
        h = merge(held)
        entry = {"rows": len(x), "tokens": len(t.unique()), "validation_rows": len(h[0])}
        for family, kinds in (("linear", ("plain", "standard")), ("nonlinear", (("cos", 1.0), ("cos", 2.0), ("relu", 1.0)))):
            if len(x) < 2 or not len(h[0]):
                continue
            rule, facts = choose(source, x, source.table[t], h, kinds, (1e-4, 1e-3, 1e-2, 1e-1))
            entry[family] = {"chosen": facts["chosen"], "effective_rank": facts["spectrum"]["effective_rank"],
                             "strata": {s: {c: {k: v for k, v in table_of(source, rule, p).items() if k in ("all", "encoder_right", "first_token", "later_tokens")} for c, p in by.items()}
                                        for s, by in test.items()}}  # fmt: skip
            kept[name, family] = rule
        report["fits"][name] = entry
        write()
        log(name)
    # Other forms of a word in the fit could carry the result for unseen words.
    function = json.loads((out / "function.json").read_text())["function"].get("words, plain", [])
    for form in ("linear", "nonlinear"):
        rows = [r for r in function if r["form"] == form]
        parts = {k: [r for r in rows if related(r["name"], splits.fit) == v] for k, v in (("with", True), ("without", False))}
        report["relatives"][form] = {k: {"words": len(p), **{m: feedback.mean(r[m] for r in p) for m in ("named", "identified", "rebuilt", "tokens_right", "centered")}} for k, p in parts.items()}
    write()
    log("relatives")
    # States only. The reader stays out, because its question did not pass for names.
    f, found = Function(bench, y_all, listed), {}
    rules = {n: kept[n, "nonlinear"] for n in ("expected tokens", "own first choice") if (n, "nonlinear") in kept}
    for context in ("place", "ask"):
        items = f.items(splits.dev_names, context, test["unseen names of unseen tokens"][context], rules)
        found[f"names, {context}"] = f.measure(items, context, None)
        log(f"read {context}")
    items = f.items([("", w) for w in splits.test[:JUDGED_WORDS]], "plain")
    g = torch.Generator(y_all.device).manual_seed(8)
    for item in items:
        noise = noise_like(y_all, len(item.ids), g)
        item.vectors |= {f"cosine {c}": at_length(disturbed(item.vectors["real"], noise, f.centre, c), f.length) for c in (0.5, 0.35, 0.23)}
    found["dose, plain"] = f.measure(items, "plain", None)
    report["states"] = {part: summarize(rows) for part, rows in found.items()}
    write()
    log("done")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("prepare", "run", "offline", "explore", "judge"))
    for name in ("text-encoder", "tokenizer", "weights", "slots"):
        parser.add_argument(f"--{name}", type=Path)
    parser.add_argument("--out", type=Path, default=Path("runs/krea2-reconstruction"))
    parser.add_argument("--minutes", type=float, default=8.5, help="no part starts after this limit; loading counts")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    contract.check_files()
    if args.command == "judge":
        for stem in ("function", "function-offline"):
            if (args.out / f"{stem}.json").exists():
                (args.out / f"{stem.replace('function', 'judged')}.json").write_text(json.dumps(judge(json.loads((args.out / f"{stem}.json").read_text())), indent=1))
        return 0
    if None in (args.text_encoder, args.tokenizer, args.weights, args.slots):
        parser.error(f"{args.command} needs --text-encoder, --tokenizer, --weights and --slots")
    if args.command == "prepare":
        print(json.dumps(prepare(args), indent=1))
    elif args.command == "run":
        (args.out / "judged.json").write_text(json.dumps(judge(run(args)), indent=1))
    else:
        if args.device != "cpu":
            parser.error(f"{args.command} runs on the CPU; use --device cpu")
        if args.command == "explore":
            explore(args)
            return 0
        (args.out / "judged-offline.json").write_text(json.dumps(judge(offline(args)), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
