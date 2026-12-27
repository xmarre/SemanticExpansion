"""Test the choice of kinds on artificial categories where the answer is known. No model, no image, CPU only.

A category has 16 valid kinds. Half of them are listed for training, the others are valid and unlisted. Categories take
their kinds from one pool, as real categories do. A test category is new, and one fifth of the pool never trains. The
context of a category is a weighted sum of patterns of its kinds, as the state before a choice is, plus noise.

Two kinds of training are compared: one list for each category, and the choice of the encoder itself in many contexts.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import torch

from semantic_expansion.slots import selection
from semantic_expansion.slots.objective import assign
from semantic_expansion.slots.selection import gap, unit

KINDS, CODE, CONTEXT, UNSEEN, POOL = 16, 32, 384, 48, 4096
MARGIN = 0.6


@dataclass
class World:
    codes: torch.Tensor  # (categories, KINDS, CODE); the first half of the kinds is listed
    identity: torch.Tensor  # (categories, KINDS); equal numbers are the same kind
    context: torch.Tensor  # (categories, CONTEXT)
    pattern: Callable[[torch.Tensor], torch.Tensor]
    pool: torch.Tensor  # all kinds; every fifth one never trains

    @property
    def listed(self) -> torch.Tensor:
        return self.codes[:, : KINDS // 2]


def standard(w: World, train: int) -> torch.Tensor:
    """Contexts in units of the training categories."""
    seen = w.context[:train]
    return (w.context - seen.mean(0)) / seen.std(0)


def world(seed: int, categories: int, kinds: int = POOL, dominance: float = 1.0) -> World:
    g = torch.Generator().manual_seed(seed)
    areas = unit(torch.randn(kinds // 64, CODE, generator=g))
    pool = unit(areas.repeat_interleave(64, 0) + unit(torch.randn(kinds, CODE, generator=g)))
    around = pool[torch.randint(kinds, (categories,), generator=g)]
    identity = (unit(around + 0.7 * unit(torch.randn(categories, CODE, generator=g))) @ pool.T).topk(KINDS, 1).indices
    identity = identity.gather(1, torch.rand(categories, KINDS, generator=g).argsort(1))
    # Kinds that no list may hold go to the unlisted half.
    identity = identity.gather(1, (identity % 5 == 0).long().argsort(dim=1, stable=True))
    codes = pool[identity]
    weight = (dominance * torch.randn(categories, KINDS, generator=g)).softmax(-1)
    # Every kind writes its own pattern, and the context is their weighted sum. A reader that knows all patterns can
    # find the kinds again, as the output matrix of a language model does with its vocabulary.
    matrix, bias = 2 * torch.randn(CODE, CONTEXT, generator=g), torch.randn(CONTEXT, generator=g)
    pattern = lambda x: torch.tanh(x @ matrix + bias)  # noqa: E731
    context = torch.einsum("ck,ckd->cd", weight, pattern(codes)) + 0.05 * torch.randn(categories, CONTEXT, generator=g)
    return World(codes, identity, context, pattern, pool)


def read(drawn: torch.Tensor, w: World, c: int) -> dict:
    """Known truth: which valid kind is a code, if it is clearly one kind?"""
    foreign = ~torch.isin(w.identity, w.identity[c])
    others = w.codes[foreign]
    others = others[:: max(len(others) // 2000, 1)]
    own, away = gap(drawn, w.codes[c]) ** 2, gap(drawn, others) ** 2
    both = torch.cat([own, away], 1)
    best, index = both.topk(2, 1, largest=False)
    clear = best[:, 0] <= MARGIN * best[:, 1]
    inside = clear & (index[:, 0] < KINDS)
    names = index[inside, 0].tolist()
    share = torch.bincount(index[inside, 0], minlength=KINDS).float() if names else torch.zeros(KINDS)
    p = share / share.sum().clamp_min(1)
    return {"valid": float(inside.float().mean()), "unlisted": sum(n >= KINDS // 2 for n in names) / len(drawn), "never trained": sum(int(w.identity[c, n]) % 5 == 0 for n in names) / len(drawn), "kinds": len(set(names)),
            "effective": float(torch.exp(-(p * p.clamp_min(1e-12).log()).sum())) if names else 0.0, "unclear": float((~clear).float().mean()),
            "in_category": float((index[:, 0] < KINDS).float().mean())}  # fmt: skip


@torch.no_grad()
def reference(w: World, chosen: Sequence[int], seeds: int = 64) -> dict:
    """A reader that knows the pattern of every kind of the world and samples in proportion to the match.

    It stands for the output matrix with its vocabulary. It is no candidate, but shows that the context holds the kinds.
    """
    rows, flat = [], w.codes.flatten(0, 1)
    known = w.pattern(flat)
    known = unit(known - known.mean(0))
    for c in chosen:
        match = 20 * known @ unit(w.context[c] - w.pattern(flat).mean(0))
        drawn = flat[torch.multinomial(match.softmax(-1), seeds, True, generator=torch.Generator().manual_seed(c))]
        rows.append(read(drawn, w, c))
    return average(rows)


def average(rows: Sequence[Mapping]) -> dict:
    return {k: round(sum(r[k] for r in rows) / len(rows), 3) for k in rows[0]}


def fit(objective: str, w: World, train: int, steps: int, seed: int, batch: int = 32, seeds: int = 16, blind: bool = False) -> tuple[torch.nn.Module, selection.Critic | None]:
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    context = torch.zeros_like(w.context) if blind else standard(w, train)
    critic = None
    if "critic" in objective:
        critic = selection.Critic(CONTEXT, CODE, 256)
        optimizer = torch.optim.AdamW(critic.parameters(), 1e-3, weight_decay=0.01)
        for _ in range(steps):
            c = torch.randint(train, (batch,), generator=g)
            c = c.unique()
            optimizer.zero_grad()
            selection.critic_loss(critic, context[c], w.listed[c], torch.ones(len(c), KINDS // 2, dtype=torch.bool), g).backward()
            optimizer.step()
        critic.requires_grad_(False)
    listed_mask = torch.ones(batch, KINDS // 2, dtype=torch.bool)
    if objective == "codes":
        residual = (w.listed - w.listed.mean(1, keepdim=True))[: min(train, 1024)].flatten(0, 1)
        model = selection.DiscreteSelector(CONTEXT, selection.Codebook(CODE, 4, 32).fit(residual, g), 384, 0.05)
    else:
        model = selection.Selector(CONTEXT, CODE, 16, 256)
    optimizer = torch.optim.AdamW(model.parameters(), 1e-3, weight_decay=0.01)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps, 1e-5)
    for _ in range(steps):
        c = torch.randint(train, (batch,), generator=g)
        x, listed = context[c], w.listed[c]
        if objective == "codes":
            loss = model.loss(x, listed, listed_mask)
        else:
            drawn = model(x, torch.randn(batch, seeds, 16, generator=g))
            if objective == "assignment":
                cost = gap(drawn, listed) ** 2 / 2
                loss = torch.stack([one.gather(1, assign(one)[:, None]).mean() for one in cost]).mean()
            else:
                loss = sum(selection.selection_loss(drawn, x, listed, listed_mask, critic).values())
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        schedule.step()
    model.eval()
    return model, critic


class Choices:
    """Varied contexts with the encoder's own choice as the teacher, in place of one list for each category.

    A context is a new mixture of 16 kinds that lie near each other. Its targets are kinds drawn with the weights of the
    mixture. ``count`` limits the number of different contexts, and ``None`` never repeats one. With ``groups``, contexts
    are small variations of this number of places.

    ``teacher``: ``draws`` takes kinds with the weights of the context. ``set`` takes evenly from the different kinds of 12
    draws, as the real data do. ``list`` takes evenly from a random half of the valid kinds, whatever their weights are.
    """

    def __init__(self, w: World, count: int | None, seed: int, groups: int | None = None, teacher: str = "draws", targets: int = 4):
        self.teacher = teacher
        self.g, self.w, self.targets = torch.Generator().manual_seed(seed + 100), w, targets
        self.pool = w.pool[torch.arange(len(w.pool)) % 5 != 0]
        self.patterns = w.pattern(self.pool)
        self.places = self.place(groups) if groups else None
        parts = [self.new(min(4096, count - k)) for k in range(0, count, 4096)] if count else []
        self.stored = tuple(torch.cat(x) for x in zip(*parts)) if parts else None

    def place(self, size: int) -> torch.Tensor:
        return unit(self.pool[torch.randint(len(self.pool), (size,), generator=self.g)] + 0.7 * unit(torch.randn(size, CODE, generator=self.g)))

    def new(self, size: int) -> tuple[torch.Tensor, torch.Tensor]:
        g = self.g
        place = self.place(size)
        if self.places is not None:
            place = unit(self.places[torch.randint(len(self.places), (size,), generator=g)] + 0.3 * unit(torch.randn(size, CODE, generator=g)))
        near = (place @ self.pool.T).topk(KINDS, 1).indices
        weight = torch.randn(size, KINDS, generator=g).softmax(-1)
        context = torch.einsum("ck,ckd->cd", weight, self.patterns[near]) + 0.05 * torch.randn(size, CONTEXT, generator=g)
        if self.teacher == "draws":
            share = weight
        elif self.teacher == "set":
            share = torch.zeros_like(weight).scatter(1, torch.multinomial(weight, 12, True, generator=g), 1.0)
        else:
            share = torch.zeros_like(weight).scatter(1, torch.rand(size, KINDS, generator=g).argsort(1)[:, : KINDS // 2], 1.0)
        return context, near.gather(1, torch.multinomial(share, self.targets, True, generator=g))

    def batch(self, size: int) -> tuple[torch.Tensor, torch.Tensor]:
        if self.stored is None:
            return self.new(size)
        rows = torch.randint(len(self.stored[0]), (size,), generator=self.g)
        return self.stored[0][rows], self.stored[1][rows]


def distill(w: World, count: int | None, steps: int, seed: int, groups: int | None = None, teacher: str = "draws", stop: bool = False, dropout: float = 0.0, levels: int = 6, batch: int = 256) -> tuple[torch.nn.Module, torch.Tensor, torch.Tensor, int]:
    """Learn the choice itself. Returns the model, the units of its context and the step of its weights. With ``stop``,
    these are the weights with the lowest loss on 1,024 other contexts."""
    torch.manual_seed(seed)
    source = Choices(w, count, seed, groups, teacher)
    start = source.new(4096)[0]
    mean, std, middle = start.mean(0), start.std(0), source.pool.mean(0)
    book = selection.Codebook(CODE, levels, 64).fit(source.pool - middle, source.g)
    model = selection.DiscreteSelector(CONTEXT, book, 512, dropout, middle)
    entries = book.write(source.pool - middle)
    optimizer = torch.optim.AdamW(model.parameters(), 1e-3, weight_decay=0.01)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, 3e-3, steps)
    if stop:
        held, right = source.new(1024)
        held = (held - mean) / std
    best = selection.Best(model, lambda m: m.loss(held, source.pool[right], torch.ones(right.shape), entries[right]))
    for step in range(steps):
        context, kinds = source.batch(batch)
        optimizer.zero_grad()
        model.loss((context - mean) / std, source.pool[kinds], torch.ones(kinds.shape), entries[kinds]).backward()
        optimizer.step()
        schedule.step()
        if stop and (step + 1) % max(steps // 25, 1) == 0:
            best.look(step + 1)
    best.restore()
    return model.eval(), mean, std, best.step or steps


@torch.no_grad()
def test(model: torch.nn.Module, w: World, chosen: Sequence[int], train: int, shift: int = 0, blind: bool = False, units: tuple[torch.Tensor, torch.Tensor] | None = None, temperature: float = 1.0) -> dict:
    rows, contexts = [], standard(w, train) if units is None else (w.context - units[0]) / units[1]
    for i, c in enumerate(chosen):
        x = contexts[chosen[(i + shift) % len(chosen)]]
        g, x = torch.Generator().manual_seed(c), torch.zeros_like(x) if blind else x
        drawn = (model(x[None], torch.rand(1, 64, model.levels, generator=g), temperature) if isinstance(model, selection.DiscreteSelector) else model(x[None], torch.randn(1, 64, 16, generator=g)))[0]
        rows.append(read(drawn, w, c))
    return average(rows)


def separation(critic: selection.Critic, w: World, context: torch.Tensor, chosen: torch.Tensor, first: int, last: int) -> dict:
    """Rank correctness of the frozen critic on kinds ``first`` to ``last``: 0.5 is chance and 1 is perfect."""
    g = torch.Generator().manual_seed(9)
    codes = w.codes[chosen, first:last]
    mask = torch.ones(codes.shape[:2], dtype=torch.bool)
    rank = lambda a, b: float((a[:, None] > b[None]).float().mean())  # noqa: E731
    with torch.no_grad():
        real, false = critic.real(codes).flatten(), critic.real(selection.false_kinds(codes, mask, g)).flatten()
        own = critic.fits(context[chosen], codes).flatten()
        other = critic.fits(context[chosen], codes.roll(1, 0)).flatten()
    return {"real": round(rank(real, false), 3), "fits": round(rank(own, other), 3)}


def degenerate(w: World, critic: selection.Critic, context: torch.Tensor, chosen: Sequence[int]) -> dict:
    """Score answers with a known fault. Lower is better for every signal. ``good`` holds valid kinds that no list has."""
    g, table = torch.Generator().manual_seed(5), {}
    half = KINDS // 2
    for i, c in enumerate(chosen):
        listed, unlisted, other = w.listed[c], w.codes[c, half:], w.listed[chosen[(i + 1) % len(chosen)]]
        middle = listed.mean(0, keepdim=True)
        pairs = torch.stack([torch.randperm(half, generator=g)[:2] for _ in range(half)])
        residual = (w.listed - w.listed.mean(1, keepdim=True)).flatten(0, 1)
        answers = {
            "good, unlisted": unlisted, "listed kinds": listed, "average": middle.expand(half, -1), "one kind repeated": listed[:1].expand(half, -1),
            "blends of two": listed[pairs].mean(1), "random, usual spread": middle + torch.randn(half, len(residual), generator=g) @ residual / len(residual) ** 0.5,
            "another category": other, "noise without a change of kind": listed[:1] + 0.05 * torch.randn(half, CODE, generator=g),
        }  # fmt: skip
        for name, x in answers.items():
            x = unit(x)
            cost = gap(x, listed) ** 2 / 2
            with torch.no_grad():
                row = {"assignment": float(cost.gather(1, assign(cost)[:, None]).mean()), "energy": float(selection.energy(x, listed)),
                       "real": float(torch.nn.functional.softplus(-critic.real(x)).mean()), "fits": float(torch.nn.functional.softplus(-critic.fits(context[c], x)).mean())}  # fmt: skip
            row["sum"] = row["energy"] + 0.1 * (row["real"] + row["fits"])
            table.setdefault(name, []).append(row)
    good = {k: [r[k] for r in table["good, unlisted"]] for k in table["average"][0]}
    return {name: {**average(rows), "worse_than_good": {k: round(sum(r[k] > a for r, a in zip(rows, good[k])) / len(rows), 2) for k in good}} for name, rows in table.items()}


def run(seed: int, train: int, objective: str, steps: int, blind: bool = False) -> dict:
    w = world(seed, train + UNSEEN)
    unseen, seen = list(range(train, train + UNSEEN)), list(range(min(train, UNSEEN)))
    model, critic = fit(objective, w, train, steps, seed, blind=blind)
    out = {"seed": seed, "categories": train, "objective": objective, "steps": steps, "exposures": round(steps * 32 / train), "blind": blind,
           "reference": reference(w, unseen),
           "seen": test(model, w, seen, train, blind=blind), "unseen": test(model, w, unseen, train, blind=blind), "unseen, other context": test(model, w, unseen, train, 1, blind)}  # fmt: skip
    if critic is not None:
        held = KINDS // 2
        out["critic"] = {"listed": separation(critic, w, standard(w, train), torch.tensor(seen), 0, held), "unlisted kinds": separation(critic, w, standard(w, train), torch.tensor(seen), held, KINDS),
                         "unseen categories": separation(critic, w, standard(w, train), torch.tensor(unseen), 0, KINDS)}  # fmt: skip
        out["degenerate"] = degenerate(w, critic, standard(w, train), unseen)
    return out


def run_contexts(seed: int, count: int | None, groups: int | None, teacher: str, steps: int, kinds: int = POOL, stop: bool = False, dropout: float = 0.0, levels: int = 6) -> dict:
    """The kinds of the test categories never appear together in training, and every fifth kind never appears at all."""
    w = world(seed, 512 + UNSEEN, kinds)
    model, *units, taken = distill(w, count, steps, seed, groups, teacher, stop, dropout, levels)
    unseen = list(range(512, 512 + UNSEEN))
    out = {"seed": seed, "kinds": kinds, "contexts": count, "places": groups, "teacher": teacher, "steps": steps, "stop": stop, "dropout": dropout, "levels": levels, "taken": taken, "reference": reference(w, unseen)}
    out |= {f"unseen, temperature {t}": test(model, w, unseen, 512, units=units, temperature=t) for t in (0.7, 0.5)}
    return out | {"unseen": test(model, w, unseen, 512, units=units), "unseen, other context": test(model, w, unseen, 512, 1, units=units)}


JOBS = {
    # The choice itself as the teacher: how many different contexts does the general operation need? The third job has as
    # many contexts as the second, but only 2,048 places, as requests that vary a category.
    "contexts": [(2048, None, "draws", 2500), (16384, None, "draws", 2500), (16384, 2048, "draws", 2500), (131072, None, "draws", 2500), (None, None, "draws", 2500),
                 (16384, 2048, "set", 2500), (2048, None, "list", 2500), (16384, None, "list", 2500), (None, None, "draws", 2500, 32768),
                 (16384, 2048, "set", 2500, POOL, True), (49152, 3072, "set", 2500), (49152, 3072, "set", 2500, POOL, True),
                 (None, None, "draws", 8000, 32768), (16384, 2048, "set", 800), (16384, 2048, "set", 2500, POOL, False, 0.3),
                 (None, None, "draws", 2500, 32768, False, 0.0, 12), (None, None, "draws", 8000, 32768, False, 0.0, 12)],
    # One list for each category: which objective gives clear kinds?
    "objectives": [(n, o, 2000) for n in (128, 2048) for o in ("assignment", "energy", "energy+critic", "codes")],
    # Breadth at equal steps, and at equal exposure of each category.
    "breadth": [(n, "codes", s) for n, s in ((128, 4000), (512, 4000), (2048, 4000), (128, 250), (512, 1000), (2048, 16000))],
    "blind": [(2048, "codes", 2000)],
}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("study", choices=list(JOBS))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seeds", type=int, default=2)
    parser.add_argument("--only", type=int, nargs="*", help="positions in the job list, to share the work between processes")
    args = parser.parse_args(argv)
    rows = []
    for index, job in enumerate(JOBS[args.study]):
        if args.only and index not in args.only:
            continue
        for seed in range(args.seeds):
            if args.study == "contexts":
                rows.append(run_contexts(seed, *job))
            else:
                n, objective, steps = job
                rows.append(run(seed, n, objective, steps, args.study == "blind"))
            args.out.write_text(json.dumps(rows, indent=1) + "\n")
            print(json.dumps({k: v for k, v in rows[-1].items() if k != "degenerate"}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
