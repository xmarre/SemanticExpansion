"""Compare four forms of a seeded choice in an artificial world where the answer is known. NumPy on the CPU, no model.

The world follows ``slots/selection_simulation.py``: a category is 16 neighbouring kinds of one pool, its context is a
weighted sum of patterns of these kinds plus noise, and one fifth of the pool never trains. In addition, every kind has
a *state* of 256 values. Only a part of the state follows from the code of the kind; the rest is its own detail.

Every form gets a context and a seed. Two forms choose a *code* first: combined levels with one choice each, or a flow.
Both are then read in the same two ways, so that the choice and the reading are not confused: a closed-form rule that
sees the code alone, and a trained decoder that also sees the context. The other forms write the state directly.
``scores`` is no candidate: it learns to score a context against the code of any kind and draws from a list of all
kinds. It shows whether a context tells anything about kinds that never trained.

An answer counts as a kind only if it is clearly nearer to this kind than to every other one.
"""

from __future__ import annotations

import argparse
import itertools
import json
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np

KINDS, CODE, CONTEXT, STATE, POOL, UNSEEN, MARGIN = 16, 32, 384, 256, 4096, 48, 0.75
FORMS = ("one answer", "levels", "flow of codes", "flow of states", "sampled bottleneck", "nearest bottleneck", "scores")


def unit(x: np.ndarray) -> np.ndarray:
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - x.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


def far(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Squared distances of all pairs."""
    return np.maximum((a * a).sum(-1)[:, None] + (b * b).sum(-1)[None] - 2 * a @ b.T, 0)


class World:
    def __init__(self, seed: int, categories: int, kinds: int = POOL, detail: float = 0.6):
        g = self.g = np.random.default_rng(seed)
        areas = unit(g.standard_normal((kinds // 64, CODE)))
        self.codes = unit(np.repeat(areas, 64, 0) + unit(g.standard_normal((kinds, CODE)))).astype("f4")
        around = self.codes[g.integers(kinds, size=categories)]
        near = unit(around + 0.7 * unit(g.standard_normal((categories, CODE)))) @ self.codes.T
        self.members = np.argpartition(-near, KINDS, 1)[:, :KINDS]
        matrix, bias = 2 * g.standard_normal((CODE, CONTEXT)), g.standard_normal(CONTEXT)
        self.pattern = np.tanh(self.codes @ matrix + bias).astype("f4")
        common = np.tanh(self.codes @ (1.5 * g.standard_normal((CODE, STATE))))
        own = g.standard_normal((kinds, STATE))
        states = (1 - detail**2) ** 0.5 * common / common.std() + detail * own
        self.states = ((states - states.mean(0)) / states.std(0)).astype("f4")
        self.trains = np.arange(kinds) % 5 != 0
        probe, _ = self.contexts(np.arange(min(categories, 2048)), g)
        self.centre, self.scale = probe.mean(0), probe.std(0)

    def contexts(self, categories: np.ndarray, g: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
        """One context for each category and the weights of its kinds."""
        weight = softmax(g.standard_normal((len(categories), KINDS)))
        x = np.einsum("ck,ckd->cd", weight, self.pattern[self.members[categories]])
        return (x + 0.05 * g.standard_normal(x.shape)).astype("f4"), weight

    def standard(self, x: np.ndarray) -> np.ndarray:
        return ((x - self.centre) / self.scale).astype("f4")


class Net:
    """Three hidden layers with SiLU, AdamW, and gradients by hand."""

    def __init__(self, sizes: Sequence[int], g: np.random.Generator):
        self.w = []
        for a, b in itertools.pairwise(sizes):
            self.w += [(g.standard_normal((a, b)) / a**0.5).astype("f4"), np.zeros(b, "f4")]
        self.w[-2] *= 0.1
        self.m, self.v, self.t = [np.zeros_like(p) for p in self.w], [np.zeros_like(p) for p in self.w], 0

    def __call__(self, x: np.ndarray, keep: list | None = None) -> np.ndarray:
        for i in range(0, len(self.w), 2):
            if keep is not None:
                keep.append(x)
            x = x @ self.w[i] + self.w[i + 1]
            if i + 2 < len(self.w):
                s = 1 / (1 + np.exp(-x))
                if keep is not None:
                    keep.append(s * (1 + x * (1 - s)))
                x = x * s
        return x

    def back(self, keep: list, d: np.ndarray) -> tuple[list[np.ndarray], np.ndarray]:
        """Gradients of all weights and of the input. ``d`` is the gradient at the output."""
        out: list = [None] * len(self.w)
        for i in range(len(self.w) - 2, -1, -2):
            x = keep[i]
            out[i], out[i + 1] = x.T @ d, d.sum(0)
            d = d @ self.w[i].T
            if i:
                d = d * keep[i - 1]
        return out, d

    def step(self, grads: Sequence[np.ndarray], rate: float) -> None:
        self.t += 1
        size = sum(float((x * x).sum()) for x in grads) ** 0.5
        for p, x, m, v in zip(self.w, grads, self.m, self.v):
            x = x * min(1.0, 1.0 / (size + 1e-9))
            m += 0.1 * (x - m)
            v += 0.001 * (x * x - v)
            p -= rate * (m / (1 - 0.9**self.t) / (np.sqrt(v / (1 - 0.999**self.t)) + 1e-8) + 0.01 * p * (p.ndim > 1))


def groups(x: np.ndarray, count: int, g: np.random.Generator, rounds: int = 25) -> np.ndarray:
    centre = x[g.choice(len(x), count, replace=False)].copy()
    for _ in range(rounds):
        nearest = far(x, centre).argmin(1)
        for k in range(count):
            mine = x[nearest == k]
            centre[k] = mine.mean(0) if len(mine) else x[g.integers(len(x))]
    return centre


class Levels:
    """Residual code: each level is one of ``entries`` vectors for what the levels before it left over."""

    def __init__(self, x: np.ndarray, levels: int, entries: int, g: np.random.Generator):
        self.books, left = [], x.copy()
        for _ in range(levels):
            self.books.append(groups(left, entries, g))
            left = left - self.books[-1][far(left, self.books[-1]).argmin(1)]

    def write(self, x: np.ndarray) -> np.ndarray:
        out, left = [], x.copy()
        for book in self.books:
            out.append(far(left, book).argmin(1))
            left = left - book[out[-1]]
        return np.stack(out, 1)

    def read(self, entries: np.ndarray, upto: int | None = None) -> np.ndarray:
        return sum((b[entries[:, i]] for i, b in enumerate(self.books[:upto])), np.zeros((len(entries), CODE), "f4"))


def train(form: str, w: World, train_on: tuple[np.ndarray, np.ndarray, np.ndarray] | None, categories: int, steps: int, seed: int, width: int = 384, batch: int = 256, coarse: int = 64, levels: int = 2) -> Callable[[np.ndarray, np.random.Generator], dict[str, np.ndarray]]:
    """Train one form. It returns its answers by name: the ``code``, and states from the ``rule``, the ``decoder`` or directly.

    ``train_on`` holds fixed contexts, weights and categories; without it no context repeats."""
    g = np.random.default_rng(seed + 100)
    hidden = [width] * 3

    def draw() -> tuple[np.ndarray, np.ndarray]:
        if train_on is None:
            c = g.integers(categories, size=batch)
            x, weight = w.contexts(c, g)
        else:
            i = g.integers(len(train_on[0]), size=batch)
            x, weight, c = train_on[0][i], train_on[1][i], train_on[2][i]
        weight = weight * w.trains[w.members[c]]
        weight = weight / weight.sum(1, keepdims=True)
        pick = (weight.cumsum(1) < g.random((batch, 1))).sum(1).clip(max=KINDS - 1)
        return w.standard(x), w.members[c, pick]

    rate = lambda i: 1e-3 * min(1, (i + 1) / 100) * (0.02 + 0.98 * 0.5 * (1 + np.cos(np.pi * i / steps)))
    known = np.flatnonzero(w.trains)

    # Readers of a code: a closed-form rule from the trained kinds, a trained decoder that also sees the context, and the
    # same decoder without the context.
    x = np.c_[w.codes[known], np.ones(len(known))]
    rule = np.linalg.solve(x.T @ x + np.eye(CODE + 1), x.T @ w.states[known]).astype("f4")
    decoder, alone = Net([CONTEXT + CODE, *hidden, STATE], g), Net([CODE, *hidden, STATE], np.random.default_rng(seed + 300))

    def learn(h: np.ndarray, c: np.ndarray, k: np.ndarray, i: int) -> None:
        for net, x in ((decoder, np.c_[h, c]), (alone, c)):
            keep: list = []
            net.step(net.back(keep, (net(x, keep) - w.states[k]) * 2 / batch / STATE)[0], rate(i))

    def read(h: np.ndarray, c: np.ndarray) -> dict[str, np.ndarray]:
        return {"code": c, "rule": np.c_[c, np.ones(len(c), "f4")] @ rule, "decoder": decoder(np.c_[h, c]), "decoder without context": alone(c)}

    if form == "one answer":
        net = Net([CONTEXT, *hidden, STATE], g)
        for i in range(steps):
            h, k = draw()
            keep: list = []
            net.step(net.back(keep, (net(h, keep) - w.states[k]) * 2 / batch / STATE)[0], rate(i))
        return lambda h, _: {"state": net(h)}

    if form == "levels":
        entries = coarse
        code = Levels(w.codes[known], levels, entries, g)
        written = code.write(w.codes)
        choose = [Net([CONTEXT + CODE, *hidden, entries], g) for _ in range(levels)]
        for i in range(steps):
            h, k = draw()
            for level, net in enumerate(choose):
                keep = []
                p = softmax(net(np.c_[h, code.read(written[k], level)], keep))
                p[np.arange(batch), written[k, level]] -= 1
                net.step(net.back(keep, p / batch)[0], rate(i))
            learn(h, code.read(written[k]), k, i)

        def answer(h: np.ndarray, r: np.random.Generator) -> dict[str, np.ndarray]:
            entry = np.zeros((len(h), levels), int)
            for level, net in enumerate(choose):
                p = softmax(net(np.c_[h, code.read(entry, level)]))
                entry[:, level] = (p.cumsum(1) < r.random((len(h), 1))).sum(1).clip(max=entries - 1)
            return read(h, code.read(entry))

        return answer

    if form.startswith("flow"):
        codes = form == "flow of codes"
        size = CODE if codes else STATE
        goal = w.codes * CODE**0.5 if codes else w.states
        waves = 2 ** np.arange(6) * np.pi / 2
        clock = lambda t: np.c_[np.sin(t * waves), np.cos(t * waves)].astype("f4")
        net = Net([CONTEXT + size + 12, *hidden, size], g)
        for i in range(steps):
            h, k = draw()
            t, start = g.random((batch, 1)).astype("f4"), g.standard_normal((batch, size)).astype("f4")
            keep = []
            out = net(np.c_[h, (1 - t) * start + t * goal[k], clock(t)], keep)
            net.step(net.back(keep, (out - (goal[k] - start)) * 2 / batch / size)[0], rate(i))
            if codes:  # The flow does not land exactly on a code, so the decoder learns with noise.
                learn(h, w.codes[k] + 0.5 * g.random((batch, 1)).astype("f4") * start / CODE**0.5, k, i)

        def flow(h: np.ndarray, r: np.random.Generator, parts: int = 32) -> dict[str, np.ndarray]:
            y = r.standard_normal((len(h), size)).astype("f4")
            for j in range(parts):
                y = y + net(np.c_[h, y, clock(np.full((len(h), 1), j / parts))]) / parts
            return read(h, y / CODE**0.5) if codes else {"state": y}

        return flow

    if form == "scores":
        left, right = Net([CONTEXT, *hidden, 128], g), Net([CODE, *hidden, 128], g)
        place = np.full(len(w.codes), -1)
        place[known] = np.arange(len(known))
        for i in range(steps):
            h, k = draw()
            one, two = [], []
            a, b = left(h, one), right(w.codes[known], two)
            p = softmax(a @ b.T)
            p[np.arange(batch), place[k]] -= 1
            left.step(left.back(one, p @ b / batch)[0], rate(i))
            right.step(right.back(two, p.T @ a / batch)[0], rate(i))

        def drawn(h: np.ndarray, r: np.random.Generator) -> dict[str, np.ndarray]:
            p = softmax(left(h) @ right(w.codes).T)
            return {"code": w.codes[(p.cumsum(1) < r.random((len(h), 1))).sum(1).clip(max=len(w.codes) - 1)]}

        return drawn

    # A decoder of context and a few free values. Either they are inferred from the answer (variational), or the
    # nearest of several draws learns (winner takes all).
    free, tries = 4, 8
    net = Net([CONTEXT + free, *hidden, STATE], g)
    infer = Net([CONTEXT + STATE, *hidden, 2 * free], g)
    for i in range(steps):
        h, k = draw()
        goal, keep = w.states[k], []
        if form == "nearest bottleneck":
            z = g.standard_normal((batch, tries, free)).astype("f4")
            out = net(np.concatenate([np.repeat(h[:, None], tries, 1), z], -1).reshape(-1, CONTEXT + free)).reshape(batch, tries, STATE)
            best = ((out - goal[:, None]) ** 2).sum(-1).argmin(1)
            out = net(np.c_[h, z[np.arange(batch), best]], keep)
            net.step(net.back(keep, (out - goal) * 2 / batch / STATE)[0], rate(i))
        else:
            seen: list = []
            middle, spread = np.split(infer(np.c_[h, goal], seen), 2, 1)
            spread = spread.clip(-6, 4)
            e = g.standard_normal(middle.shape).astype("f4")
            out = net(np.c_[h, middle + np.exp(spread / 2) * e], keep)
            # Squared error over all values with the variance 0.5, plus the divergence from a normal distribution.
            grads, d = net.back(keep, (out - goal) * 2 / batch)
            d = d[:, -free:]
            push = np.c_[d + middle / batch, d * e * np.exp(spread / 2) / 2 + (np.exp(spread) - 1) / 2 / batch]
            net.step(grads, rate(i))
            infer.step(infer.back(seen, push)[0], rate(i))
    return lambda h, r: {"state": net(np.c_[h, r.standard_normal((len(h), free)).astype("f4")])}


def judge(answer: Callable, w: World, new: np.ndarray, seed: int, draws: int = 64) -> dict[str, dict[str, float]]:
    g = np.random.default_rng(seed + 200)
    x, _ = w.contexts(new, g)
    made = answer(np.repeat(w.standard(x), draws, 0), g)
    return {name: score(y.reshape(len(new), draws, -1), w.codes if name == "code" else w.states, w, new) for name, y in made.items()}


def score(made: np.ndarray, known: np.ndarray, w: World, new: np.ndarray) -> dict[str, float]:
    out: dict[str, list] = {k: [] for k in ("valid", "clear", "right place", "never trained", "different", "ratio")}
    for c, answers in zip(new, made):
        d = far(answers, known)
        two = np.argpartition(d, 2, 1)[:, :2]
        two = np.take_along_axis(two, np.take_along_axis(d, two, 1).argsort(1), 1)
        near = np.take_along_axis(d, two, 1)
        ratio, inside = near[:, 0] / near[:, 1], np.isin(two[:, 0], w.members[c])
        good = inside & (ratio <= MARGIN)
        out["ratio"].append(np.median(ratio))
        out["clear"].append((ratio <= MARGIN).mean())
        out["right place"].append(inside.mean())
        out["valid"].append(good.mean())
        out["never trained"].append((good & ~w.trains[two[:, 0]]).mean())
        share = np.unique(two[good, 0], return_counts=True)[1] / max(good.sum(), 1)
        out["different"].append(np.exp(-(share * np.log(share)).sum()) if len(share) else 0)
    return {k: round(float(np.mean(v)), 4) for k, v in out.items()}


def reader(w: World, new: np.ndarray, seed: int) -> dict[str, dict[str, float]]:
    """The upper limit: a reader that knows every pattern of the world draws one kind from the context."""
    pattern = w.pattern - w.pattern.mean(0)

    def answer(h: np.ndarray, r: np.random.Generator) -> dict[str, np.ndarray]:
        x = h * w.scale + w.centre - w.pattern.mean(0)
        score = -far(x.astype("f4"), pattern) / (2 * 0.05**2 * CONTEXT) / 4
        p = softmax(score)
        k = (p.cumsum(1) < r.random((len(h), 1))).sum(1).clip(max=len(pattern) - 1)
        return {"code": w.codes[k], "state": w.states[k]}

    return judge(answer, w, new, seed)


def run(forms: Sequence[str], contexts: Sequence[int], steps: int, seeds: Sequence[int], detail: float, categories: int = 2048, coarse: int = 64, levels: int = 2) -> list[dict]:
    rows = []
    for seed in seeds:
        w = World(seed, categories + UNSEEN, detail=detail)
        new, old = np.arange(categories, categories + UNSEEN), np.arange(UNSEEN)
        for count in contexts:
            fixed = None
            if count:
                c = np.arange(count) % categories
                fixed = (*w.contexts(c, w.g), c)
            for form in forms:
                answer = train(form, w, fixed, categories, steps, seed, coarse=coarse, levels=levels)
                row = {"seed": seed, "contexts": count or "never repeated", "steps": steps, "detail": detail, "form": form, "entries": coarse, "levels": levels, "new": judge(answer, w, new, seed), "trained": judge(answer, w, old, seed)}
                rows.append(row)
                print(json.dumps(row), flush=True)
    return rows


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--forms", nargs="+", default=list(FORMS), choices=FORMS)
    parser.add_argument("--contexts", nargs="+", type=int, default=[2048, 32768, 0], help="fixed training contexts, 0 for contexts that never repeat")
    parser.add_argument("--steps", type=int, default=4000)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1])
    parser.add_argument("--detail", type=float, default=0.6, help="share of a state that its code does not tell")
    parser.add_argument("--coarse", type=int, default=64, help="entries of each level of the code")
    parser.add_argument("--levels", type=int, default=2, help="levels of the code")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    rows = run(args.forms, args.contexts, args.steps, args.seeds, args.detail, coarse=args.coarse, levels=args.levels)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
