"""Exploratory, made after the fixed verdict. The codes point from one choice to the other in most pairs, but they hardly leave the unchanged code. Three simple reasons are tested on saved states, without the encoder.

1. Size: the change of the main fit times a fixed gain.
2. Shape of the map: Gaussian kernel ridge regression from the same states, balanced, its width and ridge weight from training categories left out.
3. Missing competition: the input is a mean of token embeddings, weighted by softmax(scores / T), joined to the generic state. Low T gives the first token, high T approaches a linear function of the state. The softmax covers the tokens that were a first token somewhere in the data. This reads the vocabulary: diagnosis only.

    python results/krea2-encoder-decisions/sharpen.py --before OLD_RUN --run RUN --out results/krea2-encoder-decisions
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from semantic_expansion.slots import encoder_choice as choice
from semantic_expansion.slots import encoder_decisions as decisions
from semantic_expansion.slots import encoder_translation as before
from semantic_expansion.slots import relations
from semantic_expansion.slots.selection import unit

GAINS, HEATS = (2, 4, 8, 16, 32), (0.25, 1, 2, 4, 8, 16, 64)
WIDTHS, RIDGES = (0.35, 0.7, 1.4), (1e-3, 1e-2, 1e-1)


def main():
    p = argparse.ArgumentParser()
    for n in ("before", "run", "out"):
        p.add_argument(f"--{n}", type=Path, required=True)
    p.add_argument("--seconds", type=float, default=540)
    args = p.parse_args()
    began, plan, old_plan = time.time(), json.loads(decisions.PLAN.read_text("utf-8")), json.loads(before.PLAN.read_text("utf-8"))
    entries, load = relations.load(relations.ENTRIES), lambda folder, n: torch.load(folder / f"{n}.pt", weights_only=True, map_location="cpu")
    stored, saved = load(args.before, "prepared"), load(args.before, "seeded")
    made, final, goal, words, done = (load(args.run, n) for n in ("decisions", "final", "targets", "tokens", "codes"))
    known, names = before.Known(stored, entries), {choice.plain(n): n for n in stored["kind names"][::-1]}
    at = {(c, n): i for i, (c, n) in enumerate(goal["pairs"]) if int(goal["counts"][i]) > 0}
    rows = [(i, s, at[c, decisions.spelled(a, names)]) for i, (c, own) in enumerate(zip(made["categories"], made["answers"])) for s, a in enumerate(own) if a and choice.plain(a) and (c, decisions.spelled(a, names)) in at]
    i, s, target = torch.tensor(rows).T
    category = torch.tensor(made["categories"])[i]
    identity: dict = {}
    number = torch.tensor([identity.setdefault(choice.plain(goal["pairs"][t][1]), len(identity)) for t in target.tolist()])
    y, weight = goal["codes"][target].double(), decisions.even(category, number)
    bank = unit(torch.zeros(len(identity), y.shape[1], dtype=torch.float64).index_add_(0, number, y))
    fold, mine = torch.zeros(len(entries), dtype=torch.long), category.unique()
    fold[mine[torch.randperm(len(mine), generator=torch.Generator().manual_seed(plan["seed"]))]] = torch.arange(len(mine)) % plan["folds"]
    order, size = done["categories"], old_plan["seeds"] + 1
    asked = torch.cat([torch.cat([saved[c]["states"], final[c]["final"][:, None]], 1) for c in order]).double()
    generic = asked[torch.arange(len(order)).repeat_interleave(size) * size]
    states, base = made["states"][i, s].double(), made["states"][i, 0].double()

    def right(v, r):
        return float(((unit(v.double()) @ bank.T).argmax(1).eq(number[r]).double() * weight[r]).sum() / weight[r].sum())

    raw, info = {}, {"seconds": {}}

    def note(title, **more):
        info[title] = more
        info["seconds"][title] = round(time.time() - began, 1)
        print(f"{time.time() - began:.0f} s: {title}", flush=True)

    # 1. Size of the change
    for title in ("own choices", "own choices and named requests", "first token and generic state, own choices"):
        v = done[title].double()
        start = v[torch.arange(len(order)).repeat_interleave(size) * size]
        for g in GAINS:
            raw[f"{title}, change times {g}"] = start + g * (v - start)
    note("gains")

    # 3. Competition between tokens
    table = words["rows"].double()
    for heat in HEATS:
        soft = lambda h: ((h @ table.T) / heat).softmax(-1) @ table  # noqa: B023, E731
        x = [soft(states[:, 2]), base[:, 1]]
        scale = before.Scale(x)
        fitted = decisions.Fit(scale(x), y, weight, fold[category], plan["folds"])
        ridge, score, way = fitted.choose(plan["ridges"], lambda v, r: right(v, r))
        raw[f"softmax at {heat} and generic state"] = way(scale([soft(asked[:, 2]), generic[:, 1]]))
        top = ((asked[:, 2] @ table.T) / heat).softmax(-1).amax(1)
        note(f"softmax at {heat} and generic state", ridge=ridge, left_out=round(score, 4), largest_weight_median=round(float(top.median()), 4))

    # 2. Kernel regression
    x = [states[:, 0], states[:, 1]]
    scale = before.Scale(x)
    x, q = scale(x).float(), scale([asked[:, 0], asked[:, 1]]).float()
    norm = lambda a, b: (a.square().sum(1)[:, None] + b.square().sum(1)[None] - 2 * a @ b.T).clamp_min(0)  # noqa: E731
    far = norm(x, x)
    middle = float(far[torch.randperm(len(x))[:1000]].median())
    w = (weight / weight.mean()).float()

    def solve(own, width, ridges):
        k = torch.exp(-far[own][:, own] / (2 * width**2 * middle))
        mean = (y[own].float() * w[own][:, None]).sum(0) / w[own].sum()
        out = {}
        for r in ridges:
            a = k.clone()
            a.diagonal().add_(r / w[own])
            out[r] = torch.cholesky_solve(y[own].float() - mean, torch.linalg.cholesky(a)), mean
        return out

    score = {}
    for width in WIDTHS:
        for k in range(plan["folds"]):
            if time.time() - began > args.seconds * 0.75:
                break
            own, left = (fold[category] != k).nonzero()[:, 0], (fold[category] == k).nonzero()[:, 0]
            cross = torch.exp(-far[left][:, own] / (2 * width**2 * middle))
            for r, (a, mean) in solve(own, width, RIDGES).items():
                score.setdefault((width, r), []).append(right(cross @ a + mean, left))
    whole = {k: float(np.mean(v)) for k, v in score.items() if len(v) == plan["folds"]}
    width, r = max(whole, key=whole.get)
    a, mean = solve(torch.arange(len(x)), width, (r,))[r]
    raw["kernel regression"] = torch.cat([torch.exp(-norm(part, x) / (2 * width**2 * middle)) @ a + mean for part in q.split(1000)])
    note("kernel regression", width=width, ridge=r, left_out=round(whole[width, r], 4), all={f"{k[0]} / {k[1]}": round(v, 4) for k, v in whole.items()})

    refs, notes, sims = stored["references"].float(), {}, {}
    for title, v in raw.items():
        near = torch.cat([z @ refs.T for z in unit(v).float().split(2048)])
        value, best = near.topk(2, 1)
        away = (2 - 2 * value).clamp_min(0).sqrt()
        for n, c in enumerate(order):
            part, answers = slice(n * size, (n + 1) * size), [known.find(b, c) for b, _ in saved[c]["answers"]]
            some = sorted({k for k in answers if k is not None} | known.stored[c])
            notes.setdefault(str(c), {})[title] = {"nearest": best[part, 0].tolist(), "ratio": [round(z, 4) for z in (away[part, 0] / away[part, 1].clamp_min(1e-6)).tolist()], "rank": [None if k is None else int((z > z[k]).sum()) for z, k in zip(near[part], answers)]}
            sims[f"{c}/{title}"] = near[part][:, some].half().numpy()
    (args.out / "sharpen-codes.json").write_text(json.dumps(notes, separators=(",", ":")) + "\n", "utf-8")
    np.savez_compressed(args.out / "sharpen.npz", **sims)
    info["seconds"]["end"] = round(time.time() - began, 1)
    (args.out / "sharpen.json").write_text(json.dumps(info, indent=1) + "\n", "utf-8")


main()
