"""Exploratory, made after the fixed verdicts: would more training categories help? Closed-form fits on an eighth, a quarter, half and all of them. No encoder, no gradient training, CPU.

    python results/krea2-encoder-competition/variety.py --before OLD_RUN --run RUN --out results/krea2-encoder-competition
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from semantic_expansion.slots import encoder_competition as competition
from semantic_expansion.slots import encoder_decisions as decisions
from semantic_expansion.slots import encoder_translation as before
from semantic_expansion.slots import relations, residual
from semantic_expansion.slots.selection import unit

SHARES, REPEATS = (0.125, 0.25, 0.5, 1.0), 2
SOURCES = ("states", "first token and generic state")


def main():
    p = argparse.ArgumentParser()
    for n in ("before", "run", "out"):
        p.add_argument(f"--{n}", type=Path, required=True)
    p.add_argument("--seconds", type=float, default=480)
    args = p.parse_args()
    began, args.old_plan = time.time(), json.loads(before.PLAN.read_text("utf-8"))
    entries, plan, old = relations.load(relations.ENTRIES), json.loads(competition.PLAN.read_text("utf-8")), json.loads(decisions.PLAN.read_text("utf-8"))
    d = competition.assemble(args, plan, entries, residual.reserved(entries))
    refs, own, categories = d["stored"]["references"].float(), ~d["named"], d["category"].unique()
    views = {
        SOURCES[0]: ([d["state"][:, 0], d["state"][:, 1]], [d["asked"][:, 0], d["asked"][:, 1]]),
        SOURCES[1]: ([d["token rows"][d["token"]], d["generic"][:, 1]], [d["token rows"][d["asked token"]], d["asked generic"][:, 1]]),
    }
    raw, info = {}, {}
    for share in SHARES:
        for k in range(REPEATS if share < 1 else 1):
            order = categories[torch.randperm(len(categories), generator=torch.Generator().manual_seed(plan["seed"] + k))]
            some = order[: round(share * len(order))]
            fold_of = torch.full((len(entries),), -1)
            fold_of[some] = torch.arange(len(some)) % old["folds"]
            rows = (fold_of[d["category"]] >= 0).nonzero()[:, 0]
            mine, kind = own[rows], d["kind"][rows]
            w = torch.zeros(len(rows), dtype=torch.float64)
            w[mine] = decisions.even(d["category"][rows][mine], kind[mine])
            even = w.clone()
            w[mine] *= 0.5 / w[mine].sum()
            w[~mine] = 0.5 / int((~mine).sum())
            y, (numbers, at) = d["codes"][rows].double(), kind[mine].unique(return_inverse=True)
            bank = unit(torch.zeros(len(numbers), y.shape[1], dtype=torch.float64).index_add_(0, at, y[mine]))
            where = torch.full((len(rows),), -1)
            where[mine] = at

            def right(v, r, own_=mine, where_=where, even_=even, bank_=bank):
                r_, v = r[own_[r]], v[own_[r]]
                return float((((unit(v) @ bank_.T).argmax(1) == where_[r_]).double() * even_[r_]).sum() / even_[r_].sum())

            for source, (x, asked) in views.items():
                if time.time() - began > args.seconds:
                    continue
                x = [v[rows].double() for v in x]
                scale = before.Scale(x)
                ridge, score, way = decisions.Fit(scale(x), y, w, fold_of[d["category"][rows]], old["folds"]).choose(old["ridges"], right)
                title = f"{source}, {share:g} of the categories, draw {k + 1}"
                raw[title] = way(scale([v.double() for v in asked])).float()
                info[title] = {"categories": len(some), "own rows": int(mine.sum()), "different own answers": len(numbers), "kinds, own and named": len(kind.unique()), "ridge": ridge, "own answers right in categories left out": round(score, 4), "seconds": round(time.time() - began, 1)}
                print(f"{time.time() - began:.0f} s: {title}", flush=True)
    notes, sims, size = {}, {}, d["size"]
    answers = [d["known"].find(a, c) for c in d["judged"] for a, _ in d["saved"][c]["answers"]]
    for title, y in raw.items():
        at, ratio = competition.nearest(y, refs)
        near = unit(y) @ refs.T
        for n, c in enumerate(d["judged"]):
            part = slice(n * size, (n + 1) * size)
            some = sorted({k for k in answers[part] if k is not None} | d["known"].stored[c])
            notes.setdefault(str(c), {})[title] = {"nearest": at[part].tolist(), "ratio": [round(v, 4) for v in ratio[part].tolist()]}
            sims[f"{c}/{title}"] = near[part][:, some].half().numpy()
    (args.out / "variety-codes.json").write_text(json.dumps(notes, separators=(",", ":")) + "\n", "utf-8")
    np.savez_compressed(args.out / "variety.npz", **sims)
    (args.out / "variety.json").write_text(json.dumps(info, indent=1) + "\n", "utf-8")


main()
