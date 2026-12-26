"""Exploratory, after the fixed verdict: is the choice readable from seeded states with another closed-form fit? CPU, saved states only.

The fixed fit learned from named requests. Here the encoder's own answers for 128 training categories (32 seeds and the
unchanged request) join the fit or replace it. ``relative``: the input is the difference to the unchanged request of the
category, and the output is a difference to the linear map from the prompt. The ridge weight comes from own answers in
training categories that a part of the fit did not see. No unseen category has a part in any fit or choice.

``python results/krea2-encoder-translation/alignment.py <run folder>`` writes ``alignment.json`` and ``alignment.npz``.
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

from semantic_expansion.slots import encoder_translation as t
from semantic_expansion.slots import relations
from semantic_expansion.slots.selection import unit

RIDGES, FOLDS = (0.001, 0.01, 0.1, 1.0, 10.0), 4


def main(folder: Path) -> None:
    began = time.time()
    plan, entries = json.loads(t.PLAN.read_text("utf-8")), relations.load(relations.ENTRIES)
    stored, taught, generic, changed = (torch.load(folder / f"{n}.pt", weights_only=True, map_location="cpu") for n in ("prepared", "fit", "generic", "seeded"))
    spelled = torch.load(folder / "tokens.pt", weights_only=True, map_location="cpu")["spellings"]
    parts, known = t.groups_of(stored, entries, plan), t.Known(stored, entries)
    refs, codes, anchor = stored["references"].float(), stored["codes"].double(), stored["anchor"].double()
    category, unseen = stored["category"], set(parts[t.UNSEEN])
    own = torch.tensor(known.own)
    row_of = {(c, k): i for i, (c, k) in enumerate(zip(category.tolist(), known.own))}
    base = torch.zeros(len(entries), 2 * taught["states"].shape[-1], dtype=torch.float64)
    base[generic["rows"]] = generic["states"].flatten(1).double()
    for c, r in changed.items():
        base[c] = r["states"][0].flatten().double()

    rows = torch.tensor(taught["rows"])
    keep = torch.tensor([any(s[0] == f for s in spelled[k]) for k, f in zip(own[rows].tolist(), taught["first"].tolist())])
    named = (taught["states"][keep].flatten(1).double(), codes[rows[keep]], category[rows[keep]], own[rows[keep]])
    found = [(r["states"][i], row_of[c, k], c, k) for c, r in changed.items() if c not in unseen for i, (a, _) in enumerate(r["answers"]) if (k := known.find(a, c)) is not None and (c, k) in row_of]
    self_ = (torch.stack([x[0] for x in found]).flatten(1).double(), codes[torch.tensor([x[1] for x in found])], torch.tensor([x[2] for x in found]), torch.tensor([x[3] for x in found]))
    fold = torch.full((len(entries),), -1)
    mine = self_[2].unique()
    fold[mine[torch.randperm(len(mine), generator=torch.Generator().manual_seed(plan["seed"]))]] = torch.arange(len(mine)) % FOLDS
    kinds = torch.cat([named[3], self_[3]]).unique()
    bank = torch.zeros(len(refs), codes.shape[1], dtype=torch.float64)
    for part in (named, self_):
        bank.index_add_(0, part[3], part[1])
    bank = unit(bank[kinds])
    result = {"own answers with a stored code": len(found), "their categories": len(mine), "their kinds": len(self_[3].unique()), "named rows": len(named[0]), "fits": {}}
    order = sorted(changed)
    where = torch.tensor(order).repeat_interleave(plan["seeds"] + 1)
    asked = torch.cat([changed[c]["states"] for c in order]).flatten(1).double()
    sims, codes_out = {}, {}

    for relative in (False, True):
        shift = base if relative else torch.zeros_like(base)
        goal = anchor if relative else torch.zeros_like(anchor)
        for name, sets in (("named requests", (named,)), ("own answers", (self_,)), ("named requests and own answers", (named, self_))):
            x, y = torch.cat([p[0] - shift[p[2]] for p in sets]), torch.cat([p[1] - goal[p[2]] for p in sets])
            weight = torch.cat([torch.full((len(p[0]),), 1 / len(p[0]) / len(sets), dtype=torch.float64) for p in sets])
            at = fold[torch.cat([p[2] for p in sets])]
            scale = t.Scale([x])
            x = scale([x])

            def fit(use, ridges):
                w = weight[use] / weight[use].sum()
                a, b = w @ x[use], w @ y[use]
                f, g = (x[use] - a) * w.sqrt()[:, None], (y[use] - b) * w.sqrt()[:, None]
                square, cross = f.T @ f, f.T @ g
                return {r: (a, b, t.solve(square, cross, r)) for r in ridges}

            say = lambda way, s, c: unit(goal[c] + (scale([s - shift[c]]) - way[0]) @ way[2] + way[1])  # noqa: B023
            right = {r: 0 for r in RIDGES}
            for k in range(FOLDS):
                out = fold[self_[2]] == k
                for r, way in fit(at != k, RIDGES).items():
                    right[r] += int(kinds[(say(way, self_[0][out], self_[2][out]) @ bank.T).argmax(1)].eq(self_[3][out]).sum())
            best = max(right, key=lambda r: (right[r], r))
            made = say(fit(torch.ones(len(x), dtype=torch.bool), (best,))[best], asked, where).float()
            title = name + (", relative" if relative else "")
            result["fits"][title] = {"ridge": best, "right kinds of own answers in categories left out": round(right[best] / len(found), 4)}
            codes_out[title] = made
            print(f"{time.time() - began:.0f} s: {title}", flush=True)

    table = {}
    for title, made in codes_out.items():
        near = torch.cat([p @ refs.T for p in made.split(2048)])
        value, at = near.topk(2, 1)
        ratio = ((2 - 2 * value).clamp_min(0).sqrt()[:, 0] / (2 - 2 * value).clamp_min(0).sqrt()[:, 1].clamp_min(1e-6)).tolist()
        for n, c in enumerate(order):
            part = slice(n * (plan["seeds"] + 1), (n + 1) * (plan["seeds"] + 1))
            answers = [known.find(a, c) for a, _ in changed[c]["answers"]]
            some = sorted({k for k in answers if k is not None} | known.stored[c])
            table.setdefault(str(c), {})[title] = {"nearest": at[part, 0].tolist(), "ratio": [round(v, 4) for v in ratio[part]], "rank": [None if k is None else int((v > v[k]).sum()) for v, k in zip(near[part], answers)]}
            sims[f"{c}/{title}"] = near[part][:, some].half().numpy()
    result["seconds"] = round(time.time() - began, 1)
    here = Path(__file__).parent
    (here / "alignment.json").write_text(json.dumps({"about": result, "codes": table}, separators=(",", ":")) + "\n", "utf-8")
    np.savez_compressed(here / "alignment.npz", **sims)
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
