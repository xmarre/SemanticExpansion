"""Read the states of names that the encoder chose, and test the measure that judged the trained slots.

Both parts use the fused states of ``train``: what Krea 2's image model receives from one added token.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path

import torch

from semantic_expansion.slots import train
from semantic_expansion.slots.objective import assignment_loss, cosine_cost


def against_others(state: torch.Tensor, bank, category: str, leave_out: str | None = None) -> dict | None:
    """Read one state with every name except ``leave_out``, as if that name were missing in the lists."""
    kept = [i for i, n in enumerate(bank.names) if n != leave_out]
    own = [i for i in kept if bank.categories[i] == category]
    if len(own) < 2:
        return None
    names = bank.states[own]
    cost, centre = cosine_cost(state[None], bank.states)[0], names.mean(0, keepdim=True)
    first, second = sorted(kept, key=lambda i: float(cost[i]))[:2]
    usual = float((names - centre).flatten(1).norm(dim=1).median())
    return {
        "in_category": bank.categories[first] == category,
        "nearer_to_a_name_than_to_the_average": bool(cost[own].min() < cosine_cost(state[None], centre)[0, 0]),
        "distance_to_nearest_name": float(cost[own].min()),
        "distance_to_average": float(cosine_cost(state[None], centre)[0, 0]),
        "margin": float(cost[first] / cost[second].clamp_min(1e-9)),
        "distance_from_centre": float((state - centre[0]).norm()) / max(usual, 1e-9),
    }


def means(rows: Sequence[Mapping | None]) -> dict:
    rows = [r for r in rows if r]
    return {"states": len(rows), **({k: sum(float(r[k]) for r in rows) / len(rows) for k in rows[0]} if rows else {})}


class States:
    def __init__(self, text, weights: Path, slots: Path, device):
        self.encoder = train.Encoder(text, train.load_fusion(weights, device))
        self.rows = torch.load(slots / "states.pt", weights_only=True, map_location="cpu")
        self.judge = train.Judge(self.rows, train.Settings.slots)
        final = slots / "encoder-adapter.final-states.pt"
        self.generated = torch.load(final, weights_only=True, map_location="cpu") if final.exists() else {}

    def evaluation(self) -> dict:
        """Would the measure notice a valid kind that the lists lack? Each real name takes this part once.

        ``slots`` holds the same values for the trained module. ``loss`` gives the training loss of three answers for a
        training category: withheld names, which are valid but not in the targets, the average, and the targets.
        """
        found: dict[str, list] = defaultdict(list)
        for count, bank in self.judge.banks.items():
            for i, (name, category) in enumerate(zip(bank.names, bank.categories)):
                split = self.rows[category]["split"]
                if split != "train":
                    found[f"left_out.{split}"].append(against_others(bank.states[i], bank, category, name))
            for category, drawn in self.generated.items():
                key = f"slots.{self.rows[category]['split']}"
                found[key] += [against_others(s, bank, category) for s in drawn.get(count, ())]
        return {**{k: means(v) for k, v in found.items()}, "loss": self.loss()}

    def loss(self) -> dict:
        found: dict[str, list[float]] = defaultdict(list)
        for category, row in self.rows.items():
            if row["split"] != "train":
                continue
            wording = next(iter(row["prompts"]))
            for count, group in train.groups(row, wording, train.Settings.slots).items():
                targets = self.judge.standard(torch.stack(list(group.values())))
                withheld = [by[wording] for n, by in row["names"].items() if n in row["withheld"] and len(by[wording]) == count]
                if not withheld:
                    continue
                valid = self.judge.standard(torch.stack(withheld))
                repeated = valid.repeat_interleave(len(targets), 0)
                found["withheld_names"].append(float(assignment_loss(repeated, targets)))
                found["average"].append(float(assignment_loss(targets.mean(0, keepdim=True).expand_as(targets), targets)))
                found["targets"].append(float(assignment_loss(targets, targets)))
        return {**{k: sum(v) / len(v) for k, v in found.items()}, "groups": len(found["average"])}

    def state(self, head: str, tail: str) -> torch.Tensor | None:
        """Standardized states of ``tail`` after ``head``. None if the words change the tokens before them."""
        before, full = self.encoder.ids(head), self.encoder.ids(head + tail)
        if full[: len(before)] != before:
            return None
        taps = self.encoder.taps(head + tail)[len(before) - self.encoder.template :]
        return self.judge.standard(self.encoder.fuse(taps))

    def compare(self, answers: Mapping[str, Sequence[str]], categories: Mapping[str, Mapping]) -> dict:
        """States of the chosen names after the cue, against the same names in the form that works in images.

        That form is ``<prompt>, <name>``. ``same_name`` is its distance to the state after the cue. ``nearest_other`` is
        the distance to the nearest listed name with other words. ``recognized`` uses the limit of the slot experiment.
        """
        out = {}
        for prompt in categories:
            rows = []
            for answer, n in Counter(a for a in answers[prompt] if a).most_common():
                article = "an" if answer[0] in "aeiou" else "a"
                chosen, usual = self.state(f"{prompt}, for example {article}", f" {answer}"), self.state(f"{prompt},", f" {answer}")
                if chosen is None or usual is None or chosen.shape != usual.shape or len(chosen) not in self.judge.banks:
                    continue
                bank = self.judge.banks[len(chosen)]
                others = [i for i, name in enumerate(bank.names) if name.casefold() != answer]
                same = float(cosine_cost(chosen[None], usual[None]))
                nearest = float(cosine_cost(chosen[None], bank.states[others]).min())
                rows.append({"answer": answer, "draws": n, "same_name": same, "nearest_other": nearest,
                             "recognized": same / max(nearest, 1e-9) <= self.judge.limits.margin})  # fmt: skip
            out[prompt] = rows
        every = [r for rows in out.values() for r in rows]
        share = sum(r["recognized"] for r in every) / len(every) if every else None
        return {"recognized": share, "answers": len(every), "categories": out}
