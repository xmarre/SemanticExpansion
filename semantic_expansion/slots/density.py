"""How densely do kinds lie in the space of codes, and how exact must a choice be?

All distances are Euclidean distances of unit codes. ``crowding`` of a kind is the distance to the nearest *other* kind.
The same measures on the artificial worlds of ``selection_simulation`` give the comparison.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch

from semantic_expansion.slots import selection


def dimensions(x: torch.Tensor) -> float:
    """Participation ratio: the number of equally strong directions with the same concentration of variance."""
    x = x.double() - x.double().mean(0)
    value = torch.linalg.eigvalsh(x.T @ x).clamp_min(0)
    return float(value.sum() ** 2 / value.square().sum())


@torch.no_grad()
def nearest(codes: torch.Tensor, table: torch.Tensor, number: torch.Tensor, own: torch.Tensor | None = None, part: int = 1024) -> dict[str, torch.Tensor]:
    """The nearest row of ``table``, its distance, and the distance of the nearest row of another kind.

    ``number`` holds the kind of each row. With ``own``, "nearest" is the nearest row of this kind.
    """
    out: dict[str, list] = {"kind": [], "distance": [], "other": []}
    for k in range(0, len(codes), part):
        d = selection.gap(codes[k : k + part], table)
        kind = d.argmin(1) if own is None else d.masked_fill(number[None] != own[k : k + part, None], torch.inf).argmin(1)
        out["kind"].append(kind)
        out["distance"].append(d.gather(1, kind[:, None])[:, 0])
        out["other"].append(d.masked_fill(number[None] == number[kind][:, None], torch.inf).amin(1))
    return {k: torch.cat(v) for k, v in out.items()}


def quantiles(x: torch.Tensor, at: Sequence[float] = (0.05, 0.25, 0.5, 0.75, 0.95)) -> dict[str, float]:
    x = x[x.isfinite()].float().cpu()
    return {str(q): round(float(x.quantile(q)), 4) for q in at} if len(x) else {}


def kept(book: selection.Codebook, middle: torch.Tensor, codes: torch.Tensor, table: torch.Tensor, number: torch.Tensor, own: torch.Tensor, margin: float) -> dict:
    """Are kinds still themselves after they are written as code entries? This limits every choice that the entries can say."""
    read = torch.cat([selection.unit(book.read(book.write(x - middle)) + middle) for x in codes.split(4096)])
    found = nearest(read, table, number)
    right = number[found["kind"]] == own
    clear = found["distance"] <= margin * found["other"]
    return {"right": float(right.float().mean()), "clear_and_right": float((right & clear).float().mean()), "error": quantiles(selection.gap(read[:, None], codes[:, None])[:, 0, 0])}


def report(table: torch.Tensor, number: torch.Tensor, category: torch.Tensor, again: torch.Tensor, again_number: torch.Tensor, tokens: torch.Tensor, seed: int = 0) -> dict:
    """``table`` holds the code of each (category, name), and ``again`` codes of some names after another wording."""
    g = torch.Generator(table.device).manual_seed(seed)
    first = torch.full((int(number.max()) + 1,), len(number), device=table.device).scatter_reduce_(0, number, torch.arange(len(number), device=table.device), "amin")
    one = first[torch.randperm(len(first), generator=g, device=table.device)[:6000]]
    crowding = nearest(table[one], table, number, number[one])["other"]
    a, b = (one[torch.randint(len(one), (20000,), generator=g, device=table.device)] for _ in range(2))
    pair = lambda i, j: selection.gap(table[i][:, None], table[j][:, None])[:, 0, 0]  # noqa: E731
    random = pair(a[number[a] != number[b]], b[number[a] != number[b]])
    order = category.argsort(stable=True)
    same = category[order][1:] == category[order][:-1]
    inside = pair(order[1:][same], order[:-1][same])
    own = nearest(again, table, number, again_number)
    free = nearest(again, table, number)
    right = number[free["kind"]] == again_number
    ratio = own["distance"] / own["other"]
    out = {
        "kinds": len(first), "rows": len(table), "effective_dimensions": round(dimensions(table[one]), 2),
        "nearest_other_kind": quantiles(crowding), "same_category": quantiles(inside), "random_kinds": quantiles(random),
        "crowding": round(float(crowding.median() / random.median()), 4),
        "same_name_other_wording": quantiles(own["distance"]), "own_to_other_distance": quantiles(ratio),
        "another_kind_is_nearer": round(float((ratio > 1).float().mean()), 4), "by_crowding": [], "by_tokens": {},
    }  # fmt: skip
    for part in own["other"].argsort().tensor_split(4):
        if len(part):
            out["by_crowding"].append({"nearest_other": round(float(own["other"][part].median()), 4), "names": len(part), "same_name": round(float(right[part].float().mean()), 4)})
    for n in sorted(set(tokens.tolist())):
        rows = (tokens == n).to(right.device)
        out["by_tokens"][str(n)] = {"names": int(rows.sum()), "same_name": round(float(right[rows].float().mean()), 4), "own_to_other_distance": quantiles(ratio[rows], (0.5,)).get("0.5")}
    return out
