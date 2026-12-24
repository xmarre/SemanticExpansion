"""Decide on encoder states alone whether generated slots reach names of categories that training never saw.

Closeness to a real name is not enough. The average of a category is closer to its members than the members are to each
other, so a nearest-name distance rewards averaging. A generated state therefore counts as a *hit* only if one name is
much closer than the next one. States that fit the category but match no listed name are reported apart, because the
lists are incomplete.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import torch

from semantic_expansion.slots.objective import cosine_cost


@dataclass(frozen=True)
class Bank:
    """Real name states with one token count: ``(names, tokens, dim)`` and the category of each name."""

    states: torch.Tensor
    names: tuple[str, ...]
    categories: tuple[str, ...]


@dataclass(frozen=True)
class Reading:
    name: str
    category: str
    margin: float
    radius: float


def read(slots: torch.Tensor, bank: Bank, centre: torch.Tensor) -> list[Reading]:
    """Find the nearest name of each generated state.

    ``margin`` is the cost of the nearest name divided by the cost of the second nearest. 0 is an exact copy of a name,
    and 1 is a point between two names. ``radius`` is the distance to the centre of the nearest category, relative to
    the median distance of its names. ``centre`` is the mean training state, which every state shares.
    """
    x, states = slots.float() - centre, bank.states.float() - centre
    best = cosine_cost(x, states).topk(2, dim=1, largest=False)
    middles, spread = {}, {}
    for c in set(bank.categories):
        own = states[[i for i, k in enumerate(bank.categories) if k == c]]
        middles[c] = own.mean(0)
        if len(own) >= 3:
            spread[c] = float((own - middles[c]).flatten(1).norm(dim=1).median())
    # Too few names give no spread of their own.
    usual = float(torch.tensor(list(spread.values())).median()) if spread else float("nan")
    out = []
    for state, (first, second), (index, _) in zip(x, best.values.tolist(), best.indices.tolist()):
        c = bank.categories[index]
        radius = float((state - middles[c]).norm()) / max(spread.get(c, usual), 1e-9)
        out.append(Reading(bank.names[index], c, first / max(second, 1e-9), radius))
    return out


@dataclass(frozen=True)
class Limits:
    """``margin`` is calibrated on real names that were read in another context. The rest is fixed in advance."""

    margin: float = 0.6
    radius: tuple[float, float] = (0.7, 1.4)
    hit_rate: float = 0.25
    names: int = 3
    alpha: float = 0.05
    unlisted_gain: float = 0.2


def margin_limit(readings: Sequence[Reading], expected: Sequence[str], highest: float = 0.8) -> float:
    """Calibrate ``margin`` on real names that were read in another context, with known answers.

    The limit accepts 95% of the names that are found. The measure is unusable if fewer than 95% are found, or if the
    limit would accept points between two names.
    """
    found = [r.margin for r, name in zip(readings, expected, strict=True) if r.name == name]
    limit = float(torch.tensor(found).quantile(0.95)) if found else 1.0
    if len(found) < 0.95 * len(expected) or limit > highest:
        raise ValueError(f"real names are not separable: {len(found)} of {len(expected)} found, limit {limit:.2f}")
    return limit


def summarize(readings: Sequence[Reading], category: str, limits: Limits) -> dict:
    """Shares over the semantic seeds of one prompt."""
    hits = [r.name for r in readings if r.category == category and r.margin <= limits.margin]
    low, high = limits.radius
    unlisted = sum(r.category == category and r.margin > limits.margin and low <= r.radius <= high for r in readings)
    return {
        "hit_rate": len(hits) / len(readings),
        "names": len(set(hits)),
        "unlisted_rate": unlisted / len(readings),
        "on_category": sum(r.category == category for r in readings) / len(readings),
    }


def sign_test(wins: int, losses: int) -> float:
    n = wins + losses
    return sum(math.comb(n, k) for k in range(wins, n + 1)) / 2**n


def verdict(
    slots: Mapping[str, dict], control: Mapping[str, dict], gaussian: Mapping[str, dict], limits: Limits = Limits()
) -> dict:
    """Compare ``summarize`` results per unseen category. ``control`` conditions the module on another category.

    ``gaussian`` holds states sampled around the category mean. Such states fit the category without matching a name,
    and they did not give missing plants in images. Unmatched states of a module therefore keep the question open only
    if there are clearly more of them than in this arm. The category is the unit of evidence, so more seeds do not make
    the test stronger.
    """
    if not slots.keys() == control.keys() == gaussian.keys():
        raise ValueError("all arms need the same categories")
    pairs = [(slots[c]["hit_rate"], control[c]["hit_rate"]) for c in slots]
    wins, losses = sum(a > b for a, b in pairs), sum(a < b for a, b in pairs)
    rate = sum(a for a, _ in pairs) / len(pairs)
    names = sorted(s["names"] for s in slots.values())[(len(slots) - 1) // 2]
    unlisted, usual = (sum(s["unlisted_rate"] for s in arm.values()) / len(slots) for arm in (slots, gaussian))
    p = sign_test(wins, losses)
    passed = rate >= limits.hit_rate and names >= limits.names and p <= limits.alpha
    result = "pass" if passed else "undecided" if unlisted - usual >= limits.unlisted_gain else "fail"
    return {"verdict": result, "hit_rate": rate, "median_names": names, "unlisted_rate": unlisted, "wins": wins,
            "losses": losses, "p_value": p, "categories": len(slots)}  # fmt: skip


def describe(drawn: Mapping[int, torch.Tensor], banks: Mapping[int, Bank], category: str) -> dict:
    """Four separate properties of the states of one prompt. None of them shows what the image model draws.

    * specificity: is a state nearer to one name of the category than to the category average?
    * compatibility: does the nearest name of all categories belong to the category?
    * diversity: how many names are nearest over the seeds, and how far apart are the seeds compared with real names?
    * similarity: distance to the nearest name of the category
    """
    nearer, inside, costs, chosen, spreads = [], [], [], [], []
    for count, states in drawn.items():
        if count not in banks:
            continue
        bank = banks[count]
        own = [i for i, c in enumerate(bank.categories) if c == category]
        if len(own) < 2:
            continue
        x, names = states.float(), bank.states[own].float()
        to_all, to_own = cosine_cost(x, bank.states), cosine_cost(x, names)
        best = to_own.min(1)
        inside += [bank.categories[i] == category for i in to_all.argmin(1).tolist()]
        nearer += (best.values < cosine_cost(x, names.mean(0, keepdim=True))[:, 0]).tolist()
        costs += best.values.tolist()
        chosen += [bank.names[own[i]] for i in best.indices.tolist()]
        if len(x) > 1:
            spreads.append((_pairwise(x) / max(_pairwise(names), 1e-9), len(x)))
    if not chosen:
        return {}
    shares = torch.tensor([chosen.count(n) / len(chosen) for n in sorted(set(chosen))])
    return {
        "states": len(chosen),
        "specificity": sum(nearer) / len(nearer),
        "compatibility": sum(inside) / len(inside),
        "names_nearest": len(shares),
        "names_effective": float(torch.exp(-(shares * shares.log()).sum())),
        "largest_name_share": float(shares.max()),
        "spread_of_seeds": sum(s * n for s, n in spreads) / sum(n for _, n in spreads) if spreads else None,
        "distance_to_nearest_name": float(torch.tensor(costs).median()),
    }


def _pairwise(states: torch.Tensor) -> float:
    cost, n = cosine_cost(states, states), len(states)
    return float((cost.sum() - cost.diagonal().sum()) / (n * (n - 1)))


def averages(tables: Sequence[Mapping]) -> dict:
    """Mean of every property over categories."""
    tables = [t for t in tables if t]
    return {k: sum(v) / len(v) for k in (tables[0] if tables else ()) if (v := [t[k] for t in tables if t[k] is not None])}
