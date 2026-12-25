"""Can a residual flow settle on one kind if it forecasts the clean code instead of the velocity?

``train``: two matched flows, with stored and with neutral codes as targets, then the evaluation. Stored states only.
``evaluate``: the evaluation again from the saved flows, on any device.
``probe``: noisy states of real kinds, finished by the saved flows. No encoder and no training, on any device.
``draw`` and ``judge``: a reading of the answers without their source. CPU.
The analytical reference knows the targets of a training prompt. It is a diagnostic and no selector.
Protocol: ``docs/experiments/krea2-clean-code.md``.
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
import time
from collections import Counter, defaultdict
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

import torch

from semantic_expansion import contract, generate
from semantic_expansion.slots import choice, learned_feedback, neutral, relations, residual, teacher, whole_name
from semantic_expansion.slots.neutral import CLEAR, References, by_category, share
from semantic_expansion.slots.residual import POINT, RANDOM, SIMILAR, degrees
from semantic_expansion.slots.selection import unit

FOLDER = relations.FOLDER.parent / "krea2-clean-code"
SAVED, STORED, NEUTRAL = "velocity, stored targets", "clean code, stored targets", "clean code, neutral targets"
ORACLE = "analytical reference"
POSITIONS = (0, 0.25, 0.5, 0.75, 0.875, 0.96875)
TIMES = (0.05, 0.25, 0.5, 0.75, 0.9, 0.97)
FINE = 256
Predictor = Callable[[torch.Tensor, float], torch.Tensor]  # state and time to the clean endpoint, both standardized


class Clean(choice.Flow):
    """The same network, but its output is the clean code. ``forward`` still gives the velocity, so one integration serves all."""

    def clean(self, hidden: torch.Tensor, y: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        return super().forward(hidden, y, t)

    def forward(self, hidden: torch.Tensor, y: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        # The integration asks at t = j / parts, so 1 - t is never below 1 / parts.
        return (self.clean(hidden, y, t) - y) / (1 - t)

    def loss(self, context: torch.Tensor, codes: torch.Tensor, g: torch.Generator) -> torch.Tensor:
        """The random numbers are drawn in the order of ``Flow.loss``, so both forms see the same states."""
        goal = (codes - self.mean) / self.std
        start, t = torch.randn(goal.shape, generator=g, device=goal.device), torch.rand(*goal.shape[:-1], 1, generator=g, device=goal.device)
        hidden = self.read(self.drop(context))[:, None].expand(*goal.shape[:-1], -1)
        return (self.clean(hidden, (1 - t) * start + t * goal, t) - goal).square().mean()


class Arms(residual.Pair):
    """Two flows around the linear map's point. Prompts, kinds, noise, times, start values and dropout repeat the saved velocity flow."""

    def __init__(self, d: choice.Data, refs: References, settings: choice.Settings, steps: int, seed: int = 0):
        super().__init__(d, settings, steps, seed)
        self.targets = {SAVED: d.x, STORED: d.x, NEUTRAL: refs.codes[refs.at[d.number].clamp_min(0)]}
        rows = torch.cat(d.rows).to(d.device)
        if bool((refs.at[d.number[rows]] < 0).any()):
            raise ValueError("a training kind has no neutral code")
        owner = torch.repeat_interleave(torch.arange(len(d.rows), device=d.device), d.choice_count)
        self.ways_of = {n: x[rows] - self.anchor[owner] for n, x in self.targets.items()}
        self.trainers = {}
        for name in (STORED, NEUTRAL):
            way = self.ways_of[name]
            torch.manual_seed(seed)
            model = Clean(d.context.shape[1], way.mean(0), way.std(0).clamp_min(1e-4), settings.width, settings.dropout)
            self.trainers[name] = choice.Trainer(model.to(d.device), settings, steps, d.device)

    def step(self) -> None:
        d, z = self.d, self.settings
        c = torch.randint(len(d.rows), (z.batch,), generator=self.g, device=d.device)
        rows = d.choices[c].gather(1, (torch.rand(z.batch, z.targets, generator=self.g, device=d.device) * d.choice_count[c][:, None]).long())
        state, drop = self.g.get_state(), int(torch.randint(2**62, (1,), generator=self.g, device=d.device))
        for name, t in self.trainers.items():
            self.g.set_state(state)
            torch.manual_seed(drop)
            t.step(t.model.loss(d.context[c], self.targets[name][rows] - self.anchor[c][:, None], self.g))

    def model(self, name: str, weights: Mapping[str, torch.Tensor]) -> choice.Flow:
        way, z = self.ways_of[name], self.settings
        made = (choice.Flow if name == SAVED else Clean)(self.d.context.shape[1], way.mean(0), way.std(0), z.width, z.dropout).to(self.d.device)
        made.load_state_dict(weights)
        return made.eval().requires_grad_(False)


# Predictors of the clean endpoint


def learned(model: choice.Flow, context: torch.Tensor) -> Predictor:
    hidden = model.read(context)[:, None]

    def predict(y: torch.Tensor, t: float) -> torch.Tensor:
        h, at = hidden.expand(-1, y.shape[1], -1), torch.full((*y.shape[:-1], 1), t, device=y.device)
        return model.clean(h, y, at) if isinstance(model, Clean) else y + (1 - t) * model(h, y, at)

    return predict


class Oracle:
    """The best forecast for a known finite set of equally likely targets. ``targets`` ``(C, K, D)`` are standardized.

    After ``y = (1 - t) noise + t target`` the target k has the weight ``exp(-|y - t k|² / (2 (1 - t)²))``.
    """

    def __init__(self, targets: torch.Tensor, real: torch.Tensor):
        self.targets, self.real = targets.double(), real

    def weights(self, y: torch.Tensor, t: float) -> torch.Tensor:
        away = torch.cdist(y.double(), t * self.targets, compute_mode="donot_use_mm_for_euclid_dist").square()
        return (-away / (2 * (1 - t) ** 2)).masked_fill(~self.real[:, None], -torch.inf).softmax(-1)

    def __call__(self, y: torch.Tensor, t: float) -> torch.Tensor:
        return (self.weights(y, t) @ self.targets).to(y.dtype)


def switched(first: Predictor, then: Predictor, when: float) -> Predictor:
    return lambda y, t: first(y, t) if t < when else then(y, t)


def follow(predict: Predictor, noise: torch.Tensor, count: int, parts: int, look: Callable[[int, torch.Tensor, torch.Tensor], None] | None = None) -> torch.Tensor:
    """The integration of ``choice.Flow.draw``. ``look`` sees the state and the forecast before each step."""
    y = noise.expand(count, -1, -1)
    for j in range(parts):
        t = j / parts
        end = predict(y, t)
        if look:
            look(j, y, end)
        y = y + (end - y) / (1 - t) / parts
    return y


def to_code(y: torch.Tensor, model: choice.Flow, anchor: torch.Tensor) -> torch.Tensor:
    return unit(y * model.std + model.mean + anchor[:, None])


def subset(arms: Arms, name: str, model: choice.Flow, chosen: Sequence[int]) -> tuple[Oracle, torch.Tensor]:
    """The targets of the plain training prompt of each category as the training draws them, and its place in the training contexts."""
    d, places = arms.d, []
    owner = d.category[torch.stack([r[0] for r in d.rows]).to(d.device)]
    for c in chosen:
        near = (d.context - d.place[c]).abs().amax(1).masked_fill(owner != c, torch.inf)
        value, i = near.min(0)
        if float(value) > 1e-3 or float((arms.anchor[i] - arms.place_anchor[c]).abs().max()) > 1e-4:
            raise ValueError("the evaluated prompt is not the training prompt")
        places.append(int(i))
    at = torch.tensor(places, device=d.device)
    goal = arms.targets[name][d.choices[at]] - arms.anchor[at][:, None]
    real = torch.arange(goal.shape[1], device=d.device) < d.choice_count[at][:, None]
    return Oracle((goal - model.mean) / model.std, real), at


# Checks before the training


def checks(arms: Arms, chosen: Sequence[int]) -> dict:
    """Coordinates there and back, and the relation of both losses, in the numbers of this training."""
    d, out = arms.d, {}
    rows = torch.stack([r[0] for r in d.rows]).to(d.device)
    g = torch.Generator(d.device).manual_seed(1)
    for name in (STORED, NEUTRAL):
        model, x = arms.trainers[name].model.eval(), arms.targets[name][rows]
        goal = (x - arms.anchor - model.mean) / model.std
        back = unit(goal * model.std + model.mean + arms.anchor)
        start, t = torch.randn(goal.shape, generator=g, device=d.device), torch.rand(len(goal), 1, generator=g, device=d.device) * 31 / 32
        with torch.no_grad():
            hidden, y = model.read(d.context), (1 - t) * start + t * goal
            of_code = (model.clean(hidden, y, t) - goal).square().mean(1)
            of_velocity = (model(hidden, y, t) - (goal - start)).square().mean(1) * (1 - t[:, 0]) ** 2
            oracle, at = subset(arms, name, model, chosen)
            end = follow(oracle, arms.noise(2), len(chosen), arms.settings.flow_parts)
        model.train()
        nearest = ((end[:, :, None] - oracle.targets[:, None]).norm(dim=-1)).masked_fill(~oracle.real[:, None], torch.inf).amin(-1)
        out[name] = {"largest error after the way there and back": float((back - x).abs().max()), "largest relative error of the relation between both losses": float(((of_code - of_velocity).abs() / of_code).max()), "mean and spread of the standardized targets": [round(float(goal.mean()), 3), round(float(goal.std()), 3)], "largest distance of an analytical endpoint to a target, per value": round(float(nearest.max()) / goal.shape[1] ** 0.5, 4)}
    return out | {"passed": all(v["largest error after the way there and back"] < 1e-4 and v["largest relative error of the relation between both losses"] < 0.01 for v in out.values())}


# Judgment


def same_form(d: choice.Data, old: residual.Inventory, codes: torch.Tensor, where: torch.Tensor) -> dict:
    """Judged by all stored codes, also those after the tested prompt. For targets in the form of stored codes."""
    near = old.near(codes, torch.full_like(where, -1))
    value, at = near.topk(2, 1)
    away = (2 - 2 * value).clamp_min(0).sqrt()
    good, clear = d.is_listed[where, at[:, 0]], away[:, 0] / away[:, 1].clamp_min(1e-6) <= CLEAR
    return {"listed": share(good), "clear": share(clear), "listed and clear": share(good & clear)}


def look_at(d, refs: References, old: residual.Inventory, codes: torch.Tensor, at: torch.Tensor) -> tuple[dict, list[dict]]:
    flat, where = codes.flatten(0, 1), at.repeat_interleave(codes.shape[1])
    value = refs.answers(flat, where)
    mean, lines = by_category(value, where)
    before = old.answers(flat, where)
    never = value["listed"] & ~value["trained"]
    clear = value["ratio"] <= CLEAR
    more = {"listed and never trained": share(never), "listed, never trained and clear": share(never & clear), "clear among answers that name a listed kind": share(clear[value["listed"]]),
            "original judgment": {"listed": share(before["listed"]), "listed and clear": share(before["listed"] & (before["ratio"] <= CLEAR)), "clear": share(before["ratio"] <= CLEAR)}, "judged by all stored codes": same_form(d, old, flat, where)}  # fmt: skip
    if codes.shape[1] > 1:
        angle = degrees(codes @ codes.transpose(1, 2))
        more["mean angle between two answers"] = round(float(angle[:, ~torch.eye(codes.shape[1], dtype=torch.bool, device=codes.device)].mean()), 2)
    return mean | more, lines


def through_time(refs: References, model: choice.Flow, predict: Predictor, anchor: torch.Tensor, at: torch.Tensor, noise: torch.Tensor, parts: int, oracle: Oracle | None = None) -> tuple[torch.Tensor, dict]:
    """The state and the forecast of the clean endpoint at every step. ``at`` names the categories."""
    where, kinds, ratios, steps = at.repeat_interleave(len(noise)), [], [], {}
    ends: dict[float, torch.Tensor] = {}
    marks = {round(p * parts): p for p in POSITIONS}

    def look(j: int, y: torch.Tensor, end: torch.Tensor) -> None:
        clean = to_code(end, model, anchor)
        found = refs.answers(clean.flatten(0, 1), where)
        kinds.append(found["kind"])
        ratios.append(found["ratio"])
        if j in marks:
            state = refs.answers(to_code(y, model, anchor).flatten(0, 1), where)
            ends[marks[j]] = clean
            row = {n: {"listed": share(v["listed"]), "clear": share(v["ratio"] <= CLEAR), "median ratio": round(float(v["ratio"].median()), 4), "median distance to the nearest kind": round(float(v["distance"].median()), 4)} for n, v in (("state", state), ("forecast of the end", found))}
            row["velocity, root mean square per value"] = round(float(((end - y) / (1 - j / parts)).square().mean().sqrt()), 4)
            row["angle between the forecasts of two seeds"] = round(float(degrees(clean @ clean.transpose(1, 2))[:, ~torch.eye(len(noise), dtype=torch.bool, device=y.device)].mean()), 2)
            if oracle is not None:
                w = oracle.weights(y, j / parts)
                row["effective number of targets that are still possible"] = round(float((-(w * w.clamp_min(1e-30).log()).sum(-1)).exp().mean()), 3)
            steps[str(marks[j])] = row

    codes = to_code(follow(predict, noise, len(at), parts, look), model, anchor)
    final = refs.answers(codes.flatten(0, 1), where)
    for p, v in ends.items():
        steps[str(p)]["angle from the forecast to the final answer"] = round(float(degrees((v * codes).sum(-1)).mean()), 2)
    kind, ratio = torch.stack([*kinds, final["kind"]]), torch.stack([*ratios, final["ratio"]])
    moved = kind[1:] != kind[:-1]
    clear = ratio <= CLEAR
    settled = (moved * torch.arange(1, len(moved) + 1, device=kind.device)[:, None]).amax(0).float() / len(moved)
    return codes, {"positions": steps, "end": {"listed": share(final["listed"]), "clear": share(clear[-1]), "median ratio": round(float(ratio[-1].median()), 4), "median distance to the nearest kind": round(float(final["distance"].median()), 4), "angle to the point": round(float(degrees((codes * anchor[:, None]).sum(-1)).mean()), 2)},
                   "changes of the nearest kind of the forecast": round(float(moved.float().sum(0).mean()), 3), "mean time of the last change": round(float(settled.mean()), 3), "clear at some step": share(clear.any(0)), "clear at some step, but not at the end": share(clear.any(0) & ~clear[-1])}  # fmt: skip


def approximation(arms: Arms, name: str, model: choice.Flow, chosen: Sequence[int], seeds: int = 64) -> dict:
    """How far is the learned forecast from the best one, on states as the training makes them?"""
    oracle, at = subset(arms, name, model, chosen)
    predict, g = learned(model, arms.d.context[at]), torch.Generator(arms.d.device).manual_seed(3)
    pick = (torch.rand(len(at), seeds, generator=g, device=at.device) * arms.d.choice_count[at][:, None]).long()
    goal = oracle.targets.gather(1, pick[..., None].expand(-1, -1, oracle.targets.shape[2])).float()
    out = {}
    for t in TIMES:
        y = (1 - t) * torch.randn(goal.shape, generator=g, device=goal.device) + t * goal
        best, made = oracle(y, t), predict(y, t)
        mean = lambda x: round(float(x.square().mean()), 4)  # noqa: E731
        out[str(t)] = {"error of the best forecast": mean(best - goal), "error of the learned forecast": mean(made - goal), "learned against best": mean(made - best), "same error as a velocity": round(mean(made - best) / (1 - t) ** 2, 2), "variance of the best forecast": mean(best - best.mean((0, 1)))}
    return out


@torch.no_grad()
def evaluate(args, arms: Arms, refs: References, old: residual.Inventory, groups: Mapping[str, Sequence[int]], flows: Mapping, saved: Mapping, result: dict, log: Callable[[str], None], need: Callable[[float], None]) -> None:
    d, z, noise = arms.d, arms.settings, arms.noise(arms.settings.seeds)
    models = {SAVED: arms.model(SAVED, saved["best"][residual.RESIDUAL]), STORED: arms.model(STORED, flows["best"][STORED]), NEUTRAL: arms.model(NEUTRAL, flows["best"][NEUTRAL]),
              f"{SAVED}, last": arms.model(SAVED, saved["last"][residual.RESIDUAL]), f"{STORED}, last": arms.model(STORED, flows["last"][STORED]), f"{NEUTRAL}, last": arms.model(NEUTRAL, flows["last"][NEUTRAL])}  # fmt: skip
    base = lambda n: n.removesuffix(", last")  # noqa: E731
    result["arms"], result["through time"], kept, each, repeat = defaultdict(dict), defaultdict(dict), [], [], []
    earlier = defaultdict(list)
    for r in relations.load(args.earlier):
        if r["source"] == residual.RESIDUAL:
            earlier[r["category"]].append(r["kind"])
    rows = (old.open & d.is_listed[d.category, d.number]).nonzero()[:, 0]
    for split, chosen in groups.items():
        at = torch.tensor(chosen, device=d.device)
        anchor, codes = arms.place_anchor[at], {}
        for name, model in models.items():
            codes[name], path = through_time(refs, model, learned(model, d.place[at]), anchor, at, noise, z.flow_parts)
            if name == base(name):
                result["through time"][name][split] = path
        for name in (SAVED, STORED, NEUTRAL):
            arms.ways = arms.ways_of[name]
            codes[f"{RANDOM} as {name}"] = residual.random_ways(arms, codes[name], anchor)
        codes[POINT] = anchor[:, None]
        for name, x in codes.items():
            result["arms"][name][split], lines = look_at(d, refs, old, x, at)
            each += [{"arm": name, "split": split} | {k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()} for r in lines]
            if split in ("near", "far"):
                few = x[:, : residual.DRAWS]
                value = refs.answers(few.flatten(0, 1), at.repeat_interleave(few.shape[1]))
                kept += [{"category": chosen[i // few.shape[1]], "split": split, "source": name, "kind": d.key[int(k)], "trained": bool(value["trained"][i]), "ratio": round(float(value["ratio"][i]), 4), "distance": round(float(value["distance"][i]), 4)} for i, k in enumerate(value["kind"].tolist())]
        # Codes of listed kinds themselves, each asked after its own prompt.
        own = rows[torch.isin(d.category[rows], at)]
        value = refs.answers(d.x[own], d.category[own])
        result["arms"][neutral.EXACT][split] = by_category(value, d.category[own])[0]
        if split in ("near", "far"):
            names = [r for r in kept if r["split"] == split and r["source"] == SAVED]
            for c in chosen:
                repeat += [a["kind"] == b for a, b in zip([r for r in names if r["category"] == c], earlier[c])]
    result["earlier answers of the saved flow repeated"] = [sum(repeat), len(repeat)]
    log("flows judged")
    need(15)
    # The analytical reference, on training prompts only.
    chosen = groups["train"]
    at = torch.tensor(chosen, device=d.device)
    anchor = arms.place_anchor[at]
    result["analytical reference"], result["approximation"] = {}, {}
    for name in (STORED, NEUTRAL):
        model = models[name]
        oracle = subset(arms, name, model, chosen)[0]
        found = result["analytical reference"][name] = {"targets of a prompt, mean": round(float(oracle.real.sum(1).float().mean()), 2)}
        coarse = None
        for parts in (z.flow_parts, FINE):
            x, path = through_time(refs, model, oracle, anchor, at, noise, parts, oracle)
            found[f"{parts} steps"] = path | look_at(d, refs, old, x, at)[0]
            coarse = x if coarse is None else coarse
        found["mean angle between both resolutions"] = round(float(degrees((coarse * x).sum(-1)).mean()), 3)
        found["same kind with both resolutions"] = share(refs.answers(coarse.flatten(0, 1))["kind"] == refs.answers(x.flatten(0, 1))["kind"])
        for who, model_ in ((SAVED, models[SAVED]), (STORED, model)) if name == STORED else ((NEUTRAL, model),):
            made = learned(model_, d.place[at])
            own = found if name == NEUTRAL else found.setdefault(f"with {who}", {})
            for when in (0.25, 0.5, 0.75):
                for title, mix in ((f"analytical until {when}, then learned", switched(oracle, made, when)), (f"learned until {when}, then analytical", switched(made, oracle, when))):
                    own[title] = {k: v for k, v in look_at(d, refs, old, to_code(follow(mix, noise, len(at), z.flow_parts), model, anchor), at)[0].items() if k in ("listed", "listed and clear", "median ratio", "different listed kinds")}
            own["learned alone, finer integration"] = {k: v for k, v in look_at(d, refs, old, to_code(follow(made, noise, len(at), FINE), model, anchor), at)[0].items() if k in ("listed", "listed and clear", "median ratio", "different listed kinds")}
    for name in (SAVED, STORED, NEUTRAL):
        result["approximation"][name] = approximation(arms, name, models[name], chosen)
    log("analytical reference compared")
    exact = {s: result["arms"][neutral.EXACT][s]["listed and clear"] for s in groups}
    value = {n: result["arms"][n]["train"]["listed and clear"] for n in (SAVED, STORED, NEUTRAL)}
    best = result["analytical reference"][STORED][f"{z.flow_parts} steps"]["listed and clear"]
    result["gate"] = {"exact codes": exact["train"], "needed": round(0.5 * exact["train"], 4)} | value | {ORACLE: best}
    result["verdict"] = conclude(value[STORED], value[NEUTRAL], best, 0.5 * exact["train"])
    save = lambda name, data: (args.out / name).write_text(json.dumps(data, ensure_ascii=False) + "\n", "utf-8")  # noqa: E731
    save("answers.json", kept)
    save("categories.json", each)


def conclude(stored: float, neutral_: float, oracle: float, needed: float) -> str:
    if stored >= needed:
        return "the changed objective brings the decision on training categories"
    if neutral_ >= needed:
        return "only neutral targets bring the decision on training categories"
    if oracle >= needed:
        return "no learned flow decides, although the targets and the integration allow it"
    return "no learned flow decides, and the analytical reference does not either"


# Do the learned flows know a kind that they never saw, once the state already points to it?


def gaussian(targets: torch.Tensor) -> Callable[[torch.Tensor, float], torch.Tensor]:
    """The best forecast if the standardized targets were one normal cloud. It knows directions of common change and no kind."""
    value, vector = torch.linalg.eigh((targets.T @ targets).double() / len(targets))
    value, vector = value.clamp_min(0).float(), vector.float()
    return lambda y, t: ((y @ vector) * (t * value / (t**2 * value + (1 - t) ** 2))) @ vector.T


@torch.no_grad()
def probe(arms: Arms, refs: References, groups: Mapping[str, Sequence[int]], models: Mapping[str, choice.Flow], open_rows: torch.Tensor, times: Sequence[float] = (0.25, 0.5, 0.75), seeds: int = 16) -> dict:
    """States made from real listed kinds, as in the training, then finished by each flow. No answer of a selector takes part."""
    d, out = arms.d, defaultdict(lambda: defaultdict(dict))
    listed = open_rows[d.is_listed[d.category[open_rows], d.number[open_rows]]]
    parts = arms.settings.flow_parts
    for name, model in models.items():
        simple = gaussian((arms.ways_of[name] - model.mean) / model.std)
        for split, chosen in groups.items():
            g = torch.Generator(d.device).manual_seed(4)
            mine = [listed[d.category[listed] == c] for c in chosen]
            pick = torch.stack([r[torch.randint(len(r), (seeds,), generator=g, device=d.device)] for r in mine])
            at = torch.tensor(chosen, device=d.device)
            anchor = arms.place_anchor[at]
            goal = (arms.targets[name][pick] - anchor[:, None] - model.mean) / model.std
            predict, own, known = learned(model, d.place[at]), d.number[pick].flatten(), d.known[d.number[pick]].flatten()
            for t in times:
                y = (1 - t) * torch.randn(goal.shape, generator=g, device=d.device) + t * goal
                x = y
                for j in range(round(t * parts), parts):
                    x = x + (predict(x, j / parts) - x) / (1 - j / parts) / parts
                row = {}
                for who, v in (("state itself", y / t), ("one normal cloud", simple(y, t)), ("learned forecast", predict(y, t)), ("learned flow to the end", x)):
                    code = to_code(v, model, anchor).flatten(0, 1)
                    answer = refs.answers(code)
                    right, clear = answer["kind"] == own, answer["ratio"] <= CLEAR
                    row[who] = {"same kind": share(right), "same kind and clear": share(right & clear), "median ratio": round(float(answer["ratio"].median()), 4), "error": round(float((v - goal).square().mean()), 4), "same kind and clear, trained kinds": share((right & clear)[known]), "same kind and clear, never trained kinds": share((right & clear)[~known])}
                out[name][split][str(t)] = row
    return out


# Run


def run(args, settings: choice.Settings) -> int:
    clock = learned_feedback.Clock(args.out / "time.json", args.command, args.minutes, args.reserve)
    device, store = torch.device(args.device), args.out / "flows.pt"
    if args.command == "train" and store.exists():
        raise SystemExit("this folder holds an earlier result")
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
    hidden = args.hidden if args.hidden is not None else residual.reserved(relations.load(relations.ENTRIES))
    result: dict = {"code": generate.code_state(contract.ROOT), "step": args.command, "limit in minutes": args.minutes, "stopped": None, "seconds": {}, "reserved categories, not used": sorted(hidden)}

    def log(text: str) -> None:
        result["seconds"][text] = round(clock.elapsed(), 1)
        if device.type == "cuda":
            result["peak allocated gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
        (args.out / f"{args.command}.json").write_text(json.dumps(result, indent=1, ensure_ascii=False) + "\n", "utf-8")
        (args.out / "progress.txt").write_text(f"{clock.elapsed():.0f} s: {text}\n")
        clock.write()
        print(f"{clock.elapsed():.0f} s: {text}", flush=True)

    try:
        d = choice.Data(*choice.stored(args), device)
        found = torch.load(args.references, weights_only=True, map_location=device)
        refs, old = References(d, found["kinds"], found["codes"].float()), residual.Inventory(d, hidden)
        saved = torch.load(args.flows, weights_only=True, map_location=device)
        groups = {split: [c for c in d.of(split, settings.judged) if c not in hidden] for split in choice.SPLITS}
        result["categories"] = {k: len(v) for k, v in groups.items()}
        result["training"] = {"contexts": len(d.rows), "pairs of context and target": int(d.choice_count.sum())}
        trial = Arms(d, refs, settings, settings.steps)
        log("loaded")
        result["checks"] = checks(trial, groups["train"][:16])
        same = arms_match(trial, saved)
        result["checks"]["standardization of the saved flow repeated"] = same
        log("checked")
        if not result["checks"]["passed"] or not same:
            result["stopped"] = "a check failed"
            log("end")
            return 1
        if args.command == "train":
            flows = train(args, clock, d, refs, old, settings, trial, groups, result, log)
            torch.save(flows, store)
            log("flows trained and saved")
        flows = torch.load(store, weights_only=True, map_location=device)
        result["best step"] = flows["step"]
        if args.command == "probe":
            models = {SAVED: trial.model(SAVED, saved["last"][residual.RESIDUAL])} | {n: trial.model(n, flows["last"][n]) for n in (STORED, NEUTRAL)}
            result["states of real kinds"] = probe(trial, refs, groups, models, old.open.nonzero()[:, 0])
            log("end")
            return 0
        evaluate(args, trial, refs, old, groups, flows, saved, result, log, lambda s: clock.need(s) if args.command == "train" else None)
    except learned_feedback.OutOfTime:
        result["stopped"] = "the time limit"
    log("end")
    return 0


def arms_match(arms: Arms, saved: Mapping) -> bool:
    """The new arm with stored targets must have the coordinates of the saved flow."""
    model, old = arms.trainers[STORED].model, saved["best"][residual.RESIDUAL]
    return all(torch.allclose(getattr(model, k), old[k], atol=1e-5) for k in ("mean", "std"))


def train(args, clock, d, refs: References, old: residual.Inventory, settings: choice.Settings, trial: Arms, groups, result: dict, log: Callable[[str], None]) -> dict:
    device = d.device
    sync = torch.cuda.synchronize if device.type == "cuda" else lambda: None
    probe = Arms(d, refs, settings, settings.steps)
    for _ in range(20):
        probe.step()
    sync()
    began = time.monotonic()
    for _ in range(100):
        probe.step()
    sync()
    pace = (time.monotonic() - began) / 100
    steps = min(settings.steps, int(clock.left(clock.reserve) / (1.1 * pace)))
    result["speed"] = {"steps of both flows each second": round(1 / pace, 1), "steps": steps}
    log("speed measured")
    if steps < settings.least_steps:
        raise learned_feedback.OutOfTime
    pair = Arms(d, refs, settings, steps)
    looks, result["looks"] = sorted({k for k in residual.LOOKS if k < steps} | {steps}), []
    noise = pair.noise(settings.seeds)
    for step in range(1, steps + 1):
        pair.step()
        if step in looks:
            clock.need()
            pair.keep(step)
            row: dict = {"step": step, "loss": {n: t.mean() for n, t in pair.trainers.items()}}
            with torch.no_grad():
                for name in (STORED, NEUTRAL):
                    model = pair.model(name, pair.kept[step][name])
                    for split in ("train", "dev"):
                        at = torch.tensor(groups[split], device=device)
                        codes = to_code(follow(learned(model, d.place[at]), noise, len(at), settings.flow_parts), model, pair.place_anchor[at])
                        got = look_at(d, refs, old, codes, at)[0]
                        row[f"{name}, {split}"] = {k: got[k] for k in ("listed", "listed and clear", "median ratio", "different listed kinds", "original judgment", "judged by all stored codes")}
            result["looks"].append(row)
    # The rule of the saved flow: dev categories, listed plus listed and clear. The references are now the neutral ones.
    value = lambda row, name, way: (lambda v: v["listed"] + v["listed and clear"])(way(row[f"{name}, dev"]))  # noqa: E731
    pick = lambda n, way: max(result["looks"], key=lambda r: (value(r, n, way), -r["step"]))["step"]  # noqa: E731
    best = {n: pick(n, lambda v: v) for n in (STORED, NEUTRAL)}
    result["best step by the original judgment"] = {n: pick(n, lambda v: v["original judgment"]) for n in (STORED, NEUTRAL)}
    return {"best": {n: pair.kept[k][n] for n, k in best.items()}, "last": pair.kept[steps], "step": best | {"last": steps}}


# Reading

SOURCES = (SAVED, STORED, NEUTRAL, f"{STORED}, last", f"{NEUTRAL}, last", *(f"{RANDOM} as {n}" for n in (SAVED, STORED, NEUTRAL)), POINT)


def draw(rows: Sequence[Mapping], places: set[int], entries: Sequence[Mapping], known: Mapping[tuple[int, str], str], hidden: set[int], seed: int = 20251231) -> tuple[list[dict], list[str]]:
    if places & hidden:
        raise ValueError("a reserved category would be read")
    g, spelled = random.Random(seed), {teacher.key(n): n for e in entries for n in reversed(e["names"])}
    kept, new, old = [dict(r) for r in rows if r["category"] in places and r["source"] in SOURCES], defaultdict(set), defaultdict(list)
    for r in kept:
        if (r["category"], r["kind"]) not in known:
            new[r["category"]].add(r["kind"])
    for c, k in sorted(known):
        if c in places and k in spelled:
            old[c].append(k)
    lines = []
    for c in g.sample(sorted(new), len(new)):
        shown = sorted(new[c] | set(g.sample(old[c], min(4, len(old[c])))))
        g.shuffle(shown)
        lines.append(f"{c} {entries[c]['prompt']}: " + " | ".join(spelled[k] for k in shown))
    return kept, lines


def judge(rows: Sequence[Mapping], label: Mapping[tuple[int, str], str]) -> dict:
    each: dict = defaultdict(lambda: defaultdict(list))
    split_of = {r["category"]: r["split"] for r in rows}
    for r in rows:
        each[r["source"]][r["category"]].append((label[r["category"], teacher.key(r["kind"])], teacher.key(r["kind"]), r["trained"], r["ratio"] is not None and r["ratio"] <= CLEAR))
    part = lambda ok: lambda v: statistics.fmean(ok(*x) for x in v)  # noqa: E731
    measures: dict[str, Callable] = {"valid": part(lambda x, k, t, c: x == "V"), "valid and clear": part(lambda x, k, t, c: x == "V" and c), "clear": part(lambda x, k, t, c: c), "different valid kinds": lambda v: float(len({k for x, k, _, _ in v if x == "V"})), "different kinds": lambda v: float(len({k for _, k, _, _ in v})), "share of the most frequent kind": lambda v: Counter(k for _, k, _, _ in v).most_common(1)[0][1] / len(v),
                "valid, trained kind": part(lambda x, k, t, c: x == "V" and t), "valid, never trained kind": part(lambda x, k, t, c: x == "V" and not t), "trained": part(lambda x, k, t, c: t), "sibling": part(lambda x, k, t, c: x == "S"), "contradiction": part(lambda x, k, t, c: x == "X"), "associated": part(lambda x, k, t, c: x in relations.ASSOCIATED), "unrelated": part(lambda x, k, t, c: x == "U")}  # fmt: skip
    out: dict = {"sources": {}, "differences": {}}
    pairs = [(STORED, SAVED), (NEUTRAL, SAVED), (NEUTRAL, STORED)] + [(n, f"{RANDOM} as {n}") for n in (SAVED, STORED, NEUTRAL)] + [(n, x) for n in (STORED, NEUTRAL) for x in (POINT, SIMILAR)]
    for name in ("all", "near", "far"):
        cats = [c for c in sorted(split_of) if name in ("all", split_of[c])]
        out["sources"][name] = {s: {n: relations.interval([f(by[c]) for c in cats]) for n, f in measures.items()} for s, by in each.items()}
        out["differences"][name] = {f"{a} - {b}": {n: relations.interval([measures[n](each[a][c]) - measures[n](each[b][c]) for c in cats]) for n in ("valid", "valid and clear", "different valid kinds", "unrelated")} for a, b in pairs if a in each and b in each}
    return out


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("train", "evaluate", "probe", "draw", "judge"))
    for name in ("base", "widths", "flows", "references"):
        parser.add_argument(f"--{name}", type=Path)
    parser.add_argument("--earlier", type=Path, default=neutral.FOLDER / "answers.json")
    parser.add_argument("--out", type=Path, default=FOLDER)
    parser.add_argument("--minutes", type=float, default=4.5, help="limit of the step, loading and evaluation included")
    parser.add_argument("--reserve", type=float, default=70, help="seconds that the training leaves for the evaluation")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args(argv)
    args.hidden = None
    args.out.mkdir(parents=True, exist_ok=True)
    if args.command in ("train", "evaluate", "probe"):
        return run(args, choice.load_plan())
    entries = relations.load(relations.ENTRIES)
    known = residual.read(neutral.FOLDER, "blind-kinds.txt", "letters-kinds.txt") | neutral.letters_so_far()
    if args.command == "draw":
        places = {p["category"] for p in relations.load(whole_name.FOLDER / "pools.json")["pools"]}
        rows, lines = draw(relations.load(args.out / "answers.json"), places, entries, known, residual.reserved(entries))
        (args.out / "blind.txt").write_text("\n".join(lines) + "\n", "utf-8")
        (args.out / "key.json").write_text(json.dumps(rows, ensure_ascii=False) + "\n", "utf-8")
        return 0
    fresh = residual.read(args.out)
    controls = [r for r in relations.load(neutral.FOLDER / "key.json") if r["source"] in (neutral.EXACT, SIMILAR)]
    found = judge(relations.load(args.out / "key.json") + controls, fresh | known)
    twice = [p for p in fresh if p in known]
    found["pairs that were read before, same verdict on valid"] = [sum((fresh[p] == "V") == (known[p] == "V") for p in twice), len(twice)]
    (args.out / "score.json").write_text(json.dumps(found, indent=1, ensure_ascii=False) + "\n", "utf-8")
    print(json.dumps(found, indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
