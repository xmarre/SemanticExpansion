"""Encode the word lists, train slot modules on encoder states and apply the stop rule. No image is generated.

Order: ``files``, ``encode``, ``check``, ``train``, ``evaluate``, ``files``. ``files`` hashes the model files. ``check`` tests the
gradients on the real weights. ``explain`` separates the parts of the baselines without the models. ``encode`` also reads the baselines that need no training. ``evaluate`` reads the development categories unless ``--final`` is given.
The first arm of the plan runs alone. The other arms start only if it learned its training categories.
All model files must be local. Protocol: ``docs/experiments/krea2-semantic-slots.md``.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import sys
import time
from collections import Counter, defaultdict
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import torch

from semantic_expansion import contract, generate
from semantic_expansion.backends import krea2
from semantic_expansion.slots import evaluate as ev
from semantic_expansion.slots import gradients, inventory
from semantic_expansion.slots.baselines import Transition
from semantic_expansion.slots.modules import DirectSlots, EncoderSlots, fused, fused_slots
from semantic_expansion.slots.objective import assignment_loss, random_pair_loss
from semantic_expansion.slots.statistics import Moments, summary

OTHER_CONTEXT = "a quiet library"
# Semantic seeds are not image seeds. Training draws below this value and evaluation from it upwards.
FIRST_EVALUATION_SEED = 1_000_000
# Steps between two saved states of an unfinished training.
SAVE_EVERY = 100


@dataclass(frozen=True)
class Settings:
    form: str
    rank: int = 0
    slots: int = 4
    seed_dim: int = 16
    steps: int = 2000
    categories: int = 8
    seeds: int = 32
    rate: float = 1e-4
    adapter_rate: float = 1e-4
    objective: str = "assignment"
    train_categories: int | None = None
    check_every: int = 500
    seed: int = 0


class Encoder:
    """The frozen encoder with the fusion stages before the refiner."""

    def __init__(self, text: krea2.TextEncoder, fusion: torch.nn.Module):
        model = text.text_encoder
        self.model = getattr(model, "language_model", model)
        self.tokenizer, self.fusion = text.tokenizer, fusion.requires_grad_(False)
        self.template = len(text.tokenizer(text.PREFIX).input_ids)
        self.prefix, self.suffix = text.PREFIX, text.SUFFIX

    @property
    def device(self) -> torch.device:
        return self.model.embed_tokens.weight.device

    def ids(self, text: str) -> list[int]:
        return list(self.tokenizer(self.prefix + text).input_ids)

    @torch.no_grad()
    def taps(self, text: str) -> torch.Tensor:
        """Encoder states of every token after the template, ``(tokens, 12, dim)``."""
        out = self.model(input_ids=torch.tensor([self.ids(text)], device=self.device), output_hidden_states=True)
        return torch.stack([out.hidden_states[i] for i in krea2.TAP_LAYERS], dim=2)[0, self.template :]

    @torch.no_grad()
    def fuse(self, taps: torch.Tensor) -> torch.Tensor:
        return fused(self.fusion, taps[None])[0].float().cpu()

    def states(self, text: str) -> torch.Tensor:
        """Fused state of every prompt token, ``(tokens, dim)``."""
        return self.fuse(self.taps(text))

    def name(self, prompt: str, name: str, moments: Moments | None = None) -> torch.Tensor:
        """Fused states of the name in ``<prompt>, <name>``, without the comma."""
        head, full = self.ids(f"{prompt},"), self.ids(f"{prompt}, {name}")
        if full[: len(head)] != head:
            raise ValueError(f"{name!r} changes the tokens before it")
        taps = self.taps(f"{prompt}, {name}")[len(head) - self.template :]
        if moments:
            moments.add(taps)
        return self.fuse(taps)

    def measure_prompt(self, prompt: str, moments: dict[str, Moments]) -> None:
        """Add the prompt tokens and each closing template token of an unchanged prompt to ``moments``."""
        taps, count = self.taps(prompt + self.suffix), len(self.ids(prompt)) - self.template
        moments["category"].add(taps[:count])
        for i, row in enumerate(taps[count:]):
            moments[f"suffix-{i}"].add(row[None])


def load_fusion(source: Path, device, dtype=torch.bfloat16, config: dict | None = None) -> torch.nn.Module:
    """Load only the text fusion of a full-precision Krea 2 file."""
    from diffusers import Krea2Transformer2DModel
    from diffusers.loaders.single_file_utils import convert_krea2_transformer_checkpoint_to_diffusers
    from safetensors import safe_open

    files = krea2.resolve_weight_files(source)
    krea2.inspect_weights(files)
    state = {}
    for file in files:
        with safe_open(file, framework="pt") as handle:
            for key in handle.keys():
                if "txtfusion." in key or "text_fusion." in key:
                    state[key] = handle.get_tensor(key).to(device, dtype)
    if any("txtfusion." in key for key in state):
        state = convert_krea2_transformer_checkpoint_to_diffusers(state)
    with torch.device("meta"):
        fusion = Krea2Transformer2DModel(**(config or {})).text_fusion
    fusion.load_state_dict({k.split("text_fusion.", 1)[1]: v for k, v in state.items()}, strict=True, assign=True)
    return fusion.eval()


def encode(
    encoder: Encoder,
    splits: dict[str, list[inventory.Category]],
    log: Callable[[str], None] = print,
    moments: dict[str, Moments] | None = None,
) -> dict:
    """Read every name after every wording of its category, and once after an unrelated context.

    ``moments`` collects tap statistics for each token role from training categories and names that are not withheld.
    """
    rows, started = {}, time.monotonic()
    todo = [(split, c) for split, categories in splits.items() for c in categories]
    for i, (split, c) in enumerate(todo):
        wordings, withheld = inventory.wordings(c), inventory.withheld_names(c) if split == "train" else ()
        measure = moments if split == "train" else None
        if measure is not None:
            for w in wordings:
                encoder.measure_prompt(w, measure)
        rows[c.prompt] = {
            "split": split,
            "withheld": withheld,
            "prompts": {w: encoder.states(w) for w in wordings},
            "names": {
                n: {w: encoder.name(w, n, measure["name"] if measure is not None and n not in withheld else None) for w in wordings}
                for n in c.names
            },
            "elsewhere": {n: encoder.name(OTHER_CONTEXT, n) for n in c.names},
        }
        left = (time.monotonic() - started) / (i + 1) * (len(todo) - i - 1)
        log(f"{i + 1}/{len(todo)} categories, {left:.0f} s left")
    return rows


def scale(rows: dict) -> tuple[torch.Tensor, torch.Tensor]:
    """Mean and deviation of each dimension over the names that training may see."""
    x = torch.cat([s for r in rows.values() if r["split"] == "train" for n, by in r["names"].items()
                   if n not in r["withheld"] for s in by.values()])  # fmt: skip
    return x.mean(0), x.std(0).clamp_min(1e-6)


def groups(row: dict, wording: str, slots: int, least: int = 3, training: bool = True) -> dict[int, dict[str, torch.Tensor]]:
    """Names of one category by token count. A group of one or two names has nothing to choose from."""
    found: dict[int, dict[str, torch.Tensor]] = defaultdict(dict)
    for name, by in row["names"].items():
        if len(by[wording]) <= slots and not (training and name in row["withheld"]):
            found[len(by[wording])][name] = by[wording]
    return {n: g for n, g in sorted(found.items()) if len(g) >= least}


def semantic_seeds(first: int, count: int, dim: int) -> torch.Tensor:
    return torch.stack([torch.randn(dim, generator=torch.Generator().manual_seed(first + i)) for i in range(count)])


class Trainer:
    def __init__(self, settings: Settings, encoder: Encoder, rows: dict):
        torch.manual_seed(settings.seed)
        self.settings, self.encoder, self.rows = settings, encoder, rows
        self.mean, self.std = (x.to(encoder.device) for x in scale(rows))
        dim = len(self.mean)
        if settings.form == "encoder":
            self.module = EncoderSlots(encoder.model, settings.slots, settings.seed_dim, settings.rank)
        elif settings.form == "direct":
            self.module = DirectSlots(dim, settings.slots, settings.seed_dim).to(encoder.device)
        else:
            raise ValueError(f"form must be 'encoder' or 'direct', got {settings.form!r}")
        names = [c for c, r in rows.items() if r["split"] == "train"]
        self.categories = names[: settings.train_categories]
        self.lengths = name_lengths(rows, self.categories)
        # The prompt is read without the adapter, so its cache never changes during training.
        self.caches: dict[str, list] = {}
        self.initial = self.learned()

    def slots(self, wording: str, prompt: torch.Tensor, seeds: torch.Tensor, count: int) -> torch.Tensor:
        """Standardized slot states, ``(seeds, count, dim)``."""
        seeds = seeds.to(self.encoder.device)
        if self.settings.form == "direct":
            return self.module((prompt.to(self.mean) - self.mean)[None] / self.std, seeds, count)
        if wording not in self.caches:
            ids = torch.tensor([self.encoder.ids(f"{wording},")], device=self.encoder.device)
            self.caches[wording] = self.module.prompt_cache(ids)
        state = fused_slots(self.module, self.encoder.fusion, self.caches[wording], seeds, count)
        return (state.float() - self.mean) / self.std

    def optimizer(self) -> torch.optim.Optimizer:
        s, named = self.settings, [(k, p) for k, p in self.module.named_parameters() if p.requires_grad]
        rates = [
            {"params": [p for k, p in named if not k.startswith("adapters.")], "lr": s.rate},
            {"params": [p for k, p in named if k.startswith("adapters.")], "lr": s.adapter_rate},
        ]
        return torch.optim.AdamW([g for g in rates if g["params"]], weight_decay=0.01)

    def accumulate(self, choose: torch.Generator) -> float:
        """Add the gradients of one batch and return its loss."""
        s, total = self.settings, 0.0
        for _ in range(s.categories):
            category = self.categories[int(torch.randint(len(self.categories), (), generator=choose))]
            row = self.rows[category]
            wording = list(row["prompts"])[int(torch.randint(len(row["prompts"]), (), generator=choose))]
            found = groups(row, wording, s.slots)
            if not found:
                continue
            weights = torch.tensor([float(len(g)) for g in found.values()])
            count = list(found)[int(torch.multinomial(weights, 1, generator=choose))]
            targets = (torch.stack(list(found[count].values())).to(self.mean) - self.mean) / self.std
            draws = max(s.seeds // len(targets), 1) * len(targets)
            seeds = torch.randn(draws, s.seed_dim, generator=choose)
            out = self.slots(wording, row["prompts"][wording], seeds, count)
            loss = assignment_loss(out, targets) if s.objective == "assignment" else random_pair_loss(out, targets, choose)
            (loss / s.categories).backward()
            total += float(loss.detach()) / s.categories
        return total

    def fit(
        self,
        log: Callable[[str], None] = print,
        check: Callable[[int], None] | None = None,
        record: Callable[[dict], None] = lambda _: None,
        limit_minutes: float = math.inf,
        save: Callable[[dict], None] | None = None,
        resume: dict | None = None,
    ) -> dict:
        """Train and return the seconds spent on training, checks and saving.

        ``record`` receives loss, gradient norm, speed and memory of every 10 steps. ``save`` receives a state every
        ``SAVE_EVERY`` steps, and ``resume`` continues from it with the same batches. The limit counts all the time,
        including the time before an interruption.
        """
        s, times = self.settings, {"training": 0.0, "checks": 0.0, "saving": 0.0}
        parameters = [p for p in self.module.parameters() if p.requires_grad]
        optimizer, choose = self.optimizer(), torch.Generator().manual_seed(s.seed)
        first = 0
        if resume:
            if resume["settings"] != asdict(s):
                raise ValueError("the saved state belongs to other settings")
            self.load(resume["module"])
            optimizer.load_state_dict(resume["optimizer"])
            choose.set_state(resume["batches"])
            first, times = resume["step"], dict(resume["seconds"])
        started = time.monotonic() - sum(times.values())
        clock, losses, norms = gradients.Clock(self.encoder.device), [], []
        for step in range(first, s.steps):
            losses.append(self.accumulate(choose))
            if not math.isfinite(losses[-1]):
                raise FloatingPointError(f"the loss is not finite in step {step}")
            norms.append(float(torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True)))
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            done = step + 1
            if done % 10 == 0 or done == s.steps:
                part = clock.read()
                times["training"] += part["seconds"]
                record({"step": done, "loss": sum(losses) / len(losses), "gradient_norm": sum(norms) / len(norms),
                        "gradient_norm_max": max(norms), "steps_per_second": len(losses) / part.pop("seconds"), **part})  # fmt: skip
                clock, recent, losses, norms = gradients.Clock(self.encoder.device), sum(losses) / len(losses), [], []
            if done % 50 == 0 or done == s.steps:
                spent = time.monotonic() - started
                log(f"step {done}/{s.steps}, loss {recent:.4f}, {spent / done * (s.steps - done):.0f} s left")
                if done >= 100 and spent / done * s.steps > 60 * limit_minutes:
                    raise TimeoutError(f"the run would take {spent / done * s.steps / 60:.0f} min, more than {limit_minutes:.0f}")
            if check and done % s.check_every == 0:
                begun = time.monotonic()
                check(done)
                times["checks"] += time.monotonic() - begun
                clock = gradients.Clock(self.encoder.device)
            if save and (done % SAVE_EVERY == 0 or done == s.steps):
                begun = time.monotonic()
                save({"settings": asdict(s), "step": done, "module": self.learned(), "optimizer": optimizer.state_dict(),
                      "batches": choose.get_state(), "seconds": dict(times)})  # fmt: skip
                times["saving"] += time.monotonic() - begun
                clock = gradients.Clock(self.encoder.device)
        return times

    def learned(self) -> dict[str, torch.Tensor]:
        """The module without the frozen encoder layers inside the adapters."""
        return {k: p.detach().cpu().clone() for k, p in self.module.state_dict().items() if ".base." not in k}

    def load(self, state: dict[str, torch.Tensor]) -> None:
        left = self.module.load_state_dict(state, strict=False)
        if left.unexpected_keys or any(".base." not in k for k in left.missing_keys):
            raise ValueError(f"the saved module does not match the arm: {left}")

    @contextmanager
    def without_adapter(self) -> Iterator[None]:
        """Leave only the learned input vectors and the frozen encoder."""
        kept = [a.up.detach().clone() for a in self.module.adapters]
        with torch.no_grad():
            for a in self.module.adapters:
                a.up.zero_()
        try:
            yield
        finally:
            with torch.no_grad():
                for a, up in zip(self.module.adapters, kept):
                    a.up.copy_(up)

    @torch.no_grad()
    def draw(self, category: str, seeds: int = 64) -> dict[int, torch.Tensor]:
        """Slot states of one category in its first wording. The token count follows the training names."""
        row = self.rows[category]
        wording, prompt = next(iter(row["prompts"].items()))
        return {
            count: self.slots(wording, prompt, semantic_seeds(first, n, self.settings.seed_dim), count).cpu()
            for count, first, n in shares(self.lengths, seeds, self.settings.slots)
        }


def name_lengths(rows: dict, categories: Sequence[str]) -> Counter:
    """How many names that training may see have each token count."""
    return Counter(len(next(iter(by.values()))) for c in categories for n, by in rows[c]["names"].items()
                   if n not in rows[c]["withheld"])  # fmt: skip


def shares(lengths: Counter, seeds: int, slots: int) -> list[tuple[int, int, int]]:
    """Divide the evaluation seeds over the token counts, by their share in training."""
    usable = {n: k for n, k in sorted(lengths.items()) if n <= slots}
    edges, total, passed = [0], sum(usable.values()), 0
    for k in usable.values():
        passed += k
        edges.append(round(seeds * passed / total))
    return [(n, FIRST_EVALUATION_SEED + a, b - a) for n, a, b in zip(usable, edges, edges[1:]) if b > a]


class Judge:
    """Read slot states with the states of all names, training names included."""

    def __init__(self, rows: dict, slots: int):
        self.rows, (self.mean, self.std) = rows, scale(rows)
        self.banks = {}
        for count in range(1, slots + 1):
            found = [(n, c, next(iter(by.values()))) for c, r in rows.items() for n, by in r["names"].items()]
            found = [(n, c, self.standard(s)) for n, c, s in found if len(s) == count]
            if len(found) >= 2:
                names, categories, states = zip(*found)
                self.banks[count] = ev.Bank(torch.stack(states), names, categories)
        self.limits = replace(ev.Limits(), margin=self._margin())

    def standard(self, state: torch.Tensor) -> torch.Tensor:
        return (state.float() - self.mean) / self.std

    def read(self, drawn: dict[int, torch.Tensor]) -> list[ev.Reading]:
        centre = torch.zeros(len(self.mean))
        return [r for count, states in drawn.items() if count in self.banks for r in ev.read(states, self.banks[count], centre)]

    def _margin(self) -> float:
        elsewhere = {n: self.standard(s) for r in self.rows.values() for n, s in r["elsewhere"].items()}
        names = [n for bank in self.banks.values() for n in bank.names]
        drawn = {count: torch.stack([elsewhere[n] for n in bank.names]) for count, bank in self.banks.items()}
        return ev.margin_limit(self.read(drawn), names)

    def table(self, draw: Callable[[str], dict[int, torch.Tensor]], categories: Sequence[str], shift: int = 0) -> dict:
        """``shift`` conditions on another category and still asks for the names of the first."""
        given = [categories[(i + shift) % len(categories)] for i in range(len(categories))]
        return {c: ev.summarize(self.read(draw(g)), c, self.limits) for c, g in zip(categories, given)}


    def reference(self, category: str) -> dict[int, torch.Tensor]:
        """The names of one category, read in another context. They show the values that a perfect module could reach."""
        found: dict[int, list[torch.Tensor]] = defaultdict(list)
        for state in self.rows[category]["elsewhere"].values():
            if len(state) in self.banks:
                found[len(state)].append(self.standard(state))
        return {n: torch.stack(x) for n, x in found.items()}

    def describe(self, draw: Callable[[str], dict[int, torch.Tensor]], categories: Sequence[str]) -> dict:
        """Mean over categories of the four properties in ``evaluate.describe``."""
        tables = {c: ev.describe(draw(c), self.banks, c) for c in categories}
        return {"mean": ev.averages(list(tables.values())), "categories": tables}


def baseline_draws(rows: dict, lengths: Counter, slots: int, judge: Judge, form: str) -> Callable[[str], dict[int, torch.Tensor]]:
    """States of a transition operator in the units of ``Judge``."""
    train = [r for r in rows.values() if r["split"] == "train"]

    def pooled(row: dict) -> torch.Tensor:
        return judge.standard(next(iter(row["prompts"].values()))).mean(0)

    fitted = {}
    for count, _, _ in shares(lengths, 64, slots):
        found = [(r, groups(r, next(iter(r["prompts"])), slots).get(count)) for r in train]
        found = [(pooled(r), judge.standard(torch.stack(list(g.values())))) for r, g in found if g]
        fitted[count] = Transition(torch.stack([p for p, _ in found]), [t for _, t in found])

    def draw(category: str) -> dict[int, torch.Tensor]:
        return {
            count: fitted[count].sample(form, pooled(rows[category]), n, torch.Generator().manual_seed(first))
            for count, first, n in shares(lengths, 64, slots)
        }

    return draw


def loss_references(rows: dict, judge: Judge, categories: Sequence[str]) -> dict:
    """Training loss of three simple answers, to tell an untrained module from an averaging one.

    ``average``: every seed gives the category average. ``other_name``: each name is answered by another real name.
    ``same_name``: each name is answered by itself after another wording, which is close to the lowest useful value.
    """
    found: dict[str, list[float]] = defaultdict(list)
    for c in categories:
        first, other = list(rows[c]["prompts"])[:2]
        for names in groups(rows[c], first, max(judge.banks)).values():
            x = judge.standard(torch.stack(list(names.values())))
            y = judge.standard(torch.stack([rows[c]["names"][n][other] for n in names]))
            cost = ev.cosine_cost(x, x)
            found["average"].append(float(ev.cosine_cost(x.mean(0, keepdim=True), x).mean()))
            found["other_name"].append(float(cost.sum() / (len(x) * (len(x) - 1))))
            found["same_name"].append(float(ev.cosine_cost(y, x).diagonal().mean()))
    return {k: sum(v) / len(v) for k, v in found.items()}


@torch.no_grad()
def tap_fit(trainer: Trainer, categories: Sequence[str], real: dict[str, torch.Tensor]) -> dict:
    """Compare the taps of the slot rows with the taps of real name tokens. The loss does not see these values."""
    rows = []
    for c in categories:
        prompt = trainer.module.prompt_cache(torch.tensor([trainer.encoder.ids(f"{c},")], device=trainer.encoder.device))
        for count, first, n in shares(trainer.lengths, 64, trainer.settings.slots):
            seeds = semantic_seeds(first, n, trainer.settings.seed_dim).to(trainer.encoder.device)
            rows.append(trainer.module(prompt, seeds, count).flatten(0, 1).float().cpu())
    taps = torch.cat(rows)
    lengths, usual = taps.norm(dim=-1), real["lengths"]
    outside = (lengths < usual.min(0).values) | (lengths > usual.max(0).values)
    deviation = ((taps - real["mean"]) / real["std"].clamp_min(1e-6)).square().mean((0, 2)).sqrt()
    return {str(t): {"length_ratio": float(lengths[:, i].mean() / usual[:, i].mean()), "length_outside_range": float(outside[:, i].float().mean()),
                     "deviation_in_real_units": float(deviation[i])} for i, t in enumerate(krea2.TAP_LAYERS)}  # fmt: skip


@torch.no_grad()
def input_geometry(trainer: Trainer, seeds: torch.Tensor) -> dict:
    """Length of the learned input vectors and of the real token vectors that names use."""
    encoder, slots = trainer.encoder, trainer.settings.slots
    tokens = {t for c in trainer.categories for n in trainer.rows[c]["names"] for t in encoder.ids(f"a, {n}")[len(encoder.ids("a,")) :]}
    real = encoder.model.embed_tokens(torch.tensor(sorted(tokens), device=encoder.device)).float()
    learned = trainer.module.inputs(seeds.to(encoder.device), slots).float()
    lengths = real.norm(dim=-1).cpu()
    return {
        "real_length_quantiles": lengths.quantile(torch.tensor([0.0, 0.05, 0.5, 0.95, 1.0])).tolist(),
        "slot_length_mean": learned.norm(dim=-1).mean(0).tolist(),
        "slot_distance_between_seeds": float(torch.pdist(learned[:, 0]).mean()),
        "real_distance_between_tokens": float(torch.pdist(real[:200]).mean()),
        "table_mean_length": float(encoder.model.embed_tokens.weight.float().mean(0).norm()),
        "table_deviation": float(trainer.module.scale),
    }


def update_effects(trainer: Trainer, factors: Sequence[float] = (1.0, 0.3, 0.1, 0.03, 0.01)) -> dict:
    """Loss of one real batch before and after a single update at the planned rates times a factor. The state is restored."""
    kept = {k: p.detach().clone() for k, p in trainer.module.named_parameters() if p.requires_grad}
    batch = lambda: torch.Generator().manual_seed(trainer.settings.seed + 1)  # noqa: E731
    out = {}
    for factor in factors:
        optimizer = trainer.optimizer()
        for group in optimizer.param_groups:
            group["lr"] *= factor
        before = trainer.accumulate(batch())
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        after = trainer.accumulate(batch())
        trainer.module.zero_grad(set_to_none=True)
        with torch.no_grad():
            for k, p in trainer.module.named_parameters():
                if k in kept:
                    p.copy_(kept[k])
        out[str(factor)] = {"before": before, "after": after}
    return out


def check_gradients(settings: Settings, encoder: Encoder, rows: dict, log: Callable[[str], None] = print) -> dict:
    """Run real batches and compare gradients. See ``gradients.failures`` for the rules."""
    frozen = lambda: gradients.digest(encoder.model) + gradients.digest(encoder.fusion)  # noqa: E731
    log("hashing the frozen weights")
    result: dict = {"frozen_before": frozen()}
    trainer, judge = Trainer(settings, encoder, rows), Judge(rows, settings.slots)

    log("sending real name vectors through the slots")
    module, learned = trainer.module, trainer.module.inputs
    found, total = 0, 0
    with torch.no_grad():
        for c in trainer.categories[:12]:
            wording = next(iter(rows[c]["prompts"]))
            head = len(encoder.ids(f"{wording},"))
            for name, by in rows[c]["names"].items():
                if len(by[wording]) > settings.slots:
                    continue
                ids = torch.tensor([encoder.ids(f"{wording}, {name}")[head:]], device=encoder.device)
                module.inputs = lambda seeds, count, ids=ids: encoder.model.embed_tokens(ids)
                state = trainer.slots(wording, rows[c]["prompts"][wording], torch.zeros(1, settings.seed_dim), ids.shape[1])
                reading = judge.read({ids.shape[1]: state.cpu()})[0]
                found, total = found + (reading.name == name and reading.margin <= judge.limits.margin), total + 1
    module.inputs = learned
    result["real_names_found"], result["real_names"] = found / total, total

    optimizer, choose = trainer.optimizer(), torch.Generator().manual_seed(settings.seed)
    result["loss_references"] = loss_references(rows, judge, trainer.categories)
    result["steps"] = []
    for step in range(3):
        log(f"real batch {step + 1} of 3")
        clock = gradients.Clock(encoder.device)
        loss = trainer.accumulate(choose)
        parts = {k: [p.grad for p in v] for k, v in gradients.groups(module).items()}
        finite = all(bool(g.isfinite().all()) for v in parts.values() for g in v if g is not None)
        lengths = {k: gradients.norm(v) for k, v in parts.items()}
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        result["steps"].append({"step": step + 1, "loss": loss, "finite": finite, "gradient": lengths, **clock.read()})
    frozen_parameters = [p for m in (encoder.model, encoder.fusion) for p in m.parameters() if not p.requires_grad]
    result["frozen_gradients"] = sum(p.grad is not None for p in frozen_parameters)

    log("comparing with float32 and finite differences")
    trainer.rows, trainer.caches = None, {}
    precise = copy.deepcopy(trainer)
    trainer.rows = precise.rows = rows
    precise.encoder.model.float()
    precise.encoder.fusion.float()
    category = trainer.categories[0]
    wording = next(iter(rows[category]["prompts"]))
    count, names = max(groups(rows[category], wording, settings.slots).items(), key=lambda item: len(item[1]))
    targets = (torch.stack(list(names.values())).to(trainer.mean) - trainer.mean) / trainer.std
    seeds = semantic_seeds(0, len(targets), settings.seed_dim)
    result["geometry"] = input_geometry(trainer, seeds)
    result["updates"] = update_effects(trainer)
    result["precision"] = gradients.compare_precisions(trainer, precise, wording, rows[category]["prompts"][wording], targets, seeds)
    result["frozen_after"] = frozen()
    result["failures"] = gradients.failures(result)
    return result


def withheld_hits(rows: dict, trainer: Trainer, judge: Judge) -> dict:
    """Hits on names that training never saw, in categories that it did see."""
    hits, withheld, names = 0, 0, set()
    for c in trainer.categories:
        for r in judge.read(trainer.draw(c)):
            if r.category == c and r.margin <= judge.limits.margin:
                hits += 1
                if r.name in rows[c]["withheld"]:
                    withheld += 1
                    names.add(r.name)
    total = sum(len(rows[c]["names"]) for c in trainer.categories)
    return {"hits": hits, "withheld_hits": withheld, "names": sorted(names),
            "share_of_names": sum(len(rows[c]["withheld"]) for c in trainer.categories) / total}  # fmt: skip


def baseline_verdicts(rows: dict, lengths: Counter, slots: int, judge: Judge, unseen: Sequence[str], usual: dict) -> dict:
    out = {}
    for form in ("moved", "dictionary"):
        draw = baseline_draws(rows, lengths, slots, judge, form)
        out[form] = ev.verdict(judge.table(draw, unseen), judge.table(draw, unseen, shift=1), usual, judge.limits)
    return out


def untrained_baselines(rows: dict, judge: Judge, slots: int) -> dict:
    """The transition operators on the development categories. They need encoder states only."""
    lengths = name_lengths(rows, [c for c, r in rows.items() if r["split"] == "train"])
    unseen = [c for c, r in rows.items() if r["split"] == "dev"]
    draw = baseline_draws(rows, lengths, slots, judge, "gaussian")
    usual = judge.table(draw, unseen)
    return {
        "gaussian": ev.verdict(usual, judge.table(draw, unseen, shift=1), usual, judge.limits),
        **baseline_verdicts(rows, lengths, slots, judge, unseen, usual),
    }


def explain_baselines(rows: dict, judge: Judge, slots: int, seeds: int = 64) -> dict:
    """Separate the two parts of a transition operator on the development categories: the centre and the deviation.

    The centre is predicted from the prompt with several ridge strengths, or taken from the names of the category itself
    (``true_centre``). The second form uses the answer. It is a diagnostic and never a method.
    """
    train_rows = [r for r in rows.values() if r["split"] == "train"]
    unseen = [c for c, r in rows.items() if r["split"] == "dev"]
    lengths = name_lengths(rows, [c for c, r in rows.items() if r["split"] == "train"])
    pooled = lambda r: judge.standard(next(iter(r["prompts"].values()))).mean(0)  # noqa: E731
    out: dict = {"real_names_elsewhere": judge.table(judge.reference, unseen)}
    out["properties"] = {"real_names_elsewhere": judge.describe(judge.reference, unseen)["mean"]}
    for ridge in (1.0, 0.1, 0.01, 0.001, None):
        fitted, agreement = {}, []
        for count, _, _ in shares(lengths, seeds, slots):
            found = [(r, groups(r, next(iter(r["prompts"])), slots).get(count)) for r in train_rows]
            found = [(pooled(r), judge.standard(torch.stack(list(g.values())))) for r, g in found if g]
            fitted[count] = Transition(torch.stack([p for p, _ in found]), [t for _, t in found], ridge or 1.0)

        def names_of(category: str, count: int) -> torch.Tensor | None:
            group = groups(rows[category], next(iter(rows[category]["prompts"])), slots, least=1, training=False).get(count)
            return judge.standard(torch.stack(list(group.values()))) if group else None

        def draw(category: str, form: str) -> dict[int, torch.Tensor]:
            result = {}
            for count, first, n in shares(lengths, seeds, slots):
                states = fitted[count].sample(form, pooled(rows[category]), n, torch.Generator().manual_seed(first))
                if ridge is None:
                    own = names_of(category, count)
                    if own is None:
                        continue
                    states = states - fitted[count].sample("mean", pooled(rows[category]), 1, torch.Generator()) + own.mean(0)
                result[count] = states
            return result

        key = "true_centre" if ridge is None else f"ridge_{ridge}"
        for category in unseen if ridge else ():
            for count, _, _ in shares(lengths, seeds, slots):
                if (own := names_of(category, count)) is not None and len(own) >= 3:
                    centre = fitted[count].sample("mean", pooled(rows[category]), 1, torch.Generator())
                    agreement.append(1 - float(ev.cosine_cost(centre, own.mean(0, keepdim=True))))
        out[key] = {"cosine_of_centres": sum(agreement) / len(agreement) if agreement else None}
        for form in ("moved", "gaussian", "mean"):
            table = judge.table(lambda c, form=form: draw(c, form), unseen)
            out[key][form] = {k: sum(t[k] for t in table.values()) / len(table) for k in ("hit_rate", "names", "unlisted_rate", "on_category")}
            out["properties"][f"{key}.{form}"] = judge.describe(lambda c, form=form: draw(c, form), unseen)["mean"]
    return out


def report(rows: dict, trainer: Trainer, judge: Judge, splits: Sequence[str]) -> dict:
    """Apply the stop rule to whole categories that training never saw."""
    slots, out = trainer.settings.slots, {"settings": asdict(trainer.settings), "limits": asdict(judge.limits)}
    seen = trainer.categories[:12]
    out["loss_references"] = loss_references(rows, judge, trainer.categories)
    out["properties"] = {"seen": judge.describe(trainer.draw, seen)}
    out["seen"] = judge.table(trainer.draw, seen)
    # A module that fails on its own training names says nothing about transfer.
    out["seen_hit_rate"] = sum(s["hit_rate"] for s in out["seen"].values()) / len(seen)
    out["trained"] = out["seen_hit_rate"] >= judge.limits.hit_rate
    out["withheld_names"] = withheld_hits(rows, trainer, judge)
    for split in splits:
        unseen = [c for c, r in rows.items() if r["split"] == split]
        usual = judge.table(baseline_draws(rows, trainer.lengths, slots, judge, "gaussian"), unseen)
        own, control = judge.table(trainer.draw, unseen), judge.table(trainer.draw, unseen, shift=1)
        out[split] = {"verdict": ev.verdict(own, control, usual, judge.limits), "slots": own, "wrong_category": control}
        forms = {f: baseline_draws(rows, trainer.lengths, slots, judge, f) for f in ("moved", "gaussian")}
        for name, draw in {"slots": trainer.draw, "real_names": judge.reference, **forms}.items():
            out["properties"][f"{split}.{name}"] = judge.describe(draw, unseen)
        out[split] |= baseline_verdicts(rows, trainer.lengths, slots, judge, unseen, usual)
    return out


def parts(rows: dict, trainer: Trainer, judge: Judge, splits: Sequence[str]) -> dict:
    """What each part of the module adds. A description only; it never changes the verdict.

    ``without_adapter`` keeps the trained input vectors. They were trained together with the adapter, so this shows what
    the trained module loses, and not what input vectors that are trained alone could reach. ``start`` is the module
    before training: the frozen encoder with almost constant input vectors.
    """
    groups_ = {"seen": trainer.categories[:12], **{s: [c for c, r in rows.items() if r["split"] == s] for s in splits}}

    def measure(t: Trainer) -> dict:
        found = {}
        for name, categories in groups_.items():
            table = judge.table(t.draw, categories)
            means = {k: sum(v[k] for v in table.values()) / len(table) for k in ("hit_rate", "names", "unlisted_rate", "on_category")}
            found[name] = {**means, **judge.describe(t.draw, categories)["mean"]}
        return found

    out = {"trained": measure(trainer)}
    with trainer.without_adapter():
        out["without_adapter"] = measure(trainer)
    learned = trainer.learned()
    trainer.load(trainer.initial)
    try:
        out["start"] = measure(trainer)
    finally:
        trainer.load(learned)
    return out


class OrderError(RuntimeError):
    """A command would break the order that the protocol fixes."""


def check_order(command: str, arm: str, final: bool, arms: dict, out: Path) -> None:
    """Refuse a run that the protocol does not allow yet, or not any more.

    The unseen categories are read once for each arm, after all settings are fixed, and only for an arm that learned its
    training categories. An untrained arm says nothing about transfer, so its later correction still needs them unread.
    """
    first, frozen = next(iter(arms)), out / "final-settings.json"
    if frozen.exists() and json.loads(frozen.read_text()) != arms:
        raise OrderError("the settings changed after the unseen categories were read; new test categories are needed")
    if (out / f"{arm}.final.json").exists() and (final or command == "train"):
        raise OrderError(f"the unseen categories were already read for {arm}")

    def trained(name: str) -> bool:
        file = out / f"{name}.dev.json"
        found = json.loads(file.read_text()) if file.exists() else {}
        # An evaluation of earlier settings does not count.
        return found.get("trained", False) and found["settings"] == asdict(Settings(**arms[name]))

    if command == "train":
        checked, simple = out / "gradients.json", out / "baselines.dev.json"
        if not checked.exists() or json.loads(checked.read_text())["failures"]:
            raise OrderError("the gradient check has not passed")
        if not simple.exists() or json.loads(simple.read_text())["moved"]["verdict"] == "pass":
            raise OrderError("the baseline `moved` passes or was not read; it comes before any training")
    if arm != first and not trained(first):
        raise OrderError(f"{first} has not learned its training categories, so {arm} would explain nothing")
    if final and not trained(arm):
        raise OrderError(f"{arm} has not learned its training categories in the evaluation without --final")


def note_time(out: Path, arm: str, command: str, **seconds: float) -> None:
    """Add the duration of one command, in seconds, to ``<arm>.times.json``."""
    file = out / f"{arm}.times.json"
    entries = json.loads(file.read_text()) if file.exists() else []
    file.write_text(json.dumps([*entries, {"command": command, **seconds}], indent=1))


def describe_run(args: argparse.Namespace) -> dict:
    """Identify code, environment and files. A record holds no local path."""
    commit, changed = generate.code_state(contract.ROOT)
    return {
        "code": {"commit": commit, "uncommitted_changes": changed},
        "environment": {**generate.environment(), "torch": torch.__version__},
        "words": hashlib.sha256(inventory.SOURCE.read_bytes()).hexdigest(),
        "transformer": krea2.component_record(
            "krea-2-turbo", str(args.weights), krea2.resolve_weight_files(args.weights), torch.bfloat16
        ),
        "text_encoder": krea2.component_record(
            "Qwen3-VL-4B-Instruct", str(args.text_encoder), krea2.resolve_weight_files(args.text_encoder), torch.bfloat16,
            allow_scaled_fp8=True,
        ),
    }  # fmt: skip


def hash_files(args: argparse.Namespace) -> None:
    """Append fresh hashes of the model files, without the cache. Equal entries show that a run left them unchanged."""
    file = args.out / "file-hashes.json"
    entries = json.loads(file.read_text()) if file.exists() else []
    sources = {"transformer": args.weights, "text_encoder": args.text_encoder}
    found = {k: [krea2.sha256_file(f, use_cache=False) for f in krea2.resolve_weight_files(p)] for k, p in sources.items()}
    entries.append({"time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), **found})
    file.write_text(json.dumps(entries, indent=1))


def save_statistics(moments: dict[str, Moments], out: Path) -> None:
    results = {role: m.result() for role, m in moments.items() if m.rows}
    torch.save(results, out / "tap-statistics.pt")
    table = {role: dict(zip(map(str, krea2.TAP_LAYERS), summary(r))) for role, r in results.items()}
    (out / "tap-statistics.json").write_text(json.dumps(table, indent=1))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("files", "encode", "explain", "check", "train", "evaluate"))
    parser.add_argument("--plan", type=Path, default=Path("experiments/semantic-slots.json"))
    parser.add_argument("--arm", help="an arm of the plan, for train and evaluate")
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--text-encoder", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("runs/krea2-semantic-slots"))
    parser.add_argument("--final", action="store_true", help="read the unseen test categories, once per finished arm")
    parser.add_argument("--limit-minutes", type=float, default=60, help="stop training after 100 steps if it would take longer")
    parser.add_argument("--resume", action="store_true", help="continue an interrupted training from its saved state")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text("utf-8"))
    arms, splits = plan["arms"], inventory.load()[0]
    if args.command == "check":
        args.arm = args.arm or next(iter(arms))
    if args.command in ("check", "train", "evaluate") and args.arm not in arms:
        parser.error(f"--arm must be one of {', '.join(arms)}")
    contract.check_files()
    fit_names = [n for c in splits["train"] for n in c.names]
    contract.check_plan({**plan["evaluation"], "fit_names": fit_names})
    args.out.mkdir(parents=True, exist_ok=True)
    states = args.out / "states.pt"

    def log(text: str) -> None:
        print(text, flush=True)
        (args.out / "progress.txt").write_text(f"{args.command} {args.arm or ''}: {text}\n")

    if args.command == "files":
        hash_files(args)
        log("done")
        return 0
    if args.command == "explain":
        rows = torch.load(states, weights_only=True)
        judge = Judge(rows, Settings.slots)
        result = {**explain_baselines(rows, judge, Settings.slots), "loss_references": loss_references(rows, judge, [c for c, r in rows.items() if r["split"] == "train"])}
        (args.out / "baselines.explained.json").write_text(json.dumps(result, indent=1))
        log("done")
        return 0
    if args.command == "encode":
        if states.exists():
            raise FileExistsError(f"{states} exists; training runs depend on it")
        (args.out / "run.json").write_text(json.dumps(describe_run(args), indent=1))
    elif args.command != "check":
        try:
            check_order(args.command, args.arm, args.final, arms, args.out)
        except OrderError as error:
            log(f"refused: {error}")
            return 1
    begun = time.monotonic()
    text = krea2.TextEncoder.load(args.text_encoder, args.tokenizer, args.device)
    encoder = Encoder(text, load_fusion(args.weights, args.device))
    if args.command == "encode":
        moments: dict[str, Moments] = defaultdict(Moments)
        rows = encode(encoder, splits, log, moments)
        torch.save(rows, states)
        save_statistics(moments, args.out)
        try:
            judge = Judge(rows, Settings.slots)
        except ValueError as error:
            log(f"stop: {error}")
            return 1
        (args.out / "gate.json").write_text(json.dumps({"margin": judge.limits.margin}))
        baselines = untrained_baselines(rows, judge, Settings.slots)
        (args.out / "baselines.dev.json").write_text(json.dumps(baselines, indent=1))
        verdicts = ", ".join(f"{form} {v['verdict']} ({v['hit_rate']:.0%})" for form, v in baselines.items())
        log(f"done, real names are separable, margin limit {judge.limits.margin:.2f}; baselines: {verdicts}")
        return 0
    rows = torch.load(states, weights_only=True)
    if args.command == "check":
        result = check_gradients(Settings(**arms[args.arm]), encoder, rows, log)
        (args.out / "gradients.json").write_text(json.dumps(result, indent=1))
        log(f"stop: {'; '.join(result['failures'])}" if result["failures"] else "done, gradients are correct")
        return 1 if result["failures"] else 0
    trainer = Trainer(Settings(**arms[args.arm]), encoder, rows)
    loaded = time.monotonic() - begun
    file = args.out / f"{args.arm}.pt"
    judge = Judge(rows, trainer.settings.slots)
    if args.command == "train":
        saved = file.with_suffix(".resume.pt")
        if saved.exists() and not args.resume:
            raise FileExistsError(f"{saved.name} exists; continue with --resume, or move the earlier run to another folder")
        resume = torch.load(saved, map_location="cpu", weights_only=True) if args.resume else None

        def earlier(kind: str) -> list[dict]:
            found = args.out / f"{args.arm}.{kind}.json"
            return [r for r in json.loads(found.read_text()) if r["step"] <= resume["step"]] if resume and found.exists() else []

        history = earlier("history")

        def check(step: int) -> None:
            result = report(rows, trainer, judge, ["dev"])
            history.append({"step": step, "seen_hit_rate": result["seen_hit_rate"], **result["dev"]["verdict"]})
            torch.save(trainer.learned(), file.with_suffix(f".{step}.pt"))
            (args.out / f"{args.arm}.history.json").write_text(json.dumps(history, indent=1))

        curve = earlier("curve")

        def record(row: dict) -> None:
            curve.append(row)
            (args.out / f"{args.arm}.curve.json").write_text(json.dumps(curve))

        def save(state: dict) -> None:
            # A stop during the write leaves the earlier state complete.
            part = saved.with_suffix(".part")
            torch.save(state, part)
            part.replace(saved)

        note_time(args.out, args.arm, "train", load=loaded, **trainer.fit(log, check, record, args.limit_minutes, save, resume))
        best = max(history, key=lambda h: (h["hit_rate"], h["median_names"], h["seen_hit_rate"], -h["step"]))
        file.with_suffix(".json").write_text(json.dumps({"best_step": best["step"]}))
        return 0
    step = json.loads(file.with_suffix(".json").read_text())["best_step"]
    trainer.load(torch.load(file.with_suffix(f".{step}.pt"), weights_only=True))
    clock = gradients.Clock(encoder.device)
    if args.final:
        (args.out / "final-settings.json").write_text(json.dumps(arms, indent=1))
    result = {"commit": generate.code_state(contract.ROOT)[0], **report(rows, trainer, judge, ["near", "far"] if args.final else ["dev"])}
    if args.final:
        kept = [c for c, row in rows.items() if row["split"] in ("near", "far")] + trainer.categories[:12]
        torch.save({c: trainer.draw(c) for c in kept}, args.out / f"{args.arm}.final-states.pt")
    if trainer.settings.form == "encoder":
        names = torch.load(args.out / "tap-statistics.pt", weights_only=True)["name"]
        result["parts"] = parts(rows, trainer, judge, ["near", "far"] if args.final else ["dev"])
        result["taps"] = tap_fit(trainer, [c for c, row in rows.items() if row["split"] == "dev"], names)
    (args.out / f"{args.arm}.{'final' if args.final else 'dev'}.json").write_text(json.dumps({"step": step, **result}, indent=1))
    note_time(args.out, args.arm, "evaluate --final" if args.final else "evaluate", load=loaded, **clock.read())
    log(f"done, hit rate on seen categories {result['seen_hit_rate']:.0%}, trained: {result['trained']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
