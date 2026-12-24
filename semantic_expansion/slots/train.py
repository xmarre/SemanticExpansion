"""Encode the word lists, train slot modules on encoder states and apply the stop rule. No image is generated.

Order: ``encode``, ``train``, ``evaluate``. ``evaluate`` reads the development categories unless ``--final`` is given.
All model files must be local. Protocol: ``docs/experiments/krea2-semantic-slots.md``.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from collections import Counter, defaultdict
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import torch

from semantic_expansion.backends import krea2
from semantic_expansion.slots import evaluate as ev
from semantic_expansion.slots import inventory
from semantic_expansion.slots.baselines import Transition
from semantic_expansion.slots.modules import DirectSlots, EncoderSlots, fused, fused_slots
from semantic_expansion.slots.objective import assignment_loss, random_pair_loss

OTHER_CONTEXT = "a quiet library"
# Semantic seeds are not image seeds. Training draws below this value and evaluation from it upwards.
FIRST_EVALUATION_SEED = 1_000_000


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
        self.prefix = text.PREFIX

    @property
    def device(self) -> torch.device:
        return self.model.embed_tokens.weight.device

    def ids(self, text: str) -> list[int]:
        return list(self.tokenizer(self.prefix + text).input_ids)

    @torch.no_grad()
    def states(self, text: str) -> torch.Tensor:
        """Fused state of every prompt token, ``(tokens, dim)``."""
        out = self.model(input_ids=torch.tensor([self.ids(text)], device=self.device), output_hidden_states=True)
        taps = torch.stack([out.hidden_states[i] for i in krea2.TAP_LAYERS], dim=2)
        return fused(self.fusion, taps[:, self.template :])[0].float().cpu()

    def name(self, prompt: str, name: str) -> torch.Tensor:
        """Fused states of the name in ``<prompt>, <name>``, without the comma."""
        head, full = self.ids(f"{prompt},"), self.ids(f"{prompt}, {name}")
        if full[: len(head)] != head:
            raise ValueError(f"{name!r} changes the tokens before it")
        return self.states(f"{prompt}, {name}")[len(head) - self.template :]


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


def encode(encoder: Encoder, splits: dict[str, list[inventory.Category]], log: Callable[[str], None] = print) -> dict:
    """Read every name after every wording of its category, and once after an unrelated context."""
    rows, started = {}, time.monotonic()
    todo = [(split, c) for split, categories in splits.items() for c in categories]
    for i, (split, c) in enumerate(todo):
        wordings = inventory.wordings(c)
        rows[c.prompt] = {
            "split": split,
            "withheld": inventory.withheld_names(c) if split == "train" else (),
            "prompts": {w: encoder.states(w) for w in wordings},
            "names": {n: {w: encoder.name(w, n) for w in wordings} for n in c.names},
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
        self.lengths = Counter(len(next(iter(by.values()))) for c in self.categories for n, by in rows[c]["names"].items()
                               if n not in rows[c]["withheld"])  # fmt: skip

    def slots(self, wording: str, prompt: torch.Tensor, seeds: torch.Tensor, count: int) -> torch.Tensor:
        """Standardized slot states, ``(seeds, count, dim)``."""
        seeds = seeds.to(self.encoder.device)
        if self.settings.form == "direct":
            return self.module((prompt.to(self.mean) - self.mean)[None] / self.std, seeds, count)
        ids = torch.tensor([self.encoder.ids(f"{wording},")], device=self.encoder.device)
        state = fused_slots(self.module, self.encoder.fusion, self.module.prompt_cache(ids), seeds, count)
        return (state.float() - self.mean) / self.std

    def fit(self, log: Callable[[str], None] = print, check: Callable[[int], None] | None = None) -> None:
        s, started = self.settings, time.monotonic()
        parameters = [p for p in self.module.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(parameters, lr=s.rate, weight_decay=0.01)
        choose = torch.Generator().manual_seed(s.seed)
        for step in range(s.steps):
            total = 0.0
            for i in range(s.categories):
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
            if not math.isfinite(total):
                raise FloatingPointError(f"the loss is not finite in step {step}")
            torch.nn.utils.clip_grad_norm_(parameters, 1.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            if (step + 1) % 50 == 0 or step + 1 == s.steps:
                left = (time.monotonic() - started) / (step + 1) * (s.steps - step - 1)
                log(f"step {step + 1}/{s.steps}, loss {total:.4f}, {left:.0f} s left")
            if check and (step + 1) % s.check_every == 0:
                check(step + 1)

    @torch.no_grad()
    def draw(self, category: str, seeds: int = 64) -> dict[int, torch.Tensor]:
        """Slot states of one category in its first wording. The token count follows the training names."""
        row = self.rows[category]
        wording, prompt = next(iter(row["prompts"].items()))
        return {
            count: self.slots(wording, prompt, semantic_seeds(first, n, self.settings.seed_dim), count).cpu()
            for count, first, n in shares(self.lengths, seeds, self.settings.slots)
        }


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


def report(rows: dict, trainer: Trainer, judge: Judge, splits: Sequence[str]) -> dict:
    """Apply the stop rule to whole categories that training never saw."""
    slots, out = trainer.settings.slots, {"settings": asdict(trainer.settings), "limits": asdict(judge.limits)}
    seen = trainer.categories[:12]
    out["seen"] = judge.table(trainer.draw, seen)
    # A module that fails on its own training names says nothing about transfer.
    out["trained"] = sum(s["hit_rate"] for s in out["seen"].values()) / len(seen) >= judge.limits.hit_rate
    out["withheld_names"] = withheld_hits(rows, trainer, judge)
    for split in splits:
        unseen = [c for c, r in rows.items() if r["split"] == split]
        usual = judge.table(baseline_draws(rows, trainer.lengths, slots, judge, "gaussian"), unseen)
        own, control = judge.table(trainer.draw, unseen), judge.table(trainer.draw, unseen, shift=1)
        out[split] = {"verdict": ev.verdict(own, control, usual, judge.limits), "slots": own, "wrong_category": control}
        for form in ("moved", "dictionary"):
            draw = baseline_draws(rows, trainer.lengths, slots, judge, form)
            table = judge.table(draw, unseen)
            out[split][form] = ev.verdict(table, judge.table(draw, unseen, shift=1), usual, judge.limits)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("encode", "train", "evaluate"))
    parser.add_argument("--plan", type=Path, default=Path("experiments/semantic-slots.json"))
    parser.add_argument("--arm", help="an arm of the plan, for train and evaluate")
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--text-encoder", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("runs/krea2-semantic-slots"))
    parser.add_argument("--final", action="store_true", help="read the unseen test categories, once per finished arm")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    def log(text: str) -> None:
        print(text, flush=True)
        (args.out / "progress.txt").write_text(f"{args.command} {args.arm or ''}: {text}\n")

    text = krea2.TextEncoder.load(args.text_encoder, args.tokenizer, args.device)
    encoder = Encoder(text, load_fusion(args.weights, args.device))
    states = args.out / "states.pt"
    if args.command == "encode":
        torch.save(encode(encoder, inventory.load()[0], log), states)
        return
    rows = torch.load(states, weights_only=True)
    arms = json.loads(args.plan.read_text("utf-8"))["arms"]
    trainer = Trainer(Settings(**arms[args.arm]), encoder, rows)
    file = args.out / f"{args.arm}.pt"
    judge = Judge(rows, trainer.settings.slots)
    if args.command == "train":
        history = []

        def check(step: int) -> None:
            verdict = report(rows, trainer, judge, ["dev"])["dev"]["verdict"]
            history.append({"step": step, **verdict})
            torch.save({k: p.detach().cpu() for k, p in trainer.module.state_dict().items() if ".base." not in k}, file.with_suffix(f".{step}.pt"))
            (args.out / f"{args.arm}.history.json").write_text(json.dumps(history, indent=1))

        trainer.fit(log, check)
        best = max(history, key=lambda h: (h["hit_rate"], h["median_names"], -h["step"]))
        file.with_suffix(".json").write_text(json.dumps({"best_step": best["step"]}))
        return
    step = json.loads(file.with_suffix(".json").read_text())["best_step"]
    # Only the frozen encoder layers inside the adapters may be missing from the file.
    left = trainer.module.load_state_dict(torch.load(file.with_suffix(f".{step}.pt"), weights_only=True), strict=False)
    if left.unexpected_keys or any(".base." not in k for k in left.missing_keys):
        raise ValueError(f"{file.stem} does not match the arm: {left}")
    result = report(rows, trainer, judge, ["near", "far"] if args.final else ["dev"])
    (args.out / f"{args.arm}.{'final' if args.final else 'dev'}.json").write_text(json.dumps({"step": step, **result}, indent=1))
    log("done")


if __name__ == "__main__":
    main()
