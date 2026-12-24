"""Make the teacher data, train the two parts of learned feedback apart, and judge them apart. No image is generated.

Order: ``lists`` (GPU), ``audit`` (CPU, then read ``audit.json`` and ``sample.txt``), ``run`` (GPU: teacher states,
construction, selection, evaluation), ``judge`` (CPU). ``plan`` prints counts, exposures and estimates without a model.
``run`` continues from its last saved state. All model files must be local.
Protocol: ``docs/experiments/krea2-learned-feedback.md``. Design: ``docs/architecture/learned-feedback.md``.
"""

from __future__ import annotations

import time

STARTED = time.monotonic()

import argparse  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import sys  # noqa: E402
from collections import Counter, defaultdict  # noqa: E402
from collections.abc import Callable, Mapping, Sequence  # noqa: E402
from dataclasses import asdict, dataclass, fields  # noqa: E402
from pathlib import Path  # noqa: E402

import torch  # noqa: E402

from semantic_expansion import contract, generate  # noqa: E402
from semantic_expansion.backends import krea2  # noqa: E402
from semantic_expansion.slots import alignment, controls, feedback, inventory, loop, selection, teacher, train, transfer  # noqa: E402

PLAN = contract.ROOT / "experiments" / "learned-feedback.json"
YES, NO = ("Yes", "yes"), ("No", "no")
CHECK_HEAD = teacher.USER + "Does a name stand for one specific kind of thing that belongs to a category? Answer with yes or no.\nCategory:"
QUESTIONS = {
    "member": feedback.QUESTIONS["member"],
    "ends": 'Category: {p}. The text above ends with the name of one member of this category. Write this name again. If it ends without a name, answer "none".',
}
# The run does not start with data below these values.
NEEDED = {"train": 1000, "test": 48, "right": 0.8, "wrong": 0.2}
CHECK_EVERY = 20
ARMS = ("trained", "other prompt", "one seed", "untrained")


@dataclass(frozen=True)
class Settings:
    # construction
    form: str = "joint"
    rows: int = loop.ROWS
    steps: int = 2000
    categories: int = 8  # in one batch
    names: int = 8  # of each category in one batch
    rate: float = 3e-4
    noise: float = 0.15  # added to codes, because selected codes are never exact
    # selection
    requests: int = 6  # narrower requests for each category
    answers: int = 12  # drawn answers for each request
    levels: int = 6
    entries: int = 64
    sizes: tuple[int, ...] = (512,)  # smaller numbers of training categories, beside all of them
    select_steps: int = 4000
    select_batch: int = 128
    targets: int = 8  # kinds for each context of a batch
    select_rate: float = 1e-3
    dropout: float = 0.3
    width: int = 1024
    # evaluation
    temperatures: tuple[float, ...] = (1.0, 0.7, 0.5)  # the dev categories choose one
    seeds: int = 32
    judged: int = 48  # categories of each split
    share: float = 0.5  # a category passes with this share of valid answers ...
    kinds: int = 4  # ... and this number of different valid kinds
    seed: int = 0


def load_plan(path: Path = PLAN) -> tuple[Settings, dict]:
    plan = json.loads(path.read_text("utf-8"))
    contract.check_plan(plan["evaluation"])
    known = {f.name for f in fields(Settings)}
    if unknown := set(plan["settings"]) - known:
        raise ValueError(f"unknown settings: {sorted(unknown)}")
    return Settings(**{k: tuple(v) if isinstance(v, list) else v for k, v in plan["settings"].items()}), plan


# Text of the frozen encoder, used offline


class Writer:
    """Continue many texts at once. A row can also hold input vectors, so a question can stand after generated rows."""

    def __init__(self, encoder: train.Encoder):
        self.encoder, self.model, self.table = encoder, encoder.model, encoder.model.embed_tokens.weight.detach()

    def embed(self, text: str) -> torch.Tensor:
        return self.table[list(self.encoder.tokenizer(text).input_ids)]

    @torch.no_grad()
    def __call__(self, rows: Sequence[torch.Tensor], steps: int, end: str = "<|im_end|>", heat: float = 0.0, seed: int = 0, batch: int = 256, copies: int = 1) -> list[str]:
        """``copies`` answers stand together for each row. The row itself is read once."""
        from transformers import DynamicCache

        out, order = [""] * (len(rows) * copies), sorted(range(len(rows)), key=lambda i: len(rows[i]))
        stop, g = set(self.encoder.tokenizer(end).input_ids[:1]), torch.Generator(self.table.device).manual_seed(seed)
        words = self.table.float().T
        for first in range(0, len(order), batch):
            part = order[first : first + batch]
            longest = max(len(rows[i]) for i in part)
            x = torch.stack([torch.cat([self.table[:1].expand(longest - len(rows[i]), -1), rows[i].to(self.table)]) for i in part])
            mask = torch.tensor([[0] * (longest - len(rows[i])) + [1] * len(rows[i]) for i in part], device=x.device)
            cache, feed, chosen, open_ = DynamicCache(), {"inputs_embeds": x}, [], torch.ones(len(part) * copies, dtype=torch.bool, device=x.device)
            for step in range(steps):
                places = (mask.cumsum(1) - 1).clamp_min(0)[:, -(longest if not step else 1) :]
                state = self.model(**feed, attention_mask=mask, position_ids=places, past_key_values=cache, use_cache=True).last_hidden_state[:, -1]
                if not step and copies > 1:
                    state, mask = state.repeat_interleave(copies, 0), mask.repeat_interleave(copies, 0)
                    cache.batch_repeat_interleave(copies)
                logits = state.float() @ words
                token = torch.multinomial((logits / heat).softmax(-1), 1, generator=g) if heat else logits.argmax(-1, keepdim=True)
                chosen.append(token)
                open_ &= ~torch.isin(token[:, 0], torch.tensor(sorted(stop), device=x.device))
                if step % 8 == 7 and not open_.any():
                    break
                feed, mask = {"input_ids": token}, torch.cat([mask, mask.new_ones(len(mask), 1)], 1)
            for n, ids in enumerate(torch.cat(chosen, 1).tolist()):
                cut = next((k + 1 for k, t in enumerate(ids) if t in stop), len(ids))
                out[part[n // copies] * copies + n % copies] = self.encoder.tokenizer.decode(ids[:cut])
        return out


class Member:
    """Yes-minus-no score of the encoder for (category, name). The question stands first, so only the name is read anew."""

    def __init__(self, encoder: train.Encoder, batch: int = 384):
        self.encoder, self.batch = encoder, batch
        self.second = loop.SecondPass(encoder, prefix=CHECK_HEAD, whole=True)
        first = lambda words: [list(encoder.tokenizer(w).input_ids)[0] for w in words]  # noqa: E731
        self.yes, self.no = first(YES), first(NO)

    @torch.no_grad()
    def __call__(self, pairs: Sequence[tuple[str, str]]) -> dict[tuple[str, str], float]:
        s, out, rows = self.second, {}, sorted(set(pairs))
        for k in range(0, len(rows), self.batch):
            part = rows[k : k + self.batch]
            different = list(dict.fromkeys(p for p, _ in part))
            ids = [s.own_ids(f" {p}\nName: {n}{teacher.TURN}")[len(s.own_ids(f" {p}\nName:")) :] for p, n in part]
            x = torch.zeros(len(part), max(map(len, ids)), s.table.shape[1], device=s.device, dtype=s.dtype)
            for i, row in enumerate(ids):
                x[i, : len(row)] = s.table[row]
            read = s.read([f" {p}\nName:" for p in different])[torch.tensor([different.index(p) for p, _ in part])]
            last = s.taps(read, x)[torch.arange(len(part)), torch.tensor([len(r) - 1 for r in ids]), -1]
            logits = (s.model.norm(last).float() @ s.table.float().T).log_softmax(-1)
            score = logits[:, self.yes].logsumexp(-1) - logits[:, self.no].logsumexp(-1)
            out.update(zip(part, score.tolist()))
        return out


def lists(args, encoder: train.Encoder, settings: Settings, log: Callable[[str], None]) -> None:
    """Categories for each domain, then members for each category, then the encoder's own check of every member."""
    write, where = Writer(encoder), teacher.domains()
    if (args.out / "raw.json").exists():
        raw = json.loads((args.out / "raw.json").read_text())
    else:
        raw = categories_and_members(args, write, where, log)
        (args.out / "raw.json").write_text(json.dumps(raw, indent=1))
    where_from = {p: names for by in raw.values() for p, names in by.items()}
    if (args.out / "choices.json").exists():
        choices = json.loads((args.out / "choices.json").read_text())
    else:
        choices = requests_and_choices(write, where_from, settings, log)
        (args.out / "choices.json").write_text(json.dumps(choices, indent=1))
    check_members(args, encoder, where_from, choices)
    log("members checked")


def categories_and_members(args, write: Writer, where: Mapping[str, str], log: Callable[[str], None]) -> dict:
    texts = write([write.embed(teacher.CATEGORIES.format(d=d)) for d in where], 400)
    found = {d: [p for x in teacher.lines(t) if (p := teacher.phrase(x))] for d, t in zip(where, texts)}
    log(f"{sum(map(len, found.values()))} categories written")
    jobs, seen = [], set()
    # Take the first category of every domain, then the second, so a limit cuts all domains equally.
    for i in range(max(map(len, found.values()))):
        for d, prompts in found.items():
            if i < len(prompts) and teacher.key(prompts[i]) not in seen:
                seen.add(teacher.key(prompts[i]))
                jobs.append((d, prompts[i]))
    far = [j for j in jobs if where[j[0]] == "far"]
    jobs = far + [j for j in jobs if where[j[0]] != "far"][: args.categories - len(far)]
    raw: dict = defaultdict(dict)
    size = 512
    for k in range(0, len(jobs), size):
        for (d, p), t in zip(jobs[k : k + size], write([write.embed(teacher.MEMBERS.format(p=p)) for _, p in jobs[k : k + size]], 160)):
            raw[d][p] = teacher.lines(t)[:24]
        log(f"members of {min(k + size, len(jobs))} of {len(jobs)} categories written")
    return raw


def requests_and_choices(write: Writer, where_from: Mapping[str, Sequence[str]], settings: Settings, log: Callable[[str], None]) -> dict:
    """Narrower requests, and what the encoder itself chooses for each of them. They vary the context of the choice."""
    prompts, texts = list(where_from), []
    for p, t in zip(prompts, write([write.embed(teacher.VARIANTS.format(p=p, n=settings.requests + 2)) for p in prompts], 20 * (settings.requests + 2))):
        good = dict.fromkeys(v for x in teacher.lines(t) if (v := teacher.request(x, p, where_from[p])))
        texts += [(p, v) for v in list(good)[: settings.requests]]
    log(f"{len(texts)} requests written")
    given = [feedback.clean(t) for t in write([write.embed(teacher.CHOICE.format(p=v)) for _, v in texts], 8, heat=1.0, seed=17, batch=96, copies=settings.answers)]
    choices: dict = defaultdict(dict)
    for i, (p, v) in enumerate(texts):
        choices[p][v] = [n for n in dict.fromkeys(given[i * settings.answers : (i + 1) * settings.answers]) if n]
    log("choices written")
    return choices


def check_members(args, encoder: train.Encoder, where_from: Mapping[str, Sequence[str]], choices: Mapping[str, Mapping[str, Sequence[str]]]) -> None:
    member = Member(encoder)
    score = member([(p, n) for p, names in where_from.items() for n in (*names, *(x for found in choices.get(p, {}).values() for x in found))])
    # The check itself needs a check: known pairs of the reviewed word list, and the same names in foreign categories.
    known = [c for c in inventory.load()[0]["train"]]
    right = [(c.prompt, n) for c in known for n in c.names[:5]]
    wrong = [(known[(i + len(known) // 2) % len(known)].prompt, n) for i, c in enumerate(known) for n in c.names[:5]]
    found_right, found_wrong = member(right), member(wrong)
    test = {"right": sorted(found_right.values()), "wrong": sorted(found_wrong.values())}
    (args.out / "belongs.json").write_text(json.dumps({"scores": [[p, n, round(s, 3)] for (p, n), s in score.items()], "test": test}))


def member_limit(test: Mapping[str, Sequence[float]]) -> dict:
    """The score with the best balance of known right and known wrong members."""
    best = max(sorted({*test["right"], *test["wrong"]}), key=lambda x: sum(s >= x for s in test["right"]) / len(test["right"]) + sum(s < x for s in test["wrong"]) / len(test["wrong"]))
    return {"limit": best, "keeps_right": sum(s >= best for s in test["right"]) / len(test["right"]), "keeps_wrong": sum(s >= best for s in test["wrong"]) / len(test["wrong"])}


def audit(args, tokenizer) -> dict:
    raw, checked = json.loads((args.out / "raw.json").read_text()), json.loads((args.out / "belongs.json").read_text())
    limit = member_limit(checked["test"])
    count = lambda p, n: len(tokenizer(f"{p}, {n}").input_ids) - len(tokenizer(f"{p},").input_ids)  # noqa: E731
    old = inventory.load()[0]
    hierarchies = [json.loads(p.read_text("utf-8")) for p in sorted((contract.ROOT / "concepts").glob("*.json"))]
    before = [c.prompt for part in ("near", "far") for c in old[part]]
    entries, report = teacher.audit(raw, {(p, n): s for p, n, s in checked["scores"]}, hierarchies, count, before, limit["limit"], json.loads((args.out / "choices.json").read_text()))
    report["member check"] = limit
    size = {k: v["categories"] for k, v in report["splits"].items()}
    report["ready"] = {
        "training categories": size["train"] >= NEEDED["train"], "near categories": size["near"] >= NEEDED["test"], "far categories": size["far"] >= NEEDED["test"],
        "member check": limit["keeps_right"] >= NEEDED["right"] and limit["keeps_wrong"] <= NEEDED["wrong"],
    }  # fmt: skip
    (args.out / "entries.json").write_text(json.dumps(teacher.dump(entries), indent=1))
    (args.out / "audit.json").write_text(json.dumps(report, indent=1))
    shown = sorted(entries, key=lambda e: teacher.share("sample/" + e.prompt))[:60]
    (args.out / "sample.txt").write_text("".join(f"{e.split} | {e.prompt} | {', '.join(e.names)}\n" for e in shown))
    return report


# Teacher states


@dataclass
class States:
    """One row for each (category, name). ``place`` holds the expectation after every wording of each category."""

    entries: list[teacher.Entry]
    category: torch.Tensor
    names: list[str]
    keys: list[str]
    used: torch.Tensor  # names that training may see
    states: torch.Tensor  # (N, tokens, D), standardized, half precision
    counts: torch.Tensor
    closing: torch.Tensor
    again: torch.Tensor  # names that training does not use, after another wording
    again_rows: torch.Tensor  # their rows
    place: torch.Tensor  # (categories, wordings, depths, D)
    asked: torch.Tensor  # (requests, depths, D), the expectation after each narrower request of a training or dev category
    given: list[list[int]]  # rows of the kinds that belong to each request
    source: torch.Tensor  # category of each request
    mean: torch.Tensor
    std: torch.Tensor

    def of(self, split: str) -> list[int]:
        return [i for i, e in enumerate(self.entries) if e.split == split]


def wordings(prompt: str) -> tuple[str, ...]:
    """Always three forms. The first is the plain phrase, and training of the construction uses only it."""
    return tuple(inventory.wordings(inventory.Category("", prompt, ())))[:3]


def read_states(encoder: train.Encoder, entries: list[teacher.Entry], log: Callable[[str], None], batch: int = 384) -> States:
    second, place = loop.SecondPass(encoder), loop.Place(encoder)
    # Only training categories read their drawn kinds. The lists of the others stay as they are.
    pairs = [(i, n) for i, e in enumerate(entries) for n in (*e.names, *(e.drawn if e.split == "train" else ()))]
    where = {x: k for k, x in enumerate(pairs)}
    category = torch.tensor([i for i, _ in pairs])
    texts = [w for e in entries for w in wordings(e.prompt)]
    expected = torch.cat([place(texts[k : k + batch]).cpu() for k in range(0, len(texts), batch)]).unflatten(0, (len(entries), -1))
    asked = [(i, text, [where[i, n] for n in names if n not in e.withheld and (i, n) in where]) for i, e in enumerate(entries) if e.split in ("train", "dev") for text, names in e.requests]
    asked = [x for x in asked if x[2]]
    read = [place([t for _, t, _ in asked[k : k + batch]]).cpu() for k in range(0, len(asked), batch)]
    log("expectations read")

    def names(form: int, rows: Sequence[int]):
        parts = []
        for k in range(0, len(rows), batch):
            part = [pairs[i] for i in rows[k : k + batch]]
            parts.append([x.cpu() for x in second.names([f"{wordings(entries[i].prompt)[form]}," for i, _ in part], [n for _, n in part])])
        longest = max(p[0].shape[1] for p in parts)
        fit = lambda x: torch.nn.functional.pad(x, (0, 0, 0, longest - x.shape[1]))  # noqa: E731
        return torch.cat([fit(p[0]) for p in parts]), torch.cat([p[1] for p in parts]), torch.cat([p[2] for p in parts])

    states, counts, closing = names(0, range(len(pairs)))
    used = torch.tensor([entries[i].split == "train" and n not in entries[i].withheld for i, n in pairs])
    real = torch.arange(states.shape[1]) < counts[:, None]
    seen = states[used][real[used]]
    mean, std = seen.mean(0), seen.std(0).clamp_min(1e-6)
    scaled = lambda x: (x - mean) / std  # noqa: E731
    rest = (~used).nonzero()[:, 0]
    again, own, _ = names(1, rest.tolist())
    again = scaled(again) * (torch.arange(again.shape[1]) < own[:, None])[..., None]
    log("names read")
    small = torch.float16 if encoder.device.type == "cuda" else torch.float32
    return States(entries, category, [n for _, n in pairs], [teacher.key(n) for _, n in pairs], used, (scaled(states) * real[..., None]).to(small), counts,
                  scaled(closing).to(small), again.to(small), rest, expected, torch.cat(read) if read else expected[:0, 0],
                  [x for _, _, x in asked], torch.tensor([i for i, _, _ in asked], dtype=torch.long), mean, std)  # fmt: skip


def save_states(s: States, file: Path) -> None:
    torch.save({**{f.name: getattr(s, f.name) for f in fields(States) if f.name != "entries"}, "entries": teacher.dump(s.entries)}, file)


def load_states(file: Path) -> States:
    data = torch.load(file, weights_only=True, map_location="cpu")
    return States(**{**data, "entries": teacher.load(data["entries"])})


def code_check(s: States, codes: loop.Codes) -> dict:
    """Does the fixed code keep the identity? The nearest code of a name after another wording must be the same name."""
    out, first, second = {}, codes(loop.Codes.pool(s.states.float(), s.counts)), codes(loop.Codes.pool(s.again.float(), s.counts[s.again_rows]))
    numbers = {k: i for i, k in enumerate(dict.fromkeys(s.keys))}
    number = torch.tensor([numbers[k] for k in s.keys])
    for split in ("train", "near", "far"):
        rows = torch.isin(s.category[s.again_rows], torch.tensor(s.of(split))).nonzero()[:, 0][:2000]
        if len(rows):
            near = (second[rows] @ first.T).argmax(1)
            out["withheld names" if split == "train" else split] = {"names": len(rows), "same_name": float((number[near] == number[s.again_rows[rows]]).float().mean())}
    return out


# Training


def batch_of(s: States, settings: Settings, usable: Sequence[torch.Tensor], g: torch.Generator) -> torch.Tensor:
    """Rows of ``names`` members from each of ``categories`` categories. Members repeat only if there are too few."""
    chosen = torch.randperm(len(usable), generator=g)[: settings.categories].tolist()
    rows = []
    for c in chosen:
        order = usable[c][torch.randperm(len(usable[c]), generator=g)]
        rows.append(order.repeat(-(-settings.names // len(order)))[: settings.names])
    return torch.cat(rows)


def start_constructor(settings: Settings, second: loop.SecondPass, codes: loop.Codes, s: States) -> loop.Constructor:
    torch.manual_seed(settings.seed)
    ids = {t for e in s.entries if e.split == "train" for n in e.names[:4] for t in second.own_ids(f"{e.prompt}, {n}")}
    words = second.table[sorted(ids)].float()
    return loop.Constructor(codes.basis.shape[1], second.table.shape[1], words.mean(0).cpu(), float(words.norm(dim=-1).median()), settings.rows, settings.form).to(second.device)


def construct(settings: Settings, second: loop.SecondPass, codes: loop.Codes, s: States, file: Path, allowed: Callable[[], bool], log: Callable[[str], None], record: Callable[[dict], None]) -> loop.Constructor:
    """Train the constructor behind the frozen second pass. The intended name is known here, so nothing is selected."""
    module, device = start_constructor(settings, second, codes, s), second.device
    optimizer = torch.optim.AdamW(module.parameters(), settings.rate, weight_decay=0.01)
    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda i: min((i + 1) / 50, 0.5 * (1 + math.cos(math.pi * min(i / settings.steps, 1))) + 0.01))
    g, first = torch.Generator().manual_seed(settings.seed), 0
    if file.exists():
        state = torch.load(file, weights_only=True, map_location=device)
        if state["settings"] != asdict(settings):
            raise ValueError("the saved constructor belongs to other settings")
        module.load_state_dict(state["module"])
        optimizer.load_state_dict(state["optimizer"])
        schedule.load_state_dict(state["schedule"])
        g.set_state(state["batches"].cpu())
        first = state["step"]
    usable = [rows for c in s.of("train") if len(rows := ((s.category == c) & s.used).nonzero()[:, 0]) >= 2]
    all_codes = codes(loop.Codes.pool(s.states.float(), s.counts)).to(device)
    states, closing = s.states.to(device), s.closing.to(device)
    numbers = {k: i for i, k in enumerate(dict.fromkeys(s.keys))}
    number = torch.tensor([numbers[k] for k in s.keys])
    save = lambda step: torch.save({"settings": asdict(settings), "module": module.state_dict(), "optimizer": optimizer.state_dict(), "schedule": schedule.state_dict(), "batches": g.get_state(), "step": step}, file)  # noqa: E731
    began = time.monotonic()
    for step in range(first, settings.steps):
        if step % CHECK_EVERY == 0 and not allowed():
            save(step)
            log(f"construction stopped at step {step} of {settings.steps}: the time limit is near")
            break
        rows = batch_of(s, settings, usable, g)
        code = all_codes[rows.to(device)]
        # The noise has a chosen length relative to the code, in a random direction.
        side = selection.unit(torch.randn(code.shape, generator=g)).to(device)
        code = selection.unit(code + settings.noise * torch.rand(len(code), 1, generator=g).to(device) * 2 * side)
        prompts = [f"{s.entries[int(c)].prompt}," for c in s.category[rows]]
        with torch.no_grad():
            read = second.read(prompts)
        made, after = second(read, module(code, second=second, prompts=read))
        same = number[rows][:, None] == number[rows]
        parts = loop.construction_loss(made, after, states[rows.to(device)].float(), s.counts[rows], closing[rows.to(device)].float(), same.to(device))
        loss = sum(parts.values())
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(module.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        schedule.step()
        if step % 20 == 0 or step + 1 == settings.steps:
            record({"part": "construction", "step": step + 1, **{k: float(v.detach()) for k, v in parts.items()}, "gradient": float(norm), "seconds": round(time.monotonic() - began, 1)})
        if (step + 1) % 200 == 0 or step + 1 == settings.steps:
            save(step + 1)
            log(f"construction step {step + 1} of {settings.steps}")
    return module.eval()


def contexts_of(s: States, chosen: Sequence[int], requests: bool) -> tuple[torch.Tensor, list[torch.Tensor]]:
    """Every wording of a category with all its listed kinds, and every narrower request with its own kinds.

    Only kinds that training sees count, also for other categories: a kind that never trains says nothing about the choice.
    """
    known = {k for k, u in zip(s.keys, s.used.tolist()) if u}
    states, rows = [], []
    for c in chosen:
        listed = {teacher.key(n) for n in s.entries[c].names}
        own = [i for i in (s.category == c).nonzero()[:, 0].tolist() if s.keys[i] in listed & known and s.names[i] not in s.entries[c].withheld]
        states.append(s.place[c])
        rows += [torch.tensor(own)] * len(s.place[c])
    if requests and len(s.asked):
        mine = torch.isin(s.source, torch.tensor(list(chosen)))
        states.append(s.asked[mine])
        rows += [torch.tensor([k for k in s.given[i] if s.keys[k] in known], dtype=torch.long) for i in mine.nonzero()[:, 0].tolist()]
    full = [i for i, r in enumerate(rows) if len(r)]
    return torch.cat(states)[full], [rows[i] for i in full]


def select(settings: Settings, s: States, codes: torch.Tensor, relative: loop.Relative, chosen: Sequence[int], held: Sequence[int], steps: int, seed: int, requests: bool = True, blind: bool = False, again: bool = True) -> tuple[selection.DiscreteSelector, dict]:
    """Learn to choose a kind that fits the context, only from stored states. The encoder does not run.

    The code entries and the centre are the same for all prompts. A list of one category therefore gets no own output.
    Longer training stores the contexts and loses kinds. If the loss on the ``held`` categories was lowest before the last
    look, a second training with this number of steps follows. It ends with a small rate, and the better weights stay.
    """
    device, g = codes.device, torch.Generator().manual_seed(seed)
    torch.manual_seed(seed)
    states, rows = contexts_of(s, chosen, requests)

    def table(rows: list[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        most = max(map(len, rows))
        return torch.stack([torch.nn.functional.pad(r, (0, most - len(r))) for r in rows]), torch.tensor([len(r) for r in rows])

    def pick(table: torch.Tensor, count: torch.Tensor, g: torch.Generator) -> torch.Tensor:
        # Kinds are drawn evenly from the set of the context.
        return table.gather(1, (torch.rand(len(count), settings.targets, generator=g) * count[:, None]).long()).to(device)

    known = codes[torch.cat(rows).unique().to(device)]
    middle = known.mean(0)
    book = selection.Codebook(codes.shape[1], settings.levels, settings.entries).to(device).fit(known - middle, torch.Generator(device).manual_seed(seed))
    entries = torch.cat([book.write(x - middle) for x in codes.split(4096)])
    context = torch.cat([relative(x.to(device)) for x in states.split(4096)])
    model = selection.DiscreteSelector(context.shape[-1], book, settings.width, settings.dropout, middle).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), settings.select_rate, weight_decay=0.05)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, 3 * settings.select_rate, steps)
    other, right = contexts_of(s, held, True) if held else (None, [])
    if right:
        # The same contexts and kinds judge every arm.
        some = torch.randperm(len(right), generator=torch.Generator().manual_seed(3))[:2048]
        other, kinds = relative(other[some].to(device)), pick(*table([right[i] for i in some.tolist()]), torch.Generator().manual_seed(4))
        other = torch.zeros_like(other) if blind else other
        best = selection.Best(model, lambda m: m.loss(other, codes[kinds], torch.ones(kinds.shape, device=device), entries[kinds]))
    every, (choices, count) = max(steps // 25, 1), table(rows)
    for step in range(steps):
        c = torch.randint(len(rows), (settings.select_batch,), generator=g)
        kind = pick(choices[c], count[c], g)
        x = context[c.to(device)]
        optimizer.zero_grad(set_to_none=True)
        model.loss(torch.zeros_like(x) if blind else x, codes[kind], torch.ones(kind.shape, device=device), entries[kind]).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        schedule.step()
        if right and (step + 1) % every == 0:
            best.look(step + 1)
    if not right:
        return model.eval(), {"steps": steps, "taken": steps}
    first = {"steps": steps, "taken": best.step, "loss on dev": best.curve}
    if again and best.step < best.curve[-1][0]:
        shorter, second = select(settings, s, codes, relative, chosen, held, best.step, seed, requests, blind, False)
        if second["loss"] < best.value:
            return shorter, {**first, "second training": second}
    best.restore()
    return model.eval(), {**first, "loss": best.value}


# Evaluation


class Bank:
    """Every kind with its ordinary states. A generated state is clear if its nearest kind is much nearer than the next."""

    def __init__(self, s: States, codes: loop.Codes, device, short: int = 64):
        self.s, self.codes, self.device, self.short = s, codes, device, short
        self.table = codes(loop.Codes.pool(s.states.float(), s.counts)).to(device)
        self.states = s.states.to(device)
        numbers: dict[str, int] = {}
        self.number = torch.tensor([numbers.setdefault(k, len(numbers)) for k in s.keys], device=device)
        self.margin = 0.7

    @torch.no_grad()
    def read(self, states: torch.Tensor, counts: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        """Nearest kind, its distance, and the distance of the nearest other kind. The codes give a short list first."""
        counts = torch.full((len(states),), states.shape[1]) if counts is None else counts
        out = defaultdict(list)
        for x, n in zip(states.split(512), counts.split(512)):
            near = (self.codes(loop.Codes.pool(x.cpu(), n)).to(self.device) @ self.table.T).topk(min(self.short, len(self.table)), 1).indices
            names, lengths = self.states[near.flatten()].float(), self.s.counts[near.flatten().cpu()]
            left = x.float().to(self.device)
            cost = torch.empty(near.numel(), device=self.device)
            for rows in n.unique().tolist():
                own = (n == rows).repeat_interleave(near.shape[1])
                pair = alignment.token_cost(left.repeat_interleave(near.shape[1], 0)[own.to(self.device), :rows], names[own.to(self.device)])
                cost[own.to(self.device)] = (pair * alignment.path(pair, lengths[own])).sum((1, 2))
            cost = cost.view_as(near)
            best = cost.argmin(1, keepdim=True)
            kind = near.gather(1, best)[:, 0]
            other = cost.masked_fill(self.number[near] == self.number[kind][:, None], torch.inf).amin(1)
            for k, v in (("kind", kind), ("distance", cost.gather(1, best)[:, 0]), ("other", other)):
                out[k].append(v)
        return {k: torch.cat(v) for k, v in out.items()}

    def clear(self, found: Mapping[str, torch.Tensor]) -> torch.Tensor:
        return found["distance"] <= self.margin * found["other"]

    def calibrate(self, rows: torch.Tensor, pairs: Sequence[tuple[int, int]], highest: float = 0.7) -> dict:
        """95% of the real names after another wording must be clear, but never with a margin above ``highest``.

        The mean of two names in the space of the states is no kind by construction. Its pass rate is the false rate.
        """
        real, false = self.read(self.s.again[torch.searchsorted(self.s.again_rows, rows)], self.s.counts[rows]), {}
        first, second = torch.tensor(pairs).T
        for share in (0.5, 0.65, 0.8):
            false[share] = self.read(share * self.s.states[first].float() + (1 - share) * self.s.states[second].float(), self.s.counts[first])
        ratio = lambda f: f["distance"] / f["other"]  # noqa: E731
        same = self.number[real["kind"]] == self.number[rows.to(self.device)]
        self.margin = min(float(ratio(real)[same].quantile(0.95)), highest) if same.any() else highest
        return {"margin": self.margin, "names_clear_and_right": float((self.clear(real) & same).float().mean()), "blends_clear": {str(k): float(self.clear(f).float().mean()) for k, f in false.items()}}


def tally(kinds: Sequence[str | None], valid: Sequence[bool], known: set[str]) -> dict:
    """Answers of one category over seeds. ``None`` marks a state that is no clear kind."""
    good = Counter(k for k, v in zip(kinds, valid) if k is not None and v)
    total = len(kinds)
    p = [c / sum(good.values()) for c in good.values()]
    return {"clear": sum(k is not None for k in kinds) / total, "valid": sum(good.values()) / total, "kinds": len(good), "effective": math.exp(-sum(x * math.log(x) for x in p)) if p else 0.0,
            "largest": max(good.values(), default=0) / total, "new": sum(c for k, c in good.items() if k not in known) / total}  # fmt: skip


def passes(row: Mapping, settings: Settings) -> bool:
    return row["valid"] >= settings.share and row["kinds"] >= settings.kinds


@torch.no_grad()
def draw(selector: selection.DiscreteSelector, context: torch.Tensor, first: int, seeds: int, one: bool = False, temperature: float = 1.0) -> torch.Tensor:
    """Codes ``(C, S, D)``. A seed gives the same numbers in every category."""
    numbers = torch.stack([torch.rand(selector.levels, generator=torch.Generator().manual_seed(first + (0 if one else i))) for i in range(seeds)])
    return selector(context, numbers.to(context).expand(len(context), -1, -1), temperature)


class Evaluation:
    def __init__(self, settings: Settings, second: loop.SecondPass, bank: Bank, member: Callable, known: set[str]):
        self.settings, self.second, self.bank, self.member, self.known, self.s = settings, second, bank, member, known, bank.s

    @torch.no_grad()
    def render(self, module: loop.Constructor, codes: torch.Tensor, categories: Sequence[int], form: int = 0, batch: int = 256) -> tuple[torch.Tensor, torch.Tensor]:
        """States and rows for one code each, after the prompt of its category."""
        states, rows = [], []
        for k in range(0, len(codes), batch):
            prompts = self.second.read([f"{wordings(self.s.entries[c].prompt)[form]}," for c in categories[k : k + batch]])
            rows.append(module(codes[k : k + batch], second=self.second, prompts=prompts))
            states.append(self.second(prompts, rows[-1])[0])
        return torch.cat(states), torch.cat(rows)

    def kinds(self, states: torch.Tensor, categories: Sequence[int]) -> list[dict]:
        """Name every state by its nearest kind, and ask if this kind belongs to the category of the prompt."""
        found = self.bank.read(states)
        clear, kind = self.bank.clear(found).tolist(), found["kind"].tolist()
        listed = [{teacher.key(n) for n in e.names} for e in self.s.entries]
        pairs = {(self.s.entries[c].prompt, self.s.names[k]) for c, k in zip(categories, kind) if self.s.keys[k] not in listed[c]}
        score = self.member(sorted(pairs)) if pairs else {}
        # ``near`` ignores clarity. A high value with few clear kinds means the right category and an imprecise choice.
        near = [self.s.keys[k] in listed[c] or score[self.s.entries[c].prompt, self.s.names[k]] >= self.member_limit for c, k in zip(categories, kind)]
        return [{"category": c, "kind": self.s.keys[k] if ok else None, "listed": ok and self.s.keys[k] in listed[c], "near": n, "valid": ok and n}
                for c, k, ok, n in zip(categories, kind, clear, near)]  # fmt: skip

    member_limit = 0.0
    temperature = 1.0

    def construction(self, module: loop.Constructor, untrained: loop.Constructor, rows: Sequence[int], form: int = 0) -> list[dict]:
        """Rebuild names from their own codes. The control gives the code of another name of the category."""
        s, table, g = self.s, self.bank.table, torch.Generator().manual_seed(5)
        members = {int(c): (s.category == c).nonzero()[:, 0].tolist() for c in s.category[torch.tensor(rows)].unique()}
        sibling = [next(j for j in (members[int(s.category[i])] * 2)[members[int(s.category[i])].index(i) + 1 :] if s.keys[j] != s.keys[i]) for i in rows]
        categories = s.category[torch.tensor(rows)].tolist()
        noise = selection.unit(torch.randn(len(rows), table.shape[1], generator=g)).to(table)
        out = []
        for arm, m, codes in (("trained", module, table[rows]), ("sibling", module, table[sibling]), ("random code", module, noise), ("untrained", untrained, table[rows])):
            found = self.bank.read(self.render(m, codes, categories, form)[0])
            clear = self.bank.clear(found).tolist()
            for i, j, ok, k, d in zip(rows, sibling, clear, found["kind"].tolist(), found["distance"].tolist()):
                out.append({"arm": arm, "category": int(s.category[i]), "name": s.keys[i], "seen": s.keys[i] in self.known, "tokens": int(s.counts[i]), "distance": d,
                            "right": ok and s.keys[k] == s.keys[i], "sibling": ok and s.keys[k] == s.keys[j], "clear": ok})  # fmt: skip
        return out

    def selection(self, module: loop.Constructor, untrained: loop.Constructor, selector: selection.DiscreteSelector, relative: loop.Relative, chosen: Sequence[int], arms: Sequence[str] = ARMS, form: int = 0) -> dict:
        s, n = self.s, self.settings.seeds
        context = relative(s.place[list(chosen)][:, form].to(self.second.device))
        flat, out = [c for c in chosen for _ in range(n)], {}
        for arm in arms:
            given = context.roll(1, 0) if arm == "other prompt" else context
            codes = draw(selector, given, train.FIRST_EVALUATION_SEED, n, arm == "one seed", self.temperature).flatten(0, 1)
            states, _ = self.render(untrained if arm == "untrained" else module, codes, flat, form)
            found = self.kinds(states, flat)
            out[arm] = {s.entries[c].prompt: tally([r["kind"] for r in found[i * n : (i + 1) * n]], [r["valid"] for r in found[i * n : (i + 1) * n]], self.known) | {"near": sum(r["near"] for r in found[i * n : (i + 1) * n]) / n} for i, c in enumerate(chosen)}
        return out


@torch.no_grad()
def sampled_words(writer: Writer, s: States, chosen: Sequence[int], evaluation: Evaluation, seeds: int) -> dict:
    """What the frozen encoder itself says at the place, as text. This is a reference for the available choice, not a candidate."""
    texts = writer([writer.embed(writer.encoder.prefix + s.entries[c].prompt + loop.PLACE) for c in chosen for _ in range(seeds)], 8, heat=1.0, seed=11)
    names = [feedback.clean(t) for t in texts]
    pairs = [(s.entries[c].prompt, n) for c, n in zip((c for c in chosen for _ in range(seeds)), names)]
    score = evaluation.member([p for p in pairs if p[1]])
    out = {}
    for i, c in enumerate(chosen):
        part = pairs[i * seeds : (i + 1) * seeds]
        out[s.entries[c].prompt] = tally([teacher.key(n) if n else None for _, n in part], [bool(n) and score[p, n] >= evaluation.member_limit for p, n in part], evaluation.known)
    return out


@torch.no_grad()
def reader_check(writer: Writer, s: States, rows: Sequence[int], second: loop.SecondPass, member: Callable, limit: float, seed: int = 3) -> dict:
    """Ask the encoder about rows with known content. The weights of each control decide its role."""
    g, items = torch.Generator().manual_seed(seed), []
    vectors = {i: second.table[second.own_ids(f"{s.entries[int(s.category[i])].prompt}, {s.names[i]}")[len(second.own_ids(f"{s.entries[int(s.category[i])].prompt},")) :]].float() for i in rows}
    usual = float(torch.cat(list(vectors.values())).norm(dim=-1).median())
    for place, i in enumerate(rows):
        c = int(s.category[i])
        own = [j for j in rows if int(s.category[j]) == c and s.keys[j] != s.keys[i]]
        away = [j for j in rows if int(s.category[j]) != c and s.keys[j] != s.keys[i]]
        name = lambda j: (s.entries[int(s.category[j])].prompt, s.keys[j])  # noqa: E731
        random = selection.unit(torch.randn(len(vectors[i]), second.table.shape[1], generator=g)).to(second.device) * usual
        options = [(controls.content({name(i): 1}), vectors[i]), (controls.content(noise=True), random), (controls.content(), vectors[i][:0])]
        if own:
            other = own[place % len(own)]
            options.append((controls.content({name(other): 1}), vectors[other]))
            if equal := [j for j in own if len(vectors[j]) == len(vectors[i])]:
                other = equal[place % len(equal)]
                options.append((controls.content({name(i): 1, name(other): 1}), (vectors[i] + vectors[other]) / 2))
        if away:
            other = away[place % len(away)]
            options.append((controls.content({name(other): 1}), vectors[other]))
        items += [(c, i, what, v) for what, v in options]
    same = lambda a, b: teacher.key(a) == teacher.key(b)  # noqa: E731
    out: dict = {"questions": {}, "chosen": None}
    for q, question in QUESTIONS.items():
        texts = ask(writer, s, [(c, v) for c, _, _, v in items], question)
        score = member([(s.entries[c].prompt, t) for (c, _, _, _), t in zip(items, texts) if t])
        answers = [controls.Answer(s.entries[c].prompt, s.keys[i], what, t or None, bool(t) and score[s.entries[c].prompt, t] >= limit) for (c, i, what, _), t in zip(items, texts)]
        out["questions"][q] = controls.calibrate(answers, same=same)
        if out["chosen"] is None and out["questions"][q]["verdict"] == "usable":
            out["chosen"] = q
    return out


def ask(writer: Writer, s: States, rows: Sequence[tuple[int, torch.Tensor]], question: str) -> list[str]:
    head, prefix = {}, writer.encoder.prefix
    for c in {c for c, _ in rows}:
        p = s.entries[c].prompt
        head[c] = writer.embed(f"{prefix}{p},"), writer.embed(". " + question.format(p=p) + teacher.TURN)
    return [feedback.clean(t) for t in writer([torch.cat([head[c][0], v.to(writer.table), head[c][1]]) for c, v in rows], 10)]


# Verdicts


def pick(s: States, split: str, count: int) -> list[int]:
    """Categories for the evaluation, in the order of their hash."""
    return sorted(s.of(split), key=lambda c: teacher.share("judged/" + s.entries[c].prompt))[:count]


def judge(result: Mapping, settings: Settings) -> dict:
    """Fixed rules. Categories are counted, because the seeds of one category are not independent."""
    reader = "usable" if result["reader"]["chosen"] else "not usable"
    out: dict = {"reader": reader, "A construction": {}, "B and C selection": {}, "breadth": {}}
    for part, rows in result["construction"].items():
        # One vote for each category: more than half of its names are right.
        by: dict = defaultdict(lambda: defaultdict(list))
        for r in rows:
            by[r["arm"]][r["category"]].append(r)
        votes = {arm: [sum(r["right"] for r in x) / len(x) > 0.5 for x in c.values()] for arm, c in by.items()}
        share = {arm: sum(r["right"] for c in x.values() for r in c) / sum(map(len, x.values())) for arm, x in by.items()}
        need = controls.Need(sum(votes["trained"]), len(votes["trained"]), 0.5, (sum(votes["sibling"]), len(votes["sibling"])))
        words = result.get("construction read", {}).get(part)
        read = controls.Need(*words["trained"], 0.5, tuple(words["sibling"])) if words else None
        follows = sum(r["sibling"] for c in by["sibling"].values() for r in c) / sum(map(len, by["sibling"].values()))
        out["A construction"][part] = {**controls.decide(need, read, reader), "right": share, "follows a changed code": follows}
    for name, splits in result["selection"].items():
        for split, arms in splits.items():
            votes = {arm: sum(passes(r, settings) for r in x.values()) for arm, x in arms.items()}
            count = len(arms["trained"])
            base = max(votes.get("other prompt", 0), votes.get("one seed", 0), votes.get("untrained", 0))
            means = {arm: {k: sum(r[k] for r in x.values()) / len(x) for k in next(iter(x.values()))} for arm, x in arms.items()}
            out["B and C selection"].setdefault(name, {})[split] = {"verdict": {"yes": "shown", "no": "not shown", "open": "undecided"}[controls.met(controls.Need(votes["trained"], count, 0.5, (base, count)))],
                                                                    "categories_passing": votes, "categories": count, "means": means}  # fmt: skip
    largest = out["B and C selection"].get(result["main"], {})
    shown = lambda split: largest.get(split, {}).get("verdict")  # noqa: E731
    built = out["A construction"].get("near names", {}).get("states")
    out["next"] = (
        "The construction fails, so the selection cannot be judged behind the second pass. Read the selection in code space only." if built == "no"
        else "Both parts transfer. Test images with the reserved seeds." if shown("near") == shown("far") == "shown"
        else "The selection transfers only inside known domains. Compare the breadth curve before a decision." if shown("near") == "shown"
        else "The construction works and the selection does not transfer. Compare the breadth curve and the encoder's own words." if built == "yes" and shown("near") == "not shown"
        else "No clear result. Read the intervals before a larger run."
    )  # fmt: skip
    return out


# Commands


def load_encoder(args) -> train.Encoder:
    text = krea2.TextEncoder.load(args.text_encoder, args.tokenizer, args.device)
    return train.Encoder(text, train.load_fusion(args.weights, args.device))


def run(args, settings: Settings) -> dict:
    out, budget = args.out, transfer.Budget(args.minutes, STARTED, reserve=args.reserve)
    commit, changed = generate.code_state(contract.ROOT)
    timing: dict = {"commit": commit, "uncommitted_changes": changed, "torch": torch.__version__, "settings": asdict(settings), "limit_minutes": args.minutes, "stopped": None}

    def log(text: str) -> None:
        timing[text] = round(budget.elapsed(), 1)
        (out / "run.json").write_text(json.dumps(timing, indent=1))
        (out / "progress.txt").write_text(f"{budget.elapsed():.0f} s: {text}\n")
        print(f"{budget.elapsed():.0f} s: {text}", flush=True)

    def record(row: dict) -> None:
        with (out / "curve.jsonl").open("a") as f:
            f.write(json.dumps(row) + "\n")

    checked = json.loads((out / "audit.json").read_text())
    if missing := [k for k, ok in checked["ready"].items() if not ok]:
        raise ValueError(f"the audit did not pass: {missing}")
    encoder = load_encoder(args)
    log("loaded")
    file = out / "states.pt"
    if file.exists():
        s = load_states(file)
    else:
        s = read_states(encoder, teacher.load(json.loads((out / "entries.json").read_text())), log)
        save_states(s, file)
    longest = max(len(train.Encoder.ids(encoder, f"{w},")) for e in s.entries for w in wordings(e.prompt)) - encoder.template
    second = loop.SecondPass(encoder, s.mean, s.std, longest=longest)
    fitted = loop.Codes.fit(loop.Codes.pool(s.states.float(), s.counts)[s.used].to(second.device), s.category[s.used].to(second.device))
    codes = loop.Codes(fitted.mean.cpu(), fitted.basis.cpu())
    result: dict = {"codes": code_check(s, codes)}
    log("codes fitted")
    if min(x["same_name"] for x in result["codes"].values()) < args.code_limit:
        timing["stopped"] = "the fixed codes do not keep the identity"
        log("stopped")
        (out / "result.json").write_text(json.dumps(result, indent=1))
        return result
    bank, known = Bank(s, codes, second.device), {k for k, u in zip(s.keys, s.used.tolist()) if u}

    # Selection first. It is cheap, needs no second pass, and is the larger risk.
    train_rows = sorted(s.of("train"), key=lambda c: teacher.share("order/" + s.entries[c].prompt))
    sizes = [n for n in settings.sizes if n < len(train_rows)] + [len(train_rows)]
    train_states = torch.cat([s.place[train_rows].flatten(0, 1), s.asked[torch.isin(s.source, torch.tensor(train_rows))]])
    g = torch.Generator().manual_seed(2)
    relative = loop.Relative.fit(train_states[torch.randperm(len(train_states), generator=g)[:6000]].to(second.device))
    selectors, main = {}, f"{sizes[-1]} categories"
    arms = {main: (train_rows, settings.select_steps, {})}
    for n in sizes[:-1]:
        # Equal steps, and steps that give each category the same number of draws as in the main arm.
        arms[f"{n} categories"] = (train_rows[:n], settings.select_steps, {})
        arms[f"{n} categories, equal exposure"] = (train_rows[:n], max(round(settings.select_steps * n / sizes[-1]), 50), {})
    arms["lists only"] = (train_rows, settings.select_steps, {"requests": False})
    arms["no prompt"] = (train_rows, settings.select_steps, {"blind": True})
    for name, (rows, steps, more) in arms.items():
        selectors[name], result.setdefault("selection training", {})[name] = select(settings, s, bank.table, relative, rows, s.of("dev"), steps, settings.seed, **more)
    torch.save({k: m.state_dict() for k, m in selectors.items()}, out / "selectors.pt")
    log("selection trained")

    if args.compile:
        second.compile()
    module = construct(settings, second, codes, s, out / "constructor.pt", budget.allows_batch, log, record)
    second.layers, second.fusion = second.plain, loop.fused
    untrained = start_constructor(settings, second, codes, s).eval()

    # Evaluation
    member, writer = Member(encoder), Writer(encoder)
    g = torch.Generator().manual_seed(1)
    free = [i for i in torch.randperm(len(s.names), generator=g).tolist() if not s.used[i] and s.entries[int(s.category[i])].split == "train"]
    alike: dict = defaultdict(list)
    for i in free:
        alike[int(s.category[i]), int(s.counts[i])].append(i)
    pairs = [(a, b) for group in alike.values() for a, b in zip(group, group[1:])][:512]
    if len(free) < 8 or not pairs:
        raise ValueError("too few withheld names to set the margin")
    result["bank"] = bank.calibrate(torch.tensor(free[:2000]), pairs)
    evaluation = Evaluation(settings, second, bank, member, known)
    evaluation.member_limit = checked["member check"]["limit"]
    chosen = {split: pick(s, split, settings.judged) for split in ("train", "dev", "near", "far")}
    some = lambda split, ok: [i for c in chosen[split] for i in [i for i in (s.category == c).nonzero()[:, 0].tolist() if ok(i)][:6]]  # noqa: E731
    calibration = [i for i in free if s.counts[i] <= 4]
    few = [c for c, _ in Counter(int(s.category[i]) for i in calibration).most_common(16)]
    result["reader"] = reader_check(writer, s, [i for c in few for i in [i for i in calibration if int(s.category[i]) == c][:4]], second, member, evaluation.member_limit)
    log("reader and margin checked")
    parts = {"seen names": some("train", lambda i: bool(s.used[i])), "withheld names": some("train", lambda i: not s.used[i]),
             "near names": some("near", lambda i: s.keys[i] not in known), "far names": some("far", lambda i: s.keys[i] not in known)}  # fmt: skip
    result["construction"] = {k: evaluation.construction(module, untrained, rows) for k, rows in parts.items() if rows}
    if parts["near names"]:
        result["construction"]["near names, other wording"] = evaluation.construction(module, untrained, parts["near names"], 1)
    log("construction judged")
    if chosen["dev"]:
        # A lower temperature gives clearer kinds and fewer of them. The dev categories are read for this choice only.
        tried = {}
        for t in settings.temperatures:
            evaluation.temperature = t
            rows = evaluation.selection(module, untrained, selectors[main], relative, chosen["dev"], ("trained",))["trained"].values()
            tried[t] = [sum(passes(r, settings) for r in rows), round(sum(r["valid"] * r["effective"] for r in rows) / len(rows), 3)]
        evaluation.temperature = max(tried, key=lambda t: (*tried[t], t))
        result["temperature"] = {"chosen": evaluation.temperature, "passing, and valid share times effective kinds": {str(t): v for t, v in tried.items()}}
    result |= {"main": main, "selection": defaultdict(dict), "wordings": {}}
    late = lambda: budget.elapsed() > 60 * args.minutes  # noqa: E731
    # The main arm comes first, because later arms are left out after the limit.
    for name, selector in selectors.items():
        if name != main and late():
            timing["stopped"] = f"before the arm {name}"
            break
        for split in ("train", "near", "far"):
            if chosen[split]:
                result["selection"][name][split] = evaluation.selection(module, untrained, selector, relative, chosen[split], ARMS if name == main else ("trained",))
    for split in ("near", "far"):
        if chosen[split] and not late():
            result["wordings"][split] = {str(f): evaluation.selection(module, untrained, selectors[main], relative, chosen[split], ("trained",), f)["trained"] for f in (1, 2)}
            result.setdefault("encoder words", {})[split] = sampled_words(writer, s, chosen[split], evaluation, settings.seeds)
    log("selection judged")
    if (question := result["reader"]["chosen"]) and not late():
        result["construction read"] = {k: spoken(writer, evaluation, module, rows, QUESTIONS[question]) for k, rows in parts.items() if rows}
        log("rows read")
    if second.device.type == "cuda":
        timing["peak_allocated_gb"], timing["peak_reserved_gb"] = (round(f() / 1e9, 2) for f in (torch.cuda.max_memory_allocated, torch.cuda.max_memory_reserved))
    (out / "result.json").write_text(json.dumps(result, indent=1))
    log("end")
    return result


def spoken(writer: Writer, evaluation: Evaluation, module: loop.Constructor, rows: Sequence[int], question: str) -> dict:
    """Categories where the reader names more than half of the rebuilt names, and the same for a changed code."""
    s, table, out = evaluation.s, evaluation.bank.table, {}
    categories = s.category[torch.tensor(rows)].tolist()
    other = [next((j for j in rows if s.category[j] == s.category[i] and s.keys[j] != s.keys[i]), None) for i in rows]
    for arm, codes in (("trained", rows), ("sibling", other)):
        kept = [(i, c, j) for i, c, j in zip(rows, categories, codes) if j is not None]
        made = evaluation.render(module, table[[j for _, _, j in kept]], [c for _, c, _ in kept])[1]
        by = defaultdict(list)
        for (i, c, _), text in zip(kept, ask(writer, s, [(c, v) for (_, c, _), v in zip(kept, made)], question)):
            by[c].append(teacher.key(text) == s.keys[i])
        out[arm] = [sum(sum(x) / len(x) > 0.5 for x in by.values()), len(by)]
    return out


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("plan", "lists", "audit", "run", "judge"))
    for name in ("text-encoder", "tokenizer", "weights"):
        parser.add_argument(f"--{name}", type=Path)
    parser.add_argument("--plan", type=Path, default=PLAN)
    parser.add_argument("--out", type=Path, default=Path("runs/krea2-learned-feedback"))
    parser.add_argument("--categories", type=int, default=3200, help="most categories that get a member list")
    parser.add_argument("--minutes", type=float, default=30, help="the training stops before this limit, and later parts of the evaluation are left out after it")
    parser.add_argument("--reserve", type=float, default=240, help="seconds kept for the evaluation")
    parser.add_argument("--code-limit", type=float, default=0.8, help="least share of names that their code must keep")
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args(argv)
    contract.check_files()
    settings, plan = load_plan(args.plan)
    args.out.mkdir(parents=True, exist_ok=True)
    if args.command == "plan":
        entries = teacher.load(json.loads((args.out / "entries.json").read_text())) if (args.out / "entries.json").exists() else []
        sets = teacher.nested(entries, settings.sizes)
        print(json.dumps({"settings": asdict(settings), "exposures": {n: teacher.exposures(e, settings.steps, settings.categories, settings.names) for n, e in sets.items()}}, indent=1))
        return 0
    if args.command == "judge":
        (args.out / "judged.json").write_text(json.dumps(judge(json.loads((args.out / "result.json").read_text()), settings), indent=1))
        return 0
    if args.tokenizer is None or args.command != "audit" and None in (args.text_encoder, args.weights):
        parser.error(f"{args.command} needs the local model files")
    if args.command == "audit":
        from transformers import AutoTokenizer

        print(json.dumps(audit(args, AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)), indent=1))
    elif args.command == "lists":
        if (args.out / "belongs.json").exists():
            raise FileExistsError("the lists are complete; use another folder for other lists")
        lists(args, load_encoder(args), settings, lambda text: print(f"{time.monotonic() - STARTED:.0f} s: {text}", flush=True))
    else:
        run(args, settings)
    return 0


if __name__ == "__main__":
    sys.exit(main())
