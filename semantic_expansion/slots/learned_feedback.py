"""Make the teacher data, train the two parts of learned feedback apart, and judge them apart. No image is generated.

Order: ``lists`` (GPU), ``audit`` (CPU), then a reader answers the questions of ``sample.json`` in ``read.json``,
``accept`` (CPU), ``run`` (GPU: teacher states, selection, construction, evaluation), ``judge`` and ``report`` (CPU).
``plan`` prints counts and exposures without a model. Both GPU commands stop at their time limit, which also counts
earlier processes of the same command, keep what is complete, and continue from it. All model files must be local.
Protocol: ``docs/experiments/krea2-learned-feedback.md``. Design: ``docs/architecture/learned-feedback.md``.
"""

from __future__ import annotations

import time

STARTED = time.monotonic()

import argparse  # noqa: E402
import atexit  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import platform  # noqa: E402
import sys  # noqa: E402
from collections import Counter, defaultdict  # noqa: E402
from collections.abc import Callable, Collection, Mapping, Sequence  # noqa: E402
from dataclasses import asdict, dataclass, fields  # noqa: E402
from importlib import metadata  # noqa: E402
from pathlib import Path  # noqa: E402

import torch  # noqa: E402

from semantic_expansion import contract, generate  # noqa: E402
from semantic_expansion.backends import krea2  # noqa: E402
from semantic_expansion.slots import alignment, controls, density, feedback, inventory, loop, selection, supervision, teacher, train, transfer  # noqa: E402

PLAN = contract.ROOT / "experiments" / "learned-feedback.json"
YES, NO = ("Yes", "yes"), ("No", "no")
CHECK_HEAD = teacher.USER + "Does a name stand for one specific kind of thing that belongs to a category? Answer with yes or no.\nCategory:"
QUESTIONS = {
    "member": feedback.QUESTIONS["member"],
    "ends": 'Category: {p}. The text above ends with the name of one member of this category. Write this name again. If it ends without a name, answer "none".',
}
# The run does not start with data below these values.
NEEDED = {"train": 1000, "test": 48}
CHECK_EVERY = 20
SPEED = (20, 60)  # steps of the constructor between which its speed is measured
ARMS = ("trained", "other prompt", "one seed", "untrained")
TALLIED = ("clear", "valid", "kinds", "effective", "largest", "new")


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
    levels: tuple[int, ...] = (6, 12, 24)  # the smallest number that keeps the training kinds
    keeps: float = 0.9  # share of training kinds that stay clear and right after coding
    entries: int = 64
    sizes: tuple[int, ...] = (512,)  # smaller numbers of training categories, beside all of them
    select_steps: int = 4000
    select_minutes: float = 7.0  # for all arms together. A slow device lowers the steps of all arms alike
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


class OutOfTime(Exception):
    """The time limit is reached. Everything that is complete stays on disk."""


class Clock(transfer.Budget):
    """The time of one command, together with its earlier processes. Loading and imports count."""

    def __init__(self, file: Path, stage: str, minutes: float, reserve: float):
        self.file, self.stage, self.written = file, stage, 0.0
        self.earlier = json.loads(file.read_text()).get(stage, 0.0) if file.exists() else 0.0
        super().__init__(minutes, STARTED - self.earlier, reserve)
        atexit.register(self.write)

    def write(self) -> None:
        if self.file.parent.exists():
            known = json.loads(self.file.read_text()) if self.file.exists() else {}
            self.file.write_text(json.dumps(known | {self.stage: round(self.elapsed(), 1)}))
            self.written = self.clock()

    def left(self, reserve: float = 0.0) -> float:
        return self.end - self.clock() - reserve

    def need(self, seconds: float = 0.0) -> None:
        """Stop here if ``seconds`` more would pass the limit."""
        if self.clock() - self.written > 5:
            self.write()
        if self.left() < seconds:
            raise OutOfTime


# Text of the frozen encoder, used offline


def text_cache(layers: int, room: int):
    """Keys and values of one batch in buffers of a fixed length.

    A cache that appends gives every step tensors of a new size. The allocator then keeps old blocks of all sizes, and
    they fill the memory. Here a layer returns its buffer up to a multiple of ``BLOCK``, so few sizes occur. The mask of
    ``Writer`` hides the places that hold nothing yet.
    """
    from transformers.cache_utils import Cache, DynamicLayer

    class Room(DynamicLayer):
        used = 0

        def lazy_initialization(self, keys, values) -> None:
            self.device, self.is_initialized = keys.device, True
            self.keys, self.values = (x.new_zeros(*x.shape[:2], room, x.shape[3]) for x in (keys, values))

        def update(self, keys, values, *args, **kwargs):
            if not self.is_initialized:
                self.lazy_initialization(keys, values)
            end = self.used + keys.shape[2]
            self.keys[:, :, self.used : end], self.values[:, :, self.used : end] = keys, values
            self.used = end
            return self.keys[:, :, : blocks(end)], self.values[:, :, : blocks(end)]

        def get_seq_length(self) -> int:
            return self.used

    return Cache(layers=[Room() for _ in range(layers)])


BLOCK = 32


def blocks(length: int) -> int:
    return -(-length // BLOCK) * BLOCK


class Writer:
    """Continue many texts at once. A row can also hold input vectors, so a question can stand after generated rows."""

    def __init__(self, encoder: train.Encoder, need: Callable[[], None] = lambda: None):
        """``need`` is called often and may raise ``OutOfTime``."""
        self.encoder, self.model, self.table, self.need = encoder, encoder.model, encoder.model.embed_tokens.weight.detach(), need

    def embed(self, text: str) -> torch.Tensor:
        return self.table[list(self.encoder.tokenizer(text).input_ids)]

    @torch.no_grad()
    def __call__(self, rows: Sequence[torch.Tensor], steps: int, end: str = "<|im_end|>", heat: float = 0.0, seed: int = 0, batch: int = 384, copies: int = 1) -> list[str]:
        """``copies`` answers stand together for each row. The row itself is read once."""
        out, order = [""] * (len(rows) * copies), sorted(range(len(rows)), key=lambda i: len(rows[i]))
        stop, g = set(self.encoder.tokenizer(end).input_ids[:1]), torch.Generator(self.table.device).manual_seed(seed)
        words = self.table.float().T
        for first in range(0, len(order), batch):
            part = order[first : first + batch]
            longest = max(len(rows[i]) for i in part)
            x = torch.stack([torch.cat([self.table[:1].expand(longest - len(rows[i]), -1), rows[i].to(self.table)]) for i in part])
            mask = torch.tensor([[0] * (longest - len(rows[i])) + [1] * len(rows[i]) for i in part], device=x.device)
            room = blocks(longest + steps)
            # What each new token may read: all real tokens before it. A padded row reads only itself, and nothing reads it.
            real = torch.nn.functional.pad(mask.bool(), (0, room - longest), value=True)[:, None, None]
            first_mask = real[..., : blocks(longest)] & torch.ones(longest, blocks(longest), dtype=torch.bool, device=x.device).tril()
            first_mask = first_mask | torch.eye(longest, blocks(longest), dtype=torch.bool, device=x.device)
            cache, feed, chosen, open_ = text_cache(len(self.model.layers), room), {"inputs_embeds": x}, [], torch.ones(len(part) * copies, dtype=torch.bool, device=x.device)
            for step in range(steps):
                if step % 16 == 0:
                    self.need()
                places = (mask.cumsum(1) - 1).clamp_min(0)[:, -(longest if not step else 1) :]
                now = longest + step
                seen = first_mask if not step else real[..., : blocks(now)] & (torch.arange(blocks(now), device=x.device) < now)
                state = self.model(**feed, attention_mask=seen, position_ids=places, past_key_values=cache, use_cache=True).last_hidden_state[:, -1]
                if not step and copies > 1:
                    state, mask, real = (v.repeat_interleave(copies, 0) for v in (state, mask, real))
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

    def __init__(self, encoder: train.Encoder, batch: int = 384, need: Callable[[], None] = lambda: None):
        self.encoder, self.batch, self.need = encoder, batch, need
        self.second = loop.SecondPass(encoder, prefix=CHECK_HEAD, whole=True)
        first = lambda words: [list(encoder.tokenizer(w).input_ids)[0] for w in words]  # noqa: E731
        self.yes, self.no = first(YES), first(NO)

    @torch.no_grad()
    def __call__(self, pairs: Sequence[tuple[str, str]]) -> dict[tuple[str, str], float]:
        s, out, rows = self.second, {}, sorted(set(pairs))
        for k in range(0, len(rows), self.batch):
            self.need()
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


def lists(args, encoder: train.Encoder, settings: Settings, clock: Clock, log: Callable[[str], None]) -> None:
    """Categories, members, narrower requests with drawn answers, and the encoder's own check of every relation.

    Categories are handled in the order of a hash. If the time is short, whole categories are missing, in all domains alike.
    """
    write, where = Writer(encoder, clock.need), teacher.domains()
    keep = lambda name, make: json.loads((args.out / name).read_text()) if (args.out / name).exists() else make()  # noqa: E731
    save = lambda name, data: (args.out / name).write_text(json.dumps(data))  # noqa: E731
    texts = keep("categories.json", lambda: write([write.embed(teacher.CATEGORIES.format(d=d)) for d in where], 400))
    save("categories.json", texts)
    raw = categories_and_members(args, write, where, texts, keep("raw.json", dict), lambda data: save("raw.json", data), log)
    where_from = {p: names for by in raw.values() for p, names in by.items()}
    order = sorted(where_from, key=lambda p: teacher.share("lists/" + p))
    # Near and far categories never train, so nobody reads requests for them.
    asked = [p for p in order for d in (next(d for d, by in raw.items() if p in by),) if teacher.split_of(teacher.Entry(d, p, []), where.get(d, "train")) in ("train", "dev")]
    choices, size = keep("choices.json", dict), 256
    for k in range(0, len(asked), size):
        if part := [p for p in asked[k : k + size] if p not in choices]:
            if clock.left(60 * args.check_minutes) < 0:
                log(f"answers stopped after {len(choices)} of {len(asked)} categories")
                break
            found = requests_and_choices(write, {p: where_from[p] for p in part}, settings, k)
            choices |= {p: found.get(p, {}) for p in part}
            save("choices.json", choices)
            log(f"answers of {min(k + size, len(asked))} of {len(asked)} categories written")
    member = Member(encoder, need=clock.need)
    known = member([(p.category, p.name) for p in (*supervision.pairs(), *supervision.groups())])
    save("controls.json", [[p, n, s] for (p, n), s in known.items()])
    waiting = set(asked) - set(choices)
    used = [p for p in order if p not in waiting]
    scores: dict[tuple[str, str], float] = {}
    for k in range(0, len(used), size):
        scores |= member([(p, n) for p in used[k : k + size] for n in (*where_from[p], *(x for found in choices.get(p, {}).values() for x in found))])
        save("belongs.json", [[p, n, round(s, 3)] for (p, n), s in scores.items()])
    log("members checked")
    # The same question with the narrower request in place of the category. It is used only if it is complete.
    # Every answer of an established inventory is asked, because the scores remove nothing there.
    established = (args.out / "inventories.json").exists()
    limit = float("-inf") if established else supervision.member_check(known, supervision.pairs())["limit"]
    fits: dict[tuple[str, str], float] = {}
    for k in range(0, len(used), size):
        fits |= member([(text, n) for p in used[k : k + size] for text, found in choices.get(p, {}).items() for n in found if scores[p, n] >= limit])
    save("fits.json", [[t, n, round(s, 3)] for (t, n), s in fits.items()])
    log("answers checked against their requests")


def categories_and_members(args, write: Writer, where: Mapping[str, str], texts: Sequence[str], known: Mapping, save: Callable[[dict], None], log: Callable[[str], None]) -> dict:
    """Members of every category in ``texts``. ``known`` holds what an earlier process wrote."""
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
    raw: dict = defaultdict(dict, known)
    jobs, size = [(d, p) for d, p in jobs if p not in raw.get(d, ())], 512
    for k in range(0, len(jobs), size):
        for (d, p), t in zip(jobs[k : k + size], write([write.embed(teacher.MEMBERS.format(p=p)) for _, p in jobs[k : k + size]], 160)):
            raw[d][p] = teacher.lines(t)[:24]
        save(raw)
        log(f"members of {min(k + size, len(jobs))} of {len(jobs)} categories written")
    return raw


def requests_and_choices(write: Writer, where_from: Mapping[str, Sequence[str]], settings: Settings, seed: int = 0) -> dict:
    """Narrower requests, and what the encoder itself chooses for each of them. They vary the context of the choice."""
    prompts, texts = list(where_from), []
    for p, t in zip(prompts, write([write.embed(teacher.VARIANTS.format(p=p, n=settings.requests + 2)) for p in prompts], 20 * (settings.requests + 2))):
        good = dict.fromkeys(v for x in teacher.lines(t) if (v := teacher.request(x, p, where_from[p])))
        texts += [(p, v) for v in list(good)[: settings.requests]]
    given = [feedback.clean(t) for t in write([write.embed(teacher.CHOICE.format(p=v)) for _, v in texts], 8, heat=1.0, seed=17 + seed, batch=192, copies=settings.answers)]
    choices: dict = defaultdict(dict)
    for i, (p, v) in enumerate(texts):
        choices[p][v] = [n for n in dict.fromkeys(given[i * settings.answers : (i + 1) * settings.answers]) if n]
    return choices


def audit(args, tokenizer) -> dict:
    read = lambda name: json.loads((args.out / name).read_text())  # noqa: E731
    table = lambda name: {(p, n): s for p, n, s in read(name)}  # noqa: E731
    controls = table("controls.json")
    checked = supervision.member_check(controls, supervision.pairs())
    if all((p.category, p.name) in controls for p in supervision.groups()):
        checked["harder groups"] = supervision.group_check(controls, checked["limit"])
    count = lambda p, n: len(tokenizer(f"{p}, {n}").input_ids) - len(tokenizer(f"{p},").input_ids)  # noqa: E731
    old = inventory.load()[0]
    hierarchies = [json.loads(p.read_text("utf-8")) for p in sorted((contract.ROOT / "concepts").glob("*.json"))]
    before = [c.prompt for part in ("near", "far") for c in old[part]]
    fits = table("fits.json") if (args.out / "fits.json").exists() else None
    # Names of the replacement text are established before the encoder sees them. Its scores are reported and remove nothing.
    established = (args.out / "inventories.json").exists()
    entries, report = teacher.audit(read("raw.json"), table("belongs.json"), hierarchies, count, before, float("-inf") if established else checked["limit"], read("choices.json"), None if established else fits, 2 if established else 1)
    report |= {"member check": checked, "answers were checked against their requests": fits is not None, "the encoder removed names": not established}
    size = {k: v["categories"] for k, v in report["splits"].items()}
    report["ready"] = {
        "training categories": size["train"] >= NEEDED["train"], "near categories": size["near"] >= NEEDED["test"], "far categories": size["far"] >= NEEDED["test"],
        "member check": checked["passed"],
    }  # fmt: skip
    (args.out / "entries.json").write_text(json.dumps(teacher.dump(entries), indent=1))
    (args.out / "audit.json").write_text(json.dumps(report, indent=1))
    (args.out / "sample.json").write_text(json.dumps(supervision.sample(entries, teacher.share), indent=1))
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


def read_states(encoder: train.Encoder, entries: list[teacher.Entry], log: Callable[[str], None], need: Callable[[], None] = lambda: None, batch: int = 384) -> States:
    second, place = loop.SecondPass(encoder), loop.Place(encoder)
    # Only training categories read their drawn kinds. The lists of the others stay as they are.
    pairs = [(i, n) for i, e in enumerate(entries) for n in (*e.names, *(e.drawn if e.split == "train" else ()))]
    where = {x: k for k, x in enumerate(pairs)}
    category = torch.tensor([i for i, _ in pairs])
    texts = [w for e in entries for w in wordings(e.prompt)]

    def expect(texts: Sequence[str]) -> list[torch.Tensor]:
        out = []
        for k in range(0, len(texts), batch):
            need()
            out.append(place(texts[k : k + batch]).cpu())
        return out

    expected = torch.cat(expect(texts)).unflatten(0, (len(entries), -1))
    asked = [(i, text, [where[i, n] for n in names if n not in e.withheld and (i, n) in where]) for i, e in enumerate(entries) if e.split in ("train", "dev") for text, names in e.requests]
    asked = [x for x in asked if x[2]]
    read = expect([t for _, t, _ in asked])
    log("expectations read")

    def names(form: int, rows: Sequence[int]):
        parts = []
        for k in range(0, len(rows), batch):
            need()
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


def start_constructor(settings: Settings, second: loop.SecondPass, codes: loop.Codes, s: States, size: int | None = None) -> loop.Constructor:
    """``size`` replaces the width of the input. Every other weight then starts as with the ordinary width."""
    torch.manual_seed(settings.seed)
    ids = {t for e in s.entries if e.split == "train" for n in [n for n in e.names if n not in e.withheld][:4] for t in second.own_ids(f"{e.prompt}, {n}")}
    words = second.table[sorted(ids)].float()
    make = lambda size: loop.Constructor(size, second.table.shape[1], words.mean(0).cpu(), float(words.norm(dim=-1).median()), settings.rows, settings.form)  # noqa: E731
    module = make(codes.basis.shape[1])
    if size is not None and size != codes.basis.shape[1]:
        wide, first = make(size), ("body.0.weight", "body.0.bias")
        wide.load_state_dict({k: wide.state_dict()[k] if k in first else v for k, v in module.state_dict().items()})
        module = wide
    return module.to(second.device)


def construct(settings: Settings, second: loop.SecondPass, codes: loop.Codes, s: States, file: Path, left: Callable[[], float], log: Callable[[str], None], record: Callable[[dict], None], inputs: torch.Tensor | None = None, look: Callable[[loop.Constructor, int], None] | None = None) -> loop.Constructor:
    """Train the constructor behind the frozen second pass. The intended name is known here, so nothing is selected.

    ``left`` gives the seconds for this training. After the first steps, their speed sets the number of steps once, so
    that the learning rate also ends on time.

    ``inputs`` replaces the codes by other vectors of unit length, one for each name. The batches, their order and the
    length of the noise stay exactly those of the codes. ``look`` sees the module every 200 steps and must not draw from
    the generators of the training.
    """
    module, device = start_constructor(settings, second, codes, s, None if inputs is None else inputs.shape[1]), second.device
    plan = {"steps": settings.steps}
    optimizer = torch.optim.AdamW(module.parameters(), settings.rate, weight_decay=0.01)
    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda i: min((i + 1) / 50, 0.5 * (1 + math.cos(math.pi * min(i / plan["steps"], 1))) + 0.01))
    g, other, first = torch.Generator().manual_seed(settings.seed), torch.Generator().manual_seed(settings.seed + 1), 0
    if file.exists():
        state = torch.load(file, weights_only=True, map_location=device)
        if state["settings"] != asdict(settings):
            raise ValueError("the saved constructor belongs to other settings")
        module.load_state_dict(state["module"])
        optimizer.load_state_dict(state["optimizer"])
        schedule.load_state_dict(state["schedule"])
        g.set_state(state["batches"].cpu())
        if "noise" in state:
            other.set_state(state["noise"].cpu())
        first, plan["steps"] = state["step"], state["steps"]
    members = defaultdict(list)
    for i, (c, u) in enumerate(zip(s.category.tolist(), s.used.tolist())):
        if u:
            members[c].append(i)
    usable = [torch.tensor(members[c]) for c in s.of("train") if len(members[c]) >= 2]
    all_codes = codes(loop.Codes.pool(s.states.float(), s.counts)).to(device)
    given = all_codes if inputs is None else inputs.to(device)
    states, closing = s.states.to(device), s.closing.to(device)
    numbers = {k: i for i, k in enumerate(dict.fromkeys(s.keys))}
    number = torch.tensor([numbers[k] for k in s.keys])
    save = lambda step: torch.save({"settings": asdict(settings), "module": module.state_dict(), "optimizer": optimizer.state_dict(), "schedule": schedule.state_dict(), "batches": g.get_state(), "noise": other.get_state(), "step": step, "steps": plan["steps"]}, file)  # noqa: E731
    began, step = time.monotonic(), first
    while step < plan["steps"]:
        if step == SPEED[1] and first <= SPEED[0]:
            each = (time.monotonic() - warm) / (SPEED[1] - SPEED[0])
            plan["steps"] = max(min(settings.steps, step + int(left() / each)), step)
            log(f"construction needs {each:.3f} s for a step and gets {plan['steps']} steps")
        if step == SPEED[0]:
            warm = time.monotonic()
        if step % CHECK_EVERY == 0 and left() < 0:
            save(step)
            log(f"construction stopped at step {step} of {plan['steps']}: the time limit is near")
            break
        rows = batch_of(s, settings, usable, g)
        code = given[rows.to(device)]
        # The noise has a chosen length relative to the code, in a random direction.
        side = torch.randn(len(rows), all_codes.shape[1], generator=g)
        if inputs is not None:
            side = torch.randn(code.shape, generator=other)
        side = selection.unit(side).to(device)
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
        step += 1
        if step % 20 == 1 or step == plan["steps"]:
            record({"part": "construction", "step": step, **{k: float(v.detach()) for k, v in parts.items()}, "gradient": float(norm), "seconds": round(time.monotonic() - began, 1)})
        if step % 200 == 0 or step == plan["steps"]:
            save(step)
            log(f"construction step {step} of {plan['steps']}")
            if look:
                look(module, step)
    return module.eval()


def contexts_of(s: States, chosen: Sequence[int], requests: bool, kinds: Collection[str] | None = None) -> tuple[torch.Tensor, list[torch.Tensor]]:
    """Every wording of a category with all its listed kinds, and every narrower request with its own kinds.

    Only kinds that training sees count, also for other categories. The loss on dev categories therefore measures one
    thing: does the selector give a new prompt the *trained* kinds that fit it? It says nothing about kinds that never
    train, and a category without a trained kind has no part in it. ``kinds`` replaces the set for a description of these.
    """
    known = {k for k, u in zip(s.keys, s.used.tolist()) if u} if kinds is None else kinds
    states, rows, members = [], [], defaultdict(list)
    for i, c in enumerate(s.category.tolist()):
        members[c].append(i)
    for c in chosen:
        listed, hidden = {teacher.key(n) for n in s.entries[c].names}, set(s.entries[c].withheld)
        own = [i for i in members[c] if s.keys[i] in listed and s.keys[i] in known and s.names[i] not in hidden]
        states.append(s.place[c])
        rows += [torch.tensor(own)] * len(s.place[c])
    if requests and len(s.asked):
        mine = torch.isin(s.source, torch.tensor(list(chosen)))
        states.append(s.asked[mine])
        rows += [torch.tensor([k for k in s.given[i] if s.keys[k] in known], dtype=torch.long) for i in mine.nonzero()[:, 0].tolist()]
    full = [i for i, r in enumerate(rows) if len(r)]
    return torch.cat(states)[full], [rows[i] for i in full]


@dataclass
class Watched:
    """Contexts of one group of dev relations. They describe a training and never choose its weights."""

    states: torch.Tensor
    rows: list[torch.Tensor]
    categories: int


def watch(s: States, held: Sequence[int]) -> dict[str, Watched]:
    """Dev relations by what training knows: trained kinds, new kinds, and the categories without any trained kind.

    The contexts of a category stand together, so half of the list further is another category.
    """
    known = {k for k, u in zip(s.keys, s.used.tolist()) if u}
    new = set(s.keys) - known
    without = [c for c in held if not known & {teacher.key(n) for n in s.entries[c].names}]
    out = {}
    for name, part, kinds in (("trained kinds", held, known), ("new kinds", held, new), ("categories without a trained kind", without, new)):
        found = [x for x in (contexts_of(s, [c], True, kinds) for c in part) if x[1]]
        if found:
            out[name] = Watched(torch.cat([x for x, _ in found]), [r for _, rows in found for r in rows], len(found))
    return out


def select(settings: Settings, s: States, codes: torch.Tensor, relative: loop.Relative, chosen: Sequence[int], held: Sequence[int], steps: int, seed: int, requests: bool = True, blind: bool = False, again: bool = True, levels: int = 6, need: Callable[[], None] = lambda: None, watched: Mapping[str, Watched] | None = None, keep: dict | None = None) -> tuple[selection.DiscreteSelector, dict]:
    """Learn to choose a kind that fits the context, only from stored states. The encoder does not run.

    The code entries and the centre are the same for all prompts. A list of one category therefore gets no own output.
    Longer training stores the contexts and loses kinds. If the loss on the ``held`` categories was lowest before the last
    look, a second training with this number of steps follows. It ends with a small rate, and the better weights stay.
    ``watched`` groups are only recorded. ``keep`` receives the best weights of every training, also of the one that loses.
    """
    began = time.monotonic()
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
    book = selection.Codebook(codes.shape[1], levels, settings.entries).to(device).fit(known - middle, torch.Generator(device).manual_seed(seed))
    entries = torch.cat([book.write(x - middle) for x in codes.split(4096)])
    context = torch.cat([relative(x.to(device)) for x in states.split(4096)])
    model = selection.DiscreteSelector(context.shape[-1], book, settings.width, settings.dropout, middle).to(device)
    if blind:
        # A zero input gives these weights no gradient. At zero they also ignore the prompts of the evaluation.
        torch.nn.init.zeros_(model.read[0].weight)
    optimizer = torch.optim.AdamW(model.parameters(), settings.select_rate, weight_decay=0.05, fused=device.type == "cuda")
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, 3 * settings.select_rate, steps)
    other, right = contexts_of(s, held, True) if held else (None, [])
    if right:
        # The same contexts and kinds judge every arm.
        some = torch.randperm(len(right), generator=torch.Generator().manual_seed(3))[:2048]
        other, kinds = relative(other[some].to(device)), pick(*table([right[i] for i in some.tolist()]), torch.Generator().manual_seed(4))
        other = torch.zeros_like(other) if blind else other
        best = selection.Best(model, lambda m: m.loss(other, codes[kinds], torch.ones(kinds.shape, device=device), entries[kinds]))
    views = {}
    for name, w in (watched or {}).items():
        x, kinds_seen = relative(w.states.to(device)), pick(*table(w.rows), torch.Generator().manual_seed(4))
        views[name] = (torch.zeros_like(x) if blind else x, kinds_seen)

    @torch.no_grad()
    def describe() -> dict:
        """The loss of each group after its own prompt, and after the prompt of another category."""
        model.eval()
        loss = lambda x, k: round(float(model.loss(x, codes[k], torch.ones(k.shape, device=device), entries[k])), 4)  # noqa: E731
        out = {name: [loss(x, k), loss(x.roll(len(x) // 2, 0), k)] for name, (x, k) in views.items()}
        model.train()
        return out

    every, (choices, count) = max(steps // 25, 1), table(rows)
    numbers = {k: i for i, k in enumerate(dict.fromkeys(s.keys))}
    weight: Counter = Counter()
    for r in rows:
        weight.update({numbers[s.keys[i]]: 1 / len(r) for i in r.tolist()})
    even = torch.tensor(list(weight.values()), dtype=torch.float64) / len(rows)
    # What this arm really saw. Two arms with equal steps can differ in all of these.
    data = {"steps": steps, "draws": steps * settings.select_batch * settings.targets, "categories": len(chosen), "contexts": len(rows), "narrower requests": len(rows) - 3 * len(chosen) if requests else 0,
            "different kinds": len(weight), "effective kinds": round(float((-(even * even.log()).sum()).exp()), 1), "contexts drawn for each category": round(steps * settings.select_batch / len(chosen), 1),
            "draws of each kind": round(steps * settings.select_batch * settings.targets / len(weight), 1), "draws of each context": round(steps * settings.select_batch / len(rows), 1)}  # fmt: skip
    if views:
        data["described groups"] = {name: {"categories": w.categories, "contexts": len(w.rows)} for name, w in watched.items()}
    looks, total, norms, highest = [], torch.zeros((), device=device), torch.zeros((), device=device), torch.zeros((), device=device)
    for step in range(steps):
        c = torch.randint(len(rows), (settings.select_batch,), generator=g)
        kind = pick(choices[c], count[c], g)
        x = context[c.to(device)]
        optimizer.zero_grad(set_to_none=True)
        loss = model.loss(torch.zeros_like(x) if blind else x, codes[kind], torch.ones(kind.shape, device=device), entries[kind])
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        total, norms, highest = total + loss.detach(), norms + norm, torch.maximum(highest, norm)
        optimizer.step()
        schedule.step()
        if (step + 1) % every == 0:
            need()
            if right:
                best.look(step + 1)
            values = [round(float(v), 4) for v in (total / every, norms / every, highest)]
            if not all(map(math.isfinite, values)):
                raise FloatingPointError(f"the training of the selector gave a value that is not finite at step {step + 1}")
            looks.append({"step": step + 1, "training loss": values[0], "gradient": values[1], "largest gradient": values[2], **describe()})
            total, norms, highest = torch.zeros_like(total), torch.zeros_like(norms), torch.zeros_like(highest)
    data |= {"course": looks, "seconds": round(time.monotonic() - began, 2)}
    if keep is not None:
        keep["first training" if again else "second training"] = {k: v.detach().cpu().clone() for k, v in (best.weights if right and best.weights else model.state_dict()).items()}
    if not right:
        return model.eval(), {**data, "taken": steps, "updates in total": steps}
    first = {**data, "taken": best.step, "updates in total": steps, "loss on dev": best.curve}
    if again and best.step < best.curve[-1][0]:
        shorter, second = select(settings, s, codes, relative, chosen, held, best.step, seed, requests, blind, False, levels, need, watched, keep)
        first["updates in total"] += best.step
        if second["loss"] < best.value:
            return shorter, {**first, "taken": second["taken"], "second training": second}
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
        self.margin = self.code_margin = 0.7

    def _short(self, codes: torch.Tensor) -> torch.Tensor:
        """The best row of each of the nearest kinds. Many categories can share a kind, so rows alone could be one kind."""
        near = codes.to(self.device) @ self.table.T
        packed = ((near.double() + 2) * 1e9).long() * len(self.table) + torch.arange(len(self.table), device=self.device)
        kinds = int(self.number.max()) + 1
        best = torch.zeros(len(near), kinds, dtype=torch.long, device=self.device).scatter_reduce_(1, self.number.expand(len(near), -1), packed, "amax", include_self=False)
        return best.topk(min(self.short, kinds), 1).values % len(self.table)

    def read_codes(self, codes: torch.Tensor) -> dict[str, torch.Tensor]:
        """The nearest kind in the space of codes, without rows and without the encoder."""
        return density.nearest(codes.to(self.device), self.table, self.number)

    @torch.no_grad()
    def read(self, states: torch.Tensor, counts: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        """Nearest kind, its distance, and the distance of the nearest other kind. The codes give a short list first."""
        counts = torch.full((len(states),), states.shape[1]) if counts is None else counts
        out = defaultdict(list)
        for x, n in zip(states.split(512), counts.split(512)):
            near = self._short(self.codes(loop.Codes.pool(x.cpu(), n)))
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

    def clear(self, found: Mapping[str, torch.Tensor], margin: float | None = None) -> torch.Tensor:
        return found["distance"] <= (self.margin if margin is None else margin) * found["other"]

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
        # The same rule in the space of codes. A code of a choice is judged with it before any row is written.
        code = self.read_codes(self.codes(loop.Codes.pool(self.s.again[torch.searchsorted(self.s.again_rows, rows)].float(), self.s.counts[rows])))
        alike = self.number[code["kind"]] == self.number[rows.to(self.device)]
        self.code_margin = min(float(ratio(code)[alike].quantile(0.95)), highest) if alike.any() else highest
        own = {"code_margin": self.code_margin, "code_names_clear_and_right": float((self.clear(code, self.code_margin) & alike).float().mean())}
        return {**own, "margin": self.margin, "names_clear_and_right": float((self.clear(real) & same).float().mean()), "blends_clear": {str(k): float(self.clear(f).float().mean()) for k, f in false.items()}}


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
    """Judge both parts. Every single answer is kept in ``answers``, so that later questions need no model."""

    def __init__(self, settings: Settings, second: loop.SecondPass, bank: Bank, member: Callable, known: set[str], need: Callable[[], None] = lambda: None):
        self.settings, self.second, self.bank, self.member, self.known, self.s, self.need = settings, second, bank, member, known, bank.s, need
        self.listed = [{teacher.key(n) for n in e.names} for e in self.s.entries]
        self.scores: dict[tuple[str, str], float] = {}
        self.answers: list[dict] = []
        self.member_limit, self.temperature = 0.0, 1.0

    def belongs(self, pairs: Sequence[tuple[str, str]]) -> list[bool]:
        if new := sorted(set(pairs) - set(self.scores)):
            self.scores |= self.member(new)
        return [self.scores[p] >= self.member_limit for p in pairs]

    @torch.no_grad()
    def render(self, module: loop.Constructor, codes: torch.Tensor, categories: Sequence[int], form: int = 0, batch: int = 256) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """States, rows and closing states for one code each, after the prompt of its category."""
        states, rows, closing = [], [], []
        for k in range(0, len(codes), batch):
            self.need()
            prompts = self.second.read([f"{wordings(self.s.entries[c].prompt)[form]}," for c in categories[k : k + batch]])
            rows.append(module(codes[k : k + batch], second=self.second, prompts=prompts))
            made, after = self.second(prompts, rows[-1])
            states.append(made)
            closing.append(after)
        return torch.cat(states), torch.cat(rows), torch.cat(closing)

    def kinds(self, found: Mapping[str, torch.Tensor], categories: Sequence[int], margin: float) -> list[dict]:
        """Name every state or code by its nearest kind, and ask if this kind belongs to the category of the prompt."""
        clear, kind, ratio = self.bank.clear(found, margin).tolist(), found["kind"].tolist(), (found["distance"] / found["other"]).tolist()
        listed = [self.s.keys[k] in self.listed[c] for c, k in zip(categories, kind)]
        asked = iter(self.belongs([(self.s.entries[c].prompt, self.s.names[k]) for c, k, ok in zip(categories, kind, listed) if not ok]))
        # ``near`` ignores clarity. A high value with few clear kinds means the right category and an imprecise choice.
        near = [ok or next(asked) for ok in listed]
        return [{"category": c, "kind": self.s.keys[k], "clear": ok, "ratio": round(q, 4), "listed": own, "near": n, "valid": ok and n}
                for c, k, ok, q, own, n in zip(categories, kind, clear, ratio, listed, near)]  # fmt: skip

    def tallies(self, found: list[dict], chosen: Sequence[int], where: Mapping) -> dict:
        n, out = self.settings.seeds, {}
        for i, c in enumerate(chosen):
            part = found[i * n : (i + 1) * n]
            out[self.s.entries[c].prompt] = tally([r["kind"] if r["clear"] else None for r in part], [r["valid"] for r in part], self.known) | {"near": sum(r["near"] for r in part) / n}
        self.answers += [{**where, "seed": i % n, **r} for i, r in enumerate(found)]
        return out

    def construction(self, module: loop.Constructor, untrained: loop.Constructor, rows: Sequence[int], form: int = 0) -> list[dict]:
        """Rebuild names from their own codes. The control gives the code of another name of the category."""
        s, table, g = self.s, self.bank.table, torch.Generator().manual_seed(5)
        members = {int(c): (s.category == c).nonzero()[:, 0].tolist() for c in s.category[torch.tensor(rows)].unique()}
        sibling = [next(j for j in (members[int(s.category[i])] * 2)[members[int(s.category[i])].index(i) + 1 :] if s.keys[j] != s.keys[i]) for i in rows]
        categories = s.category[torch.tensor(rows)].tolist()
        noise = selection.unit(torch.randn(len(rows), table.shape[1], generator=g)).to(table)
        usual = s.closing[torch.tensor(rows)].to(table.device).float()
        crowding = density.nearest(table[rows], table, self.bank.number, self.bank.number[rows])["other"].tolist()
        out = []
        for arm, m, codes in (("trained", module, table[rows]), ("sibling", module, table[sibling]), ("random code", module, noise), ("untrained", untrained, table[rows])):
            states, _, after = self.render(m, codes, categories, form)
            found = self.bank.read(states)
            clear, ratio = self.bank.clear(found).tolist(), (found["distance"] / found["other"]).tolist()
            closing = torch.nn.functional.cosine_similarity(after, usual, dim=-1).mean(1).tolist()
            for i, j, ok, k, d, q, end, near in zip(rows, sibling, clear, found["kind"].tolist(), found["distance"].tolist(), ratio, closing, crowding):
                out.append({"arm": arm, "category": int(s.category[i]), "name": s.keys[i], "seen": s.keys[i] in self.known, "tokens": int(s.counts[i]), "distance": d, "ratio": round(q, 4), "nearest": s.keys[k],
                            "closing": round(end, 4), "crowding": round(near, 4), "right": ok and s.keys[k] == s.keys[i], "sibling": ok and s.keys[k] == s.keys[j], "clear": ok})  # fmt: skip
        return out

    def drawn(self, selector: selection.DiscreteSelector, relative: loop.Relative, chosen: Sequence[int], arm: str, form: int, temperature: float) -> torch.Tensor:
        context = relative(self.s.place[list(chosen)][:, form].to(self.second.device))
        return draw(selector, context.roll(1, 0) if arm == "other prompt" else context, train.FIRST_EVALUATION_SEED, self.settings.seeds, arm == "one seed", temperature).flatten(0, 1)

    def in_codes(self, selector: selection.DiscreteSelector, relative: loop.Relative, chosen: Sequence[int], where: Mapping, arms: Sequence[str], temperature: float) -> dict:
        """The choice alone: the chosen code is compared with the codes of real names. No constructor is involved."""
        flat, out = [c for c in chosen for _ in range(self.settings.seeds)], {}
        for arm in arms:
            self.need()
            found = self.bank.read_codes(self.drawn(selector, relative, chosen, arm, 0, temperature))
            out[arm] = self.tallies(self.kinds(found, flat, self.bank.code_margin), chosen, {"space": "codes", "arm": arm, "form": 0, "temperature": temperature, **where})
        return out

    def selection(self, module: loop.Constructor, untrained: loop.Constructor, selector: selection.DiscreteSelector, relative: loop.Relative, chosen: Sequence[int], where: Mapping, arms: Sequence[str] = ARMS, form: int = 0) -> dict:
        flat, out = [c for c in chosen for _ in range(self.settings.seeds)], {}
        for arm in arms:
            codes = self.drawn(selector, relative, chosen, arm, form, self.temperature)
            states = self.render(untrained if arm == "untrained" else module, codes, flat, form)[0]
            found = self.kinds(self.bank.read(states), flat, self.bank.margin)
            # Does the code that the second pass shows still agree with the chosen code?
            back = self.bank.codes(loop.Codes.pool(states.cpu(), torch.full((len(states),), states.shape[1]))).to(codes)
            for row, a in zip(found, (back * codes).sum(-1).tolist()):
                row["agreement"] = round(a, 4)
            spread = selection.gap(back.unflatten(0, (len(chosen), -1)), back.unflatten(0, (len(chosen), -1)))
            out[arm] = self.tallies(found, chosen, {"space": "states", "arm": arm, "form": form, "temperature": self.temperature, **where})
            for i, c in enumerate(chosen):
                # Do two seeds with the same nearest kind differ less than two seeds with different kinds?
                names = [r["kind"] for r in found[i * self.settings.seeds : (i + 1) * self.settings.seeds]]
                same = torch.tensor([[a == b for b in names] for a in names], device=spread.device)
                pairs = ~torch.eye(len(names), dtype=torch.bool, device=spread.device)
                mean = lambda m: round(float(spread[i][m & pairs].mean()), 4) if (m & pairs).any() else None  # noqa: B023, E731
                out[arm][self.s.entries[c].prompt] |= {"distance of equal kinds": mean(same), "distance of different kinds": mean(~same)}
        return out

    def temperature_for(self, judge: Callable[[float], Mapping]) -> dict:
        """A lower temperature gives clearer kinds and fewer of them. Only dev categories decide."""
        tried = {}
        for t in self.settings.temperatures:
            rows = judge(t).values()
            tried[t] = [sum(passes(r, self.settings) for r in rows), round(sum(r["valid"] * r["effective"] for r in rows) / len(rows), 3)]
        return {"chosen": max(tried, key=lambda t: (*tried[t], t)), "passing, and valid share times effective kinds": {str(t): v for t, v in tried.items()}}


@torch.no_grad()
def sampled_words(writer: Writer, s: States, chosen: Sequence[int], evaluation: Evaluation, seeds: int) -> dict:
    """What the frozen encoder itself says at the place, as text. This is a reference for the available choice, not a candidate."""
    texts = writer([writer.embed(writer.encoder.prefix + s.entries[c].prompt + loop.PLACE) for c in chosen for _ in range(seeds)], 8, heat=1.0, seed=11)
    names = [feedback.clean(t) for t in texts]
    pairs = [(s.entries[c].prompt, n) for c, n in zip((c for c in chosen for _ in range(seeds)), names)]
    score = dict(zip([p for p in pairs if p[1]], evaluation.belongs([p for p in pairs if p[1]])))
    evaluation.answers += [{"space": "encoder words", "category": c, "seed": k % seeds, "kind": teacher.key(n), "valid": bool(n) and score[p, n]} for k, (c, (p, n)) in enumerate(zip((c for c in chosen for _ in range(seeds)), pairs))]
    out = {}
    for i, c in enumerate(chosen):
        part = pairs[i * seeds : (i + 1) * seeds]
        out[s.entries[c].prompt] = tally([teacher.key(n) if n else None for _, n in part], [bool(n) and score[p, n] for p, n in part], evaluation.known)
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
    reader = "usable" if result.get("reader", {}).get("chosen") else "not usable"
    out: dict = {"reader": reader, "A construction": {}, "B and C selection": {}, "B and C selection in codes": {}}
    for part, rows in result.get("construction", {}).items():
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
    for where, name, split, arms in ((w, n, sp, a) for w, k in (("B and C selection", "selection"), ("B and C selection in codes", "selection in codes")) for n, x in result.get(k, {}).items() for sp, a in x.items()):
        votes = {arm: sum(passes(r, settings) for r in x.values()) for arm, x in arms.items()}
        count = len(arms["trained"])
        base = max(votes.get("other prompt", 0), votes.get("one seed", 0), votes.get("untrained", 0))
        means = {arm: {k: sum(r[k] for r in x.values()) / len(x) for k in TALLIED} for arm, x in arms.items()}
        out[where].setdefault(name, {})[split] = {"verdict": {"yes": "shown", "no": "not shown", "open": "undecided"}[controls.met(controls.Need(votes["trained"], count, 0.5, (base, count)))],
                                                                "categories_passing": votes, "categories": count, "means": means}  # fmt: skip
    largest = out["B and C selection"].get(result.get("main"), {})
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


MEMORY = 0.85  # share of the card. At this limit torch frees its unused blocks before the driver runs out


def load_encoder(args) -> train.Encoder:
    if torch.device(args.device).type == "cuda":
        torch.cuda.set_per_process_memory_fraction(MEMORY)
    text = krea2.TextEncoder.load(args.text_encoder, args.tokenizer, args.device)
    return train.Encoder(text, train.load_fusion(args.weights, args.device))


def transformers_version() -> str | None:
    try:
        return metadata.version("transformers")
    except metadata.PackageNotFoundError:
        return None


def runtime(encoder: train.Encoder, second: loop.SecondPass) -> dict:
    """What really runs. Read from the loaded objects and not from the settings."""
    cuda = second.device.type == "cuda"
    return {
        "device": torch.cuda.get_device_name() if cuda else "cpu", "software": {"python": platform.python_version(), "torch": torch.__version__, "cuda": torch.version.cuda, "transformers": transformers_version()}, "encoder precision": str(second.dtype), "fusion precision": str(next(encoder.fusion.parameters()).dtype),
        "encoder attention": second.model.config._attn_implementation, "sdpa kernels": {k: getattr(torch.backends.cuda, f"{k}_sdp_enabled")() for k in ("flash", "mem_efficient", "math")} if cuda else None,
        "trainable values in encoder and fusion": sum(p.numel() for m in (second.model, encoder.fusion) for p in m.parameters() if p.requires_grad),
        "fixed prompt length": second.longest, "activation checkpointing": second.save_memory,
    }  # fmt: skip


def compiled(second: loop.SecondPass, settings: Settings, prompts: Sequence[str]) -> dict:
    """Compile the layers, and compare one batch with the plain layers. A failure or a difference leaves the plain ones."""
    size, rows = settings.categories * settings.names, torch.randn(1, 1 if settings.form == "single" else settings.rows, second.table.shape[1], device=second.device, generator=torch.Generator(second.device).manual_seed(0))
    rows = selection.unit(rows).expand(size, -1, -1) * second.table.float().norm(dim=-1).median()
    batch = second.read((list(prompts) * size)[:size])

    def once() -> tuple[torch.Tensor, torch.Tensor]:
        x = rows.clone().requires_grad_()
        states = second(batch, x)[0]
        return states.detach(), torch.autograd.grad((states * states.detach().roll(1, -1)).sum(), x)[0]

    plain, began = once(), time.monotonic()
    try:
        second.compile()
        fast = once()
        near = [float(torch.nn.functional.cosine_similarity(a.flatten(), b.flatten(), dim=0)) for a, b in zip(plain, fast)]
        ok = min(near) > 0.999
        out = {"used": ok, "same states": near[0], "same gradients": near[1]}
    except Exception as error:  # noqa: BLE001 - any failure of the compiler has the same answer
        out = {"used": False, "error": f"{type(error).__name__}: {error}"[:500]}
    if not out["used"]:
        second.layers, second.fusion = second.plain, loop.fused
    return {**out, "seconds": round(time.monotonic() - began, 1)}


def choose_levels(settings: Settings, bank: Bank, rows: torch.Tensor) -> tuple[int, dict]:
    """The smallest number of code levels that keeps the training kinds apart. Only training kinds decide."""
    codes, own = bank.table[rows], bank.number[rows]
    middle, tried = codes.mean(0), {}
    for levels in settings.levels:
        book = selection.Codebook(codes.shape[1], levels, settings.entries).to(codes.device).fit(codes - middle, torch.Generator(codes.device).manual_seed(settings.seed))
        some = torch.randperm(len(rows), generator=torch.Generator().manual_seed(6))[:4000].to(codes.device)
        tried[str(levels)] = {"training kinds": density.kept(book, middle, codes[some], codes, own, own[some], bank.code_margin)}
        other = torch.tensor([not u for u in bank.s.used.tolist()], device=codes.device).nonzero()[:, 0][:4000]
        tried[str(levels)]["other kinds"] = density.kept(book, middle, bank.table[other], bank.table, bank.number, bank.number[other], bank.code_margin)
        if tried[str(levels)]["training kinds"]["clear_and_right"] >= settings.keeps:
            break
    return levels, {"chosen": levels, "tried": tried}


def run(args, settings: Settings) -> dict:
    out, clock = args.out, Clock(args.out / "time.json", "run", args.minutes, args.reserve)
    commit, changed = generate.code_state(contract.ROOT)
    timing: dict = {"commit": commit, "uncommitted_changes": changed, "torch": torch.__version__, "settings": asdict(settings), "limit_minutes": args.minutes, "stopped": None, "phases": {}}
    result: dict = {}

    def log(text: str) -> None:
        timing["phases"][text] = round(clock.elapsed(), 1)
        if torch.cuda.is_available():
            timing["peak_allocated_gb"], timing["peak_reserved_gb"] = (round(f() / 1e9, 2) for f in (torch.cuda.max_memory_allocated, torch.cuda.max_memory_reserved))
        (out / "run.json").write_text(json.dumps(timing, indent=1))
        (out / "result.json").write_text(json.dumps(result, indent=1))
        (out / "progress.txt").write_text(f"{clock.elapsed():.0f} s: {text}\n")
        clock.write()
        print(f"{clock.elapsed():.0f} s: {text}", flush=True)

    checked = json.loads((out / "audit.json").read_text())
    accepted = json.loads((out / "accepted.json").read_text()) if (out / "accepted.json").exists() else {"passed": False}
    if missing := [k for k, ok in (checked["ready"] | {"sample that a reader accepted": accepted["passed"]}).items() if not ok]:
        raise ValueError(f"the audit did not pass: {missing}")
    try:
        _run(args, settings, clock, checked, timing, result, log)
    except OutOfTime:
        timing["stopped"] = "the time limit"
    log("end")
    return result


def _run(args, settings: Settings, clock: Clock, checked: Mapping, timing: dict, result: dict, log: Callable[[str], None]) -> None:
    """Fill ``result`` step by step, so that a stop keeps everything before it."""
    out = args.out

    def record(row: dict) -> None:
        with (out / "curve.jsonl").open("a") as f:
            f.write(json.dumps(row) + "\n")

    encoder = load_encoder(args)
    log("loaded")
    file = out / "states.pt"
    if file.exists():
        s = load_states(file)
    else:
        s = read_states(encoder, teacher.load(json.loads((out / "entries.json").read_text())), log, clock.need)
        save_states(s, file)
        log("states saved")
    longest = max(len(train.Encoder.ids(encoder, f"{w},")) for e in s.entries for w in wordings(e.prompt)) - encoder.template
    second = loop.SecondPass(encoder, s.mean, s.std, longest=longest)
    timing["runtime"] = runtime(encoder, second)
    fitted = loop.Codes.fit(loop.Codes.pool(s.states.float(), s.counts)[s.used].to(second.device), s.category[s.used].to(second.device))
    codes = loop.Codes(fitted.mean.cpu(), fitted.basis.cpu())
    result["codes"] = code_check(s, codes)
    log("codes fitted")
    bank, known = Bank(s, codes, second.device), {k for k, u in zip(s.keys, s.used.tolist()) if u}
    again = codes(loop.Codes.pool(s.again.float(), s.counts[s.again_rows])).to(second.device)
    result["density"] = density.report(bank.table, bank.number, s.category.to(second.device), again, bank.number[s.again_rows.to(second.device)], s.counts[s.again_rows])
    if min(x["same_name"] for x in result["codes"].values()) < args.code_limit:
        timing["stopped"] = "the fixed codes do not keep the identity"
        return
    g = torch.Generator().manual_seed(1)
    free = [i for i in torch.randperm(len(s.names), generator=g).tolist() if not s.used[i] and s.entries[int(s.category[i])].split == "train"]
    alike: dict = defaultdict(list)
    for i in free:
        alike[int(s.category[i]), int(s.counts[i])].append(i)
    pairs = [(a, b) for group in alike.values() for a, b in zip(group, group[1:])][:512]
    if len(free) < 8 or not pairs:
        raise ValueError("too few withheld names to set the margin")
    result["bank"] = bank.calibrate(torch.tensor(free[:2000]), pairs)
    torch.save({"codes": bank.table.half().cpu(), "keys": s.keys, "category": s.category, "used": s.used}, out / "bank.pt")
    levels, result["code levels"] = choose_levels(settings, bank, s.used.nonzero()[:, 0].to(second.device))
    evaluation = Evaluation(settings, second, bank, Member(encoder, need=clock.need), known, clock.need)
    evaluation.member_limit = checked["member check"]["limit"]
    chosen = {split: pick(s, split, settings.judged) for split in ("train", "dev", "near", "far")}
    log("density, margins and code levels measured")

    # Selection first. It is cheap, needs no second pass, and is the larger risk.
    train_rows = sorted(s.of("train"), key=lambda c: teacher.share("order/" + s.entries[c].prompt))
    sizes = [n for n in settings.sizes if n < len(train_rows)] + [len(train_rows)]
    train_states = torch.cat([s.place[train_rows].flatten(0, 1), s.asked[torch.isin(s.source, torch.tensor(train_rows))]])
    g = torch.Generator().manual_seed(2)
    relative = loop.Relative.fit(train_states[torch.randperm(len(train_states), generator=g)[:6000]].to(second.device))
    torch.save({f.name: getattr(relative, f.name).cpu() for f in fields(relative)}, out / "relative.pt")
    selectors, main = {}, f"{sizes[-1]} categories"
    learn = lambda rows, steps, held, **more: select(settings, s, bank.table, relative, rows, held, steps, settings.seed, levels=levels, need=clock.need, **more)  # noqa: E731
    # One common limit for the steps of all arms, from the speed of this device and before any result.
    marks = []
    for steps in (50, 250):
        began = time.monotonic()
        learn(train_rows, steps, [])
        marks.append(time.monotonic() - began)
    each = max(marks[1] - marks[0], 1e-6) / 200
    whole = 2 * (len(sizes) + 2 + sum(n / sizes[-1] for n in sizes[:-1]))  # full trainings. Every arm may train twice
    limit = max(min(settings.select_steps, int(60 * settings.select_minutes / each / whole)), min(settings.select_steps, 500))
    result["selection speed"] = {"seconds for a step": round(each, 5), "limit of steps": limit}
    arms = {main: (train_rows, limit, {})}
    for n in sizes[:-1]:
        # Equal steps, and steps that give each category the same number of draws as in the main arm.
        arms[f"{n} categories"] = (train_rows[:n], limit, {})
        arms[f"{n} categories, equal exposure"] = (train_rows[:n], max(round(limit * n / sizes[-1]), 50), {})
    arms["lists only"] = (train_rows, limit, {"requests": False})
    arms["no prompt"] = (train_rows, limit, {"blind": True})
    result |= {"main": main, "selection training": {}, "selection in codes": defaultdict(dict), "selection": defaultdict(dict), "wordings": {}, "construction": {}}
    groups, kept = watch(s, s.of("dev")), {}
    for name, (rows, steps, more) in arms.items():
        kept[name] = {}
        selectors[name], result["selection training"][name] = learn(rows, steps, s.of("dev"), watched=groups, keep=kept[name], **more)
        torch.save({k: m.state_dict() for k, m in selectors.items()}, out / "selectors.pt")
        torch.save(kept, out / "selectors-of-every-training.pt")
        log(f"selector trained: {name}")
    log("selection trained")

    def save_answers() -> None:
        (out / "answers.json").write_text(json.dumps(evaluation.answers))
        (out / "scores.json").write_text(json.dumps([[p, n, v] for (p, n), v in evaluation.scores.items()]))

    if chosen["dev"]:
        result["temperature in codes"] = evaluation.temperature_for(lambda t: evaluation.in_codes(selectors[main], relative, chosen["dev"], {"model": main, "split": "dev"}, ("trained",), t)["trained"])
    heat = result.get("temperature in codes", {"chosen": 1.0})["chosen"]
    for name, selector in selectors.items():
        for split in ("train", "near", "far"):
            if chosen[split]:
                result["selection in codes"][name][split] = evaluation.in_codes(selector, relative, chosen[split], {"model": name, "split": split}, tuple(a for a in ARMS if a != "untrained") if name == main else ("trained",), heat)
    save_answers()
    log("choice judged in codes")

    if args.compile:
        timing["compilation"] = compiled(second, settings, [f"{s.entries[c].prompt}," for c in train_rows[:64]])
        log("compiled")
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    module = construct(settings, second, codes, s, out / "constructor.pt", lambda: clock.left(clock.reserve), log, record)
    if torch.cuda.is_available():
        timing["constructor_peak_reserved_gb"] = round(torch.cuda.max_memory_reserved() / 1e9, 2)
    second.layers, second.fusion = second.plain, loop.fused
    untrained = start_constructor(settings, second, codes, s).eval()

    # Evaluation. The questions of the protocol come in the order of their weight, because a late one can be left out.
    some = lambda split, ok: [i for c in chosen[split] for i in [i for i in (s.category == c).nonzero()[:, 0].tolist() if ok(i)][:6]]  # noqa: E731
    parts = {"near names": some("near", lambda i: s.keys[i] not in known), "far names": some("far", lambda i: s.keys[i] not in known),
             "withheld names": some("train", lambda i: not s.used[i]), "seen names": some("train", lambda i: bool(s.used[i]))}  # fmt: skip
    for k, rows in parts.items():
        if rows:
            result["construction"][k] = evaluation.construction(module, untrained, rows)
    log("construction judged")
    if chosen["dev"]:
        def with_heat(t: float) -> dict:
            evaluation.temperature = t
            return evaluation.selection(module, untrained, selectors[main], relative, chosen["dev"], {"model": main, "split": "dev"}, ("trained",))["trained"]

        result["temperature"] = evaluation.temperature_for(with_heat)
        evaluation.temperature = result["temperature"]["chosen"]
    judged = lambda name, split, arms, form=0: evaluation.selection(module, untrained, selectors[name], relative, chosen[split], {"model": name, "split": split}, arms, form)  # noqa: E731
    for split in ("near", "far", "train"):
        if chosen[split]:
            result["selection"][main][split] = judged(main, split, ARMS)
            save_answers()
    log("main selection judged")
    writer = Writer(encoder, clock.need)
    for split in ("near", "far"):
        if chosen[split]:
            result.setdefault("encoder words", {})[split] = sampled_words(writer, s, chosen[split], evaluation, settings.seeds)
    log("words of the encoder judged")
    calibration = [i for i in free if s.counts[i] <= 4]
    few = [c for c, _ in Counter(int(s.category[i]) for i in calibration).most_common(16)]
    result["reader"] = reader_check(writer, s, [i for c in few for i in [i for i in calibration if int(s.category[i]) == c][:4]], second, evaluation.member, evaluation.member_limit)
    if question := result["reader"]["chosen"]:
        result["construction read"] = {k: spoken(writer, evaluation, module, rows, QUESTIONS[question]) for k, rows in parts.items() if rows}
    log("reader checked")
    for name in selectors:
        if name != main:
            for split in ("near", "far", "train"):
                if chosen[split]:
                    result["selection"][name][split] = judged(name, split, ("trained",))
            save_answers()
    log("other arms judged")
    if parts["near names"]:
        result["construction"]["near names, other wording"] = evaluation.construction(module, untrained, parts["near names"], 1)
    for split in ("near", "far"):
        if chosen[split]:
            result["wordings"][split] = {str(f): judged(main, split, ("trained",), f)["trained"] for f in (1, 2)}
    save_answers()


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
    parser.add_argument("command", choices=("plan", "lists", "audit", "accept", "run", "judge", "report"))
    for name in ("text-encoder", "tokenizer", "weights"):
        parser.add_argument(f"--{name}", type=Path)
    parser.add_argument("--plan", type=Path, default=PLAN)
    parser.add_argument("--out", type=Path, default=Path("runs/krea2-learned-feedback"))
    parser.add_argument("--categories", type=int, default=3200, help="most categories that get a member list")
    parser.add_argument("--minutes", type=float, help="limit of this command with all its processes, 20 for lists and 30 for run")
    parser.add_argument("--reserve", type=float, default=420, help="seconds that the training of the constructor leaves for the evaluation")
    parser.add_argument("--check-minutes", type=float, default=5.5, help="part of the limit of lists that is kept for the member check")
    parser.add_argument("--code-limit", type=float, default=0.8, help="least share of names that their code must keep")
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args(argv)
    contract.check_files()
    settings, plan = load_plan(args.plan)
    args.minutes = args.minutes or (20 if args.command == "lists" else 30)
    args.out.mkdir(parents=True, exist_ok=True)
    if args.command == "plan":
        entries = teacher.load(json.loads((args.out / "entries.json").read_text())) if (args.out / "entries.json").exists() else []
        sets = teacher.nested(entries, settings.sizes)
        print(json.dumps({"settings": asdict(settings), "exposures": {n: teacher.exposures(e, settings.steps, settings.categories, settings.names) for n, e in sets.items()}}, indent=1))
        return 0
    if args.command == "judge":
        (args.out / "judged.json").write_text(json.dumps(judge(json.loads((args.out / "result.json").read_text()), settings), indent=1))
        return 0
    if args.command == "accept":
        read = lambda name: json.loads((args.out / name).read_text())  # noqa: E731
        found = supervision.accept(read("sample.json"), read("read.json")["relations"], read("read.json")["lists"])
        (args.out / "accepted.json").write_text(json.dumps(found, indent=1))
        print(json.dumps(found, indent=1))
        return 0
    if args.command == "report":
        from semantic_expansion.slots import feedback_report

        (args.out / "report.json").write_text(json.dumps(feedback_report.report(args.out), indent=1))
        return 0
    if args.tokenizer is None or args.command != "audit" and None in (args.text_encoder, args.weights):
        parser.error(f"{args.command} needs the local model files")
    if args.command == "audit":
        from transformers import AutoTokenizer

        print(json.dumps(audit(args, AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)), indent=1))
    elif args.command == "lists":
        if (args.out / "fits.json").exists():
            raise FileExistsError("the lists are complete; use another folder for other lists")
        clock, phases = Clock(args.out / "time.json", "lists", args.minutes, 0), {}

        def log(text: str) -> None:
            phases[text] = round(clock.elapsed(), 1)
            (args.out / "lists-run.json").write_text(json.dumps({"code": generate.code_state(contract.ROOT), "limit_minutes": args.minutes, "phases": phases, "peak_reserved_gb": round(torch.cuda.max_memory_reserved() / 1e9, 2) if torch.cuda.is_available() else None}, indent=1))
            (args.out / "progress.txt").write_text(f"{clock.elapsed():.0f} s: {text}\n")
            print(f"{clock.elapsed():.0f} s: {text}", flush=True)

        try:
            lists(args, load_encoder(args), settings, clock, log)
        except OutOfTime:
            log("stopped by the time limit")
    else:
        run(args, settings)
    return 0


if __name__ == "__main__":
    sys.exit(main())
