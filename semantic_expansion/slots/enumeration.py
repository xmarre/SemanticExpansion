"""One request to the frozen encoder for several different kinds, from which a semantic seed picks one.

``measure``: the only step with the encoder, on the GPU. ``ask``: answers to label, without their source or place. ``judge``: values from the labels. CPU.
Protocol: ``docs/experiments/krea2-enumeration.md``.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import time
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import torch
from transformers import DynamicCache

from semantic_expansion import contract, generate
from semantic_expansion.slots import encoder_choice as choice
from semantic_expansion.slots import encoder_recurrence as recurrence
from semantic_expansion.slots import encoder_sites as sites
from semantic_expansion.slots import encoder_translation as before
from semantic_expansion.slots import every_token as single
from semantic_expansion.slots import first_choice as last
from semantic_expansion.slots import knowledge, learned_feedback, relations, residual

PLAN = contract.ROOT / "experiments" / "enumeration.json"
FOLDER = contract.ROOT / "results" / "krea2-enumeration"
PARTS = (single.UNSEEN, single.FIXED, single.OPEN)
MARK = re.compile(r"^\s*(?:\(?\d+\s*[.):]|[-*•])\s*")
INSTRUCTION, CONTEXT = "list request, first name only", "single request, default excluded"
WHOLE, FOUR, EIGHT = "list, any of 16 places", "list, first 4 places", "list, first 8 places"
ONCE, CHECKED, HALF = "list, each place once", "list, any place, checked", "half default excluded, half plain"
OWN, OWN_FIRST = "own sampled list for each seed, any place", "own sampled list for each seed, first place"


def named(line: str) -> str:
    return MARK.sub("", line).strip().strip("*").strip()


class Writer(single.Sampler):
    """Written answers of requests of any length in one batch. Shorter requests are filled up in front, behind a mask."""

    def __init__(self, model, tokenizer):
        super().__init__(model, tokenizer)
        size = len(self.table)
        known = min(len(tokenizer) if hasattr(tokenizer, "__len__") else size, size)
        self.use = recurrence.Basis(self.table, self.ends, known).use
        # A byte-level vocabulary writes a line break as this letter. Decoding every token would cost seconds
        cut = ["Ċ" in (t or "") for t in tokenizer.convert_ids_to_tokens(list(range(known)))] if hasattr(tokenizer, "convert_ids_to_tokens") else []
        if not any(cut):
            cut = ["\n" in tokenizer.decode([i]) for i in range(known)]
        self.breaks = torch.tensor(cut + [False] * (size - known), device=self.device)

    def tick(self) -> float:
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        return time.perf_counter()

    def stored(self, front: Sequence[tuple] | None, rows: int) -> tuple[DynamicCache | None, int]:
        if front is None:
            return None, 0
        cache = DynamicCache()
        for i, (k, v) in enumerate(front):
            cache.update(k.expand(rows, -1, -1, -1), v.expand(rows, -1, -1, -1), i)
        return cache, front[0][0].shape[2]

    @torch.no_grad()
    def write(self, texts: Sequence[str], keys: Sequence[str], slots: Sequence[int], heat: float, items: int, steps: int, gumbel: torch.Tensor | None, plan: Mapping, timed: bool = False, front: Sequence[tuple] | None = None) -> dict:
        """One row for each text and slot. A row ends with the end token or after ``items`` lines. ``front``: keys and values of rows before every text. A text may be a list of token ids."""
        began = self.tick()
        ids, n = [t if isinstance(t, list) else self.ids(t) for t in texts], len(slots)
        longest = max(map(len, ids))
        x = torch.tensor([[0] * (longest - len(i)) + i for i in ids], device=self.device)
        mask = torch.tensor([[0] * (longest - len(i)) + [1] * len(i) for i in ids], device=self.device)
        given, stored = self.stored(front, len(ids))
        mask = torch.cat([torch.ones(len(ids), stored, dtype=mask.dtype, device=self.device), mask], 1)
        out = self.model(input_ids=x, attention_mask=mask, position_ids=(mask.cumsum(1) - 1).clamp_min(0)[:, stored:], past_key_values=given, use_cache=True)
        state = out.last_hidden_state[:, -1].repeat_interleave(n, 0)
        cache = out.past_key_values
        if n > 1:
            more = DynamicCache()
            for i, c in enumerate(cache.layers):
                more.update(c.keys.repeat_interleave(n, 0), c.values.repeat_interleave(n, 0), i)
            cache = more
        mask, size, total = mask.repeat_interleave(n, 0), len(self.table), len(texts) * n
        place = mask.sum(1)
        slot = torch.tensor(list(slots), device=self.device).repeat(len(texts))
        moved = torch.tensor([single.shift(k, size) for k in keys], device=self.device).repeat_interleave(n)
        row = torch.arange(total, device=self.device)
        token = torch.full((total, steps), -1, device=self.device)
        log, top = torch.zeros((total, steps), device=self.device), torch.zeros((total, steps), device=self.device)
        done, lines, empty = torch.zeros(total, dtype=torch.bool, device=self.device), torch.zeros(total, dtype=torch.long, device=self.device), torch.ones(total, dtype=torch.bool, device=self.device)
        clocks = [self.tick() - began]
        for k in range(steps):
            logits = self._logits(state).masked_fill(~(self.use.index_fill(0, self.ends, k > 0)), -torch.inf)
            value, which = logits.log_softmax(-1).topk(min(plan["candidates"], size), -1)
            best = torch.zeros(len(row), 1, dtype=torch.long, device=self.device)
            if heat:
                g = gumbel[slot[row][:, None], (which + moved[row, None] + 7919 * k) % size]
                best = (value / heat + g).masked_fill(value < value[:, :1] + float(np.log(plan["gate"])), -torch.inf).argmax(1, keepdim=True)
            picked = which.gather(1, best)[:, 0]
            token[row, k], log[row, k], top[row, k] = picked, value.gather(1, best)[:, 0], value[:, 0]
            over, cut = torch.isin(picked, self.ends), self.breaks[picked]
            lines[row] += (cut & ~empty[row]).long()
            empty[row] = cut
            over |= lines[row] >= items
            done[row] |= over
            if timed:
                clocks.append(self.tick() - began)
            left = ~over
            if k + 1 == steps or not bool(left.any()):
                break
            if float(left.float().mean()) < 1:
                cache.batch_select_indices(left.nonzero()[:, 0])
                row, mask, place, picked = row[left], mask[left], place[left], picked[left]
            mask = torch.cat([mask, torch.ones_like(mask[:, :1])], 1)
            state = self.model(input_ids=picked[:, None], attention_mask=mask, position_ids=place[:, None], past_key_values=cache, use_cache=True).last_hidden_state[:, -1]
            place = place + 1
        found, stop, breaks = [], set(self.ends.tolist()), set(self.breaks.nonzero()[:, 0].tolist())
        for t, v, h, d in zip(token.tolist(), log.tolist(), top.tolist(), done.tolist()):
            found.append(self.lines(t, v, h, d, stop, breaks))
        return {"rows": [found[i * n : (i + 1) * n] for i in range(len(texts))], "clocks": clocks, "seconds": self.tick() - began, "cache bytes": sum(c.keys.nbytes + c.values.nbytes for c in cache.layers), "request tokens": longest}

    def lines(self, tokens: Sequence[int], logs: Sequence[float], tops: Sequence[float], done: bool, stop: set[int], breaks: set[int]) -> dict:
        """The names of one row, each with its number of tokens, log probability, and the probability of the strongest first token."""
        tokens = [t for t in tokens if t >= 0]
        found, start = [], 0
        for k, t in enumerate(tokens):
            if t in stop or t in breaks:
                text = named(self.tokenizer.decode(tokens[start : k + (t not in stop)]))
                if text:
                    found.append({"text": text, "tokens": k - start, "log chance": round(sum(logs[start : k + 1]), 3), "strongest first token": round(float(np.exp(tops[start])), 4), "step": k + 1})
                start = k + 1
        return {"items": found, "tokens": len(tokens), "ended": done}

    @torch.no_grad()
    def chance(self, prompts: Sequence[str], names: Sequence[str], batch: int) -> list[list[float]]:
        """The written name after the ordinary request: its log probability with the end, and that of its first token against the strongest one."""
        heads, tails = [self.ids(self.request(p)) for p in prompts], [self.ids(n) for n in names]
        out: list = [None] * len(names)
        order = sorted(range(len(names)), key=lambda i: len(heads[i]) + len(tails[i]))
        for k in range(0, len(order), batch):
            part = order[k : k + batch]
            size = max(len(heads[i]) + len(tails[i]) for i in part)
            x = torch.tensor([heads[i] + tails[i] + [0] * (size - len(heads[i]) - len(tails[i])) for i in part], device=self.device)
            state = self.model(input_ids=x, use_cache=False).last_hidden_state
            for j, i in enumerate(part):
                a = len(heads[i]) - 1
                log = self._logits(state[j, a : a + len(tails[i]) + 1]).log_softmax(-1)
                own = log[torch.arange(len(tails[i])), torch.tensor(tails[i], device=self.device)]
                out[i] = [round(float(own.sum() + log[-1, self.ends].logsumexp(0)), 3), round(float(own[0] - log[0].max()), 3)]
        return out


def noise(plan: Mapping, size: int) -> torch.Tensor:
    return torch.stack([torch.rand(size, generator=torch.Generator().manual_seed(plan["seed"] * 1000 + i)) for i in range(plan["seeds"])]).clamp_(1e-7, 1 - 1e-7).log_().neg_().log_().neg_()


def measure(args, plan: Mapping) -> int:
    clock = choice.Clock(args.started or time.time(), args.seconds)
    if (args.out / "run.json").exists():
        raise SystemExit("this folder holds an earlier result")
    work = {k: r for k, r in args.saved.items() if r["part"] in PARTS}
    tuned = {k: r for k, r in args.saved.items() if r["part"] == single.DEVELOPMENT}
    result: dict = {"code": generate.code_state(contract.ROOT), "limit in seconds, from the start of the process": args.seconds, "seconds": {}, "batches": [], "skipped": []}
    got: dict = {k: {"part": r["part"], "prompt": r["prompt"]} for k, r in work.items()}

    def log(text: str) -> None:
        result["seconds"][text] = round(clock.elapsed(), 1)
        if args.device == "cuda":
            result["peak allocated gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
        (args.out / "run.json").write_text(json.dumps(result, indent=1) + "\n", "utf-8")
        (args.out / "answers.json").write_text(json.dumps(got, ensure_ascii=False) + "\n", "utf-8")
        print(f"{clock.elapsed():.0f} s: {text}", flush=True)

    encoder = args.reader(args)
    site = Writer(encoder.model, encoder.tokenizer)
    site.wording = sites.WORDINGS[args.old_plan["wording"]]
    gumbel = noise(plan, len(site.table)).to(site.device)
    log("encoder loaded")
    keys = list(work)

    def ask(name: str, texts: Mapping[str, str], slots: Sequence[int], heat: float, items: int, steps: int) -> dict:
        found, own = {}, list(texts)
        size = max(1, plan["rows_in_a_batch"] // len(slots))
        for i in range(0, len(own), size):
            part = own[i : i + size]
            r = site.write([texts[k] for k in part], part, slots, heat, items, steps, gumbel, plan)
            found |= zip(part, r["rows"])
            result["batches"].append({"what": name, "rows": len(part) * len(slots), "seconds": round(r["seconds"], 2), "tokens": sum(x["tokens"] for y in r["rows"] for x in y), "cache gb at the end": round(r["cache bytes"] / 1e9, 2)})
        return found

    def fits(name: str, seconds: float) -> bool:
        if clock.left() < seconds + 4:
            result["skipped"].append(name)
            return False
        return True

    # The wording: more different lines in the lists of the development categories. No judgment of their content.
    tried = []
    for i, w in enumerate(plan["wordings"]):
        r = ask(f"wording {i}", {k: site.request(x["prompt"], w) for k, x in tuned.items()}, [0], 0, plan["items"], plan["list_tokens"])
        tried.append(round(float(np.mean([len({last.words(a["text"]) for a in v[0]["items"]} - {""}) for v in r.values()])), 3))
        result.setdefault("development lists", []).append({k: [a["text"] for a in v[0]["items"]] for k, v in r.items()})
    wording = plan["wordings"][int(np.argmax(tried))]
    result["wording"] = {"mean different lines": tried, "chosen": wording}
    log("wording chosen")
    asked = {k: site.request(r["prompt"], wording) for k, r in work.items()}
    for k, v in ask("strongest list", asked, [0], 0, plan["items"], plan["list_tokens"]).items():
        got[k]["list"] = v[0]
    log("strongest lists")

    def sampled(first: int) -> None:
        slots = list(range(first, first + plan["lists_in_a_round"]))
        for k, v in ask("sampled lists", asked, slots, plan["list_heat"], plan["items"], plan["list_tokens"]).items():
            got[k].setdefault("sampled lists", []).extend(v)
        log(f"{slots[-1] + 1} sampled lists")

    began = time.time()
    sampled(0)
    round_ = time.time() - began

    # One prompt alone, as in use. The first one only warms up.
    if fits("alone", 25):
        rows = []
        for k in list(tuned)[: plan["alone"] + 1]:
            text = site.request(tuned[k]["prompt"], wording)
            r, one = site.write([text], [k], [0], 0, plan["items"], plan["list_tokens"], gumbel, plan, True), site.write([site.request(tuned[k]["prompt"])], [k], [0], plan["answer_heat"], 1, plan["answer_tokens"] + 1, gumbel, plan, True)
            a = r["rows"][0][0]
            a0 = time.perf_counter()
            for s in range(1000):
                random.Random(s).choice(a["items"] or [None])
            rows.append({
                "category": k, "request tokens": r["request tokens"], "written tokens": a["tokens"], "names": len(a["items"]), "prefill": round(r["clocks"][0], 4), "whole list": round(r["seconds"], 4),
                "seconds to name": {str(i): round(r["clocks"][a["items"][i - 1]["step"]], 4) for i in (1, 4, 8, 16) if i <= len(a["items"])}, "cache mb": round(r["cache bytes"] / 1e6, 1), "another seed from the list, microseconds": round((time.perf_counter() - a0) * 1e3, 2),
                "one ordinary answer": round(one["seconds"], 4), "tokens of the ordinary answer": one["rows"][0][0]["tokens"], "same list as in the batch": [last.words(x["text"]) for x in a["items"]] == [last.words(t) for t in result["development lists"][plan["wordings"].index(wording)][k]],
            })  # fmt: skip
        result["alone"] = rows[1:]
        log("one prompt alone")
    if fits(INSTRUCTION, 8):
        for k, v in ask(INSTRUCTION, asked, range(plan["seeds"]), plan["answer_heat"], 1, plan["answer_tokens"] + 4).items():
            got[k][INSTRUCTION] = [x["items"][0]["text"] if x["items"] else last.UNFINISHED for x in v]
        log(INSTRUCTION)
    if fits(CONTEXT, 8):
        texts = {}
        for k, r in work.items():
            j = r["arms"][single.STRONGEST][0]
            if j >= 0:
                texts[k] = knowledge.KREA + plan["excluding"].format(r["prompt"], r["answers"][j]["text"]) + knowledge.TURN
        for k, v in ask(CONTEXT, texts, range(plan["seeds"]), plan["answer_heat"], 1, plan["answer_tokens"] + 1).items():
            got[k][CONTEXT] = [x["items"][0]["text"] if x["items"] else last.UNFINISHED for x in v]
        log(CONTEXT)
    rows = [(k, a) for k in keys for a in got[k]["list"]["items"]]
    if fits("chance under the ordinary request", 8):
        for (_, a), v in zip(rows, site.chance([work[k]["prompt"] for k, _ in rows], [a["text"] for _, a in rows], 256)):
            a["ordinary request: log chance, first token against the strongest"] = v
        log("chance under the ordinary request")
    if fits("check", 12):
        q = args.last_plan["questions"]["whole"]
        for (_, a), v in zip(rows, site.yes([q.replace("{subject}", work[k]["prompt"]).replace("{answer}", a["text"]) for k, a in rows], plan["check_batch"])):
            a["check"] = v
        log("check")
    for first in range(plan["lists_in_a_round"], plan["seeds"], plan["lists_in_a_round"]):
        if not fits(f"sampled lists from {first}", 1.3 * round_):
            break
        sampled(first)
    log("end")
    return 0


# Labels


def places(plan: Mapping, key: str) -> np.random.Generator:
    return np.random.default_rng([plan["seed"], single.shift(key, 2**31)])


def different(items: Sequence[Mapping]) -> list[dict]:
    """The names of a list without repeated texts. This needs no knowledge."""
    seen, out = set(), []
    for a in items:
        w = last.words(a["text"])
        if w and w not in seen:
            seen.add(w)
            out.append(a)
    return out


def own_places(r: Mapping, key: str, plan: Mapping) -> list[str]:
    """Each seed: its own sampled list and one random place in it."""
    g = places(plan, key)
    lists = [[a["text"] for a in different(x["items"])] or [last.UNFINISHED] for x in r.get("sampled lists", [])]
    return [own[int(g.integers(len(own)))] for own in lists]


def complete(got: Mapping, plan: Mapping) -> list[str]:
    """Categories whose first sampled lists are labeled as a whole: the first ones in the random order of the run before."""
    return [k for k, r in got.items() if r["part"] == single.UNSEEN][: plan["complete_lists_labeled"]["categories"]]


def ask(got: Mapping, plan: Mapping, old: Mapping) -> list[dict]:
    g, out, whole = random.Random(plan["seed"]), [], set(complete(got, plan))
    for key in g.sample(sorted(got), len(got)):
        r = got[key]
        texts = {a["text"] for a in r["list"]["items"]} | set(own_places(r, key, plan)) | set(r.get(INSTRUCTION, ())) | set(r.get(CONTEXT, ())) | {x["items"][0]["text"] for x in r.get("sampled lists", ()) if x["items"]}
        if key in whole:
            texts |= {a["text"] for x in r.get("sampled lists", [])[: plan["complete_lists_labeled"]["lists"]] for a in x["items"]}
        texts = sorted({last.words(t) for t in texts if t != last.UNFINISHED and last.words(t)} - set(old[key]))
        g.shuffle(texts)
        known = [[a, *x[:3]] for a, x in old[key].items()]
        g.shuffle(known)
        out.append({"id": key, "task": "fixed" if r["part"] == single.FIXED else "kind", "prompt": r["prompt"], "known": known, "answers": texts})
    return out


# Values


def read(texts: Sequence[str], default: str, label: Mapping) -> dict[str, float]:
    v = last.values(texts, default, label, [0] * len(texts))
    return {**v, "invalid": 1 - v["valid"]}


def mean_of(rows: Sequence[Mapping]) -> dict[str, float]:
    return {m: float(np.mean([r[m] for r in rows])) for m in rows[0]}


def drawn(items: Sequence[str], g: np.random.Generator, plan: Mapping, default: str, label: Mapping) -> dict[str, float]:
    """Sixteen independent seeds pick a place each. The expected values, from many such sets."""
    items = list(items) or [last.UNFINISHED]
    return mean_of([read([items[i] for i in g.integers(len(items), size=plan["seeds"])], default, label) for _ in range(plan["picks"])])


def judge(got: Mapping, saved: Mapping, label: Mapping, notes: Mapping, frozen: Mapping, plan: Mapping) -> dict:
    n, ref, old, rule = plan["seeds"], plan["reference"], plan["earlier reference"], plan["rule"]
    table: dict = {p: defaultdict(dict) for p in PARTS}
    at: dict = {p: defaultdict(list) for p in PARTS}
    grow, lists, facts = {p: defaultdict(list) for p in PARTS}, defaultdict(list), {}
    marks, whole = defaultdict(list), set(complete(got, plan))
    bad = ("U", "", "", False)
    for k, r in got.items():
        p, own, s = r["part"], label[k], saved[k]
        default, look = single.text(s, s["arms"][single.STRONGEST][0]), lambda t, own=own: own.get(last.words(t), bad) if t != last.UNFINISHED else bad
        plain = [single.text(s, j) for j in s["arms"][ref]]
        put = lambda name, v, k=k, p=p: table[p][name].__setitem__(k, v)
        put(ref, read(plain[:n], default, own))
        if p == single.UNSEEN:
            put(old, read(single.pushed(notes, k, n), default, own))
        items = different(r["list"]["items"])
        texts, g = [a["text"] for a in items], places(plan, k)
        for name, part in ((WHOLE, texts), (FOUR, texts[:4]), (EIGHT, texts[:8])):
            put(name, drawn(part, g, plan, default, own))
        put(ONCE, read([texts[i % len(texts)] for i in range(n)] if texts else [last.UNFINISHED] * n, default, own))
        if all("check" in a for a in items) and items:
            put(CHECKED, drawn([a["text"] for a in items if a["check"] >= frozen["accept from"]] or [default], g, plan, default, own))
        lists_ = r.get("sampled lists", [])
        if len(lists_) == n:
            put(OWN, read(own_places(r, k, plan), default, own))
            put(OWN_FIRST, read([x["items"][0]["text"] if x["items"] else last.UNFINISHED for x in lists_], default, own))
        for name in (INSTRUCTION, CONTEXT):
            if name in r:
                put(name, read(r[name], default, own))
        if CONTEXT in r:
            put(HALF, read(plain[: n // 2] + r[CONTEXT][: n // 2], default, own))
        # Development along the list
        usual = {look(t)[2] for t in plain if look(t)[0] == "V"}
        names, kinds, seen = set(), set(), set()
        for i, a in enumerate(r["list"]["items"][: plan["items"]]):
            x, w = look(a["text"]), last.words(a["text"])
            extra = a.get("ordinary request: log chance, first token against the strongest")
            at[p][i + 1].append({
                "valid": x[0] == "V", **{f"letter {c}": x[0] == c for c in "GCWU"}, "text again": w in seen, "identity again, other text": x[0] == "V" and x[1] in names and w not in seen, "same picture, other identity": x[0] == "V" and x[2] in kinds and x[1] not in names,
                "new valid visual kind": x[0] == "V" and x[2] not in kinds, "new, and never in 48 single answers": x[0] == "V" and x[2] not in kinds | usual, "rare": x[3], "tokens": a["tokens"],
                "log chance": a["log chance"], "strongest first token": a["strongest first token"], **({"first token inside the gate of the ordinary request": extra[1] >= np.log(plan["gate"]), "log chance in the ordinary request": extra[0]} if extra else {}),
            })  # fmt: skip
            if x[0] == "V":
                names.add(x[1])
                kinds.add(x[2])
            seen.add(w)
            if "check" in a:
                marks[x[0]].append(a["check"])
        looks = [look(a["text"])[2] if look(a["text"])[0] == "V" else None for a in r["list"]["items"]]
        for d in (1, 2, 4, 8, 16):
            grow[p][d].append(len(set(looks[:d]) - {None}))
        first = r["list"]["items"][0]["text"] if r["list"]["items"] else last.UNFINISHED
        facts[k] = {
            "part": p, "names written": len(r["list"]["items"]), "different texts": len(texts), "valid identities": len(names), "valid visual kinds": len(kinds), "visual kinds in 48 single answers": len(usual), "of them in the list": len(usual & kinds), "ended": r["list"]["ended"], "tokens": r["list"]["tokens"],
            "first name is the default": last.words(first) == last.words(default) or (look(first)[0] == look(default)[0] == "V" and look(first)[2] == look(default)[2]), "default valid": look(default)[0] == "V", "first name valid": look(first)[0] == "V",
        }  # fmt: skip
        if k in whole and lists_:
            each = [{look(a["text"])[2] for a in x["items"]} - {""} for x in lists_[: plan["complete_lists_labeled"]["lists"]]]
            for i in range(1, len(each) + 1):
                lists[i].append(len(set().union(*each[:i])))
            lists["one list, valid share"].append(float(np.mean([look(a["text"])[0] == "V" for x in lists_[: len(each)] for a in x["items"]] or [0])))
            lists["strongest list"].append(len(kinds))
    mean = lambda p, a, m: float(np.mean([v[m] for v in table[p][a].values()]))

    def against(a: str, b: str, p: str = single.UNSEEN) -> dict:
        shared = [k for k in table[p][a] if k in table[p][b]]
        change = [table[p][a][k][last.MAIN] - table[p][b][k][last.MAIN] for k in shared]
        return {"gain": round(mean(p, a, last.MAIN) / max(mean(p, b, last.MAIN), 1e-9), 3), **{m: sites.interval([table[p][a][k][m] - table[p][b][k][m] for k in shared]) for m in (last.MAIN, "different valid visual kinds", "valid", "invalid", "two seeds, two different valid visual kinds")}, "categories better / same / worse": [int(sum(x > 0.25 for x in change)), int(sum(abs(x) <= 0.25 for x in change)), int(sum(x < -0.25 for x in change))]}

    def verdict(a: str) -> dict:
        x, y = against(a, old), against(a, ref)
        goal = {"1.5 times the earlier reference": x["gain"] >= rule["gain"], "at most 5 points more invalid answers": x["invalid"][0] <= rule["valid_loss"]}
        return {"goal": goal, "reaches the goal": all(goal.values()), "better than every-token sampling": y[last.MAIN][1] > 0 and y["invalid"][0] <= rule["valid_loss"]}

    unseen = table[single.UNSEEN]
    value = lambda a, k: unseen[a][k][last.MAIN]
    more = lambda a, k: value(a, k) >= rule["gain"] * value(ref, k) and value(a, k) >= value(ref, k) + rule["more"]
    narrow = [k for k in unseen[ref] if value(ref, k) <= rule["narrow"]]
    arms = [a for a in unseen if a not in (ref, old)]
    own = [f for f in facts.values() if f["part"] == single.UNSEEN]
    share = lambda v: [round(float(np.mean(v)), 4) if v else None, len(v)]
    number = lambda v: round(float(np.mean([float(x) for x in v])), 4)
    good, line = marks["V"], frozen["accept from"]
    return {
        "categories": len(unseen[ref]), "verdict": {a: verdict(a) for a in arms}, "against the earlier reference": {a: against(a, old) for a in arms}, "against every-token sampling": {a: {p: against(a, ref, p) for p in PARTS if a in table[p]} for a in arms},
        "categories with much more": {a: {"all": [sum(more(a, k) for k in unseen[a]), len(unseen[a])], "narrow before": [sum(more(a, k) for k in narrow), len(narrow)], "effective kinds in the narrow ones, before and now": [round(float(np.mean([value(x, k) for k in narrow])), 3) if narrow else None for x in (ref, a)]} for a in arms},
        "lists": {p: {m: number([f[m] for f in facts.values() if f["part"] == p]) for m in own[0] if m != "part"} for p in PARTS},
        "narrow categories, kinds in the list": sorted(facts[k]["valid visual kinds"] for k in narrow), "narrow categories, first name is the default": number([facts[k]["first name is the default"] for k in narrow] or [0]),
        "kinds after places of the list": {p: {str(d): number(v) for d, v in x.items()} for p, x in grow.items()},
        "by place": {p: {str(i): {"lists": len(v), **{m: number([x[m] for x in v if m in x]) for m in v[0]}} for i, v in sorted(x.items())} for p, x in at.items()},
        "independent lists, complete labels": {str(m): number(v) for m, v in lists.items()} | {"categories": len(lists["strongest list"])},
        "check": {"valid, rejected": share([v < line for v in good]), **{f"{c}, accepted": share([v >= line for v in marks[c]]) for c in "GCWU"}, "separation": single.separation(good, [v for c in "GCWU" for v in marks[c]])},
        "means": {p: {a: {m: sites.interval([v[m] for v in x.values()]) for m in next(iter(x.values()))} for a, x in own_.items()} for p, own_ in table.items()},
        "by category": {k: {**f, **{a: [round(table[f["part"]][a][k][m], 3) for m in (last.MAIN, "valid")] for a in table[f["part"]] if k in table[f["part"]][a]}} for k, f in facts.items()},
    }  # fmt: skip


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("measure", "ask", "judge"))
    for name in ("weights", "text-encoder", "tokenizer"):
        parser.add_argument(f"--{name}", type=Path)
    parser.add_argument("--out", type=Path, default=FOLDER)
    parser.add_argument("--seconds", type=float, default=110, help="limit from the start of the process, loading included")
    parser.add_argument("--started", type=float, help="time at which the process was started, in seconds since 1970")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args(argv)
    load = lambda p: json.loads(p.read_text("utf-8"))
    lines = lambda p: [json.loads(x) for x in p.read_text("utf-8").splitlines() if x.strip()]
    args.reader, args.old_plan, args.last_plan, args.saved = learned_feedback.load_encoder, load(before.PLAN), load(single.PLAN), load(single.FOLDER / "answers.json")
    args.out.mkdir(parents=True, exist_ok=True)
    plan, entries = load(PLAN), relations.load(relations.ENTRIES)
    if {str(c) for c in residual.reserved(entries)} & set(args.saved):
        raise SystemExit("a reserved category is among the prompts")
    if args.command == "measure":
        return measure(args, plan)
    got = load(args.out / "answers.json")
    known = last.read_labels(lines(single.FOLDER / "labels-evaluation.jsonl"), lines(single.FOLDER / "blind-evaluation.jsonl"))
    if args.command == "ask":
        shown = ask(got, plan, known)
        (args.out / "blind.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in shown), "utf-8")
        print(len(shown), "prompts,", sum(len(x["answers"]) for x in shown), "answers")
        return 0
    new = last.read_labels(lines(args.out / "labels.jsonl"), lines(args.out / "blind.jsonl"))
    label = {k: {**known[k], **new[k]} for k in got}
    notes = {r["category"]: r for r in load(before.FOLDER / "seeded.json")}
    found = judge(got, args.saved, label, notes, load(single.FOLDER / "frozen.json"), plan)
    (args.out / "score.json").write_text(json.dumps(found, indent=1, ensure_ascii=False) + "\n", "utf-8")
    print(json.dumps(found["verdict"], indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
