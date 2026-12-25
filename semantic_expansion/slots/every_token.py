"""Sampling at every token of the encoder's answer, and a check of each answer by the same frozen encoder.

``measure``: the only step with the encoder, on the GPU. All draws of all arms in one tree of token prefixes, then yes or no questions about each different answer.
``ask``: answers to label, without their source. ``calibrate``: setting and thresholds from development labels alone. ``judge``: values from the labels. CPU.
Protocol: ``docs/experiments/krea2-every-token.md``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from itertools import pairwise
from pathlib import Path

import numpy as np
import torch
from transformers import DynamicCache

from semantic_expansion import contract, generate
from semantic_expansion.slots import encoder_choice as choice
from semantic_expansion.slots import encoder_recurrence as recurrence
from semantic_expansion.slots import encoder_sites as sites
from semantic_expansion.slots import encoder_translation as before
from semantic_expansion.slots import first_choice as last
from semantic_expansion.slots import knowledge, learned_feedback, relations, residual

PLAN = contract.ROOT / "experiments" / "every-token.json"
FOLDER = contract.ROOT / "results" / "krea2-every-token"
DEVELOPMENT, DEV_FIXED, DEV_OPEN, UNSEEN, FIXED, OPEN = PARTS = ("development", "development, fixed", "development, open", "unseen", "fixed", "open")
TUNED = (DEVELOPMENT, DEV_FIXED, DEV_OPEN)
STRONGEST, UNFINISHED = "strongest", last.UNFINISHED
THREE = "lowest of member, real, specific"
KEPT, FALLBACK = "not expandable, prompt kept", "no accepted answer, prompt kept"


def shift(prompt: str, size: int) -> int:
    """Every prompt reads the noise from another place, so one seed does not favor the same tokens everywhere."""
    return int.from_bytes(hashlib.sha256(prompt.encode()).digest()[:8], "big") % size


def noise(plan: Mapping, size: int) -> torch.Tensor:
    """Gumbel noise ``(seed and attempt, step, token)`` from the CPU. It depends on nothing else."""
    count, steps = plan["seeds"] * plan["attempts"], plan["answer_tokens"] + 1
    out = torch.empty(count, steps, size)
    for i in range(count):
        out[i] = torch.rand(steps, size, generator=torch.Generator().manual_seed(plan["seed"] * 1000 + i)).clamp_(1e-7, 1 - 1e-7).log_().neg_().log_().neg_()
    return out


class Sampler(recurrence.Loop):
    @torch.no_grad()
    def tree(self, prompts: Sequence[str], gumbel: torch.Tensor, use: torch.Tensor, plan: Mapping) -> list[dict]:
        """All draws of all arms for requests of one length. A prefix that several draws share is computed once."""
        steps, size, n = plan["answer_tokens"], len(use), len(prompts)
        slots, heats, names = [0], [[0.0] * (steps + 1)], [STRONGEST]
        for name, heat in plan["arms"].items():
            for s in range(plan["seeds"] * plan["attempts"]):
                slots.append(s)
                heats.append([heat[min(k, len(heat) - 1)] for k in range(steps + 1)])
                names.append(name)
        count = len(slots)
        slot, heat = torch.tensor(slots, device=self.device).repeat(n), torch.tensor(heats, device=self.device).repeat(n, 1)
        moved = torch.tensor([shift(p, size) for p in prompts], device=self.device).repeat_interleave(count)
        ids, at = self.place(prompts)
        state, store = self.begin(ids, (0, at, torch.zeros(n, self.table.shape[1], device=self.device)))
        node = torch.arange(n, device=self.device).repeat_interleave(count)
        row = torch.arange(n * count, device=self.device)
        path, chance = [(i, ()) for i in range(n)], [0.0] * n
        done: list = [None] * (n * count)
        gates, cut = [[] for _ in range(n)], 0
        for k in range(steps + 1):
            logits = self._logits(state)
            ends = torch.zeros_like(use).index_fill(0, self.ends, True)
            logits = logits.masked_fill(~use if k == 0 else ~(use | ends), -torch.inf)
            log = logits.log_softmax(-1)
            value, token = log.topk(min(plan["candidates"], size), -1)
            inside = value >= value[:, :1] + float(np.log(plan["gate"]))
            cut += int(inside[:, -1].sum()) if token.shape[1] < size else 0
            for (i, _), g in zip(path, inside.sum(1).tolist()):
                gates[i].append((k, g))
            t, h = token[node], heat[row, k][:, None]
            g = gumbel[slot[row], k].gather(1, (t + moved[row, None]) % size)
            x = torch.where(h > 0, value[node] / h.clamp_min(1e-6) + g, value[node])
            best = x.masked_fill(~inside[node], -torch.inf).argmax(1, keepdim=True)
            picked, gain = t.gather(1, best)[:, 0], value[node].gather(1, best)[:, 0]
            over = torch.isin(picked, self.ends)
            for r, m, v, o in zip(row.tolist(), node.tolist(), gain.tolist(), over.tolist()):
                if o:
                    done[r] = (path[m][1], chance[m] + v)
            row, node, picked, gain = row[~over], node[~over], picked[~over], gain[~over]
            if k == steps or not len(row):
                break
            pair, back = torch.unique(torch.stack([node, picked], 1), dim=0, return_inverse=True)
            step = torch.empty(len(pair), device=self.device).scatter_(0, back, gain)
            chance = [chance[m] + v for m, v in zip(pair[:, 0].tolist(), step.tolist())]
            path = [(path[m][0], (*path[m][1], w)) for m, w in pair.tolist()]
            cache = DynamicCache()
            for i, (a, b) in enumerate(store):
                cache.update(a[pair[:, 0]], b[pair[:, 0]], i)
            out = self.model(input_ids=pair[:, 1:], past_key_values=cache, use_cache=True)
            state, store, node = out.last_hidden_state[:, -1], [(x.keys, x.values) for x in out.past_key_values.layers], back
        found = []
        for i in range(n):
            own, seen = done[i * count : (i + 1) * count], {}
            for d in own:
                if d is not None:
                    seen.setdefault(d[0], d[1])
            place = {w: j for j, w in enumerate(seen)}
            arms = defaultdict(list)
            for name, d in zip(names, own):
                arms[name].append(-1 if d is None else place[d[0]])
            found.append({"answers": [{"text": self.tokenizer.decode(list(w)).strip(), "tokens": list(w), "log chance": round(v, 3)} for w, v in seen.items()], "arms": dict(arms), "tokens inside the gate, by step": [round(float(np.mean([g for s, g in gates[i] if s == k])), 2) for k in sorted({s for s, _ in gates[i]})], "steps with more candidates than counted": cut})
        return found

    @torch.no_grad()
    def yes(self, texts: Sequence[str], batch: int) -> list[float]:
        """Log probability of yes minus that of no. Rows are filled up behind their end, which a causal model does not see."""
        words = [torch.tensor(sorted({self.ids(w)[0] for w in pair}), device=self.device) for pair in (("Yes", "yes"), ("No", "no"))]
        ids, out = [self.ids(knowledge.KREA + t + knowledge.TURN) for t in texts], [0.0] * len(texts)
        order = sorted(range(len(ids)), key=lambda i: len(ids[i]))
        for k in range(0, len(order), batch):
            part = order[k : k + batch]
            longest = len(ids[part[-1]])
            x = torch.tensor([ids[i] + [0] * (longest - len(ids[i])) for i in part], device=self.device)
            state = self.model(input_ids=x, use_cache=False).last_hidden_state
            log = self._logits(state[torch.arange(len(part), device=self.device), torch.tensor([len(ids[i]) - 1 for i in part], device=self.device)])
            for i, v in zip(part, (log[:, words[0]].logsumexp(-1) - log[:, words[1]].logsumexp(-1)).tolist()):
                out[i] = round(v, 4)
        return out


def ordered(categories: Sequence[int], entries, seed: int) -> list[int]:
    """One category of each domain in turn, in random order. Any beginning of the list is spread over domains and lengths."""
    g, by = random.Random(seed), defaultdict(list)
    for c in sorted(categories):
        by[entries[c]["domain"]].append(c)
    for own in by.values():
        g.shuffle(own)
    out = []
    while by:
        names = sorted(by)
        g.shuffle(names)
        for d in names:
            out.append(by[d].pop())
            if not by[d]:
                del by[d]
    return out


def work_of(args, plan: Mapping, entries, hidden: set[int]) -> dict[str, tuple[str, str]]:
    """What is asked, in the order of the run."""
    parts = last.drawn(args.notes, args.last_plan, hidden)
    used = {k for k, r in args.last_answers.items() if r["part"] == last.UNSEEN}
    out = {str(c): (DEVELOPMENT, entries[c]["prompt"]) for c in parts[last.DEVELOPMENT]}
    for name, source, key in ((DEV_FIXED, args.last_plan, "fixed"), (DEV_OPEN, args.last_plan, "open"), (FIXED, plan, "fixed"), (OPEN, plan, "open")):
        out |= {f"{name} {i}": (name, p) for i, p in enumerate(source[f"{key} prompts"])}
    return out | {str(c): (UNSEEN, entries[c]["prompt"]) for c in ordered([c for c in parts[last.UNSEEN] if str(c) not in used], entries, plan["seed"])}


def measure(args, plan: Mapping, entries, hidden: set[int]) -> int:
    clock = choice.Clock(args.started or time.time(), args.seconds)
    if (args.out / "run.json").exists():
        raise SystemExit("this folder holds an earlier result")
    work = work_of(args, plan, entries, hidden)
    result: dict = {"code": generate.code_state(contract.ROOT), "limit in seconds, from the start of the process": args.seconds, "stopped": None, "seconds": {}, "asked": dict(Counter(k for k, _ in work.values())), "blocks": []}

    def log(text: str) -> None:
        result["seconds"][text] = round(clock.elapsed(), 1)
        if args.device == "cuda":
            result["peak allocated gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
        (args.out / "run.json").write_text(json.dumps(result, indent=1) + "\n", "utf-8")
        print(f"{clock.elapsed():.0f} s: {text}", flush=True)

    log("started")
    encoder = args.reader(args)
    site = Sampler(encoder.model, encoder.tokenizer)
    site.wording = sites.WORDINGS[args.old_plan["wording"]]
    known = min(len(encoder.tokenizer) if hasattr(encoder.tokenizer, "__len__") else len(site.table), len(site.table))
    use = recurrence.Basis(site.table, site.ends, known).use
    log("encoder loaded")
    gumbel = noise(plan, len(site.table)).to(site.device)
    log("noise ready")

    def draw(keys: Sequence[str], together: int) -> dict:
        by, found = defaultdict(list), {}
        for k in keys:
            by[len(site.ids(site.request(work[k][1])))].append(k)
        for own in by.values():
            for i in range(0, len(own), together):
                part = own[i : i + together]
                found |= zip(part, site.tree([work[k][1] for k in part], gumbel, use, plan))
        return found

    def block(keys: Sequence[str]) -> dict:
        began = time.time()
        found = draw(keys, plan["prompts_in_a_batch"])
        drawn = time.time()
        fill = lambda q, k, a="": q.replace("{subject}", work[k][1]).replace("{answer}", a)
        asked = [(k, j, name) for k in keys for j in range(len(found[k]["answers"])) for name in plan["questions"]]
        for (k, j, name), v in zip(asked, site.yes([fill(plan["questions"][name], k, found[k]["answers"][j]["text"]) for k, j, name in asked], plan["check_batch"])):
            found[k]["answers"][j].setdefault("check", {})[name] = v
        for k, v in zip(keys, site.yes([fill(plan["expandable"], k) for k in keys], plan["check_batch"])):
            found[k]["expandable"] = v
        result["blocks"].append({"prompts": len(keys), "different answers": sum(len(r["answers"]) for r in found.values()), "questions": len(asked) + len(keys), "seconds, draws": round(drawn - began, 2), "seconds, check": round(time.time() - drawn, 2)})
        return found

    order, got, longest = list(work), {}, 0.0
    front = [k for k in order if work[k][0] != UNSEEN]
    back = [k for k in order if work[k][0] == UNSEEN]
    for keys in [part[i : i + plan["block"]] for part in (front, back) for i in range(0, len(part), plan["block"])]:
        if clock.left() < 1.3 * longest + 6:
            result["stopped"] = "the time limit"
            break
        began = time.time()
        got |= block(keys)
        longest = max(longest, time.time() - began)
        log(f"{len(got)} of {len(work)} prompts")
        if len(result["blocks"]) == 1:
            result["expected seconds for all prompts"] = round(clock.elapsed() + longest / len(keys) * (len(work) - len(keys)), 1)
    (args.out / "answers.json").write_text(json.dumps({k: {"part": work[k][0], "prompt": work[k][1], **r} for k, r in got.items()}, ensure_ascii=False) + "\n", "utf-8")
    log("answers saved")
    if not result["stopped"] and clock.left() > 12:
        again = {}
        for k in back[: plan["repeated_categories"]]:
            if clock.left() < 5:
                break
            r = draw([k], 1)[k]
            again[k] = {a: [r["answers"][j]["text"] if j >= 0 else UNFINISHED for j in v] for a, v in r["arms"].items()}
        (args.out / "again.json").write_text(json.dumps(again, ensure_ascii=False) + "\n", "utf-8")
        log(f"{len(again)} categories again, each alone in its batch")
    log("end")
    return 0


# Policies


def text(r: Mapping, j: int | None) -> str | None:
    return None if j is None else UNFINISHED if j < 0 else r["answers"][j]["text"]


def score_of(answer: Mapping, check: str) -> float:
    return min(answer["check"][k] for k in ("member", "real", "specific")) if check == THREE else answer["check"][check]


def checked(r: Mapping, arm: str, frozen: Mapping, plan: Mapping, expand: bool = True) -> list[dict]:
    """For each seed the first of its three draws that passes. ``answer``: ``None`` if the prompt stays as it is."""
    if expand and r["expandable"] < frozen["expandable from"]:
        return [{"answer": None, "attempts": 0, "why": KEPT} for _ in range(plan["seeds"])]
    out = []
    for s in range(plan["seeds"]):
        for a in range(plan["attempts"]):
            j = r["arms"][arm][a * plan["seeds"] + s]
            if j >= 0 and score_of(r["answers"][j], frozen["check"]) >= frozen["accept from"]:
                out.append({"answer": j, "attempts": a + 1, "why": "accepted"})
                break
        else:
            out.append({"answer": None, "attempts": plan["attempts"], "why": FALLBACK})
    return out


def pushed(notes: Mapping[int, Mapping], key: str, seeds: int) -> list[str]:
    return [a for a, _ in notes[int(key)]["answers"][1 : seeds + 1]]


# Labels


def ask(got: Mapping, plan: Mapping, notes: Mapping, frozen: Mapping | None, old: Mapping) -> list[dict]:
    """Answers without a label, in random order. Development first; the rest only with a frozen policy.

    ``known``: earlier labels of the same prompt, so that the same thing keeps the same name.
    """
    g, out = random.Random(plan["seed"]), []
    for key in g.sample(sorted(got), len(got)):
        r, tuned = got[key], got[key]["part"] in TUNED
        if tuned == (frozen is not None):
            continue
        texts = {text(r, j) for a, v in r["arms"].items() for j in (v if tuned or a in (STRONGEST, frozen["arm"]) else v[: plan["seeds"]])}
        if r["part"] == UNSEEN:
            texts |= set(pushed(notes, key, plan["seeds"]))
        if not tuned:
            texts |= {text(r, x["answer"]) for x in checked(r, plan["reference"], frozen, plan, False) if x["answer"] is not None}
        texts = sorted({last.words(t) for t in texts if t and t != UNFINISHED and last.words(t)} - set(old.get(key, {})))
        g.shuffle(texts)
        out.append({"id": key, "task": "fixed" if r["part"] in (FIXED, DEV_FIXED) else "kind", "prompt": r["prompt"], "known": [[a, *x[:3]] for a, x in old.get(key, {}).items()], "answers": texts})
    return out


def earlier_labels(got: Mapping, labels: Mapping, last_answers: Mapping) -> dict:
    """Labels of the test before for the same prompts, under the keys of this one."""
    by = {r["prompt"]: k for k, r in last_answers.items()}
    return {k: dict(labels[by[r["prompt"]]]) for k, r in got.items() if r["part"] in TUNED}


# Thresholds


def separation(good: Sequence[float], bad: Sequence[float]) -> float | None:
    """Chance that a good answer has a higher value than a bad one."""
    if not len(good) or not len(bad):
        return None
    a, b = np.asarray(good)[:, None], np.asarray(bad)[None]
    return round(float((a > b).mean() + (a == b).mean() / 2), 4)


def letters(got: Mapping, label: Mapping, parts: Sequence[str]) -> list[tuple[str, Mapping, tuple]]:
    return [(k, a, label[k][last.words(a["text"])]) for k, r in got.items() if r["part"] in parts for a in r["answers"] if last.words(a["text"]) in label[k]]


def read_of(r: Mapping, label: Mapping, picks: Sequence[int | None], default: str) -> dict[str, float]:
    """The values of the test before. A kept prompt is neither valid nor invalid."""
    texts = [text(r, j) for j in picks]
    ranks = [0] * len(texts)
    v = last.values([t if t is not None else "" for t in texts], default, label, ranks)
    kept = sum(t is None for t in texts) / len(texts)
    v["letter U"] -= kept
    v["prompt kept"] = kept
    v["invalid"] = 1 - v["valid"] - kept
    base = label.get(last.words(default), ("U", "", ""))
    alike = lambda x: x[0] == base[0] == "V" and x[2] == base[2]
    v["repeats the default"] = float(np.mean([t is not None and (last.words(t) == last.words(default) or alike(label.get(last.words(t), ("U", "", "")))) for t in texts]))
    v["longer than four tokens"] = float(np.mean([j is not None and j >= 0 and len(r["answers"][j]["tokens"]) > 4 for j in picks]))
    return v


def calibrate(got: Mapping, label: Mapping, plan: Mapping) -> dict:
    """From development prompts alone: the all-token setting, the check and its threshold, the threshold of expansion."""
    seeds, rule = plan["seeds"], plan["rule"]
    part = [k for k, r in got.items() if r["part"] == DEVELOPMENT]
    all_ = plan["seeds"] * plan["attempts"]
    table = {a: {m: round(float(np.mean([read_of(got[k], label[k], got[k]["arms"][a][:all_], text(got[k], got[k]["arms"][STRONGEST][0]))[m] for k in part])), 4) for m in (last.MAIN, "valid")} for a in plan["arms"]}
    fit = [a for a in plan["eligible"] if table[a]["valid"] >= table[plan["reference"]]["valid"] - rule["valid_loss"]]
    arm = max(fit, key=lambda a: table[a][last.MAIN]) if fit else max(plan["eligible"], key=lambda a: table[a]["valid"])
    rows = letters(got, label, (DEVELOPMENT, DEV_OPEN, DEV_FIXED))
    power = {c: separation([score_of(a, c) for _, a, x in rows if x[0] == "V"], [score_of(a, c) for _, a, x in rows if x[0] != "V"]) for c in ("whole", THREE)}
    check = max(power, key=lambda c: power[c] or 0)
    good = sorted(score_of(a, check) for _, a, x in rows if x[0] == "V")
    accept = good[int(rule["rejected_valid"] * len(good))]
    yes, no = ([r["expandable"] for r in got.values() if r["part"] in p] for p in ((DEVELOPMENT, DEV_OPEN), (DEV_FIXED,)))
    spots = sorted({*yes, *no})
    middle = [spots[0] - 1, *((a + b) / 2 for a, b in pairwise(spots)), spots[-1] + 1]
    balance = lambda t: (np.mean([v >= t for v in yes]) + np.mean([v < t for v in no])) / 2
    best = max(balance(t) for t in middle)
    line = [t for t in middle if balance(t) == best]
    return {"arm": arm, "all-token arm keeps validity": bool(fit), "check": check, "accept from": accept, "expandable from": round(float(line[len(line) // 2]), 4), "on development prompts": {"arms": table, "separation": power, "expandable, right on both sides": round(float(best), 4), "seeds and draws": [seeds, all_]}}


# Values


def compared(a: Sequence[int], b: Sequence[int], r: Mapping, label: Mapping) -> Counter:
    """Draws with the same first token: the reference against sampling behind it."""
    out: Counter = Counter()
    for i, j in zip(a, b):
        x, y = (label.get(last.words(text(r, k)), ("U", "", "", False)) if k >= 0 else ("U", "", "", False) for k in (i, j))
        if i == j:
            out["same tokens"] += 1
        elif x[0] == y[0] == "V":
            out["another spelling or synonym" if x[1] == y[1] else "another identity, same picture" if x[2] == y[2] else "another visual kind"] += 1
        elif x[0] == "V":
            out["valid before, now " + ("unfinished" if j < 0 else "cut short" if i >= 0 and r["answers"][i]["tokens"][: len(r["answers"][j]["tokens"])] == r["answers"][j]["tokens"] else "too general" if y[0] == "G" else "unreal or broken" if y[0] == "U" else "no member or breaks a condition")] += 1
        else:
            out["invalid before, now valid" if y[0] == "V" else "invalid both times"] += 1
    return out


def branches(picks: Sequence[int], r: Mapping, label: Mapping) -> dict[str, float]:
    """Valid visual kinds that share their first one or two tokens with another valid visual kind of the same arm."""
    kinds = defaultdict(set)
    for j in picks:
        if j >= 0:
            x = label.get(last.words(text(r, j)), ("U",))
            if x[0] == "V":
                kinds[x[2]].add(tuple(r["answers"][j]["tokens"]))
    out = {}
    for n in (1, 2):
        heads = defaultdict(set)
        for k, paths in kinds.items():
            for p in paths:
                if len(p) >= n:
                    heads[p[:n]].add(k)
        out[f"valid visual kinds behind a shared start of {n}"] = float(len(set().union(*(v for v in heads.values() if len(v) > 1))))
        out[f"valid visual kinds lost with one kind for each start of {n}"] = float(max(0, len(kinds) - len(heads)))
    return out


def judge(got: Mapping, label: Mapping, frozen: Mapping, notes: Mapping, again: Mapping, plan: Mapping) -> dict:
    n, ref, old, rule, chosen = plan["seeds"], plan["reference"], plan["earlier reference"], plan["rule"], frozen["arm"]
    filtered, control, plain = f"{chosen}, checked", f"{ref}, checked", f"{chosen}, checked, always expanded"
    table: dict = {p: defaultdict(dict) for p in (UNSEEN, FIXED, OPEN)}
    tries: dict = {p: defaultdict(list) for p in table}
    draws, many, branch = Counter(), {p: defaultdict(list) for p in table}, defaultdict(list)
    for k, r in got.items():
        p = r["part"]
        if p not in table:
            continue
        own, default = label[k], text(r, r["arms"][STRONGEST][0])
        for a in plan["arms"]:
            table[p][a][k] = read_of(r, own, r["arms"][a][:n], default)
        if p == UNSEEN:
            made = {**r, "answers": [{"text": t, "tokens": []} for t in pushed(notes, k, n)]}
            table[p][old][k] = read_of(made, own, range(n), default)
            draws += compared(r["arms"][ref][:n], r["arms"]["every token, T 2"][:n], r, own)
            for a in plan["arms"]:
                branch[a].append(branches(r["arms"][a][:n], r, own))
        for name, arm, expand in ((filtered, chosen, True), (plain, chosen, False), (control, ref, False)):
            got_ = checked(r, arm, frozen, plan, expand)
            tries[p][name] += [(x["why"], x["attempts"], k) for x in got_]
            table[p][name][k] = read_of(r, own, [x["answer"] for x in got_], default)
        looks = [own[last.words(text(r, j))][2] if j >= 0 and last.words(text(r, j)) in own and own[last.words(text(r, j))][0] == "V" else None for j in r["arms"][chosen]]
        for d in (1, 2, 4, 8, 16, 24, 32, 48):
            if d <= len(looks):
                many[p][d].append(last.coverage(looks, d))
    mean = lambda p, a, m: float(np.mean([v[m] for v in table[p][a].values()]))

    def gap(a: str, b: str, m: str, p: str = UNSEEN) -> list[float]:
        return sites.interval([table[p][a][k][m] - table[p][b][k][m] for k in table[p][a]])

    def against(a: str, b: str) -> dict:
        change = [table[UNSEEN][a][k][last.MAIN] - table[UNSEEN][b][k][last.MAIN] for k in table[UNSEEN][a]]
        return {"gain": round(mean(UNSEEN, a, last.MAIN) / max(mean(UNSEEN, b, last.MAIN), 1e-9), 3), **{m: gap(a, b, m) for m in (last.MAIN, "effective valid identities", "different valid visual kinds", "valid", "invalid", "two seeds, two different valid visual kinds", "leading visual kind, share of all seeds")}, "categories better / same / worse": [int(sum(x > 0.25 for x in change)), int(sum(abs(x) <= 0.25 for x in change)), int(sum(x < -0.25 for x in change))]}

    def verdict(a: str) -> dict:
        x, y = against(a, old), against(a, ref)
        goal = {"1.5 times the earlier reference": x["gain"] >= rule["gain"], "at most 5 points more invalid answers": x["invalid"][0] <= rule["valid_loss"]}
        return {"goal": goal, "reaches the goal": all(goal.values()), "better than first-token sampling": y[last.MAIN][1] > 0 and y["invalid"][0] <= rule["valid_loss"]}

    # The check by itself, on answers of the evaluation prompts
    rows, check, power = letters(got, label, tuple(table)), {}, {}
    passed = lambda a: score_of(a, frozen["check"]) >= frozen["accept from"]
    share = lambda v: [round(float(np.mean(v)), 4) if v else None, len(v)]
    for name, own in (("valid, rejected", [r for r in rows if r[2][0] == "V"]), ("valid and rare, rejected", [r for r in rows if r[2][0] == "V" and r[2][3]]), *((f"{t}, accepted", [r for r in rows if r[2][0] == x]) for t, x in (("too general", "G"), ("breaks a condition", "C"), ("no member", "W"), ("unreal or broken", "U")))):
        check[name] = share([passed(a) != name.endswith("rejected") for _, a, _ in own])
    check["other thing for a fixed prompt, accepted"] = share([passed(a) for k, a, x in rows if got[k]["part"] == FIXED and x[0] in "WC"])
    check["breaks a condition of an open prompt, accepted"] = share([passed(a) for k, a, x in rows if got[k]["part"] == OPEN and x[0] in "CW"])
    for q in (*plan["questions"], THREE):
        good = [score_of(a, q) for _, a, x in rows if x[0] == "V"]
        power[q] = {"all invalid": separation(good, [score_of(a, q) for _, a, x in rows if x[0] != "V"])} | {x: separation(good, [score_of(a, q) for _, a, y in rows if y[0] == x]) for x in "GCWU"}
    power["chance of the answer itself"] = {"all invalid": separation([a["log chance"] for _, a, x in rows if x[0] == "V"], [a["log chance"] for _, a, x in rows if x[0] != "V"])}
    expand = {p: share([r["expandable"] >= frozen["expandable from"] for r in got.values() if r["part"] == p]) for p in PARTS}
    apart = separation([r["expandable"] for r in got.values() if r["part"] in (UNSEEN, OPEN)], [r["expandable"] for r in got.values() if r["part"] == FIXED])

    def trying(p: str, name: str) -> dict:
        x = tries[p][name]
        used = [t for t in x if t[0] != KEPT]
        reach = [sum(t[1] >= i for t in used) for i in range(1, plan["attempts"] + 1)]
        taken = [sum(t[0] == "accepted" and t[1] == i for t in used) for i in range(1, plan["attempts"] + 1)]
        made = sum(t[1] for t in x) / max(len(table[p][name]), 1)
        kinds = mean(p, name, "different valid visual kinds")
        return {"seeds": len(x), "not expandable": round(1 - len(used) / max(len(x), 1), 4), "fallback after all attempts": round(sum(t[0] == FALLBACK for t in x) / max(len(x), 1), 4), "mean attempts": round(sum(t[1] for t in x) / max(len(used), 1), 3), "accepted at attempt": [round(a / b, 4) if b else None for a, b in zip(taken, reach)], "questions for each delivered choice": round((sum(t[1] for t in x) * (3 if frozen["check"] == THREE else 1) + (len(x) if name == filtered else 0) / n) / max(len(x), 1), 3), "candidates for 16 seeds": round(made, 2), "different valid visual kinds": round(kinds, 3), "unchecked sampling with the same number of candidates": round(float(np.interp(made, sorted(many[p]), [np.mean(many[p][d]) for d in sorted(many[p])])), 3)}

    stable = {a: round(float(np.mean([last.words(x) == last.words(text(got[k], j)) for k, v in again.items() for x, j in zip(v[a], got[k]["arms"][a])])), 4) for a in plan["arms"]} if again else {}
    total = sum(draws.values())
    policies = [*plan["arms"], filtered, plain, control]
    return {
        "frozen": {k: frozen[k] for k in ("arm", "check", "accept from", "expandable from")}, "categories": len(table[UNSEEN][ref]),
        "verdict": {a: verdict(a) for a in policies},
        "against the earlier reference": {a: against(a, old) for a in policies}, "against first-token sampling": {a: against(a, ref) for a in policies if a != ref}, "checked against unchecked": against(plain, chosen),
        "same first tokens, T 2: sampling behind them": {k: round(v / total, 4) for k, v in draws.most_common()},
        "branches": {a: {m: round(float(np.mean([x[m] for x in v])), 3) for m in v[0]} for a, v in branch.items()},
        "check": check, "separation": power, "expanded": expand, "separation of expandable and fixed prompts": apart,
        "attempts": {p: {name: trying(p, name) for name in (filtered, plain, control)} for p in table},
        "coverage of the unchecked arm by draws": {p: {str(d): round(float(np.mean(v)), 3) for d, v in x.items()} for p, x in many.items()},
        "means": {p: {a: {m: sites.interval([v[m] for v in x.values()]) for m in next(iter(x.values()))} for a, x in own.items()} for p, own in table.items()},
        "again, each category alone": stable, "first token groups": {"tokens inside the gate at the first step, median": float(np.median([r["tokens inside the gate, by step"][0] for r in got.values() if r["part"] == UNSEEN])), "at the second step": round(float(np.mean([r["tokens inside the gate, by step"][1] for r in got.values() if r["part"] == UNSEEN and len(r["tokens inside the gate, by step"]) > 1])), 2)},
        "by category": {k: {a: {m: round(table[UNSEEN][a][k][m], 3) for m in (last.MAIN, "valid", "invalid")} for a in table[UNSEEN]} for k in table[UNSEEN][ref]},
    }  # fmt: skip


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("measure", "ask", "calibrate", "judge"))
    for name in ("weights", "text-encoder", "tokenizer"):
        parser.add_argument(f"--{name}", type=Path)
    parser.add_argument("--out", type=Path, default=FOLDER)
    parser.add_argument("--seconds", type=float, default=110, help="limit from the start of the process, loading included")
    parser.add_argument("--started", type=float, help="time at which the process was started, in seconds since 1970")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args(argv)
    load = lambda p: json.loads(p.read_text("utf-8"))
    lines = lambda p: [json.loads(x) for x in p.read_text("utf-8").splitlines() if x.strip()]
    args.reader, args.old_plan, args.last_plan = learned_feedback.load_encoder, load(before.PLAN), load(last.PLAN)
    args.notes, args.last_answers = load(before.FOLDER / "seeded.json"), load(last.FOLDER / "answers.json")
    args.out.mkdir(parents=True, exist_ok=True)
    plan, entries = load(PLAN), relations.load(relations.ENTRIES)
    if args.command == "measure":
        return measure(args, plan, entries, residual.reserved(entries))
    got, notes = load(args.out / "answers.json"), {r["category"]: r for r in args.notes}
    label = earlier_labels(got, last.read_labels(lines(last.FOLDER / "labels.jsonl"), lines(last.FOLDER / "blind.jsonl")), args.last_answers)
    frozen, new = args.out / "frozen.json", args.out / "labels-development.jsonl"
    if args.command == "ask":
        name = "blind-evaluation.jsonl" if frozen.exists() else "blind-development.jsonl"
        shown = ask(got, plan, notes, load(frozen) if frozen.exists() else None, label)
        (args.out / name).write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in shown), "utf-8")
        print(len(shown), "prompts,", sum(len(x["answers"]) for x in shown), "answers")
        return 0
    for k, own in last.read_labels(lines(new), lines(args.out / "blind-development.jsonl")).items():
        label[k] |= own
    if args.command == "calibrate":
        found = calibrate(got, label, plan)
        frozen.write_text(json.dumps(found, indent=1) + "\n", "utf-8")
        print(json.dumps(found, indent=1))
        return 0
    label |= last.read_labels(lines(args.out / "labels-evaluation.jsonl"), lines(args.out / "blind-evaluation.jsonl"))
    again = args.out / "again.json"
    found = judge(got, label, load(frozen), notes, load(again) if again.exists() else {}, plan)
    (args.out / "score.json").write_text(json.dumps(found, indent=1, ensure_ascii=False) + "\n", "utf-8")
    print(json.dumps(found["verdict"], indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
