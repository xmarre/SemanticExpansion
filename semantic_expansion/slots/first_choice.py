"""Can the encoder's first token be chosen more widely, while the rest of the answer stays the encoder's own strongest-token loop?

``measure``: the only step with the encoder, on the GPU. First-token scores of the unchanged and the pushed request, the choice of every arm, and its completion.
``blind``: all different answers without their arms. ``judge``: values from the labels. CPU.
Protocol: ``docs/experiments/krea2-first-choice.md``.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from collections import Counter, defaultdict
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
from semantic_expansion.slots import learned_feedback, relations, residual

PLAN = contract.ROOT / "experiments" / "first-choice.json"
FOLDER = contract.ROOT / "results" / "krea2-first-choice"
UNSEEN, DEVELOPMENT, FIXED, OPEN = PARTS = ("unseen", "development", "fixed", "open")
VALID, GENERAL, CONFLICT, OTHER, UNREAL = LETTERS = "VGCWU"
UNFINISHED = "<unfinished>"
STEPS = (1, 2, 4, 8, 16)


# The first token


def noise(seed: int, count: int, size: int) -> torch.Tensor:
    """Gumbel noise of each semantic seed. It comes from the CPU, so no device or batch changes it."""
    u = torch.stack([torch.rand(size, generator=torch.Generator().manual_seed(seed + s), dtype=torch.float64) for s in range(count)])
    return -(-u.clamp(1e-15, 1 - 1e-15).log()).log().float()


def scores(arm: Mapping, plain: torch.Tensor, pushed: torch.Tensor | None, gumbel: torch.Tensor | None, use: torch.Tensor, gate: float) -> torch.Tensor:
    """What the arm maximizes. ``plain``: logits of the unchanged request, ``pushed``: logits under the push.

    ``pushed - k * plain`` equals ``(1 - k) * (plain + (pushed - plain) / (1 - k))``. So lowering by ``k`` is the push of the logits, made ``1 / (1 - k)`` times larger.
    """
    x = plain / arm["heat"] + gumbel if "heat" in arm else pushed - arm.get("lowered", 0) * plain
    allowed = use.expand_as(x)
    if arm.get("gate"):
        low = plain.masked_fill(~use, -torch.inf).amax(-1, keepdim=True) + float(np.log(gate))
        allowed = allowed & (plain >= low)
    return x.masked_fill(~allowed, -torch.inf)


class Chooser(recurrence.Loop):
    @torch.no_grad()
    def complete(self, first: torch.Tensor, store: Sequence[tuple], steps: int) -> list[list[int] | None]:
        """The strongest-token loop behind a given first token. ``None``: no end within ``steps`` tokens."""
        cache = DynamicCache()
        for i, (k, v) in enumerate(store):
            cache.update(k, v, i)
        said, token, open_ = [first], first, torch.ones(len(first), dtype=torch.bool, device=self.device)
        for _ in range(steps):
            out = self.model(input_ids=token[:, None], past_key_values=cache, use_cache=True)
            cache, token = out.past_key_values, self._logits(out.last_hidden_state[:, -1]).argmax(-1)
            open_ = open_ & ~torch.isin(token, self.ends)
            said.append(token)
            if not open_.any():
                break
        ends = set(self.ends.tolist())
        rows = [(r, next((i for i, t in enumerate(r) if t in ends), None)) for r in torch.stack(said, 1).tolist()]
        return [None if n is None else r[:n] for r, n in rows]

    def text(self, row: Sequence[int] | None) -> str:
        return UNFINISHED if row is None else self.tokenizer.decode(row).strip()


def explore(site: Chooser, prompts: Sequence[str], strengths: Sequence[float], ways: torch.Tensor, gumbel: torch.Tensor, use: torch.Tensor, plan: Mapping) -> list[dict]:
    """All arms for prompts whose requests have one length."""
    point, steps, size, count = plan["site"], plan["answer_tokens"], len(ways), len(prompts)
    ids, at = site.place(prompts)
    norm = site.norms(ids, at, point)
    state, calm = site.begin(ids, (point, at, torch.zeros(count, ways.shape[1], device=site.device)))
    plain = site._logits(state)
    log, order = plain.log_softmax(-1), plain.masked_fill(~use, -torch.inf).argsort(-1, descending=True)
    rank = torch.empty_like(order).scatter_(1, order, torch.arange(order.shape[1], device=site.device).expand_as(order))
    wide = plain.repeat_interleave(size, 0)
    owner = torch.arange(count, device=site.device).repeat_interleave(size)
    out = [{"default": None, "arms": {}, "top": log[i].topk(min(200, log.shape[1]))} for i in range(count)]
    for i, row in enumerate(site.complete(order[:, 0], calm, steps)):
        out[i]["default"] = site.text(row)

    def from_calm(first: torch.Tensor) -> list[str]:
        """Equal first tokens of one prompt have one completion behind the unchanged request."""
        pair, back = torch.unique(torch.stack([owner, first], 1), dim=0, return_inverse=True)
        rows = site.complete(pair[:, 1], [(k[pair[:, 0]], v[pair[:, 0]]) for k, v in calm], steps)
        return [site.text(rows[i]) for i in back.tolist()]

    def keep(name: str, x: torch.Tensor, store) -> None:
        best = x.topk(2, -1)
        first = best.indices[:, 0]
        same = from_calm(first)
        own = same if store is None else [site.text(r) for r in site.complete(first, store, steps)]
        for i in range(count):
            part = slice(i * size, (i + 1) * size)
            t = first[part]
            out[i]["arms"][name] = {"answers": own[part], **({} if store is None else {"behind the unchanged request": same[part]}), "first": t.tolist(), "rank": rank[i, t].tolist(), "chance": [round(v, 6) for v in log[i, t].exp().tolist()], "lead": [round(v, 4) for v in (best.values[part, 0] - best.values[part, 1]).clamp(max=99).tolist()]}

    arms = plan["arms"]
    for name, arm in arms.items():
        if "heat" in arm:
            keep(name, scores(arm, wide, None, gumbel.repeat(count, 1), use, plan["gate"]), None)
    for power in dict.fromkeys(a["push"] for a in arms.values() if "push" in a):
        delta = torch.cat([ways * s * n * power for s, n in zip(strengths, norm)])
        state, store = site.begin(ids.repeat_interleave(size, 0), (point, at.repeat_interleave(size, 0), delta))
        pushed = site._logits(state)
        for name, arm in arms.items():
            if arm.get("push") == power:
                keep(name, scores(arm, wide, pushed, None, use, plan["gate"]), store)
        del store, pushed
    return out


def drawn(notes: Sequence[Mapping], plan: Mapping, hidden: set[int]) -> dict[str, list[int]]:
    """Categories by part. The development categories were left out of every fit before."""
    unseen = sorted(r["category"] for r in notes if r["part"] == before.UNSEEN)
    held = sorted(r["category"] for r in notes if before.HELD in r["part"])
    if (set(unseen) | set(held)) & hidden:
        raise SystemExit("a reserved category would be read")
    return {UNSEEN: unseen, DEVELOPMENT: sorted(random.Random(plan["seed"]).sample(held, plan["development_categories"]))}


def measure(args, plan: Mapping, entries, hidden: set[int]) -> int:
    clock, old = choice.Clock(args.started or time.time(), args.seconds), args.old_plan
    if (args.out / "run.json").exists():
        raise SystemExit("this folder holds an earlier result")
    notes = {r["category"]: r for r in args.notes}
    parts = drawn(args.notes, plan, hidden)
    result: dict = {"code": generate.code_state(contract.ROOT), "limit in seconds, from the start of the process": args.seconds, "stopped": None, "seconds": {}, "parts": {k: len(v) for k, v in parts.items()}}

    def log(text: str) -> None:
        result["seconds"][text] = round(clock.elapsed(), 1)
        if args.device == "cuda":
            result["peak allocated gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
        (args.out / "run.json").write_text(json.dumps(result, indent=1) + "\n", "utf-8")
        print(f"{clock.elapsed():.0f} s: {text}", flush=True)

    log("started")
    encoder = args.reader(args)
    site = Chooser(encoder.model, encoder.tokenizer)
    site.wording = sites.WORDINGS[old["wording"]]
    known = min(len(encoder.tokenizer) if hasattr(encoder.tokenizer, "__len__") else len(site.table), len(site.table))
    use = recurrence.Basis(site.table, site.ends, known).use
    size, full = plan["seeds"], {**plan, "site": old["site"]}
    ways, gumbel = before.pushes(old, site.table.shape[1])[:size].to(site.device), noise(plan["seed"], size, len(site.table)).to(site.device)
    log("encoder loaded")

    work = {**{str(c): (k, entries[c]["prompt"], notes[c]["strength"]) for k in (DEVELOPMENT, UNSEEN) for c in parts[k]}}
    asked = {f"{k} {i}": (k, p) for k in (FIXED, OPEN) for i, p in enumerate(plan[f"{k} prompts"])}
    for key, (k, p) in asked.items():
        found = before.seeded(site, [p], {**old, "answer_tokens": 1, "points": [0]})[0]
        work[key] = (k, p, found["strength"])
    log(f"strengths of {len(asked)} prompts")

    def batches(keys: Sequence[str], rows: int) -> list[list[str]]:
        by = defaultdict(list)
        for k in keys:
            by[len(site.ids(site.request(work[k][1])))].append(k)
        n = max(1, rows // size)
        return [own[i : i + n] for own in by.values() for i in range(0, len(own), n)]

    def run(groups: Sequence[Sequence[str]], reserve: float) -> dict:
        found, longest = {}, 0.0
        for part in groups:
            if clock.left() < 1.5 * longest + reserve:
                result["stopped"] = "the time limit"
                break
            began = time.time()
            found |= zip(part, explore(site, [work[k][1] for k in part], [work[k][2] for k in part], ways, gumbel, use, full))
            longest = max(longest, time.time() - began)
        return found

    order = [k for name in (FIXED, OPEN, DEVELOPMENT, UNSEEN) for k in sorted(k for k in work if work[k][0] == name)]
    groups = [g for name in (FIXED, OPEN, DEVELOPMENT) for g in batches([k for k in order if work[k][0] == name], plan["rows_in_a_batch"])]
    # A stop would leave a random part of the unseen categories
    last = batches([k for k in order if work[k][0] == UNSEEN], plan["rows_in_a_batch"])
    random.Random(plan["seed"]).shuffle(last)
    got = run(groups + last, 6)
    top = {k: r.pop("top") for k, r in got.items()}
    (args.out / "answers.json").write_text(json.dumps({k: {"part": work[k][0], "prompt": work[k][1], "strength": work[k][2], **r} for k, r in got.items()}, ensure_ascii=False) + "\n", "utf-8")
    np.savez_compressed(args.out / "first.npz", **{f"{k}/{n}": v.cpu().numpy().astype(t) for k, x in top.items() for n, v, t in (("log", x.values, np.float32), ("token", x.indices, np.int32))})
    log(f"{len(got)} prompts, all arms")
    if not result["stopped"]:
        some = random.Random(plan["seed"]).sample([k for k in got if work[k][0] == UNSEEN], min(plan["repeated_categories"], len(parts[UNSEEN])))
        again = run([[k] for k in some], 3)
        for r in again.values():
            r.pop("top")
        (args.out / "again.json").write_text(json.dumps(again, ensure_ascii=False) + "\n", "utf-8")
        log(f"{len(again)} categories again, each alone in its batch")
    log("end")
    return 0


# Judgment


def words(text: str) -> str:
    return " ".join(choice.plain(text))


def blind(got: Mapping, seed: int) -> list[dict]:
    """Every different answer of every prompt, in random order and without its source."""
    g, out = random.Random(seed), []
    for key in g.sample(sorted(got), len(got)):
        r = got[key]
        texts = sorted({words(a) for x in [[r["default"]], *(v["answers"] for v in r["arms"].values())] for a in x if a != UNFINISHED and words(a)})
        g.shuffle(texts)
        out.append({"id": key, "task": "fixed" if r["part"] == FIXED else "kind", "prompt": r["prompt"], "answers": texts})
    return out


def read_labels(lines: Sequence[Mapping], shown: Sequence[Mapping]) -> dict[str, dict[str, tuple[str, str, str, bool]]]:
    """``labels``: one list for each answer: letter, identity, visual kind, and 1 for a rare kind."""
    by, out = {x["id"]: x["labels"] for x in lines}, {}
    for s in shown:
        own = by[s["id"]]
        if len(own) != len(s["answers"]) or any(x[0] not in LETTERS for x in own):
            raise ValueError(f"{s['id']}: {len(own)} labels for {len(s['answers'])} answers")
        out[s["id"]] = {a: (x[0], *(str(v).strip().lower() if x[0] == VALID and v else "" for v in x[1:3]), bool(x[3])) for a, x in zip(s["answers"], own)}
        if any(v[0] == VALID and not (v[1] and v[2]) for v in out[s["id"]].values()):
            raise ValueError(f"{s['id']}: a valid answer without identity")
    return out


def effective(names: Sequence[str]) -> float:
    if not names:
        return 0.0
    p = np.array(list(Counter(names).values())) / len(names)
    return float(np.exp(-(p * np.log(p)).sum()))


def coverage(names: Sequence[str | None], draws: int) -> float:
    """Mean number of different valid kinds in ``draws`` of the seeds, over all subsets."""
    from math import comb

    n = len(names)
    return sum(1 - comb(n - k, draws) / comb(n, draws) for k in Counter(x for x in names if x is not None).values())


def values(answers: Sequence[str], default: str, label: Mapping, ranks: Sequence[int]) -> dict[str, float]:
    read = [label.get(words(a), (UNREAL, "", "", False)) if a != UNFINISHED else (UNREAL, "", "", False) for a in answers]
    base, n = label.get(words(default), (UNREAL, "", "", False)), len(answers)
    good = [x for x in read if x[0] == VALID]
    looks, kinds = [x[2] if x[0] == VALID else None for x in read], [x[1] for x in good]
    same = [words(a) == words(default) or (x[0] == base[0] == VALID and x[2] == base[2]) for a, x in zip(answers, read)]
    pairs = [looks[i] is not None and looks[j] is not None and looks[i] != looks[j] for i in range(n) for j in range(i)]
    seen = [x for x in looks if x is not None]
    return {
        "effective valid visual kinds": effective(seen), "effective valid identities": effective(kinds),
        "different texts": len({words(a) for a in answers}), "different valid identities": len(set(kinds)), "different valid visual kinds": len(set(seen)),
        "valid": len(good) / n, **{f"letter {k}": sum(x[0] == k for x in read) / n for k in LETTERS[1:]}, "unfinished": sum(a == UNFINISHED for a in answers) / n,
        "repeats the default": float(np.mean(same)), "leading visual kind, share of all seeds": max(Counter(seen).values(), default=0) / n,
        "two seeds, two different valid visual kinds": float(np.mean(pairs)), "rare kinds, share of all seeds": sum(x[3] for x in good) / n,
        "different valid visual kinds from first tokens of rank 4 and lower": len({x for x, r in zip(looks, ranks) if x is not None and r >= 3} - {x for x, r in zip(looks, ranks) if r < 3}),
        **{f"valid visual kinds after {k} seeds": coverage(looks, k) for k in STEPS if k <= n},
    }  # fmt: skip


MAIN, SHARE = "effective valid visual kinds", "valid"


def judge(got: Mapping, label: Mapping, again: Mapping, plan: Mapping) -> dict:
    arms, ref, rule = list(plan["arms"]), plan["reference"], plan["rule"]
    table: dict = {p: {a: {k: values(r["arms"][a]["answers"], r["default"], label[k], r["arms"][a]["rank"]) for k, r in got.items() if r["part"] == p} for a in arms} for p in PARTS}
    mean = lambda p, a, m: float(np.mean([v[m] for v in table[p][a].values()]))

    def gap(p: str, a: str, b: str, m: str) -> list[float]:
        return sites.interval([table[p][a][k][m] - table[p][b][k][m] for k in table[p][a]])

    # The setting of each family, from the development categories alone
    families, chosen = defaultdict(list), {}
    for a, x in plan["arms"].items():
        families[x["family"]].append(a)
    for f, own in families.items():
        if f not in ("reference", "diagnosis"):
            fit = [a for a in own if mean(DEVELOPMENT, a, SHARE) >= mean(DEVELOPMENT, ref, SHARE) - rule["valid_loss"]]
            chosen[f] = {"arm": max(fit, key=lambda a: mean(DEVELOPMENT, a, MAIN)) if fit else max(own, key=lambda a: mean(DEVELOPMENT, a, SHARE)), "keeps validity on development categories": bool(fit)}
    tests = {}
    for a in arms:
        gain = mean(UNSEEN, a, MAIN) / max(mean(UNSEEN, ref, MAIN), 1e-9)
        change = [table[UNSEEN][a][k][MAIN] - table[UNSEEN][ref][k][MAIN] for k in table[UNSEEN][a]]
        up = np.sort(np.clip(change, 0, None))[::-1]
        kept = {p: round(mean(p, a, SHARE) - mean(p, ref, SHARE), 4) for p in (FIXED, OPEN)}
        lost = mean(UNSEEN, ref, SHARE) - mean(UNSEEN, a, SHARE)
        tests[a] = {
            "gain": round(gain, 3), "valid minus reference": gap(UNSEEN, a, ref, SHARE), "effective minus reference": gap(UNSEEN, a, ref, MAIN), "valid share of the prompts minus reference": kept,
            "categories better / same / worse": [int(sum(x > 0.25 for x in change)), int(sum(abs(x) <= 0.25 for x in change)), int(sum(x < -0.25 for x in change))],
            "categories with more than 5 points less validity": int(sum(table[UNSEEN][a][k][SHARE] < table[UNSEEN][ref][k][SHARE] - 0.05 for k in table[UNSEEN][a])),
            "share of the whole gain in its best tenth of categories": round(float(up[: max(1, len(up) // 10)].sum() / max(up.sum(), 1e-9)), 3),
            "passes": {"gain": gain >= rule["gain"], "validity": lost <= rule["valid_loss"], "prompts": all(v >= -rule["kept_loss"] for v in kept.values())},
        }  # fmt: skip
    best = {f: x["arm"] for f, x in chosen.items()}
    versus = {f"{best['sampling']} minus {best[f]}": {m: gap(UNSEEN, best["sampling"], best[f], m) for m in (MAIN, SHARE, "two seeds, two different valid visual kinds")} for f in best if f != "sampling"}
    calm = {a: {"same text behind the pushed and the unchanged request": round(float(np.mean([words(x) == words(y) for r in got.values() if r["part"] == UNSEEN for x, y in zip(r["arms"][a]["answers"], r["arms"][a]["behind the unchanged request"])])), 4)} for a in arms if "push" in plan["arms"][a]}
    stable = {a: {"same first token": round(float(np.mean([x == y for k in again for x, y in zip(got[k]["arms"][a]["first"], again[k]["arms"][a]["first"])])), 4), "same answer": round(float(np.mean([words(x) == words(y) for k in again for x, y in zip(got[k]["arms"][a]["answers"], again[k]["arms"][a]["answers"])])), 4)} for a in arms} if again else {}
    lead = {a: round(float(np.mean([v < 0.125 for r in got.values() if r["part"] == UNSEEN for v in r["arms"][a]["lead"]])), 4) for a in arms}
    return {
        "chosen on development categories": chosen,
        "verdict": {f: {"arm": a, **tests[a]["passes"], "passes": all(tests[a]["passes"].values())} for f, a in best.items()},
        "against the reference, unseen": tests, "sampling against the other families, unseen": versus,
        "means": {p: {a: {m: sites.interval([v[m] for v in table[p][a].values()]) for m in next(iter(table[p][a].values()))} for a in arms} for p in PARTS if table[p][ref]},
        "completion": calm, "again, each category alone": stable, "first choice nearer than 0.125 to the next": lead,
        "by category": {p: {k: {a: {m: round(table[p][a][k][m], 3) for m in (MAIN, SHARE, "repeats the default")} for a in arms} for k in table[p][ref]} for p in PARTS},
    }  # fmt: skip


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("measure", "blind", "judge"))
    for name in ("weights", "text-encoder", "tokenizer"):
        parser.add_argument(f"--{name}", type=Path)
    parser.add_argument("--out", type=Path, default=FOLDER)
    parser.add_argument("--labels", type=Path, default=FOLDER / "labels.jsonl")
    parser.add_argument("--seconds", type=float, default=110, help="limit from the start of the process, loading included")
    parser.add_argument("--started", type=float, help="time at which the process was started, in seconds since 1970")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args(argv)
    args.reader, args.old_plan = learned_feedback.load_encoder, json.loads(before.PLAN.read_text("utf-8"))
    args.notes = json.loads((before.FOLDER / "seeded.json").read_text("utf-8"))
    args.out.mkdir(parents=True, exist_ok=True)
    plan, entries = json.loads(PLAN.read_text("utf-8")), relations.load(relations.ENTRIES)
    if args.command == "measure":
        return measure(args, plan, entries, residual.reserved(entries))
    got = json.loads((args.out / "answers.json").read_text("utf-8"))
    lines = lambda p: [json.loads(x) for x in p.read_text("utf-8").splitlines() if x.strip()]
    if args.command == "blind":
        (args.out / "blind.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in blind(got, plan["seed"])), "utf-8")
        return 0
    again = args.out / "again.json"
    found = judge(got, read_labels(lines(args.labels), lines(args.out / "blind.jsonl")), json.loads(again.read_text("utf-8")) if again.exists() else {}, plan)
    (args.out / "score.json").write_text(json.dumps(found, indent=1, ensure_ascii=False) + "\n", "utf-8")
    print(json.dumps({k: found[k] for k in ("chosen on development categories", "verdict")}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
