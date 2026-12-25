"""Do fixed rows inside the frozen encoder widen its choice better than a higher temperature?

The rows are keys and values of one sentence before the subject. They name no kind and are the same for every prompt.
``measure``: the only step with the encoder, on the GPU. ``ask``: answers to label, without their source. ``judge``: values from the labels, CPU.
Protocol: ``docs/experiments/krea2-stored-rows.md``.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file

from semantic_expansion import contract, generate
from semantic_expansion.slots import encoder_choice as choice
from semantic_expansion.slots import encoder_sites as sites
from semantic_expansion.slots import encoder_translation as before
from semantic_expansion.slots import every_token as single
from semantic_expansion.slots import first_choice as last
from semantic_expansion.slots import knowledge, learned_feedback, relations, residual
from semantic_expansion.slots import preference_shift as shift

PLAN = contract.ROOT / "experiments" / "stored-rows.json"
FOLDER = contract.ROOT / "results" / "krea2-stored-rows"
PARTS = OPEN, CONSTRAINED, FIXED = "open", "constrained", "fixed"
PLAIN, SECOND, NOT = "ordinary", "ordinary, other seeds", "ordinary, default excluded"
AFTER, BEFORE, ROWS, NEUTRAL, ROWS_NOT = "wish after the subject, text", "wish before the subject, text", "wish as stored rows", "neutral stored rows", "wish as stored rows, default excluded"
HOT, WIDE_HOT = "ordinary, hotter", "ordinary, hotter, wider gate"
HALF, ROWS_HALF = "ordinary, half default excluded", "wish as stored rows, half default excluded"
LOGITS = "first-token-logits.safetensors"


def drawn(entries, used: set[int], plan: Mapping) -> dict[str, dict]:
    """Fresh categories in turn over the domains; conditions from the next ones, so that both sets are disjoint."""
    order = single.ordered([c for c in range(len(entries)) if c not in used], entries, plan["seed"])
    out = {str(c): {"part": OPEN, "prompt": entries[c]["prompt"], "domain": entries[c]["domain"]} for c in order[: plan["open"]]}
    g = random.Random(plan["seed"])
    more = [c for c in order[plan["open"] :] if entries[c].get("requests")][: plan["constrained"]]
    out |= {f"constrained {c}": {"part": CONSTRAINED, "prompt": g.choice(entries[c]["requests"])[0], "domain": entries[c]["domain"]} for c in more}
    return out | {f"fixed {i}": {"part": FIXED, "prompt": p} for i, p in enumerate(plan["fixed prompts"])}


class Rows(shift.Shifter):
    """Answers behind stored rows. Text and rows give the same tokens, positions and mask."""

    def lines(self, tokens, logs, tops, done, stop, breaks) -> dict:
        return {**super().lines(tokens, logs, tops, done, stop, breaks), "ids": [t for t in tokens if t >= 0 and t not in stop and t not in breaks]}

    @torch.no_grad()
    def store(self, head: Sequence[int]) -> list[tuple]:
        out = self.model(input_ids=torch.tensor([list(head)], device=self.device), use_cache=True)
        return [(c.keys, c.values) for c in out.past_key_values.layers]

    def draw(self, texts, keys, gumbel, plan, front=None, slots=None, heat=None) -> list[list[dict]]:
        slots = range(plan["seeds"]) if slots is None else slots
        size, out = max(1, plan["rows_in_a_batch"] // len(slots)), []
        for i in range(0, len(texts), size):
            out += self.write(texts[i : i + size], keys[i : i + size], slots, plan["heat"] if heat is None else heat, 1, plan["answer_tokens"] + 1, gumbel, plan, front=front)["rows"]
        return out

    @torch.no_grad()
    def logs(self, texts: Sequence[list[int]], front=None, batch: int = 64) -> torch.Tensor:
        """Log probabilities of the next token behind each list of tokens. The end token is allowed, so the same set holds at every step."""
        free, out = self.use.index_fill(0, self.ends, True), []
        for i in range(0, len(texts), batch):
            ids = texts[i : i + batch]
            longest = max(map(len, ids))
            given, stored = self.stored(front, len(ids))
            x = torch.tensor([[0] * (longest - len(a)) + a for a in ids], device=self.device)
            mask = torch.tensor([[1] * stored + [0] * (longest - len(a)) + [1] * len(a) for a in ids], device=self.device)
            end = self.model(input_ids=x, attention_mask=mask, position_ids=(mask.cumsum(1) - 1).clamp_min(0)[:, stored:], past_key_values=given, use_cache=True).last_hidden_state[:, -1]
            out.append(self._logits(end).masked_fill(~free, -torch.inf).log_softmax(-1))
        return torch.cat(out)


def distance(p: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    return (p.exp() * (p - q).masked_fill(~torch.isfinite(p), 0)).sum(-1)


def scaled(plain: torch.Tensor, now: torch.Tensor, grid: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """For each history the power of the ordinary distribution that comes closest to ``now``: the power, the distance left, and the scaled log probabilities."""
    left = torch.stack([distance(now, (plain * b).log_softmax(-1)) for b in grid])
    best = left.argmin(0)
    return grid[best], left.gather(0, best[None])[0], (plain * grid[best][:, None]).log_softmax(-1)


def changes(plain: torch.Tensor, now: torch.Tensor, gate: float) -> list[dict]:
    """How much of a change is one temperature, and how much reorders the tokens. One entry for each history."""
    grid = torch.logspace(-1.3, 0.7, 81, device=plain.device)
    out = []
    for i in range(0, len(plain), 64):
        p, q = plain[i : i + 64], now[i : i + 64]
        power, left, _ = scaled(p, q, grid)
        whole = distance(q, p)
        for j in range(len(p)):
            k = torch.cat([p[j].topk(min(20, p.shape[1] // 4)).indices, q[j].topk(min(20, p.shape[1] // 4)).indices]).unique()
            a, b = p[j, k].argsort().argsort().float(), q[j, k].argsort().argsort().float()
            inside, within = p[j] >= p[j].max() + np.log(gate), q[j] >= q[j].max() + np.log(gate)
            out.append({"distance": round(float(whole[j]), 5), "left after the best temperature": round(float(left[j]), 5), "best temperature": round(1 / float(power[j]), 3), "rank correlation of the strongest": round(float(torch.corrcoef(torch.stack([a, b]))[0, 1]), 4), "same favorite": bool(p[j].argmax() == q[j].argmax()), "tokens inside the gate, before and now": [int(inside.sum()), int(within.sum())], "of them new": int((within & ~inside).sum())})
    return out


def measure(args, plan: Mapping, work: Mapping[str, dict], tuned: Mapping[str, str]) -> int:
    clock = choice.Clock(args.started or time.time(), args.seconds)
    if (args.out / "run.json").exists():
        raise SystemExit("this folder holds an earlier result")
    result: dict = {"code": generate.code_state(contract.ROOT), "limit in seconds, from the start of the process": args.seconds, "seconds": {}, "skipped": [], "prompts": dict(Counter(r["part"] for r in work.values()))}
    got = {k: dict(r) for k, r in work.items()}

    def log(text: str) -> None:
        result["seconds"][text] = round(clock.elapsed(), 1)
        if args.device == "cuda":
            result["peak allocated gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
        (args.out / "run.json").write_text(json.dumps(result, indent=1, ensure_ascii=False) + "\n", "utf-8")
        (args.out / "answers.json").write_text(json.dumps(got, ensure_ascii=False) + "\n", "utf-8")
        print(f"{clock.elapsed():.0f} s: {text}", flush=True)

    encoder = args.reader(args)
    site = Rows(encoder.model, encoder.tokenizer)
    gumbel = shift.enumeration.noise({**plan, "seeds": 2 * plan["seeds"]}, len(site.table)).to(site.device)
    log("encoder loaded")
    keys, prompts = list(work), [r["prompt"] for r in work.values()]
    dev, dev_prompts = list(tuned), list(tuned.values())
    tail = lambda p, added="": plan["request"].format(p, added) + knowledge.TURN
    full = lambda p, sentence="", added="": knowledge.KREA + (sentence + " " if sentence else "") + tail(p, added)
    neutral = min(plan["neutral"], key=lambda s: abs(len(site.ids(s)) - len(site.ids(plan["wish"]))))
    result["neutral sentence"], result["tokens of the sentences"] = neutral, {"wish": len(site.ids(plan["wish"])), "neutral": len(site.ids(neutral))}

    def split(sentence: str, texts: Sequence[str]) -> tuple[list[tuple], list[list[int]], int]:
        """Stored rows for the tokens that all texts share up to the end of the sentence, and the rest of every text."""
        ids, cut = [site.ids(t) for t in texts], len(site.ids(knowledge.KREA + sentence))
        while len({tuple(i[:cut]) for i in ids}) > 1:
            cut -= 1
        return site.store(ids[0][:cut]), [i[cut:] for i in ids], cut

    # Temperature: as many different texts as the rows give, on development categories alone
    front, rest, _ = split(plan["wish"], [full(p, plan["wish"]) for p in dev_prompts])
    different = lambda rows: float(np.mean([len({last.words(a["text"]) for a in r}) for r in rows]))
    goal = different(site.draw(rest, dev, gumbel, plan, front))
    plain_dev = [full(p) for p in dev_prompts]
    tried = {f"{g}": {f"{h}": round(different(site.draw(plain_dev, dev, gumbel, {**plan, "gate": g}, heat=h)), 3) for h in (plan["heat"], *plan["heats"])} for g in plan["gates"]}
    hot = {g: float(min(v, key=lambda h: abs(v[h] - goal))) for g, v in tried.items()}
    reached = {g: abs(tried[g][f"{h}"] - goal) <= plan["near"] * goal for g, h in hot.items()}
    first, second = (f"{g}" for g in plan["gates"])
    result["temperature"] = {"different texts, stored rows": round(goal, 3), "different texts, ordinary": tried, "chosen": hot, "close enough": reached, "main heat arm": HOT if reached[first] or not reached[second] else WIDE_HOT}
    log("temperature chosen")

    greedy = site.draw([full(p) for p in prompts], keys, None, plan, slots=[0], heat=0)
    for k, r in zip(keys, greedy):
        got[k]["default"] = r[0]["text"] if r[0]["text"] != last.UNFINISHED else got[k]["prompt"]
    out = [" " + plan["exclusion"].format(got[k]["default"]) for k in keys]
    texts = {PLAIN: [full(p) for p in prompts], NOT: [full(p, "", o) for p, o in zip(prompts, out)], AFTER: [full(p, "", " " + plan["wish"]) for p in prompts], BEFORE: [full(p, plan["wish"]) for p in prompts], NEUTRAL: [full(p, neutral) for p in prompts], ROWS_NOT: [full(p, plan["wish"], o) for p, o in zip(prompts, out)]}
    ids = {a: [site.ids(t) for t in v] for a, v in texts.items()}
    stored, tails, cut = split(plan["wish"], texts[BEFORE])
    aside, tails_n, cut_n = split(neutral, texts[NEUTRAL])
    if any(a != b for a, b in zip((i[:cut] for i in ids[ROWS_NOT]), (i[:cut] for i in ids[BEFORE]))):
        raise SystemExit("the stored rows do not fit the request with an excluded default")
    tails_x = [i[cut:] for i in ids[ROWS_NOT]]
    result["rows"] = {"stored, wish and neutral": [cut, cut_n], "of them the chat start": len(site.ids(knowledge.KREA)), "mean tokens of the requests": {a: round(float(np.mean([len(i) for i in v])), 1) for a, v in ids.items()}, "bytes": sum(k.nbytes + v.nbytes for k, v in stored)}

    first_logs = {PLAIN: site.logs(ids[PLAIN]), AFTER: site.logs(ids[AFTER]), BEFORE: site.logs(ids[BEFORE]), ROWS: site.logs(tails, stored), NEUTRAL: site.logs(tails_n, aside), NOT: site.logs(ids[NOT]), ROWS_NOT: site.logs(tails_x, stored)}
    apart = lambda a, b: {"mean total variation": round(float((a.exp() - b.exp()).abs().sum(1).mean() / 2), 5), "largest": round(float((a.exp() - b.exp()).abs().sum(1).max() / 2), 5), "same favorite": round(float((a.argmax(1) == b.argmax(1)).float().mean()), 4)}
    result["text against stored rows, first token"] = {"text, stored rows": apart(first_logs[BEFORE], first_logs[ROWS]), "text again in other batches": apart(first_logs[BEFORE], site.logs(ids[BEFORE], batch=23)), "one prompt alone, text and stored rows": apart(torch.cat([site.logs([i]) for i in ids[BEFORE][:8]]), torch.cat([site.logs([i], stored) for i in tails[:8]])), "moved: after and before": apart(first_logs[AFTER], first_logs[BEFORE])}
    log("stored rows checked")

    longest = 0.0
    limit = (first_logs[PLAIN].masked_fill(~site.use, -torch.inf)).cpu()
    limit = (limit - limit.amax(1, keepdim=True)).nan_to_num(neginf=-99.0)

    def arm(name: str, what, front=None, slots=None, heat=None, gate=None) -> None:
        nonlocal longest
        if clock.left() < 1.5 * longest + 6:
            result["skipped"].append(name)
            return
        began = time.time()
        rows = site.draw(what, keys, gumbel, {**plan, "gate": gate or plan["gate"]}, front, slots, heat)
        for i, (k, r) in enumerate(zip(keys, rows)):
            for a in r:
                a["first token, log chance against the ordinary favorite"] = round(float(limit[i, a.pop("first token")]), 3)
            got[k].setdefault("arms", {})[name] = r
        longest = max(longest, time.time() - began)

    arm(PLAIN, texts[PLAIN])
    arm(ROWS, tails, stored)
    arm(HOT, texts[PLAIN], heat=hot[first], gate=plan["gates"][0])
    arm(NEUTRAL, tails_n, aside)
    arm(SECOND, texts[PLAIN], slots=range(plan["seeds"], 2 * plan["seeds"]))
    arm(WIDE_HOT, texts[PLAIN], heat=hot[second], gate=plan["gates"][1])
    log("primary comparison")
    arm(NOT, texts[NOT])
    arm(ROWS_NOT, tails_x, stored)
    arm(AFTER, texts[AFTER])
    arm(BEFORE, texts[BEFORE])
    log("answers")
    if BEFORE in got[keys[0]].get("arms", {}):
        result["text against stored rows, answers"] = {"same tokens, share of all seeds": round(float(np.mean([a["ids"] == b["ids"] for k in keys for a, b in zip(got[k]["arms"][BEFORE], got[k]["arms"][ROWS])])), 4)}

    # The same histories under each request: every start of the most frequent ordinary answers
    if clock.left() > 15:
        spots = []
        for i, k in enumerate(keys):
            common = [w for w, _ in Counter(tuple(a["ids"]) for a in got[k]["arms"][PLAIN] if a["text"] != last.UNFINISHED).most_common(plan["histories"]["answers"])]
            spots += [(i, h) for h in sorted({w[:n] for w in common for n in range(len(w) + 1)} | {()})]
        behind = lambda lists: [lists[i] + list(h) for i, h in spots]
        base = site.logs(behind(ids[PLAIN]))
        notes = {name: changes(base, site.logs(behind(lists), rows), plan["gate"]) for name, lists, rows in ((ROWS, tails, stored), (NEUTRAL, tails_n, aside), (AFTER, ids[AFTER], None), (NOT, ids[NOT], None))}
        (args.out / "histories.json").write_text(json.dumps([{"prompt": keys[i], "tokens": len(h), "history": site.tokenizer.decode(list(h)), **{a: v[j] for a, v in notes.items()}} for j, (i, h) in enumerate(spots)], ensure_ascii=False) + "\n", "utf-8")
        log("histories")
    # First tokens that the rows raise beyond any temperature, and those that they lower
    if clock.left() > 8:
        grid = torch.logspace(-1.3, 0.7, 81, device=site.device)
        p = first_logs[PLAIN].masked_fill(~site.use, -torch.inf).log_softmax(-1)
        for name, lists, rows in ((ROWS, tails, stored), (NEUTRAL, tails_n, aside)):
            q = first_logs[name].masked_fill(~site.use, -torch.inf).log_softmax(-1)
            near = torch.cat([scaled(p[i : i + 32], q[i : i + 32], grid)[2] for i in range(0, len(p), 32)])
            extra, line = (q - near).nan_to_num(nan=0.0, posinf=0.0, neginf=0.0), float(np.log(plan["promoted"]["factor"]))
            up = extra.masked_fill(~((q >= q.amax(1, keepdim=True) + float(np.log(plan["gate"]))) & (extra > line)), 0).topk(plan["promoted"]["most"], 1)
            down = (-extra).masked_fill(~((p >= p.amax(1, keepdim=True) + float(np.log(plan["gate"]))) & (extra < -line)), 0).topk(plan["promoted"]["most"], 1)
            for what, found, own, front in (("raised", up, lists, rows), ("lowered", down, ids[PLAIN], None)):
                spots = [(i, t, v) for i, (a, b) in enumerate(zip(found.indices.tolist(), found.values.tolist())) for t, v in zip(a, b) if v > 0]
                if not spots:
                    continue
                said = site.draw([own[i] + [t] for i, t, _ in spots], [keys[i] for i, _, _ in spots], None, plan, front, [0], 0)
                for (i, t, v), r in zip(spots, said):
                    text = shift.enumeration.named(site.tokenizer.decode([t, *r[0]["ids"]]))
                    got[keys[i]].setdefault(what, {}).setdefault(name, []).append({"text": text or last.UNFINISHED, "beyond temperature, log": round(v, 3), "ordinary log chance against the favorite": round(float(p[i, t] - p[i].max()), 3), "log chance now against the favorite": round(float(q[i, t] - q[i].max()), 3)})
        log("raised and lowered tokens")
    save_file({a.replace(" ", "_").replace(",", ""): v.half().cpu().contiguous() for a, v in first_logs.items()}, str(args.out / LOGITS))
    log("end")
    return 0


def ask(got: Mapping, plan: Mapping) -> list[dict]:
    g, out = random.Random(plan["seed"]), []
    for key in g.sample(sorted(got), len(got)):
        r = got[key]
        texts = {a["text"] for v in r["arms"].values() for a in v} | {r["default"]} | {a["text"] for w in ("raised", "lowered") for v in r.get(w, {}).values() for a in v}
        texts = sorted({last.words(t) for t in texts if t != last.UNFINISHED and last.words(t)})
        g.shuffle(texts)
        out.append({"id": key, "task": "fixed" if r["part"] == FIXED else "kind", "prompt": r["prompt"], "known": [], "answers": texts})
    return out


def judge(got: Mapping, label: Mapping, histories: Sequence[Mapping], heat_arm: str, plan: Mapping) -> dict:
    half, table = plan["seeds"] // 2, {p: {} for p in PARTS}
    for k, r in got.items():
        arms = dict(r["arms"])
        for name, a, b in ((HALF, PLAIN, NOT), (ROWS_HALF, ROWS, ROWS_NOT)):
            if a in arms and b in arms:
                arms[name] = arms[a][:half] + arms[b][half:]
        for a, rows in arms.items():
            table[r["part"]].setdefault(a, {})[k] = shift.read(rows, r["default"], label[k], set(), plan["gate"])
    main, own = last.MAIN, table[OPEN]
    groups = {"open": (own, list(own[PLAIN])), "open, narrow": (own, [k for k, v in own[SECOND].items() if v[main] <= plan["narrow"]]) if SECOND in own else (own, []), CONSTRAINED: (table[CONSTRAINED], list(table[CONSTRAINED][PLAIN])), FIXED: (table[FIXED], list(table[FIXED][PLAIN]))}
    shown = (main, "different valid visual kinds", "valid", "invalid", "member of the category", "letter C", "letter G", "letter W", "letter U", "repeats the default", "another kind dominates")

    def against(a: str, b: str, group: str) -> dict:
        t, keys = groups[group]
        change = [t[a][k][main] - t[b][k][main] for k in keys]
        return {**{m: sites.interval([t[a][k][m] - t[b][k][m] for k in keys]) for m in shown}, "prompts better / same / worse": [sum(x > 0.25 for x in change), sum(abs(x) <= 0.25 for x in change), sum(x < -0.25 for x in change)]}

    kept = lambda x: x["invalid"][0] <= plan["rule"]["valid_loss"]

    def better(a: str, b: str, group: str) -> bool:
        x = against(a, b, group)
        return x[main][1] > 0 and kept(x)

    say = lambda a, b, g: "first is better" if better(a, b, g) else "second is better" if better(b, a, g) else "inconclusive"
    pairs = [p for p in ((ROWS, PLAIN), (ROWS, heat_arm), (ROWS, HOT), (ROWS, WIDE_HOT), (ROWS, NEUTRAL), (NEUTRAL, PLAIN), (HOT, PLAIN), (WIDE_HOT, PLAIN), (AFTER, PLAIN), (BEFORE, AFTER), (ROWS, BEFORE), (HALF, PLAIN), (ROWS_HALF, HALF), (ROWS_HALF, ROWS), (ROWS_HALF, PLAIN), (NOT, PLAIN), (ROWS_NOT, NOT)) if p[0] in own and p[1] in own]
    share = lambda v: [round(float(np.mean(v)), 4) if len(v) else None, len(v)]
    tokens = {}
    for g, (_, keys) in groups.items():
        look = lambda k, t: label[k].get(last.words(t), ("U",))[0] == "V" if t != last.UNFINISHED else False
        tokens[g] = {f"{what}, {name}: valid": share([look(k, a["text"]) for k in keys for a in got[k].get(what, {}).get(name, [])]) for what in ("raised", "lowered") for name in (ROWS, NEUTRAL)}
        tokens[g]["different ordinary answers: valid"] = share([look(k, t) for k in keys for t in {a["text"] for a in got[k]["arms"][PLAIN]}])
    moves = {}
    for p in PARTS:
        for when, test in (("first token", lambda n: n == 0), ("later tokens", lambda n: n > 0)):
            rows = [h for h in histories if got[h["prompt"]]["part"] == p and test(h["tokens"])]
            for a in (ROWS, NEUTRAL, AFTER, NOT):
                v = [h[a] for h in rows if a in h]
                if v:
                    whole, left = sum(x["distance"] for x in v), sum(x["left after the best temperature"] for x in v)
                    moves.setdefault(p, {}).setdefault(when, {})[a] = {"histories": len(v), "mean distance": round(whole / len(v), 4), "share explained by one temperature for each history": round(1 - left / max(whole, 1e-9), 4), "median best temperature": round(float(np.median([x["best temperature"] for x in v])), 3), "rank correlation of the strongest": round(float(np.nanmean([x["rank correlation of the strongest"] for x in v])), 4), "same favorite": round(float(np.mean([x["same favorite"] for x in v])), 4), "new tokens inside the gate": round(float(np.mean([x["of them new"] for x in v])), 3)}
    return {
        "prompts": {g: len(k) for g, (_, k) in groups.items()}, "main heat arm": heat_arm,
        "verdict": {g: {"rows against heat": say(ROWS, heat_arm, g), "rows against neutral rows": say(ROWS, NEUTRAL, g), "rows against ordinary": say(ROWS, PLAIN, g), "rows beside half exclusion": say(ROWS_HALF, HALF, g) if ROWS_HALF in own else None} for g in groups if groups[g][1]},
        "pairs": {f"{a} | {b}": {g: against(a, b, g) for g in groups if groups[g][1]} for a, b in pairs}, "tokens": tokens, "ranking": moves,
        "means": {g: {a: {m: round(float(np.mean([v[k][m] for k in keys])), 4) for m in next(iter(v.values()))} for a, v in t.items()} for g, (t, keys) in groups.items() if keys},
        "by prompt": {k: {"part": r["part"], "prompt": r["prompt"], "default": r["default"], **{a: [round(v[k][m], 3) for m in (main, "valid")] for a, v in table[r["part"]].items()}} for k, r in got.items()},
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
    args.out.mkdir(parents=True, exist_ok=True)
    plan = load(PLAN)
    if args.command == "measure":
        args.reader = learned_feedback.load_encoder
        work, tuned = prompts_of(plan)
        return measure(args, plan, work, tuned)
    got = load(args.out / "answers.json")
    if args.command == "ask":
        shown = ask(got, plan)
        (args.out / "blind.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in shown), "utf-8")
        print(len(shown), "prompts,", sum(len(x["answers"]) for x in shown), "answers")
        return 0
    found = judge(got, last.read_labels(lines(args.out / "labels.jsonl"), lines(args.out / "blind.jsonl")), load(args.out / "histories.json") if (args.out / "histories.json").exists() else [], load(args.out / "run.json")["temperature"]["main heat arm"], plan)
    (args.out / "score.json").write_text(json.dumps(found, indent=1, ensure_ascii=False) + "\n", "utf-8")
    print(json.dumps(found["verdict"], indent=1))
    return 0


def prompts_of(plan: Mapping) -> tuple[dict[str, dict], dict[str, str]]:
    """Fresh prompts and the development ones. Left out: reserved categories and all whose answers of this encoder were read or used before."""
    load = lambda p: json.loads(p.read_text("utf-8"))
    entries = relations.load(relations.ENTRIES)
    hidden, saved = residual.reserved(entries), load(single.FOLDER / "answers.json")
    used = {int(k) for f in (single.FOLDER, last.FOLDER, shift.FOLDER) for k in load(f / "answers.json") if k.isdigit()} | {r["category"] for r in load(before.FOLDER / "seeded.json")}
    work = drawn(entries, hidden | used, plan)
    if {int(k.split()[-1]) for k, r in work.items() if r["part"] != FIXED} & (hidden | used):
        raise SystemExit("a reserved or used category is among the prompts")
    return work, {k: r["prompt"] for k, r in saved.items() if r["part"] == single.DEVELOPMENT}


if __name__ == "__main__":
    raise SystemExit(main())
