"""Does the encoder's likelihood of a whole name choose valid kinds among candidates that fit the topic? No training.

``pools``: the candidates of every category, from stored states. CPU.
``score``: log probability of every name token after every prompt. The only step with the encoder, on the GPU.
``draw`` and ``judge``: choices of all sources from the same candidates, and their blind reading. CPU.
Protocol: ``docs/experiments/krea2-whole-name.md``.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import statistics
import time
from collections import Counter, defaultdict
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

import numpy as np
import torch

from semantic_expansion import contract, generate
from semantic_expansion.slots import choice, learned_feedback, loop, relation_test, relations, teacher, teacher_selector
from semantic_expansion.slots.selection import unit

FOLDER = relations.FOLDER.parent / "krea2-whole-name"
CANDIDATES, REFERENCES, DRAWS, WIDTH = 300, 64, 5, 10.0
ENDS = (",", ".", "<|im_end|>")
MAIN, FIRST, EVEN, ANCHOR = "whole name, corrected", "first token, corrected", "even draw", "similarity to the linear map"
FORMULAS = ("whole name, raw", "whole name, raw, for each token", "whole name, corrected, for each token")
NATURAL, NEAREST = "whole name, corrected, natural weight", "nearest to the linear map"
MATCHED = (MAIN, FIRST, ANCHOR, *FORMULAS)


# Candidates


def candidates(d: choice.Data, places: Sequence[int], spelled: Mapping[int, str]) -> list[dict]:
    """The trained kinds nearest to the linear map's point. Their codes come from training rows, so no judged prompt left a trace."""
    points, code = relation_test.forecasts(d)["linear map"], choice.Kinds(d).code
    kinds = d.known.nonzero()[:, 0]
    out = []
    for c in places:
        near, at = (unit(code[kinds]) @ points[c]).topk(min(CANDIDATES, len(kinds)))
        own = kinds[at].tolist()
        out.append({"category": c, "names": [spelled[k] for k in own], "similarity": [round(v, 5) for v in near.tolist()], "listed": [k in d.listed[c] for k in own], "listed trained kinds": sum(bool(d.known[k]) for k in d.listed[c])})
    return out


def reference_prompts(entries: Sequence[Mapping], count: int = REFERENCES, seed: int = 20251228) -> list[int]:
    return random.Random(seed).sample([c for c, e in enumerate(entries) if e["split"] == "train"], count)


# Scores


class Scorer:
    """Log probability of each token of a name after one prompt. The prompt is read once."""

    def __init__(self, model, tokenizer, prefix: str):
        self.model, self.tokenizer, self.prefix = model, tokenizer, prefix
        self.table = model.embed_tokens.weight.detach().float()
        self.ends = sorted({list(tokenizer(e).input_ids)[0] for e in ENDS})

    def head(self, prompt: str) -> list[int]:
        return list(self.tokenizer(self.prefix + prompt + loop.PLACE).input_ids)

    def tail(self, prompt: str, name: str) -> list[int]:
        head, whole = self.head(prompt), list(self.tokenizer(self.prefix + prompt + loop.PLACE + f" {name}").input_ids)
        if whole[: len(head)] != head or len(whole) == len(head):
            raise ValueError(f"{name!r} changes the tokens before it")
        return whole[len(head) :]

    @torch.no_grad()
    def __call__(self, prompt: str, names: Sequence[Sequence[int]], batch: int = 512) -> tuple[torch.Tensor, torch.Tensor]:
        """``(names, longest)`` with zeros after the end, and the log probability that a name ends there."""
        from transformers import DynamicCache

        device, longest = self.table.device, max(map(len, names))
        first = self.model(input_ids=torch.tensor([self.head(prompt)], device=device), use_cache=True)
        start = (first.last_hidden_state[:, -1].float() @ self.table.T).log_softmax(-1)[0]
        out, close = torch.zeros(len(names), longest, device=device), torch.zeros(len(names), device=device)
        order = sorted(range(len(names)), key=lambda i: len(names[i]))
        for k in range(0, len(order), batch):
            part = order[k : k + batch]
            size = max(len(names[i]) for i in part)
            ids = torch.tensor([list(names[i]) + [0] * (size - len(names[i])) for i in part], device=device)
            count = torch.tensor([len(names[i]) for i in part], device=device)
            cache = DynamicCache()
            for j, layer in enumerate(first.past_key_values.layers):
                cache.update(layer.keys.expand(len(part), -1, -1, -1), layer.values.expand(len(part), -1, -1, -1), j)
            # Padding stands on the right. The encoder is causal, so no real token reads it.
            state = self.model(input_ids=ids, past_key_values=cache, use_cache=True).last_hidden_state
            log = (state.float() @ self.table.T).log_softmax(-1)
            rows = torch.arange(len(part), device=device)
            value = torch.cat([start[ids[:, :1]], log[:, :-1].gather(2, ids[:, 1:, None])[..., 0]], 1)
            at = torch.tensor(part, device=device)
            out[at, :size] = value * (torch.arange(size, device=device) < count[:, None])
            close[at] = log[rows, count - 1][:, self.ends].logsumexp(-1)
        return out, close

    @torch.no_grad()
    def slowly(self, prompt: str, name: Sequence[int]) -> list[float]:
        """The plain way: one complete pass for each token, without a cache, a batch or padding."""
        ids, out = self.head(prompt), []
        for t in name:
            state = self.model(input_ids=torch.tensor([ids], device=self.table.device), use_cache=False).last_hidden_state[0, -1]
            out.append(float((state.float() @ self.table.T).log_softmax(-1)[t]))
            ids = [*ids, t]
        return out


def ranks(x: Sequence[float]) -> list[float]:
    return torch.tensor(x).double().argsort().argsort().double().tolist()


def same_scores(fast: Sequence[Sequence[float]], slow: Sequence[Sequence[float]]) -> dict:
    """The cached way must give the scores of the plain way. The limits leave room for the rounding of half precision."""
    a, b = [sum(x) for x in fast], [sum(x) for x in slow]
    gap = [abs(x - y) for x, y in zip(a, b)]
    order = float(np.corrcoef(ranks(a), ranks(b))[0, 1])
    return {"names": len(a), "mean difference of a name": round(statistics.fmean(gap), 4), "largest": round(max(gap), 4), "rank correlation": round(order, 5), "largest difference of a token": round(max(abs(x - y) for p, q in zip(fast, slow) for x, y in zip(p, q)), 4), "passed": statistics.fmean(gap) <= 0.25 and max(gap) <= 1.0 and order >= 0.99}


def score(args) -> int:
    clock = learned_feedback.Clock(args.out / "time.json", "whole-name", args.minutes, 0)
    if (args.out / "scores.npz").exists():
        raise SystemExit("this folder holds an earlier result")
    pools, entries = json.loads((args.out / "pools.json").read_text("utf-8")), relations.load(relations.ENTRIES)
    result: dict = {"code": generate.code_state(contract.ROOT), "limit in minutes": args.minutes, "stopped": None, "seconds": {}}

    def log(text: str) -> None:
        result["seconds"][text] = round(clock.elapsed(), 1)
        if args.device == "cuda":
            result["peak allocated gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
        (args.out / "run.json").write_text(json.dumps(result, indent=1) + "\n", "utf-8")
        (args.out / "progress.txt").write_text(f"{clock.elapsed():.0f} s: {text}\n")
        clock.write()
        print(f"{clock.elapsed():.0f} s: {text}", flush=True)

    scorer = open_scorer(args)
    log("encoder loaded")
    prompt = lambda c: entries[c]["prompt"]  # noqa: E731
    names = sorted({n for p in pools["pools"] for n in p["names"]})
    place = {n: i for i, n in enumerate(names)}
    tails = [scorer.tail(prompt(pools["pools"][0]["category"]), n) for n in names]
    # The names must split into the same tokens after every prompt.
    g = random.Random(0)
    for p in pools["pools"]:
        for n in g.sample(p["names"], min(5, len(p["names"]))):
            if scorer.tail(prompt(p["category"]), n) != tails[place[n]]:
                raise ValueError(f"{n!r} splits into other tokens after another prompt")
    log("names split into tokens")
    sample = [(p, g.randrange(len(p["names"]))) for p in g.sample(pools["pools"], min(args.sample, len(pools["pools"])))]
    fast, slow = [], []
    for p, i in sample:
        own = [tails[place[n]] for n in p["names"]]
        fast.append(scorer(prompt(p["category"]), own)[0][i, : len(own[i])].tolist())
        slow.append(scorer.slowly(prompt(p["category"]), own[i]))
    result["check against the plain way"] = same_scores(fast, slow)
    log("checked")
    if not result["check against the plain way"]["passed"]:
        result["stopped"] = "the cached scores differ from the plain ones"
        log("end")
        return 1
    longest = max(map(len, tails))
    own, close = np.zeros((len(pools["pools"]), len(pools["pools"][0]["names"]), longest), np.float32), np.zeros((len(pools["pools"]), len(pools["pools"][0]["names"])), np.float32)
    try:
        for k, p in enumerate(pools["pools"]):
            clock.need(5)
            value, end = scorer(prompt(p["category"]), [tails[place[n]] for n in p["names"]])
            own[k, :, : value.shape[1]], close[k] = value.cpu().numpy(), end.cpu().numpy()
        log("candidates scored")
        reference = np.zeros((len(names), REFERENCES, longest), np.float32)
        done, chosen = 0, reference_prompts(entries)
        for r, c in enumerate(chosen):
            began = time.monotonic()
            value = scorer(prompt(c), tails)[0]
            reference[:, r] = value.cpu().numpy()
            done, took = r + 1, time.monotonic() - began
            if r == 0:
                result["speed"] = {"names each second": round(len(names) / took), "names": len(names), "seconds for one reference prompt": round(took, 2)}
                log("first reference prompt scored")
            if done < REFERENCES and clock.left() < took + 10:
                break
        result["reference prompts"] = done
    except learned_feedback.OutOfTime:
        result["stopped"] = "the time limit"
        log("end")
        return 1
    np.savez_compressed(args.out / "tokens.npz", reference=reference[:, :done].astype(np.float16))
    np.savez_compressed(args.out / "scores.npz", own=own, close=close, count=np.array([len(t) for t in tails], np.int16), first=np.array([t[0] for t in tails], np.int32), reference=reference[:, :done].sum(2).astype(np.float16), reference_first=reference[:, :done, 0].astype(np.float16))
    (args.out / "names.json").write_text(json.dumps(names, ensure_ascii=False) + "\n", "utf-8")
    log("end")
    return 0


def open_scorer(args) -> Scorer:
    from semantic_expansion.backends import krea2

    text = krea2.TextEncoder.load(args.text_encoder, args.tokenizer, args.device)
    return Scorer(getattr(text.text_encoder, "language_model", text.text_encoder), text.tokenizer, text.PREFIX)


# Choices


def corrected(own: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Log of the probability over its mean, taken over the reference prompts and the own prompt."""
    reference = reference.astype(np.float64)
    return own - (np.logaddexp(np.logaddexp.reduce(reference, axis=1), own) - math.log(reference.shape[1] + 1))


def values(pool: Mapping, own: np.ndarray, at: np.ndarray, data: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
    """One value for each candidate and source. ``at``: place of the candidates in the arrays of all names."""
    count, total = data["count"][at], own.sum(1).astype(np.float64)
    whole = corrected(total, data["reference"][at])
    first = data["first"][at]
    # Candidates with one first token share its weight.
    shared = np.log([np.sum(first == t) for t in first])
    return {
        MAIN: whole,
        FIRST: corrected(own[:, 0].astype(np.float64), data["reference_first"][at]) - shared,
        ANCHOR: np.array(pool["similarity"], np.float64),
        FORMULAS[0]: total,
        FORMULAS[1]: total / count,
        FORMULAS[2]: whole / count,
    }


def soft(value: np.ndarray, heat: float) -> np.ndarray:
    x = value / heat
    x = np.exp(x - x.max())
    return x / x.sum()


def width(p: np.ndarray) -> float:
    p = p[p > 0]
    return float(np.exp(-(p * np.log(p)).sum()))


def matched(value: np.ndarray, wanted: float = WIDTH) -> np.ndarray:
    """The weights of one source with a fixed effective number of kinds, so no source gains by being narrow."""
    low, high = 1e-6, 1e6
    for _ in range(200):
        heat = math.sqrt(low * high)
        low, high = (low, heat) if width(soft(value, heat)) > wanted else (heat, high)
    return soft(value, high)


def weights(value: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
    n = len(value[MAIN])
    return {s: matched(value[s]) for s in MATCHED} | {EVEN: np.full(n, 1 / n), NATURAL: soft(value[MAIN], 1.0)}


def draw(pools: Sequence[Mapping], data: Mapping[str, np.ndarray], place: Mapping[str, int], entries: Sequence[Mapping], seed: int = 20251228) -> tuple[list[dict], list[str], dict]:
    g, rows, shape = random.Random(seed), [], defaultdict(list)
    for k, pool in enumerate(pools):
        c, at = pool["category"], np.array([place[n] for n in pool["names"]])
        own, listed = data["own"][k], np.array(pool["listed"])
        value = values(pool, own, at, data)
        usual = np.logaddexp.reduce(data["reference"][at].astype(np.float64), axis=1) - math.log(data["reference"].shape[1])
        low = usual.argsort().argsort() / len(usual)
        for n, (source, w) in enumerate(weights(value).items()):
            picked = np.random.default_rng([seed, c, n]).choice(len(w), DRAWS, p=w / w.sum()).tolist()
            rows += [{"category": c, "source": source, "kind": pool["names"][i], "tokens": int(data["count"][at[i]]), "usual rank": round(float(low[i]), 3)} for i in picked]
            shape[source].append({"effective kinds": width(w), "largest share": float(w.max()), "share on listed kinds": float(w[listed].sum()), "mean rank of the usual likelihood": float((w * low).sum()), "mean tokens": float((w * data["count"][at]).sum()), "share of one-token names": float(w[data["count"][at] == 1].sum())})
        rows.append({"category": c, "source": NEAREST, "kind": pool["names"][0], "tokens": int(data["count"][at[0]]), "usual rank": round(float(low[0]), 3)})
        rows.append({"category": c, "source": "listed", "kind": g.choice(entries[c]["names"]), "tokens": 0, "usual rank": 0})
        shape["pool"].append({"listed kinds in the pool": int(listed.sum()), "listed trained kinds": pool["listed trained kinds"], "same first token as another candidate": float(np.mean([np.sum(data["first"][at] == t) > 1 for t in data["first"][at]]))} | {f"rank correlation of the corrected and the usual likelihood, {s}": float(np.corrcoef(ranks(value[s]), ranks(usual))[0, 1]) for s in (MAIN, FORMULAS[0], FORMULAS[2])})
    # One spelling for each kind, also for the listed ones.
    spelled = {teacher.key(n): n for e in entries for n in reversed(e["names"])}
    kinds: dict[int, set[str]] = defaultdict(set)
    for r in rows:
        r["kind"] = spelled.get(teacher.key(r["kind"]), r["kind"])
        kinds[r["category"]].add(r["kind"])
    order, lines = sorted(kinds), []
    g.shuffle(order)
    for c in order:
        shown = sorted(kinds[c])
        g.shuffle(shown)
        lines.append(f"{c} {entries[c]['prompt']}: " + " | ".join(shown))
    return rows, lines, {s: {k: round(statistics.fmean(r[k] for r in v), 4) for k in v[0]} for s, v in shape.items()}


# Judgment


def judge(rows: Sequence[Mapping], label: Mapping[tuple[int, str], str]) -> dict:
    each: dict = defaultdict(lambda: defaultdict(list))
    for r in rows:
        each[r["source"]][r["category"]].append((label[r["category"], r["kind"]], r["kind"], r["tokens"], r["usual rank"]))
    share = lambda v, wanted: statistics.fmean(x[0] in wanted for x in v)  # noqa: E731
    valid = lambda v: [x[1] for x in v if x[0] == "V"]  # noqa: E731
    measures: dict[str, Callable] = {"valid": lambda v: share(v, "V"), "sibling": lambda v: share(v, "S"), "contradiction": lambda v: share(v, "X"), "associated": lambda v: share(v, relations.ASSOCIATED), "unrelated": lambda v: share(v, "U"),
                "different valid kinds": lambda v: float(len(set(valid(v)))), "effective valid kinds": lambda v: choice.effective(valid(v)), "different kinds": lambda v: float(len({x[1] for x in v})), "share of the most frequent kind": lambda v: Counter(x[1] for x in v).most_common(1)[0][1] / len(v)}  # fmt: skip
    cats = sorted(each[MAIN])
    out: dict = {"sources": {s: {n: relations.interval([f(by[c]) for c in cats]) for n, f in measures.items()} | {"categories without a valid kind": sum(not valid(by[c]) for c in cats)} for s, by in each.items()}}
    gap = lambda a, b, n: relations.interval([measures[n](each[a][c]) - measures[n](each[b][c]) for c in cats])  # noqa: E731
    out["differences"] = {f"{MAIN} - {s}": {n: gap(MAIN, s, n) for n in ("valid", "different valid kinds", "unrelated")} for s in each if s != MAIN} | {f"{a} - {b}": {n: gap(a, b, n) for n in ("valid", "different valid kinds", "unrelated")} for a, b in ((ANCHOR, EVEN), (FIRST, EVEN))}
    lengths, usual = defaultdict(lambda: defaultdict(list)), defaultdict(lambda: defaultdict(list))
    for s, by in each.items():
        if s != "listed":
            for x in (x for v in by.values() for x in v):
                lengths[s][str(min(x[2], 4)) + ("+" if x[2] > 3 else "")].append(x[0] == "V")
                usual[s][("rare third", "middle third", "common third")[min(int(3 * x[3]), 2)]].append(x[0] == "V")
    table = lambda t: {s: {k: [round(statistics.fmean(v), 3), len(v)] for k, v in sorted(by.items())} for s, by in t.items()}  # noqa: E731
    out["valid by number of tokens, with the number of draws"], out["valid by usual likelihood in the pool"] = table(lengths), table(usual)
    d = out["differences"]
    main = out["sources"][MAIN]
    return out | {"verdict": conclude(main["valid"][0], *(d[f"{MAIN} - {s}"]["valid"][1] > 0 for s in (EVEN, FIRST, ANCHOR)), main["different valid kinds"][0] >= 2)}


def conclude(valid: float, even: bool, first: bool, anchor: bool, several: bool) -> str:
    if even and not first:
        return "the restriction of the candidates does the work, not the whole name"
    if valid < 0.5 or not even:
        return "no usable teacher"
    if not several:
        return "valid, but too narrow"
    return "a usable teacher, better than draws around the linear map" if anchor else "a usable teacher, but not better than draws around the linear map"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("pools", "score", "draw", "judge"))
    for name in ("base", "widths", "text-encoder", "tokenizer"):
        parser.add_argument(f"--{name}", type=Path)
    parser.add_argument("--out", type=Path, default=FOLDER)
    parser.add_argument("--minutes", type=float, default=4.5, help="limit of the GPU step, loading included")
    parser.add_argument("--sample", type=int, default=24, help="names that the plain way scores again")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    save = lambda name, data: (args.out / name).write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n", "utf-8")  # noqa: E731
    entries = relations.load(relations.ENTRIES)
    if args.command == "pools":
        s, bank, relative, x = choice.stored(args)
        d = choice.Data(s, bank, relative, x, torch.device("cpu"))
        places = teacher_selector.places_of(entries, {r["category"] for r in relations.load(relations.FOLDER / "key.json")})
        found = candidates(d, places["near"] + places["far"], dict(zip(bank.number.tolist(), s.names)))
        (args.out / "pools.json").write_text(json.dumps({"code": generate.code_state(contract.ROOT), "pools": found}, ensure_ascii=False) + "\n", "utf-8")
        print(len(found), "categories,", len({n for p in found for n in p["names"]}), "names")
        return 0
    if args.command == "score":
        return score(args)
    if args.command == "draw":
        pools, names = relations.load(args.out / "pools.json")["pools"], relations.load(args.out / "names.json")
        rows, lines, shape = draw(pools, dict(np.load(args.out / "scores.npz")), {n: i for i, n in enumerate(names)}, entries)
        (args.out / "blind.txt").write_text("\n".join(lines) + "\n", "utf-8")
        save("key.json", rows)
        save("shape.json", shape)
        return 0
    label = relations.join(*((args.out / n).read_text("utf-8").splitlines() for n in ("blind.txt", "letters.txt")))
    found = judge(relations.load(args.out / "key.json"), label)
    save("score.json", found)
    print(json.dumps(found, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
