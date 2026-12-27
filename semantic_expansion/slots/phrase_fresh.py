"""Fresh open concepts in complex scenes: the plain prompt against a pool of eight candidates that the encoder chooses itself.

Entry *k* of the pool is the encoder's answer after all earlier entries are excluded. It depends on the prompt and *k* alone. Semantic seed *s* takes
entry *s* mod 8. The entry stands behind the marked phrase, and the image model reads the phrase as usual.

Order: ``prepare`` (hashes and one full read of the model files, without the GPU), ``run`` (all candidates, then images), ``pack``, ``answers`` (blind list
of the candidates), ``score``. Protocol: ``docs/experiments/krea2-phrase-fresh.md``.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from collections.abc import Mapping, Sequence
from pathlib import Path

import torch

from semantic_expansion import contract, records
from semantic_expansion.backends import krea2
from semantic_expansion.slots import phrase_control, phrase_images, phrase_ladder, relations, residual
from semantic_expansion.slots import first_choice as last
from semantic_expansion.slots.control_images import far
from semantic_expansion.slots.phrase_images import EXPANDED, PLAIN, key_of
from semantic_expansion.slots.recurrence_images import Layout

RUN_ID = "krea2-phrase-fresh.turbo"
PLAN = contract.ROOT / "experiments" / "phrase-fresh.json"
POOL = "pool"
MAIN = "distinct valid kinds, all conditions kept"


class Pool(phrase_images.Chooser):
    """The candidates of each phrase, computed one at a time up to the needed one."""

    def __init__(self, model, tokenizer, plan: Mapping):
        super().__init__(model, tokenizer, plan)
        self.entries: dict = {}

    def entry(self, picture: str, phrase: str, k: int) -> dict:
        if self.rows is None:
            self.store()
        found = self.entries.setdefault((picture, phrase), [])
        while len(found) <= k:
            earlier = {last.words(e["answer"]): e["answer"] for e in found if e["answer"] != last.UNFINISHED}
            out = phrase_control.without(list(earlier.values()), self.exclusion)
            r = self.site.draw([self.tail(self.request(picture, phrase, out))], [phrase], self.gumbel, self.plan, self.rows, [len(found)])[0][0]
            found.append({"answer": r["text"], "ids": r["ids"], "log chance": r["log chance"]})
        return found[k]

    def __call__(self, picture: str, phrase: str, seed: int) -> dict:
        return self.entry(picture, phrase, seed % self.plan["pool"])


def jobs_of(plan: Mapping) -> list[tuple[int, str, int]]:
    """Prompt, arm and draw. Pairs stay together, and an early stop loses the last draw."""
    return [(p, arm, i) for i in range(1, plan["draws"] + 1) for p in range(len(plan["prompts"])) for arm in (PLAIN, POOL)]


def choose(layout: Layout, tokenizer, plan: Mapping, apart: float, write) -> tuple[Pool, dict]:
    """All candidates of all prompts, written before anything is drawn."""
    pool, found, seconds = Pool(layout.model, tokenizer, plan), {}, []
    pool.store()
    for p, a in enumerate(plan["prompts"]):
        entries = []
        for k in range(plan["pool"]):
            began = pool.site.tick()
            entries.append(dict(pool.entry(a["text"], a["phrase"], k)))
            seconds.append(round(pool.site.tick() - began, 4))
        draws = []
        for seed in a["semantic seeds"]:
            got = pool(a["text"], a["phrase"], seed)
            usable = got["answer"] != last.UNFINISHED and bool(got["ids"])
            about = {"semantic seed": seed, "position": seed % plan["pool"], **got, "default excluded": seed % plan["pool"] > 0, "falls back to the plain prompt": not usable}
            if usable:
                about["text"] = tokenizer.decode(phrase_images.expanded(layout, a["text"], a["phrase"], got["ids"])[0])
            draws.append(about)
        found[str(p)] = {"prompt": a["text"], "phrase": a["phrase"], "pool": entries, "draws": draws}
    out = {"own layout against the native one": apart, "stored rows": len(pool.head), "prompts": found, "seconds for each candidate": seconds}
    write("choices.json", out)
    return pool, out


def run(args, plan: Mapping, sampler=None) -> int:
    started, run_dir = args.started or time.time(), args.out / RUN_ID
    elapsed = lambda: time.time() - started
    if run_dir.exists():
        raise FileExistsError(f"{run_dir.name} exists; one run is allowed")
    (run_dir / "images").mkdir(parents=True)
    timing: dict = {}
    write = lambda name, data: (run_dir / name).write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n", "utf-8")

    def log(text: str) -> None:
        print(text, flush=True)
        (run_dir / "progress.txt").write_text(text + "\n")
        timing[text] = round(elapsed(), 1)
        write("timing.json", timing)

    if sampler is None:
        from semantic_expansion.baseline import ARMS as MODELS
        from semantic_expansion.baseline import Krea2Sampler

        log("imports done")
        sampler = Krea2Sampler(MODELS["turbo-native"], {"turbo": str(args.weights)}, str(args.text_encoder), str(args.tokenizer), str(args.vae), device=args.device)
        write("manifest.json", records.validate("run_manifest", {**sampler.manifest(RUN_ID, plan["evaluation"]["image_seeds"], contract.ROOT), "experiment_id": RUN_ID.partition(".")[0]}))
    log("loaded")
    layout, tokenizer, prompts = Layout(sampler.text, plan["text_rows"]), sampler.text.tokenizer, plan["prompts"]
    first = prompts[0]["text"]
    apart = far(layout(layout.ids(first)).embeds[0].float().cpu(), sampler.text.encode([first]).embeds[0].float().cpu())
    if apart > plan["layout_limit"]:
        log(f"stopped: this layout does not repeat the native text path, {apart}")
        return 1
    pool, choices = choose(layout, tokenizer, plan, apart, write)
    log("candidates written")

    jobs = []
    for p, arm, i in jobs_of(plan):
        a, got = prompts[p], choices["prompts"][str(p)]["draws"][i - 1]
        if arm == POOL and got["falls back to the plain prompt"]:
            continue
        ids = layout.ids(a["text"]) if arm == PLAIN else phrase_images.expanded(layout, a["text"], a["phrase"], got["ids"])[0]
        jobs.append((key_of(p, arm, i), plan["evaluation"]["image_seeds"][i - 1], layout(ids)))
    left = lambda: plan["limit_seconds"] - elapsed()
    log(f"{len(jobs)} images follow, they need about {plan['seconds_per_image'] * len(jobs):.0f} s of {left():.0f} s")
    done = phrase_ladder.draw(sampler, RUN_ID, run_dir, jobs, left, log)
    if str(sampler.device).startswith("cuda"):
        write("memory.json", {"peak_allocated_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2)})
    # The same candidates again from empty memories, prompts in reverse order, as far as time allows
    pool.entries, again = {}, {}
    for p in reversed(range(len(prompts))):
        if left() < 5:
            break
        pool.entry(prompts[p]["text"], prompts[p]["phrase"], plan["pool"] - 1)
        again[str(p)] = [e["ids"] for e in pool.entries[prompts[p]["text"], prompts[p]["phrase"]]] == [e["ids"] for e in choices["prompts"][str(p)]["pool"]]
    write("repeat.json", {"same candidates in the reverse order of prompts": again})
    log(f"done: {done} images")
    return 0


def pack(run_dir: Path, target: Path, plan: Mapping, size: int = 768) -> str:
    rows = [(run_dir / r["path"], r["sha256"], r["prompt_id"]) for r in records.load("image", run_dir / "images.jsonl") if r["path"]]
    return phrase_control.control_images.blind(rows, run_dir, target, plan["evaluation"]["image_seeds"][0], {k: plan["prompts"][int(k[1 : k.index(".")])]["text"] for _, _, k in rows}, size)


def shown(choices: Mapping, plan: Mapping) -> list[dict]:
    """The different answers of each prompt in random order, without their positions."""
    g, out = random.Random(plan["rotation_seed"]), []
    for p, v in choices["prompts"].items():
        names = sorted({last.words(e["answer"]) for e in v["pool"] if e["answer"] != last.UNFINISHED})
        g.shuffle(names)
        out.append({"id": p, "task": "kind", "prompt": v["phrase"], "picture": v["prompt"], "known": [], "answers": names})
    return out


def positions(choices: Mapping, label: Mapping, plan: Mapping) -> dict:
    """Validity, repetition and new kinds by place in the pool, over all prompts."""
    rows = []
    for p, v in choices["prompts"].items():
        kinds: list = []
        for k, e in enumerate(v["pool"]):
            letter, name, kind = label[p].get(last.words(e["answer"]), ("U", "", ""))[:3]
            repeated = last.words(e["answer"]) in {last.words(x["answer"]) for x in v["pool"][:k]}
            rows.append({"prompt": p, "position": k, "answer": e["answer"], "letter": letter, "identity": name, "kind": kind, "same answer as before": repeated, "same kind as before": letter == "V" and kind in kinds, "new valid kind": letter == "V" and kind not in kinds})
            kinds += [kind] * (letter == "V")
    count = lambda ks, f: sum(f(r) for r in rows if r["position"] in ks)
    tests = {"valid": lambda r: r["letter"] == "V", "new valid kind": lambda r: r["new valid kind"], "same kind as before": lambda r: r["same kind as before"], "same answer as before": lambda r: r["same answer as before"]}
    half, out = plan["pool"] // 2, {"candidates": rows}
    out["by position"] = {name: [count([k], f) for k in range(plan["pool"])] for name, f in tests.items()}
    out["halves"] = {name: [count(range(half), f), count(range(half, plan["pool"]), f)] for name, f in tests.items()}
    out["reading"] = {name: "degrades" if out["halves"][name][0] - out["halves"][name][1] >= plan["rule"]["position"] else "no clear degradation" for name in ("valid", "new valid kind")}
    out["different valid kinds in the pool"] = {p: len({r["kind"] for r in rows if r["prompt"] == p and r["letter"] == "V"}) for p in choices["prompts"]}
    return out


def score(first: Sequence[Mapping], second: Sequence[Mapping], key: Mapping, choices: Mapping, label: Mapping, plan: Mapping) -> dict:
    first, second, at, part, rule = list(first), list(second), {w["prompt_id"]: n for n, w in key["images"].items()}, {}, plan["rule"]
    for p, arm, i in jobs_of(plan):
        n, own = at.get(key_of(p, arm, i)), EXPANDED if arm == POOL else PLAIN
        if n is None and arm == POOL and choices["prompts"][str(p)]["draws"][i - 1]["falls back to the plain prompt"]:
            # The conditioning is the plain one, so the plain image is the image of this choice
            old = at[key_of(p, PLAIN, i)]
            n = old + "="
            first += [{**r, "image_id": n} for r in first if r["image_id"] == old]
            second += [{**r, "image_id": n} for r in second if r["image_id"] == old]
        if n is not None:
            part[n] = {"prompt_id": key_of(p, own, i)}
    got = phrase_images.score(first, second, {"images": part}, choices, label, plan)
    got.pop("verdict")
    writing = {part[r["image_id"]]["prompt_id"]: r["writing"] for r in first if r["image_id"] in part and r["writing"]}
    images, prompts, arms = got["images"], got["prompts"], got["arms"]
    for arm in (PLAIN, EXPANDED):
        arms[arm] |= {"images with writing": {k: v for k, v in writing.items() if f".{arm}" in k}, "subject lost": sorted(k for k, v in images.items() if f".{arm}" in k and v["in_category"] == "no")}

    chosen = {k: v for k, v in images.items() if f".{EXPANDED}" in k}
    drawn = {p: {images[k]["valid kind"] for k in images if k.startswith(f"p{p}.{PLAIN}")} for p in prompts}
    other = {k: v for k, v in chosen.items() if v["letter"] == "V" and v["visual kind of the answer"] not in drawn[int(k[1 : k.index(".")])]}
    recognized = sum(v["answer recognizable"] == "yes" for v in other.values())
    valid, different = got["choice and transmission"]["valid choices"][0], got["choice and transmission"]["different valid visual kinds chosen"]
    share = recognized / len(other) if other else None
    more = [v[EXPANDED][MAIN] - v[PLAIN][MAIN] for v in prompts.values()]
    lost = arms[PLAIN]["all conditions kept"] - arms[EXPANDED]["all conditions kept"]
    works = sum(more) >= rule["more"] and sum(x > 0 for x in more) >= rule["prompts"] and sum(x < 0 for x in more) <= rule["fewer_prompts"] and lost < rule["kept_loss"]
    got["parts"] = {
        "end to end": {"pool minus plain": more, "sum": sum(more), "images with all conditions kept, lost": lost, "verdict": "works" if works else "partly" if sum(more) > 0 else "no gain"},
        "selection": {"valid choices": valid, "different valid kinds chosen": different, "verdict": "passed" if valid >= rule["valid"] and different >= rule["different"] else "failed"},
        "rendering": {"valid choices of a kind that no plain image shows": len(other), "of them recognizable": recognized, "names": {k: [v["answer"], v["answer recognizable"]] for k, v in other.items()}, "verdict": "not testable" if share is None else "passed" if share >= rule["recognizable"] else "failed" if share < rule["not_recognizable"] else "unclear"},
        "conditions": "failed" if lost >= rule["kept_loss"] else "passed",
        "plain prompt at the ceiling": arms[PLAIN][MAIN] >= rule["ceiling"],
    }  # fmt: skip
    got["candidates"] = positions(choices, label, plan)
    rename = lambda x: x.replace(f".{EXPANDED}", f".{POOL}") if isinstance(x, str) else x
    got["images"] = {rename(k): v for k, v in images.items()}
    got["parts"]["rendering"]["names"] = {rename(k): v for k, v in got["parts"]["rendering"]["names"].items()}
    for x in (*prompts.values(), arms):
        x[POOL] = x.pop(EXPANDED)
    arms[POOL]["images with writing"] = {rename(k): v for k, v in arms[POOL]["images with writing"].items()}
    arms[POOL]["subject lost"] = [rename(k) for k in arms[POOL]["subject lost"]]
    return got


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("prepare", "run", "pack", "answers", "score"))
    for name in ("weights", "text-encoder", "tokenizer", "vae", "zip", "labels"):
        parser.add_argument(f"--{name}", type=Path)
    parser.add_argument("--rater", default="a")
    parser.add_argument("--out", type=Path, default=Path("runs"))
    parser.add_argument("--started", type=float, help="start of the process in seconds since the epoch, so that imports count")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args(argv)
    load = lambda path: json.loads(path.read_text("utf-8"))
    lines = lambda path: [json.loads(x) for x in path.read_text("utf-8").splitlines() if x.strip()]
    plan = load(PLAN)
    contract.check_files()
    contract.check_plan(plan["evaluation"])
    if {p["category"] for p in plan["prompts"]} & residual.reserved(relations.load(relations.ENTRIES)):
        raise ValueError("a reserved category would be read")
    needed = {"prepare": ("weights", "text_encoder", "vae"), "run": ("weights", "text_encoder", "tokenizer", "vae"), "pack": ("zip",), "answers": ("labels",), "score": ("labels",)}[args.command]
    if missing := [n for n in needed if getattr(args, n) is None]:
        parser.error(f"{args.command} needs --{', --'.join(missing)}")
    if args.command == "prepare":
        for name in needed:
            for file in krea2.resolve_weight_files(getattr(args, name)):
                digest, began, size = krea2.sha256_file(file), time.monotonic(), 0
                with open(file, "rb") as f:
                    while part := f.read(1 << 24):
                        size += len(part)
                spent = time.monotonic() - began
                print(name, digest, f"{size / 1e9:.1f} GB read in {spent:.1f} s, {size / 1e9 / spent:.1f} GB/s", flush=True)
    elif args.command == "run":
        return run(args, plan)
    elif args.command == "pack":
        print(pack(args.out / RUN_ID, args.zip, plan))
    elif args.command == "answers":
        (args.labels / "blind-answers.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in shown(load(args.labels / "choices.json"), plan)), "utf-8")
    else:
        label = last.read_labels(lines(args.labels / f"answer-labels-{args.rater}.jsonl"), lines(args.labels / "blind-answers.jsonl"))
        rows = [lines(args.labels / f"rater-{args.rater}-pass-{k}.jsonl") for k in (1, 2)]
        print(json.dumps(score(*rows, load(args.labels / "key.json"), load(args.labels / "choices.json"), label, plan), indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
