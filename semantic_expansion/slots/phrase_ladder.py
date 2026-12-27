"""Do choices behind a fixed ladder of exclusions, with the marked phrase closed for the image model, give more valid kinds than the plain prompt?

Arm ``ladder``: the encoder's choice for semantic seed *s* after the first *s* mod 4 strongest answers are excluded. It stands behind the phrase, and
the rows of the phrase are closed behind the encoder. Saved images are the arms ``plain`` and ``appended``.

A run that its time limit stopped is completed with ``run --saved <its folder>``: the choices are read, and only the missing images are drawn.

Order: ``run``, ``pack``, ``mix`` (new and saved images under new names), ``score``. Protocol: ``docs/experiments/krea2-phrase-ladder.md``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from collections.abc import Mapping, Sequence
from pathlib import Path

import torch

from semantic_expansion import contract, records
from semantic_expansion.backends import krea2
from semantic_expansion.slots import phrase_control, phrase_images, rebuilt
from semantic_expansion.slots import first_choice as last
from semantic_expansion.slots.control_images import far
from semantic_expansion.slots.phrase_images import EXPANDED, PLAIN, key_of, semantic_seed
from semantic_expansion.slots.recurrence_images import Layout

RUN_ID = "krea2-phrase-ladder.turbo"
REST = RUN_ID + "-rest"
PLAN = contract.ROOT / "experiments" / "phrase-ladder.json"
BEFORE = phrase_control.BEFORE
APPENDED, LADDER = "appended", "ladder"


class Chooser(phrase_images.Chooser):
    """One choice at a time. ``steps``: the strongest answers of a phrase, each with the ones before it excluded."""

    def __init__(self, model, tokenizer, plan: Mapping, depths: int):
        super().__init__(model, tokenizer, plan)
        self.depths, self.steps = depths, {}

    def ladder(self, picture: str, phrase: str, depth: int) -> list[str]:
        """The first ``depth`` strongest answers. An unfinished one is kept in the list and excludes nothing."""
        steps = self.steps.setdefault((picture, phrase), [])
        while len(steps) < depth:
            text = self.tail(self.request(picture, phrase, self.out(steps)))
            steps.append(self.site.draw([text], [phrase], None, self.plan, self.rows, [0], 0)[0][0]["text"])
        return steps[:depth]

    def out(self, steps: Sequence[str]) -> str:
        return phrase_control.without([s for s in steps if s != last.UNFINISHED], self.exclusion)

    def __call__(self, picture: str, phrase: str, seed: int) -> dict:
        if self.rows is None:
            self.store()
        if (picture, phrase, seed) not in self.choices:
            steps = self.ladder(picture, phrase, seed % self.depths)
            r = self.site.draw([self.tail(self.request(picture, phrase, self.out(steps)))], [phrase], self.gumbel, self.plan, self.rows, [seed])[0][0]
            self.choices[picture, phrase, seed] = {"semantic seed": seed, "depth": seed % self.depths, "excluded": list(steps), "answer": r["text"], "ids": r["ids"], "log chance": r["log chance"]}
        return self.choices[picture, phrase, seed]


def closed(layout: Layout, text: str, phrase: str, answer: Sequence[int]) -> tuple[list[int], slice]:
    """The tokens of ``… phrase, answer, …`` and the rows of ``phrase,`` that the image model must not read."""
    ids, (_, end) = phrase_images.expanded(layout, text, phrase, answer)
    before = layout.ids(text.partition(phrase)[0].rstrip())
    rows = slice(len(before), len(layout.ids(text.partition(phrase)[0] + phrase + ", ")))
    if ids[: rows.start] != before or ids[rows.stop : rows.stop + len(answer)] != list(answer) or not rows.start < rows.stop < end:
        raise ValueError(f"{phrase!r} has no tokens of its own")
    return ids, rows


def choose(layout: Layout, tokenizer, words: Mapping, depths: int, units: Sequence[tuple[int, int]], apart: float, write) -> dict:
    """All choices, each request alone. They are written before anything is drawn."""
    chooser, prompts = Chooser(layout.model, tokenizer, words, depths), words["prompts"]
    chooser.store()
    seconds: dict = {"choice, first use of its ladder steps": [], "choice, ladder kept": []}
    found: dict = {str(p): {"prompt": a["text"], "phrase": a["phrase"], "draws": [None] * words["draws"]} for p, a in enumerate(prompts)}
    for p, i in units:
        a, began = prompts[p], chooser.site.tick()
        got = chooser(a["text"], a["phrase"], semantic_seed(p, i, words))
        seconds["choice, first use of its ladder steps"].append(round(chooser.site.tick() - began, 4))
        usable = got["answer"] != last.UNFINISHED and bool(got["ids"])
        about = {**got, "default excluded": got["depth"] > 0, "falls back to the plain prompt": not usable}
        if usable:
            ids, rows = closed(layout, a["text"], a["phrase"], got["ids"])
            whole = layout(ids)
            open_rows = rebuilt.without(whole, rows).mask
            about |= {"text": tokenizer.decode(ids), "closed": tokenizer.decode(ids[rows]), "closed rows": [rows.start, rows.stop], "open rows": [int(whole.mask.sum()), int(open_rows.sum())]}
        found[str(p)]["draws"][i - 1] = about
    # The same again in the reverse order, with empty memories
    chooser.steps, chooser.choices = {}, {}
    for p, i in reversed(units):
        chooser.ladder(prompts[p]["text"], prompts[p]["phrase"], semantic_seed(p, i, words) % depths)
        began = chooser.site.tick()
        about = found[str(p)]["draws"][i - 1]
        about["same tokens in the reverse order"] = chooser(prompts[p]["text"], prompts[p]["phrase"], about["semantic seed"])["ids"] == about["ids"]
        seconds["choice, ladder kept"].append(round(chooser.site.tick() - began, 4))
    write("choices.json", {"own layout against the native one": apart, "stored rows": len(chooser.head), "prompts": found, "seconds": seconds})
    return found


def draw(sampler, run_id: str, run_dir: Path, jobs: Sequence[tuple[str, int, krea2.TextConditioning]], left, log) -> int:
    """One image for each key, diffusion seed and conditioning, until the time is used. Returns the number of images."""
    config, longest, done = sampler.config, 0.0, 0
    with torch.no_grad():
        for key, seed, cond in jobs:
            if left() < 1.15 * longest + 2:
                log(f"stopped after {done} of {len(jobs)} images: the time limit is near")
                break
            began = time.monotonic()
            latents = krea2.denoise(sampler.transformer, krea2.initial_noise([seed], config, sampler.dtype, sampler.device), config.sigmas(), config, cond)
            ok = bool(latents.isfinite().all())
            row = {"schema_version": "1.0", "image_id": f"{run_id}.{key}", "run_id": run_id, "prompt_id": key, "seed": seed, "status": "ok" if ok else "failed", "failure": None if ok else "non-finite output",
                   "path": None, "sha256": None, "batch_id": f"batch.{key}", "batch_size": 1, "batch_index": 0, "wall_time_s": 0.0}  # fmt: skip
            if ok:
                path = Path("images") / f"{key}.png"
                sampler.decoder.decode(latents, config)[0].save(run_dir / path, compress_level=1)
                row |= {"path": path.as_posix(), "sha256": hashlib.sha256((run_dir / path).read_bytes()).hexdigest()}
            row["wall_time_s"] = round(time.monotonic() - began, 4)
            longest = max(longest, row["wall_time_s"])
            records.append("image", run_dir / "images.jsonl", [row])
            done += 1
            log(f"images: {done} of {len(jobs)}")
    return done


def run(args, plan: Mapping, words: Mapping, sampler=None) -> int:
    """``words``: the plan of the first test, with its prompts and requests."""
    started, saved = args.started or time.time(), getattr(args, "saved", None)
    run_id = REST if saved else RUN_ID
    elapsed, run_dir = lambda: time.time() - started, args.out / run_id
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

        sampler = Krea2Sampler(MODELS["turbo-native"], {"turbo": str(args.weights)}, str(args.text_encoder), str(args.tokenizer), str(args.vae), device=args.device)
        write("manifest.json", records.validate("run_manifest", {**sampler.manifest(run_id, plan["evaluation"]["image_seeds"], contract.ROOT), "experiment_id": RUN_ID.partition(".")[0]}))
    log("loaded")
    layout, tokenizer, prompts = Layout(sampler.text, words["text_rows"]), sampler.text.tokenizer, words["prompts"]
    first = prompts[0]["text"]
    apart = far(layout(layout.ids(first)).embeds[0].float().cpu(), sampler.text.encode([first]).embeds[0].float().cpu())
    if apart > words["layout_limit"]:
        log(f"stopped: this layout does not repeat the native text path, {apart}")
        return 1

    units, drawn = [(p, i) for i in range(1, words["draws"] + 1) for p in range(len(prompts))], set()
    if saved:
        found = json.loads((saved / "choices.json").read_text("utf-8"))["prompts"]
        drawn = {r["prompt_id"] for r in records.load("image", saved / "images.jsonl") if r["path"]}
    else:
        found = choose(layout, tokenizer, words, plan["depths"], units, apart, write)
    conds = {}
    for p, i in units:
        got = found[str(p)]["draws"][i - 1]
        if not got["falls back to the plain prompt"] and key_of(p, LADDER, i) not in drawn:
            ids, rows = closed(layout, prompts[p]["text"], prompts[p]["phrase"], got["ids"])
            conds[p, i] = rebuilt.without(layout(ids), rows)
            if [rows.start, rows.stop] != got["closed rows"] or int(conds[p, i].mask.sum()) != got["open rows"][1]:
                raise ValueError(f"the saved choice of {key_of(p, LADDER, i)} does not fit this text path")
    jobs = [u for u in units if u in conds]
    log(f"choices {'read' if saved else 'written'}: {len(jobs)} images follow")

    done = draw(sampler, run_id, run_dir, [(key_of(p, LADDER, i), plan["evaluation"]["image_seeds"][i - 1], conds[p, i]) for p, i in jobs], lambda: plan["limit_seconds"] - elapsed(), log)
    if str(sampler.device).startswith("cuda"):
        write("memory.json", {"peak_allocated_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2)})
    log(f"done: {done} images")
    return 0


def pack(run_dir: Path, target: Path, plan: Mapping, words: Mapping, size: int = 768, saved: Path | None = None) -> str:
    """All images of the run, with those of the stopped run ``saved``. The key is written to ``run_dir``."""
    rows = [(d / r["path"], r["sha256"], r["prompt_id"]) for d in (run_dir, *([saved] if saved else [])) for r in records.load("image", d / "images.jsonl") if r["path"]]
    if len({k for _, _, k in rows}) != len(rows):
        raise ValueError("an image occurs twice")
    return phrase_control.control_images.blind(rows, run_dir, target, plan["evaluation"]["image_seeds"][0], {k: words["prompts"][int(k[1 : k.index(".")])]["text"] for _, _, k in rows}, size)


def score(first: Sequence[Mapping], second: Sequence[Mapping], mixed: Mapping, key: Mapping, choices: Mapping, old: Mapping, label: Mapping, plan: Mapping, words: Mapping) -> dict:
    """Both paths against the plain prompt by the rules of the first test, and against each other. All labels are new, also those of the saved images."""
    at = {(key["images"][k[4:]]["prompt_id"] if k.startswith("new:") else k[6:]): n for n, k in mixed["images"].items()}
    first, second = list(first), list(second)
    units = [(p, i) for p in range(len(words["prompts"])) for i in range(1, words["draws"] + 1)]
    for p, i in units:
        if choices["prompts"][str(p)]["draws"][i - 1]["falls back to the plain prompt"]:
            # The conditioning is the plain one, so the saved plain image is the image of this choice
            n = at[key_of(p, PLAIN, i)]
            at[key_of(p, LADDER, i)] = n + "="
            first += [{**r, "image_id": n + "="} for r in first if r["image_id"] == n]
            second += [{**r, "image_id": n + "="} for r in second if r["image_id"] == n]
    out: dict = {}
    for arm, source, made in ((APPENDED, EXPANDED, old), (LADDER, LADDER, choices)):
        part = {n: {"prompt_id": k} for k, n in at.items() if f".{PLAIN}" in k} | {at[key_of(p, source, i)]: {"prompt_id": key_of(p, EXPANDED, i)} for p, i in units if key_of(p, source, i) in at}
        out[arm] = phrase_images.score(first, second, {"images": part}, made, label, words)
        for x in ("prompts", "arms"):
            for v in out[arm][x].values() if x == "prompts" else [out[arm][x]]:
                v[arm] = v.pop(EXPANDED)
        out[arm]["images"] = {k.replace(EXPANDED, arm): v for k, v in out[arm]["images"].items()}
    writing = {r["image_id"]: r["writing"] for r in first}
    place = {PLAIN: PLAIN, APPENDED: EXPANDED, LADDER: LADDER}
    out["images with writing"] = {arm: {k: writing[n] for k, n in at.items() if f".{source}" in k and writing[n]} for arm, source in place.items()}
    main = "distinct valid kinds, all conditions kept"
    more = [out[LADDER]["prompts"][p][LADDER][main] - out[APPENDED]["prompts"][p][APPENDED][main] for p in range(len(words["prompts"]))]
    rule = plan["rule"]
    out["verdict"] = {"against the plain prompt": out[LADDER]["verdict"]["primary"], "ladder minus appended": more, "against the earlier path": "better" if sum(more) >= rule["more"] and sum(x > 0 for x in more) >= rule["prompts"] else "worse" if sum(more) <= -rule["more"] else "no clear difference"}
    return out


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("run", "pack", "mix", "score"))
    for name in ("weights", "text-encoder", "tokenizer", "vae", "zip", "old-zip", "labels", "target", "saved"):
        parser.add_argument(f"--{name}", type=Path)
    parser.add_argument("--rater", default="a")
    parser.add_argument("--out", type=Path, default=Path("runs"))
    parser.add_argument("--started", type=float, help="start of the process in seconds since the epoch, so that imports count")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args(argv)
    load = lambda path: json.loads(path.read_text("utf-8"))
    lines = lambda path: [json.loads(x) for x in path.read_text("utf-8").splitlines() if x.strip()]
    plan, words = load(PLAN), load(phrase_images.PLAN)
    contract.check_files()
    contract.check_plan(plan["evaluation"])
    needed = {"run": ("weights", "text_encoder", "tokenizer", "vae"), "pack": ("zip",), "mix": ("zip", "old_zip", "target"), "score": ("labels",)}[args.command]
    if missing := [n for n in needed if getattr(args, n) is None]:
        parser.error(f"{args.command} needs --{', --'.join(missing)}")
    if args.command == "run":
        return run(args, plan, words)
    if args.command == "pack":
        print(pack(args.out / (REST if args.saved else RUN_ID), args.zip, plan, words, saved=args.saved))
    elif args.command == "mix":
        units = [{"prompt": p, "draw": i} for p in range(len(words["prompts"])) for i in range(1, words["draws"] + 1)]
        print(phrase_control.mix(args.zip, args.old_zip, load(BEFORE / "key.json"), {"items": units}, args.target))
    else:
        rows = [lines(args.labels / f"rater-{args.rater}-pass-{k}.jsonl") for k in (1, 2)]
        label: dict = {}
        for folder in (BEFORE, contract.ROOT / "results" / "krea2-phrase-control", args.labels):
            if (folder / "answer-labels.jsonl").exists():
                for i, v in last.read_labels(lines(folder / "answer-labels.jsonl"), lines(folder / "blind-answers.jsonl")).items():
                    label.setdefault(i, {}).update(v)
        print(json.dumps(score(*rows, load(args.labels / "mixed-key.json"), load(args.labels / "key.json"), load(args.labels / "choices.json"), load(BEFORE / "choices.json"), label, plan, words), indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
