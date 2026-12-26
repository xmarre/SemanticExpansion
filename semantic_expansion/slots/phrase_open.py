"""The saved choices of the ladder with the marked phrase left open: which part changed the images, the choice or the closed phrase?

Arms: ``plain``, ``appended`` (first choices, phrase open), ``closed`` (ladder, phrase closed) and ``open`` (ladder, phrase open).
``appended`` against ``open`` shows the choice, ``closed`` against ``open`` shows the mask. Where the first path made the same choice for the same
diffusion seed, its saved image is the image of ``open``.

Order: ``prepare`` (hashes of the model files, without the GPU, so that ``run`` does not compute them within its time limit), ``run``, ``pack``, ``mix`` (all images under new names), ``score``. Protocol: ``docs/experiments/krea2-phrase-open.md``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import secrets
import sys
import time
import zipfile
from collections.abc import Mapping, Sequence
from pathlib import Path

import torch

from semantic_expansion import contract, records
from semantic_expansion.backends import krea2
from semantic_expansion.slots import phrase_images, phrase_ladder
from semantic_expansion.slots import first_choice as last
from semantic_expansion.slots.control_images import far
from semantic_expansion.slots.phrase_images import EXPANDED, PLAIN, key_of
from semantic_expansion.slots.phrase_ladder import LADDER
from semantic_expansion.slots.recurrence_images import Layout

RUN_ID = "krea2-phrase-open.turbo"
PLAN = contract.ROOT / "experiments" / "phrase-open.json"
FIRST, SECOND = contract.ROOT / "results" / "krea2-phrase-images", contract.ROOT / "results" / "krea2-phrase-ladder"
APPENDED, CLOSED, OPEN = "appended", "closed", "open"
SOURCE = {PLAIN: PLAIN, APPENDED: EXPANDED, CLOSED: LADDER, OPEN: OPEN}
MAIN = "distinct valid kinds, all conditions kept"


def units_of(words: Mapping) -> list[tuple[int, int]]:
    return [(p, i) for i in range(1, words["draws"] + 1) for p in range(len(words["prompts"]))]


def same(old: Mapping, new: Mapping, p: int, i: int) -> bool:
    """The first path has the same tokens at this place, so its image is the image of ``open``."""
    return old["prompts"][str(p)]["draws"][i - 1]["ids"] == new["prompts"][str(p)]["draws"][i - 1]["ids"]


def run(args, plan: Mapping, words: Mapping, old: Mapping, new: Mapping, sampler=None) -> int:
    """``old``, ``new``: the saved choices of the first path and of the ladder. No choice is computed."""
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
    layout, prompts, jobs = Layout(sampler.text, words["text_rows"]), words["prompts"], []
    first = prompts[0]["text"]
    if apart := far(layout(layout.ids(first)).embeds[0].float().cpu(), sampler.text.encode([first]).embeds[0].float().cpu()):
        if apart > words["layout_limit"]:
            log(f"stopped: this layout does not repeat the native text path, {apart}")
            return 1
    for p, i in units_of(words):
        got = new["prompts"][str(p)]["draws"][i - 1]
        if got["falls back to the plain prompt"] or same(old, new, p, i):
            continue
        ids, _ = phrase_images.expanded(layout, prompts[p]["text"], prompts[p]["phrase"], got["ids"])
        cond = layout(ids)
        if int(cond.mask.sum()) != got["open rows"][0] or sampler.text.tokenizer.decode(ids) != got["text"]:
            raise ValueError(f"the saved choice of {key_of(p, OPEN, i)} does not fit this text path")
        jobs.append((key_of(p, OPEN, i), plan["evaluation"]["image_seeds"][i - 1], cond))
    needed, left = plan["seconds_per_image"] * len(jobs) + 2, lambda: plan["limit_seconds"] - elapsed()
    if left() < needed:
        log(f"stopped before the first image: {len(jobs)} images need {needed:.0f} s, {left():.0f} s are left")
        return 1
    log(f"{len(jobs)} images follow, they need about {needed:.0f} s of {left():.0f} s")
    done = phrase_ladder.draw(sampler, RUN_ID, run_dir, jobs, left, log)
    if str(sampler.device).startswith("cuda"):
        write("memory.json", {"peak_allocated_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2)})
    log(f"done: {done} images")
    return 0


def mix(archives: Sequence[tuple[str, Path, Mapping | None]], target: Path) -> str:
    """All images of all archives under new names. ``archives``: a name, the file and its open key, or None for a key that stays closed. Returns the hash of the mixed key."""
    files = []
    for name, path, key in archives:
        with zipfile.ZipFile(path) as z:
            for n in sorted(x[:-4] for x in z.namelist() if x.endswith(".png")):
                files.append((f"{name}:{n}" if key is None else f"saved:{key['images'][n]['prompt_id']}", z.read(f"{n}.png")))
    random.SystemRandom().shuffle(files)
    target.mkdir(parents=True)
    for i, (_, data) in enumerate(files):
        (target / f"img{i:03d}.png").write_bytes(data)
    text = json.dumps({"salt": secrets.token_hex(16), "images": {f"img{i:03d}": k for i, (k, _) in enumerate(files)}}, indent=1)
    (target.parent / "mixed-key.json").write_text(text)
    return hashlib.sha256(text.encode()).hexdigest()


def compare(a: Mapping, b: Mapping, units: Sequence[tuple[str, str, str]]) -> dict:
    """Changes from ``a`` to ``b``. ``units``: name of the pair and the image keys."""
    member = lambda x: x["in_category"] == "yes" or x["in_category"] == "partly"
    shown = lambda x: x.get("answer recognizable") == "yes"
    out: dict = {"pairs": len(units), "subject recovered": [], "subject lost": [], "own choice newly recognizable": [], "own choice no longer recognizable": [], "conditions gained": 0, "conditions lost": 0}
    for name, i, j in units:
        x, y = a[i], b[j]
        out["subject recovered"] += [name] * (member(y) and not member(x))
        out["subject lost"] += [name] * (member(x) and not member(y))
        out["own choice newly recognizable"] += [name] * (shown(y) and not shown(x))
        out["own choice no longer recognizable"] += [name] * (shown(x) and not shown(y))
        states = [(x["conditions"][c] == "yes", y["conditions"][c] == "yes") for c in x["conditions"]]
        out["conditions gained"] += sum(v and not u for u, v in states)
        out["conditions lost"] += sum(u and not v for u, v in states)
    return out


def score(first: Sequence[Mapping], second: Sequence[Mapping], mixed: Mapping, key: Mapping, old: Mapping, new: Mapping, label: Mapping, plan: Mapping, words: Mapping) -> dict:
    """Every arm against the plain prompt by the rules of the first test, then the choice and the mask apart."""
    at = {(key["images"][k[4:]]["prompt_id"] if k.startswith("new:") else k[6:]): n for n, k in mixed["images"].items()}
    first, second, units = list(first), list(second), units_of(words)
    for p, i in units:
        if same(old, new, p, i):
            n = at[key_of(p, EXPANDED, i)]
            at[key_of(p, OPEN, i)] = n + "="
            first += [{**r, "image_id": n + "="} for r in first if r["image_id"] == n]
            second += [{**r, "image_id": n + "="} for r in second if r["image_id"] == n]
    writing, out = {r["image_id"]: r["writing"] for r in first}, {"arms": {}, "prompts": {}, "choice and transmission": {}, "against the plain prompt": {}, "images": {}}
    for arm, made in ((APPENDED, old), (CLOSED, new), (OPEN, new)):
        part = {at[key_of(p, a, i)]: {"prompt_id": key_of(p, b, i)} for p, i in units for a, b in ((PLAIN, PLAIN), (SOURCE[arm], EXPANDED)) if key_of(p, a, i) in at}
        got = phrase_images.score(first, second, {"images": part}, made, label, words)
        for place, name in ((PLAIN, PLAIN), (EXPANDED, arm)):
            out["arms"][name] = got["arms"][place]
            out["images"][name] = {k.replace(f".{place}", "."): v for k, v in got["images"].items() if f".{place}" in k}
            for p, v in got["prompts"].items():
                out["prompts"].setdefault(p, {})[name] = v[place]
        out["choice and transmission"][arm], out["against the plain prompt"][arm] = got["choice and transmission"], got["verdict"]
    for arm, images in out["images"].items():
        found = {f"p{p}.{i}": writing[at[key_of(p, SOURCE[arm], i)]] for p, i in units if key_of(p, SOURCE[arm], i) in at}
        out["arms"][arm] |= {"images with writing": {k: v for k, v in found.items() if v}, "no member of the category": sorted(k for k, v in images.items() if v["in_category"] == "no")}

    def verdict(a: str, b: str) -> dict:
        more, rule = [v[b][MAIN] - v[a][MAIN] for v in out["prompts"].values()], plan["rule"]
        return {f"{b} minus {a}": more, "reading": "better" if sum(more) >= rule["more"] and sum(x > 0 for x in more) >= rule["prompts"] else "worse" if sum(more) <= -rule["more"] else "no clear difference"}

    place = lambda p, i: f"p{p}.{i}"
    names = {(p, i): f"{new['prompts'][str(p)]['draws'][i - 1]['answer']} ({place(p, i)})" for p, i in units}
    ready = [(p, i) for p, i in units if place(p, i) in out["images"][OPEN] and place(p, i) in out["images"][CLOSED]]
    weak = {last.words(x) for x in plan["weak names"]}
    groups = {"all": ready, "weak names": [u for u in ready if last.words(new["prompts"][str(u[0])]["draws"][u[1] - 1]["answer"]) in weak]}
    groups["other names"] = [u for u in ready if u not in groups["weak names"]]
    out["mask: closed to open, same choice and seed"] = {**verdict(CLOSED, OPEN), **{g: compare(out["images"][CLOSED], out["images"][OPEN], [(names[u], place(*u), place(*u)) for u in v]) for g, v in groups.items()}}
    out["choice: first path to ladder, phrase open"] = {**verdict(APPENDED, OPEN), "same choice in both": sum(same(old, new, p, i) for p, i in units)}
    return out


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("prepare", "run", "pack", "mix", "score"))
    for name in ("weights", "text-encoder", "tokenizer", "vae", "zip", "first-zip", "ladder-zip", "labels", "target"):
        parser.add_argument(f"--{name}", type=Path)
    parser.add_argument("--rater", default="a")
    parser.add_argument("--out", type=Path, default=Path("runs"))
    parser.add_argument("--started", type=float, help="start of the process in seconds since the epoch, so that imports count")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args(argv)
    load = lambda path: json.loads(path.read_text("utf-8"))
    lines = lambda path: [json.loads(x) for x in path.read_text("utf-8").splitlines() if x.strip()]
    plan, words, old, new = load(PLAN), load(phrase_images.PLAN), load(FIRST / "choices.json"), load(SECOND / "choices.json")
    contract.check_files()
    contract.check_plan(plan["evaluation"])
    needed = {"prepare": ("weights", "text_encoder", "vae"), "run": ("weights", "text_encoder", "tokenizer", "vae"), "pack": ("zip",), "mix": ("zip", "first_zip", "ladder_zip", "target"), "score": ("labels",)}[args.command]
    if missing := [n for n in needed if getattr(args, n) is None]:
        parser.error(f"{args.command} needs --{', --'.join(missing)}")
    if args.command == "prepare":
        for name in needed:
            for file in krea2.resolve_weight_files(getattr(args, name)):
                print(name, krea2.sha256_file(file))
        return 0
    if args.command == "run":
        return run(args, plan, words, old, new)
    if args.command == "pack":
        print(phrase_ladder.pack(args.out / RUN_ID, args.zip, plan, words))
    elif args.command == "mix":
        print(mix([("new", args.zip, None), ("first", args.first_zip, load(FIRST / "key.json")), ("ladder", args.ladder_zip, load(SECOND / "key.json"))], args.target))
    else:
        label: dict = {}
        for folder in (FIRST, contract.ROOT / "results" / "krea2-phrase-control"):
            for i, v in last.read_labels(lines(folder / "answer-labels.jsonl"), lines(folder / "blind-answers.jsonl")).items():
                label.setdefault(i, {}).update(v)
        rows = [lines(args.labels / f"rater-{args.rater}-pass-{k}.jsonl") for k in (1, 2)]
        print(json.dumps(score(*rows, load(args.labels / "mixed-key.json"), load(args.labels / "key.json"), old, new, label, plan, words), indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
