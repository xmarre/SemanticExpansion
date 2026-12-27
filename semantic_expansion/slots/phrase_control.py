"""Why are the encoder's own choices for a marked phrase not drawn?

Arms, for the saved choices that are valid and new: ``replaced`` the long prompt with the choice in place of the phrase, ``short`` the choice alone.
Saved images of the test before are the arms ``plain`` and ``appended``. Text only: other exclusions, and the choices computed again in another order.

Order: ``run``, ``pack``, ``mix`` (new and saved images under new names), ``score``. Protocol: ``docs/experiments/krea2-phrase-control.md``.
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
from semantic_expansion.slots import control_images, phrase_images
from semantic_expansion.slots import first_choice as last
from semantic_expansion.slots.control_images import far
from semantic_expansion.slots.recurrence_images import Layout, kind_of

RUN_ID = "krea2-phrase-control.turbo"
PLAN = contract.ROOT / "experiments" / "phrase-control.json"
BEFORE = contract.ROOT / "results" / "krea2-phrase-images"
PLAIN, APPENDED, REPLACED, SHORT = ARMS = ("plain", "appended", "replaced", "short")
SCENES = (PLAIN, APPENDED, REPLACED)


def saved_key(item: Mapping, arm: str) -> str:
    return phrase_images.key_of(item["prompt"], phrase_images.PLAIN if arm == PLAIN else phrase_images.EXPANDED, item["draw"])


def without(names: Sequence[str], exclusion: str) -> str:
    """``It is not A, B or C.``"""
    return exclusion.format(names[0] if len(names) == 1 else ", ".join(names[:-1]) + " or " + names[-1]) if names else ""


def exclusions(chooser, prompts: Sequence[Mapping], plan: Mapping, left, note) -> dict:
    """Answers of all seeds with the first answers of this path excluded, and with all answers of earlier seeds excluded. No record of use enters."""
    site, own, seeds = chooser.site, chooser.plan, list(range(plan["seeds"]))
    ask = lambda p, names: chooser.tail(chooser.request(p["text"], p["phrase"], without(names, chooser.exclusion)))
    out: dict = {p["phrase"]: {"ladder": [], "answers with the ladder": {}, "answers without earlier ones": []} for p in prompts}
    phrases = [p["phrase"] for p in prompts]
    for depth in range(plan["depths"]):
        if left() < 5:
            return out
        texts = [ask(p, out[p["phrase"]]["ladder"]) for p in prompts]
        for name, rows in zip(phrases, site.draw(texts, phrases, chooser.gumbel, {**own, "rows_in_a_batch": len(texts) * len(seeds)}, chooser.rows, seeds)):
            out[name]["answers with the ladder"][str(depth)] = [a["text"] for a in rows]
        if depth + 1 < plan["depths"]:
            for name, text in zip(phrases, texts):
                r = site.draw([text], [name], None, own, chooser.rows, [0], 0)[0][0]
                out[name]["ladder"].append(r["text"] if r["text"] != last.UNFINISHED else name)
        note(f"ladder {depth}")
    for seed in seeds:
        if left() < 3:
            break
        texts = []
        for p in prompts:
            seen = {last.words(t): t for t in out[p["phrase"]]["answers without earlier ones"] if t != last.UNFINISHED}
            texts.append(ask(p, list(seen.values())))
        for name, rows in zip(phrases, site.draw(texts, phrases, chooser.gumbel, own, chooser.rows, [seed])):
            out[name]["answers without earlier ones"].append(rows[0]["text"])
    note("earlier answers excluded")
    return out


def run(args, plan: Mapping, before: Mapping, words: Mapping, sampler=None) -> int:
    """``before``: the saved choices. ``words``: the plan of the test before, with its requests."""
    started = args.started or time.time()
    elapsed, run_dir = lambda: time.time() - started, args.out / RUN_ID
    left = lambda: plan["limit_seconds"] - elapsed()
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
        write("manifest.json", records.validate("run_manifest", {**sampler.manifest(RUN_ID, plan["evaluation"]["image_seeds"], contract.ROOT), "experiment_id": RUN_ID.partition(".")[0]}))
    log("loaded")
    layout, first = Layout(sampler.text, plan["text_rows"]), plan["items"][0]["replaced"]
    apart = far(layout(layout.ids(first)).embeds[0].float().cpu(), sampler.text.encode([first]).embeds[0].float().cpu())
    if apart > plan["layout_limit"]:
        log(f"stopped: this layout does not repeat the native text path, {apart}")
        return 1
    config, longest, done = sampler.config, 0.0, 0
    jobs = [(n, arm) for arm in (REPLACED, SHORT) for n in range(len(plan["items"]))]
    with torch.no_grad():
        for n, arm in jobs:
            if left() < 1.15 * longest + 3:
                log(f"stopped after {done} of {len(jobs)} images: the time limit is near")
                break
            item, began = plan["items"][n], time.monotonic()
            key, seed = f"i{n}.{arm}", plan["evaluation"]["image_seeds"][item["draw"] - 1]
            latents = krea2.denoise(sampler.transformer, krea2.initial_noise([seed], config, sampler.dtype, sampler.device), config.sigmas(), config, layout(layout.ids(item[arm])))
            ok = bool(latents.isfinite().all())
            row = {"schema_version": "1.0", "image_id": f"{RUN_ID}.{key}", "run_id": RUN_ID, "prompt_id": key, "seed": seed, "status": "ok" if ok else "failed", "failure": None if ok else "non-finite output",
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

    # Text only. The choices of the test before, one request at a time, in another process and a random order
    text: dict = {}
    if left() > 8:
        chooser = phrase_images.Chooser(layout.model, sampler.text.tokenizer, words)
        jobs = [(p, i) for p in range(len(words["prompts"])) for i in range(words["draws"])]
        random.Random(plan["draw_seed"]).shuffle(jobs)
        same = {}
        for p, i in jobs:
            a, old = words["prompts"][p], before["prompts"][str(p)]["draws"][i]
            same[phrase_images.key_of(p, phrase_images.EXPANDED, i + 1)] = chooser(a["text"], a["phrase"], old["semantic seed"])["ids"] == old["ids"]
        text["same tokens as in the run before, other order"] = same
        text["same default as in the run before"] = {p["phrase"]: chooser.default(p["text"], p["phrase"]) == before["prompts"][str(i)]["default"] for i, p in enumerate(words["prompts"])}
        log("choices repeated")
        text["exclusions"] = exclusions(chooser, words["prompts"], plan, left, log)
    write("answers.json", text)
    if str(sampler.device).startswith("cuda"):
        write("memory.json", {"peak_allocated_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2)})
    log(f"done: {done} images")
    return 0


def pack(run_dir: Path, target: Path, plan: Mapping, size: int = 768) -> str:
    rows = [(run_dir / r["path"], r["sha256"], r["prompt_id"]) for r in records.load("image", run_dir / "images.jsonl") if r["path"]]
    return control_images.blind(rows, run_dir, target, plan["evaluation"]["image_seeds"][0], {k: "scene" if k.endswith(REPLACED) else "short" for _, _, k in rows}, size)


def mix(new: Path, old: Path, old_key: Mapping, plan: Mapping, target: Path) -> str:
    """New blind images together with the saved ones, all under new names. The new ones keep their closed key. Returns the hash of the mixed key."""
    at = {w["prompt_id"]: i for i, w in old_key["images"].items()}
    wanted = sorted({saved_key(i, arm) for i in plan["items"] for arm in (PLAIN, APPENDED)})
    files = []
    with zipfile.ZipFile(new) as z, zipfile.ZipFile(old) as o:
        for n in sorted(json.loads(z.read("categories.json"))):
            files.append((f"new:{n}", z.read(f"{n}.png")))
        files += [(f"saved:{k}", o.read(f"{at[k]}.png")) for k in wanted]
    random.SystemRandom().shuffle(files)
    target.mkdir(parents=True)
    for i, (_, data) in enumerate(files):
        (target / f"img{i:03d}.png").write_bytes(data)
    text = json.dumps({"salt": secrets.token_hex(16), "images": {f"img{i:03d}": k for i, (k, _) in enumerate(files)}}, indent=1)
    (target.parent / "mixed-key.json").write_text(text)
    return hashlib.sha256(text.encode()).hexdigest()


def score(first: Sequence[Mapping], second: Sequence[Mapping], mixed: Mapping, key: Mapping, plan: Mapping, words: Mapping) -> dict:
    """``first``: every image alone. ``second``: every name for every image."""
    source = {n: (key["images"][k[4:]]["prompt_id"] if k.startswith("new:") else k[6:]) for n, k in mixed["images"].items()}
    at = {k: n for n, k in source.items()}
    alone, named = {r["image_id"]: r for r in first}, {(r["image_id"], r["name"]): r for r in second}
    items = []
    for i, item in enumerate(plan["items"]):
        row: dict = {"kind": item["kind"]}
        for arm in ARMS:
            n = at.get(f"i{i}.{arm}" if arm in (REPLACED, SHORT) else saved_key(item, arm))
            if n is None:
                continue
            r, a = alone[n], named[n, item["kind"]]
            kept = [r["conditions"][c] == "yes" for c in words["prompts"][item["prompt"]]["conditions"]] if arm in SCENES else []
            row[arm] = {"recognizable": a["recognizable"], "form": a["morphology"], "kind seen": r["kind"], "level": r["level"], "valid kind": kind_of(r), "hybrid": r["hybrid"], "invented": r["invented"], "morphology": r["morphology"], "writing": r["writing"], "quality": r["quality"], "conditions kept": sum(kept), "conditions": len(kept), "note": r["note"]}
        yes = {arm: row[arm]["recognizable"] == "yes" for arm in ARMS if arm in row}
        row["reading"] = "drawn before" if yes[APPENDED] else "category words compete" if yes.get(REPLACED) else "the scene suppresses the name" if yes.get(SHORT) else "open: name, drawing or knowledge"
        items.append(row)
    out: dict = {"items": items, "arms": {}}
    for arm in ARMS:
        v = [r[arm] for r in items if arm in r]
        out["arms"][arm] = {"images": len(v), "recognizable": sum(x["recognizable"] == "yes" for x in v), "partly": sum(x["recognizable"] == "partly" for x in v), "correct form of the kind": sum(x["form"] == "correct" for x in v), "hybrid": sum(x["hybrid"] for x in v), "invented": sum(x["invented"] for x in v), "writing": sum(bool(x["writing"]) for x in v), "good quality": sum(x["quality"] == "good" for x in v), "conditions kept": [sum(x["conditions kept"] for x in v), sum(x["conditions"] for x in v)]}
    n, rule = {a: out["arms"][a]["recognizable"] for a in ARMS}, plan["rule"]
    lost = out["arms"][APPENDED]["conditions kept"][0] - out["arms"][REPLACED]["conditions kept"][0]
    out["verdict"] = {"replacement": ("helps" if lost <= rule["conditions_lost"] else "helps, but costs conditions") if n[REPLACED] - n[APPENDED] >= rule["more"] else "no clear help", "scene": "suppresses names" if n[SHORT] - n[REPLACED] >= rule["more"] else "no clear suppression", "conditions lost against appended": lost}
    return out


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("run", "pack", "mix", "score"))
    for name in ("weights", "text-encoder", "tokenizer", "vae", "zip", "old-zip", "labels", "target"):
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
        return run(args, plan, load(BEFORE / "choices.json"), words)
    if args.command == "pack":
        print(pack(args.out / RUN_ID, args.zip, plan))
    elif args.command == "mix":
        print(mix(args.zip, args.old_zip, load(BEFORE / "key.json"), plan, args.target))
    else:
        rows = [lines(args.labels / f"rater-{args.rater}-pass-{k}.jsonl") for k in (1, 2)]
        print(json.dumps(score(*rows, load(args.labels / "mixed-key.json"), load(args.labels / "key.json"), plan, words), indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
