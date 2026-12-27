"""Does the encoder's own choice for one marked phrase survive in images of a longer prompt?

Arms: ``plain`` the prompt as written, ``expanded`` the same prompt with the encoder's own choice behind the marked phrase. The choice reads the
whole prompt behind stored rows of one name-free sentence. Odd semantic seeds exclude the encoder's own default.

Order: ``run`` (choices, then images), ``pack``, ``score``. Protocol: ``docs/experiments/krea2-phrase-images.md``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import torch

from semantic_expansion import contract, records
from semantic_expansion.backends import krea2
from semantic_expansion.slots import control_images, knowledge, relations, residual, stored_rows, transfer
from semantic_expansion.slots import first_choice as last
from semantic_expansion.slots.control_images import far
from semantic_expansion.slots.recurrence_images import Layout, kind_of

RUN_ID = "krea2-phrase-images.turbo"
PLAN = contract.ROOT / "experiments" / "phrase-images.json"
PLAIN, EXPANDED = ARMS = ("plain", "expanded")
NO_PICTURE = "Subject: {phrase}.{out} Which specific kind is it? Answer with the name only."


def semantic_seed(prompt: int, draw: int, plan: Mapping) -> int:
    """Other semantic seeds for every prompt. The diffusion seed depends on the draw alone."""
    return prompt * plan["draws"] + draw - 1


def excluded(seed: int) -> bool:
    return seed % 2 == 1


class Chooser:
    """The encoder's own choice for a marked phrase. It keeps the stored rows, each default and each choice for reuse."""

    def __init__(self, model, tokenizer, plan: Mapping):
        words = json.loads(stored_rows.PLAN.read_text("utf-8"))
        self.plan, self.wish, self.exclusion = plan, words["wish"], words["exclusion"]
        self.site = stored_rows.Rows(model, tokenizer)
        self.gumbel = stored_rows.shift.enumeration.noise({"seed": plan["draw_seed"], "seeds": plan["seeds"]}, len(self.site.table)).to(self.site.device)
        self.rows, self.head, self.defaults, self.choices = None, None, {}, {}

    def store(self) -> None:
        """The rows of the start and the sentence. They are the same for every prompt."""
        start = knowledge.KREA + self.wish
        texts = [self.site.ids(start + " " + self.request(p["text"], p["phrase"], out)) for p in self.plan["prompts"] for out in ("", "It is not x.")]
        cut = len(self.site.ids(start))
        while len({tuple(t[:cut]) for t in texts}) > 1:
            cut -= 1
        self.head = texts[0][:cut]
        self.rows = self.site.store(self.head)

    def request(self, picture: str, phrase: str, out: str = "", form: str | None = None) -> str:
        return (form or self.plan["request"]).format(picture=picture, phrase=phrase, out=out and " " + out) + knowledge.TURN

    def tail(self, text: str) -> list[int]:
        ids = self.site.ids(knowledge.KREA + self.wish + " " + text)
        if ids[: len(self.head)] != self.head:
            raise ValueError("the stored rows do not fit this request")
        return ids[len(self.head) :]

    def default(self, picture: str, phrase: str) -> str:
        """The strongest answer to the ordinary request, without the sentence."""
        if (picture, phrase) not in self.defaults:
            r = self.site.draw([knowledge.KREA + self.request(picture, phrase)], ["default"], None, self.plan, slots=[0], heat=0)[0][0]
            self.defaults[picture, phrase] = r["text"] if r["text"] != last.UNFINISHED else phrase
        return self.defaults[picture, phrase]

    def __call__(self, picture: str, phrase: str, seed: int) -> dict:
        if self.rows is None:
            self.store()
        if (picture, phrase, seed) not in self.choices:
            out = self.exclusion.format(self.default(picture, phrase)) if excluded(seed) else ""
            r = self.site.draw([self.tail(self.request(picture, phrase, out))], [phrase], self.gumbel, self.plan, self.rows, [seed])[0][0]
            self.choices[picture, phrase, seed] = {"semantic seed": seed, "default excluded": excluded(seed), "answer": r["text"], "ids": r["ids"], "log chance": r["log chance"]}
        return self.choices[picture, phrase, seed]

    def many(self, picture: str, phrase: str) -> dict[str, list[str]]:
        """All seeds in one batch, for the distribution alone: this path, without the picture, and the ordinary request."""
        seeds = list(range(self.plan["seeds"]))
        say = lambda texts, rows, slots: [a["text"] for a in self.site.draw(texts, [phrase], self.gumbel, self.plan, rows, slots)[0]]
        out = {"ordinary, with the picture": say([knowledge.KREA + self.request(picture, phrase)], None, seeds)}
        for name, form in (("this path", None), ("this path, without the picture", NO_PICTURE)):
            default = self.default(picture, phrase) if form is None else self.site.draw([knowledge.KREA + self.request(picture, phrase, form=form)], ["default"], None, self.plan, slots=[0], heat=0)[0][0]["text"]
            parts = [say([self.tail(self.request(picture, phrase, self.exclusion.format(default) if odd else "", form))], self.rows, [s for s in seeds if excluded(s) == odd]) for odd in (False, True)]
            out[name] = [parts[s % 2][s // 2] for s in seeds]
        return out


def expanded(layout: Layout, text: str, phrase: str, answer: Sequence[int]) -> tuple[list[int], tuple[int, int]]:
    """``… phrase, answer, …``: the tokens of the prompt with the answer behind the phrase, and the first and last place of the added ones."""
    before, found, after = text.partition(phrase)
    if not found or phrase in after:
        raise ValueError("the phrase must occur exactly once")
    comma = "" if after[:1] in tuple(",.;:!?") else ","
    head, tail = layout.ids(before + phrase + ", "), list(layout.text.tokenizer(comma + after).input_ids)
    start = len(layout.ids(before + phrase))
    return head + list(answer) + tail, (start, len(head) + len(answer) + len(comma and list(layout.text.tokenizer(comma).input_ids)))


def allocate(plan: Mapping) -> list[tuple[int, str, int]]:
    """Prompt, arm and draw. An early stop loses the last draw."""
    return [(p, arm, i) for i in range(1, plan["draws"] + 1) for p in range(len(plan["prompts"])) for arm in ARMS]


def key_of(p: int, arm: str, i: int) -> str:
    return f"p{p}.{arm}{i}"


def run(args, plan: Mapping, sampler=None, entries=None) -> int:
    budget, run_dir = transfer.Budget(args.minutes, reserve=3.0), args.out / RUN_ID
    if run_dir.exists():
        raise FileExistsError(f"{run_dir.name} exists; one run is allowed")
    if {p["category"] for p in plan["prompts"]} & residual.reserved(entries or relations.load(relations.ENTRIES)):
        raise ValueError("a reserved category would be read")
    (run_dir / "images").mkdir(parents=True)
    timing: dict = {}
    write = lambda name, data: (run_dir / name).write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n", "utf-8")

    def log(text: str) -> None:
        print(text, flush=True)
        (run_dir / "progress.txt").write_text(text + "\n")
        timing[text] = round(budget.elapsed(), 1)
        write("timing.json", timing)

    if sampler is None:
        from semantic_expansion.baseline import ARMS as MODELS
        from semantic_expansion.baseline import Krea2Sampler

        sampler = Krea2Sampler(MODELS["turbo-native"], {"turbo": str(args.weights)}, str(args.text_encoder), str(args.tokenizer), str(args.vae), device=args.device)
        write("manifest.json", records.validate("run_manifest", {**sampler.manifest(RUN_ID, plan["evaluation"]["image_seeds"], contract.ROOT), "experiment_id": RUN_ID.partition(".")[0]}))
    log("loaded")
    layout, tokenizer = Layout(sampler.text, plan["text_rows"]), sampler.text.tokenizer
    prompts, first = plan["prompts"], plan["prompts"][0]["text"]
    native, own = sampler.text.encode([first]), layout(layout.ids(first))
    apart = far(own.embeds[0].float().cpu(), native.embeds[0].float().cpu())
    if apart > plan["layout_limit"]:
        write("choices.json", {"own layout against the native one": apart})
        log("stopped: this layout does not repeat the native text path")
        return 1

    def timed(work) -> tuple[object, float]:
        began = chooser.site.tick()
        out = work()
        return out, round(chooser.site.tick() - began, 4)

    # The choices, one request at a time as in use. Nothing is drawn before all of them are written
    chooser = Chooser(layout.model, tokenizer, plan)
    cost: dict = {"stored rows, once for the model": timed(chooser.store)[1], "default, first use": [], "choice, first use": [], "choice, the rows and the default kept": [], "choice kept": [], "text pass, plain": [], "text pass, expanded": []}
    found, conds = {}, {}
    for p, a in enumerate(prompts):
        text, phrase = a["text"], a["phrase"]
        default, seconds = timed(lambda text=text, phrase=phrase: chooser.default(text, phrase))
        cost["default, first use"].append(seconds)
        conds[p, PLAIN], seconds = timed(lambda text=text: layout(layout.ids(text)))
        cost["text pass, plain"].append(seconds)
        found[p] = {"prompt": text, "phrase": phrase, "default": default, "draws": []}
        for i in range(1, plan["draws"] + 1):
            seed = semantic_seed(p, i, plan)
            once, seconds = timed(lambda text=text, phrase=phrase, seed=seed: chooser(text, phrase, seed))
            cost["choice, first use"].append(seconds)
            del chooser.choices[text, phrase, seed]
            again, seconds = timed(lambda text=text, phrase=phrase, seed=seed: chooser(text, phrase, seed))
            cost["choice, the rows and the default kept"].append(seconds)
            cost["choice kept"].append(timed(lambda text=text, phrase=phrase, seed=seed: chooser(text, phrase, seed))[1])
            usable = once["answer"] != last.UNFINISHED and bool(once["ids"])
            about = {**once, "same tokens when repeated": once["ids"] == again["ids"], "falls back to the plain prompt": not usable}
            if usable:
                ids, (start, end) = expanded(layout, text, phrase, once["ids"])
                conds[p, EXPANDED, i], seconds = timed(lambda ids=ids: layout(ids))
                cost["text pass, expanded"].append(seconds)
                old, new, size = conds[p, PLAIN].embeds[0].float(), conds[p, EXPANDED, i].embeds[0].float(), len(layout.ids(text))
                same = ids[:start] + ids[end:] == layout.ids(text)
                about |= {"tokens of the prompt unchanged": same, "text": tokenizer.decode(ids), "change of the rows before the choice": far(new[:start].cpu(), old[:start].cpu())}
                about |= {"change of the rows behind the choice": far(new[end : len(ids)].cpu(), old[start:size].cpu())} if same and size > start else {}
            else:
                conds[p, EXPANDED, i] = conds[p, PLAIN]
            found[p]["draws"].append(about)
    write("choices.json", {"own layout against the native one": apart, "stored rows": len(chooser.head), "prompts": found, "seconds": cost})
    for p, a in enumerate(prompts):
        found[p]["all seeds"] = chooser.many(a["text"], a["phrase"])
    write("choices.json", {"own layout against the native one": apart, "stored rows": len(chooser.head), "prompts": found, "seconds": cost})
    jobs, noise = allocate(plan), plan["evaluation"]["image_seeds"]
    log(f"choices written: {len(jobs)} images follow")

    longest, config, done = 0, sampler.config, 0
    with torch.no_grad():
        for p, arm, i in jobs:
            if budget.elapsed() + 1.15 * longest + budget.reserve > budget.end - budget.started:
                log(f"stopped after {done} of {len(jobs)} images: the time limit is near")
                break
            began, key, seed = time.monotonic(), key_of(p, arm, i), noise[i - 1]
            cond = conds[p, PLAIN] if arm == PLAIN else conds[p, EXPANDED, i]
            latents = krea2.denoise(sampler.transformer, krea2.initial_noise([seed], config, sampler.dtype, sampler.device), config.sigmas(), config, cond)
            ok = bool(latents.isfinite().all())
            cost.setdefault("diffusion", []).append(round(time.monotonic() - began, 3))
            row = {"schema_version": "1.0", "image_id": f"{RUN_ID}.{key}", "run_id": RUN_ID, "prompt_id": key, "seed": seed, "status": "ok" if ok else "failed", "failure": None if ok else "non-finite output",
                   "path": None, "sha256": None, "batch_id": f"batch.{key}", "batch_size": 1, "batch_index": 0, "wall_time_s": 0.0}  # fmt: skip
            if ok:
                path = Path("images") / f"{key}.png"
                sampler.decoder.decode(latents, config)[0].save(run_dir / path, compress_level=1)
                row |= {"path": path.as_posix(), "sha256": hashlib.sha256((run_dir / path).read_bytes()).hexdigest()}
            longest = max(longest, time.monotonic() - began)
            row["wall_time_s"] = round(time.monotonic() - began, 4)
            records.append("image", run_dir / "images.jsonl", [row])
            done += 1
            log(f"images: {done} of {len(jobs)}, {budget.elapsed():.0f} s in total")
    write("cost.json", cost)
    if str(sampler.device).startswith("cuda"):
        write("memory.json", {"peak_allocated_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2)})
    log(f"done: {done} images")
    return 0


def pack(run_dir: Path, target: Path, plan: Mapping, size: int = 768) -> str:
    rows = [(run_dir / r["path"], r["sha256"], r["prompt_id"]) for r in records.load("image", run_dir / "images.jsonl") if r["path"]]
    prompts = {k: plan["prompts"][int(k.partition(".")[0][1:])]["text"] for _, _, k in rows}
    return control_images.blind(rows, run_dir, target, plan["evaluation"]["image_seeds"][0], prompts, size)


def score(first: Sequence[Mapping], second: Sequence[Mapping], key: Mapping, choices: Mapping, label: Mapping, plan: Mapping) -> dict:
    """``first``: every image alone, with the state of each condition. ``second``: every chosen name for every image of its prompt. ``label``: letter, identity and visual kind of each answer."""
    at = {w["prompt_id"]: i for i, w in key["images"].items()}
    alone, named = {r["image_id"]: r for r in first}, {(r["image_id"], last.words(r["name"])): r for r in second}
    images, by_prompt = {}, {}
    for p, a in enumerate(plan["prompts"]):
        got = {arm: [] for arm in ARMS}
        for arm in ARMS:
            for i in range(1, plan["draws"] + 1):
                n = at.get(key_of(p, arm, i))
                if n is None:
                    continue
                r = alone[n]
                kept = {c: r["conditions"][c] == "yes" for c in a["conditions"]}
                kind = kind_of(r)
                x = {"kind": r["kind"], "valid kind": kind, "conditions": r["conditions"], "all conditions kept": all(kept.values()), "conditions kept": sum(kept.values()), "counts": kind if all(kept.values()) else None, **{m: r[m] for m in ("level", "in_category", "hybrid", "invented", "morphology", "quality", "note")}}
                if arm == EXPANDED:
                    c = choices["prompts"][str(p)]["draws"][i - 1]
                    known = label[str(p)].get(last.words(c["answer"]), ("U", "", ""))
                    seen = named.get((n, last.words(c["answer"])))
                    plain = named.get((at.get(key_of(p, PLAIN, i)), last.words(c["answer"])))
                    x |= {"answer": c["answer"], "default excluded": c["default excluded"], "letter": known[0], "visual kind of the answer": known[2], "answer recognizable": seen and seen["recognizable"], "form of the answer": seen and seen["morphology"], "answer recognizable in the plain image": plain and plain["recognizable"]}
                images[key_of(p, arm, i)] = x
                got[arm].append(x)
        kinds = lambda v, m: len({x[m] for x in v} - {None})
        by_prompt[p] = {arm: {"distinct valid kinds, all conditions kept": kinds(v, "counts"), "distinct valid kinds": kinds(v, "valid kind"), "images that count": sum(x["counts"] is not None for x in v), "images": len(v), "kinds": [x["valid kind"] for x in v], "all conditions kept": sum(x["all conditions kept"] for x in v)} for arm, v in got.items()}
    out: dict = {"prompts": by_prompt, "arms": {}, "images": images}
    for arm in ARMS:
        v = [x for k, x in images.items() if f".{arm}" in k]
        out["arms"][arm] = {"images": len(v), **{m: sum(q[arm][m] for q in by_prompt.values()) for m in ("distinct valid kinds, all conditions kept", "distinct valid kinds", "images that count", "all conditions kept")}, "valid kind": sum(x["valid kind"] is not None for x in v), "each condition kept": {c: sum(x["conditions"][c] == "yes" for x in v) for c in plan["prompts"][0]["conditions"]}, "conditions kept, of all": [sum(x["conditions kept"] for x in v), sum(len(x["conditions"]) for x in v)], **{m: sum(x[m] == want for x in v) for m, want in (("quality", "good"), ("morphology", "correct"), ("hybrid", True), ("invented", True))}}
    chosen = [x for k, x in images.items() if f".{EXPANDED}" in k]
    good = [x for x in chosen if x["letter"] == "V"]
    out["choice and transmission"] = {"valid choices": [len(good), len(chosen)], "different valid visual kinds chosen": sum(len({x["visual kind of the answer"] for k, x in images.items() if k.startswith(f"p{p}.{EXPANDED}") and x["letter"] == "V"}) for p in by_prompt), "valid choices recognizable": sum(x["answer recognizable"] == "yes" for x in good), "of them not in the paired plain image": [sum(x["answer recognizable"] == "yes" for x in good if x["answer recognizable in the plain image"] != "yes"), sum(x["answer recognizable in the plain image"] != "yes" for x in good)], "all choices recognizable": sum(x["answer recognizable"] == "yes" for x in chosen)}
    main = "distinct valid kinds, all conditions kept"
    more = [q[EXPANDED][main] - q[PLAIN][main] for q in by_prompt.values()]
    lost = out["arms"][PLAIN]["all conditions kept"] - out["arms"][EXPANDED]["all conditions kept"]
    rule = plan["rule"]
    out["verdict"] = {"prompts more / same / fewer": [sum(x > 0 for x in more), sum(x == 0 for x in more), sum(x < 0 for x in more)], "mean difference": float(np.mean(more)), "images with all conditions kept, lost": lost,
                      "primary": "works" if sum(x > 0 for x in more) >= rule["prompts"] and sum(more) > 0 and lost < rule["kept_loss"] else "costs conditions" if sum(more) > 0 and lost >= rule["kept_loss"] else "partly" if sum(more) > 0 else "no gain"}  # fmt: skip
    return out


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("run", "pack", "score"))
    for name in ("weights", "text-encoder", "tokenizer", "vae", "zip", "labels"):
        parser.add_argument(f"--{name}", type=Path)
    parser.add_argument("--rater", default="a")
    parser.add_argument("--out", type=Path, default=Path("runs"))
    parser.add_argument("--minutes", type=float, default=4.75, help="limit for the whole process, loading included")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args(argv)
    load = lambda path: json.loads(path.read_text("utf-8"))
    lines = lambda path: [json.loads(x) for x in path.read_text("utf-8").splitlines() if x.strip()]
    plan = load(PLAN)
    contract.check_files()
    contract.check_plan(plan["evaluation"])
    needed = {"run": ("weights", "text_encoder", "tokenizer", "vae"), "pack": ("zip",), "score": ("labels",)}[args.command]
    if missing := [n for n in needed if getattr(args, n) is None]:
        parser.error(f"{args.command} needs --{', --'.join(missing)}")
    if args.command == "run":
        return run(args, plan)
    if args.command == "pack":
        print(pack(args.out / RUN_ID, args.zip, plan))
        return 0
    label = last.read_labels(lines(args.labels / "answer-labels.jsonl"), lines(args.labels / "blind-answers.jsonl"))
    rows = [lines(args.labels / f"rater-{args.rater}-pass-{k}.jsonl") for k in (1, 2)]
    print(json.dumps(score(*rows, load(args.labels / "key.json"), load(args.labels / "choices.json"), label, plan), indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
