"""Three-arm Krea 2 Turbo mechanism-isolation experiment: plain, variable neutral insertion, and pool of eight.

Keeps the training-free reference unchanged (stored instruction-prefix rows, temperature 2.0, gate 0.01,
iterative exclusion, batch_size=1, open marked phrase, appended behind phrase, full contextual encoding).
Adds:
- Variable, category-preserving neutral insertion matched to each draw's semantic candidate token count.
- Per-token log probabilities and exclusion history for all 48 candidates (no filtering / no greedy k=0).
- DualClock (monotonic + epoch) plus lightweight per-image phase timings (denoise/decode/save/log).
- Full repeatability check across all six prompts.

Order: ``prepare``, ``run``, ``pack``, ``answers``, ``score``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import time
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import torch

from semantic_expansion import contract, records
from semantic_expansion.backends import krea2
from semantic_expansion.slots import (
    control_images,
    enumeration,
    first_choice as last,
    knowledge,
    phrase_control,
    phrase_fresh,
    phrase_images,
    phrase_scoring_3arm as s3,
    relations,
    residual,
    stored_rows,
)
from semantic_expansion.slots.control_images import far
from semantic_expansion.slots.recurrence_images import Layout
from semantic_expansion.slots.run_clock import DualClock

RUN_ID = "krea2-phrase-isolation.turbo"
PLAN = contract.ROOT / "experiments" / "phrase-isolation.json"

# Three disjoint, category-preserving, posture-neutral phrase families (draw 1, draw 2, draw 3).
# Deliberately excludes specificity, rarity, diversity, emphasis, identity, and posture words.
NEUTRAL_BANK: dict[int, tuple[str, ...]] = {
    1: (
        "there",
        "visible",
        "in view",
        "as seen",
        "close by",
        "near here",
        "there in view",
        "as seen there",
        "which is there",
        "one seen there",
        "which is right there",
        "as it appears there",
        "one that is there",
        "which is seen there",
        "one that is in view",
        "one that is seen here",
        "the one that is there",
        "one which is right there",
        "the one that is seen here",
        "the one that is right there",
        "which is there as it appears",
        "one that is right there in view",
        "which is there as it appears here",
        "the one that is right there in view",
    ),
    2: (
        "here",
        "seen",
        "in place",
        "as shown",
        "right here",
        "over there",
        "here in view",
        "as shown here",
        "that is here",
        "one shown here",
        "that is right here",
        "as it appears here",
        "one that is here",
        "that is seen here",
        "one that is seen there",
        "the one that is here",
        "one that is in place",
        "that which is right here",
        "the one that is shown there",
        "the one that is seen there",
        "that is here as it appears",
        "one that is seen here in view",
        "that is here as it appears there",
        "the one that is seen here in view",
    ),
    3: (
        "shown",
        "near",
        "on hand",
        "in sight",
        "right there",
        "seen here",
        "there as seen",
        "which is shown",
        "one shown there",
        "seen right here",
        "as shown right here",
        "one that is shown",
        "which is seen here",
        "as seen right there",
        "one which is shown there",
        "the one that is shown",
        "one that is on hand",
        "which is there in sight",
        "the one that is shown here",
        "the one that is in sight",
        "the one that is over there",
        "one that is shown right here",
        "which is shown right there in sight",
        "the one that is seen right over there",
    ),
}


class TracingRows(stored_rows.Rows):
    """Identical sampling to ``stored_rows.Rows``, additionally recording per-token log probabilities."""

    def lines(self, tokens: Sequence[int], logs: Sequence[float], tops: Sequence[float], done: bool, stop: set[int], breaks: set[int]) -> dict:
        tokens_clean = [t for t in tokens if t >= 0]
        found, start = [], 0
        for k, t in enumerate(tokens_clean):
            if t in stop or t in breaks:
                raw_slice = tokens_clean[start : k + (t not in stop)]
                text = enumeration.named(self.tokenizer.decode(raw_slice))
                if text:
                    step_logs = [round(float(x), 4) for x in logs[start : k + 1]]
                    content_logs = [round(float(x), 4) for x in logs[start:k]] if t in stop else step_logs
                    found.append(
                        {
                            "text": text,
                            "tokens": k - start,
                            "log chance": round(sum(logs[start : k + 1]), 3),
                            "token_log_probs": step_logs,
                            "content_token_log_probs": content_logs,
                            "strongest first token": round(float(np.exp(tops[start])), 4),
                            "step": k + 1,
                        }
                    )
                start = k + 1
        item = found[0] if found else {
            "text": last.UNFINISHED,
            "tokens": 0,
            "log chance": 0.0,
            "token_log_probs": [],
            "content_token_log_probs": [],
            "strongest first token": 0.0,
            "step": 0,
        }
        return {
            "text": item["text"],
            "tokens": item["tokens"],
            "log chance": item["log chance"],
            "token_log_probs": item["token_log_probs"],
            "content_token_log_probs": item["content_token_log_probs"],
            "strongest first token": item["strongest first token"],
            "ids": [t for t in tokens_clean if t not in stop and t not in breaks],
            "ended": done,
        }


class TracingPool:
    """Bounded pool matching ``phrase_fresh.Pool`` exactly, with full exclusion & token-score logging."""

    def __init__(self, model, tokenizer, plan: Mapping):
        words = json.loads(stored_rows.PLAN.read_text("utf-8"))
        self.plan, self.wish, self.exclusion = plan, words["wish"], words["exclusion"]
        self.site = TracingRows(model, tokenizer)
        self.gumbel = stored_rows.shift.enumeration.noise(
            {"seed": plan["draw_seed"], "seeds": plan["seeds"]}, len(self.site.table)
        ).to(self.site.device)
        self.rows, self.head, self.entries = None, None, {}

    def request(self, picture: str, phrase: str, out: str = "") -> str:
        return self.plan["request"].format(picture=picture, phrase=phrase, out=out and " " + out) + knowledge.TURN

    def store(self) -> None:
        start = knowledge.KREA + self.wish
        texts = [
            self.site.ids(start + " " + self.request(p["text"], p["phrase"], out))
            for p in self.plan["prompts"]
            for out in ("", "It is not x.")
        ]
        cut = len(self.site.ids(start))
        while len({tuple(t[:cut]) for t in texts}) > 1:
            cut -= 1
        self.head = texts[0][:cut]
        self.rows = self.site.store(self.head)

    def tail(self, text: str) -> list[int]:
        ids = self.site.ids(knowledge.KREA + self.wish + " " + text)
        if ids[: len(self.head)] != self.head:
            raise ValueError("the stored rows do not fit this request")
        return ids[len(self.head) :]

    def entry(self, picture: str, phrase: str, k: int) -> dict:
        if self.rows is None:
            self.store()
        found = self.entries.setdefault((picture, phrase), [])
        while len(found) <= k:
            idx = len(found)
            earlier_map = {last.words(e["answer"]): e["answer"] for e in found if e["answer"] != last.UNFINISHED}
            excluded = list(earlier_map.values())
            out = phrase_control.without(excluded, self.exclusion)
            began = self.site.tick()
            r = self.site.draw(
                [self.tail(self.request(picture, phrase, out))],
                [phrase],
                self.gumbel,
                self.plan,
                self.rows,
                [idx],
            )[0][0]
            latency = round(self.site.tick() - began, 4)
            norm = "" if r["text"] == last.UNFINISHED else last.words(r["text"])
            dup_pos = next(
                (i for i, prev in enumerate(found) if prev["answer"] != last.UNFINISHED and last.words(prev["answer"]) == norm and norm),
                None,
            )
            found.append(
                {
                    "position": idx,
                    "answer": r["text"],
                    "ids": r["ids"],
                    "log chance": r["log chance"],
                    "token_log_probs": r["token_log_probs"],
                    "content_token_log_probs": r["content_token_log_probs"],
                    "strongest first token": r["strongest first token"],
                    "excluded": excluded,
                    "duplicate_of_position": dup_pos,
                    "unfinished": r["text"] == last.UNFINISHED,
                    "seconds": latency,
                }
            )
        return found[k]

    def __call__(self, picture: str, phrase: str, seed: int) -> dict:
        return self.entry(picture, phrase, seed % self.plan["pool"])


def choose_neutral(layout: Layout, draw_idx: int, target_token_count: int, used: set[str], bank: Mapping[int, Sequence[str]] = NEUTRAL_BANK) -> dict:
    """Pick a distinct neutral phrase from ``bank[draw_idx]`` minimizing |len(ids) - target_token_count|."""
    candidates = [p for p in bank[draw_idx] if p not in used] or list(bank[draw_idx])
    scored = []
    for phrase in candidates:
        ids = layout.ids(phrase)
        scored.append((abs(len(ids) - target_token_count), len(ids), phrase, ids))
    # Deterministic tie-break by (distance, phrase length, order)
    best_dist, best_len, best_phrase, best_ids = min(scored, key=lambda x: (x[0], x[1]))
    used.add(best_phrase)
    return {
        "phrase": best_phrase,
        "ids": best_ids,
        "neutral_token_count": best_len,
        "target_token_count": target_token_count,
        "token_count_diff": best_len - target_token_count,
        "exact_match": best_dist == 0,
    }


def jobs_of(plan: Mapping) -> list[tuple[int, str, int]]:
    """Keep matched (prompt, draw) triplets together so an early stop drops whole triplets from the end."""
    return [(p, arm, i) for i in range(1, plan["draws"] + 1) for p in range(len(plan["prompts"])) for arm in s3.ARMS]


def choose_all(layout: Layout, tokenizer, plan: Mapping, apart: float, write) -> tuple[TracingPool, dict]:
    pool = TracingPool(layout.model, tokenizer, plan)
    pool.store()
    found, all_seconds = {}, []
    used_neutral_per_draw: dict[int, set[str]] = {1: set(), 2: set(), 3: set()}
    for p, a in enumerate(plan["prompts"]):
        entries = [dict(pool.entry(a["text"], a["phrase"], k)) for k in range(plan["pool"])]
        all_seconds.extend(e["seconds"] for e in entries)
        draws = []
        for draw_idx, seed in enumerate(a["semantic seeds"], start=1):
            got = pool(a["text"], a["phrase"], seed)
            usable = got["answer"] != last.UNFINISHED and bool(got["ids"])
            target_len = len(got["ids"]) if usable else 2
            neutral = choose_neutral(layout, draw_idx, target_len, used_neutral_per_draw[draw_idx])
            neutral_ids = phrase_images.expanded(layout, a["text"], a["phrase"], neutral["ids"])[0]
            about = {
                "draw": draw_idx,
                "semantic seed": seed,
                "position": seed % plan["pool"],
                **got,
                "default excluded": seed % plan["pool"] > 0,
                "falls back to the plain prompt": not usable,
                "neutral": {
                    **neutral,
                    "text": tokenizer.decode(neutral_ids),
                    "expanded_token_count": len(neutral_ids),
                },
            }
            if usable:
                exp_ids = phrase_images.expanded(layout, a["text"], a["phrase"], got["ids"])[0]
                about["text"] = tokenizer.decode(exp_ids)
                about["expanded_token_count"] = len(exp_ids)
                about["plain_token_count"] = len(layout.ids(a["text"]))
                about["actual_added_delta_pool_minus_neutral"] = len(exp_ids) - len(neutral_ids)
            draws.append(about)
        found[str(p)] = {"prompt": a["text"], "phrase": a["phrase"], "pool": entries, "draws": draws}
    out = {
        "own layout against the native one": apart,
        "stored rows": len(pool.head),
        "prompts": found,
        "seconds for each candidate": all_seconds,
        "neutral_bank_version": "1.0",
    }
    write("choices.json", out)
    return pool, out


def draw_images(sampler, run_id: str, run_dir: Path, jobs: Sequence[tuple[str, int, krea2.TextConditioning]], clock: DualClock, limit_s: float, log, phase_log: list[dict]) -> int:
    config, longest, done = sampler.config, 0.0, 0
    is_cuda = str(sampler.device).startswith("cuda")
    with torch.no_grad():
        for key, seed, cond in jobs:
            left = limit_s - clock.elapsed_monotonic()
            # Reserve 15s for repeat.json verification across all 6 prompts + 2s margin
            if left < 1.15 * longest + 17.0:
                log(f"stopped after {done} of {len(jobs)} images: limit near ({left:.1f} s left)")
                break
            t0_mono = time.monotonic()
            t0_epoch = time.time()
            ev_s = ev_m = ev_e = None
            if is_cuda:
                ev_s = torch.cuda.Event(enable_timing=True)
                ev_m = torch.cuda.Event(enable_timing=True)
                ev_e = torch.cuda.Event(enable_timing=True)
                ev_s.record()
            latents = krea2.denoise(
                sampler.transformer,
                krea2.initial_noise([seed], config, sampler.dtype, sampler.device),
                config.sigmas(),
                config,
                cond,
            )
            if is_cuda:
                ev_m.record()
            ok = bool(latents.isfinite().all())
            t_save_start = time.monotonic()
            row = {
                "schema_version": "1.0",
                "image_id": f"{run_id}.{key}",
                "run_id": RUN_ID,
                "prompt_id": key,
                "seed": seed,
                "status": "ok" if ok else "failed",
                "failure": None if ok else "non-finite output",
                "path": None,
                "sha256": None,
                "batch_id": f"batch.{key}",
                "batch_size": 1,
                "batch_index": 0,
                "wall_time_s": 0.0,
            }
            if ok:
                path = Path("images") / f"{key}.png"
                sampler.decoder.decode(latents, config)[0].save(run_dir / path, compress_level=1)
                if is_cuda:
                    ev_e.record()
                row |= {"path": path.as_posix(), "sha256": hashlib.sha256((run_dir / path).read_bytes()).hexdigest()}
            elif is_cuda:
                ev_e.record()
            t_after_save = time.monotonic()
            if is_cuda:
                torch.cuda.synchronize()
                denoise_ms = round(float(ev_s.elapsed_time(ev_m)), 2)
                decode_save_ms = round(float(ev_m.elapsed_time(ev_e)), 2)
            else:
                denoise_ms = round((t_save_start - t0_mono) * 1000.0, 2)
                decode_save_ms = round((t_after_save - t_save_start) * 1000.0, 2)
            t_end_mono = time.monotonic()
            row["wall_time_s"] = round(t_end_mono - t0_mono, 4)
            longest = max(longest, row["wall_time_s"])
            t_rec_start = time.monotonic()
            records.append("image", run_dir / "images.jsonl", [row])
            t_rec_end = time.monotonic()
            done += 1
            snap = clock.snapshot()
            phase_log.append(
                {
                    "index": done,
                    "prompt_id": key,
                    "seed": seed,
                    "denoise_ms": denoise_ms,
                    "decode_save_gpu_ms": decode_save_ms,
                    "wall_time_s": row["wall_time_s"],
                    "records_append_ms": round((t_rec_end - t_rec_start) * 1000.0, 2),
                    "epoch_start": round(t0_epoch, 3),
                    "epoch_end": round(time.time(), 3),
                    **snap,
                }
            )
            log(f"images: {done} of {len(jobs)}")
    return done


def run(args, plan: Mapping, sampler=None) -> int:
    clock = DualClock(started_epoch=args.started)
    run_dir = args.out / RUN_ID
    if run_dir.exists():
        raise FileExistsError(f"{run_dir.name} exists; preserve existing runs")
    (run_dir / "images").mkdir(parents=True)
    timing: dict = {}
    phase_log: list[dict] = []
    write = lambda name, data: (run_dir / name).write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n", "utf-8")

    def log(text: str) -> None:
        print(text, flush=True)
        (run_dir / "progress.txt").write_text(text + "\n")
        timing[text] = clock.snapshot()
        write("timing.json", timing)

    if sampler is None:
        from semantic_expansion.baseline import ARMS as MODELS
        from semantic_expansion.baseline import Krea2Sampler

        log("imports done")
        sampler = Krea2Sampler(
            MODELS["turbo-native"],
            {"turbo": str(args.weights)},
            str(args.text_encoder),
            str(args.tokenizer),
            str(args.vae),
            device=args.device,
        )
        write(
            "manifest.json",
            records.validate(
                "run_manifest",
                {
                    **sampler.manifest(RUN_ID, plan["evaluation"]["image_seeds"], contract.ROOT),
                    "experiment_id": RUN_ID.partition(".")[0],
                },
            ),
        )
    log("loaded")
    layout, tokenizer, prompts = Layout(sampler.text, plan["text_rows"]), sampler.text.tokenizer, plan["prompts"]
    first = prompts[0]["text"]
    apart = far(
        layout(layout.ids(first)).embeds[0].float().cpu(),
        sampler.text.encode([first]).embeds[0].float().cpu(),
    )
    if apart > plan["layout_limit"]:
        log(f"stopped: layout mismatch {apart}")
        return 1
    pool, choices = choose_all(layout, tokenizer, plan, apart, write)
    log("candidates written")

    jobs = []
    for p, arm, i in jobs_of(plan):
        a, got = prompts[p], choices["prompts"][str(p)]["draws"][i - 1]
        if arm == s3.PLAIN:
            ids = layout.ids(a["text"])
        elif arm == s3.NEUTRAL:
            ids = phrase_images.expanded(layout, a["text"], a["phrase"], got["neutral"]["ids"])[0]
        else:
            if got["falls back to the plain prompt"]:
                continue
            ids = phrase_images.expanded(layout, a["text"], a["phrase"], got["ids"])[0]
        jobs.append((s3.key_of(p, arm, i), plan["evaluation"]["image_seeds"][i - 1], layout(ids)))

    log(f"{len(jobs)} images follow, est {plan['seconds_per_image'] * len(jobs):.0f} s of {plan['limit_seconds'] - clock.elapsed_monotonic():.0f} s")
    done = draw_images(sampler, RUN_ID, run_dir, jobs, clock, plan["limit_seconds"], log, phase_log)
    write("phases.json", phase_log)
    if str(sampler.device).startswith("cuda"):
        write("memory.json", {"peak_allocated_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2)})

    # Deterministic repeat check across ALL 6 prompts in reverse order from empty memories
    pool.entries, again = {}, {}
    for p in reversed(range(len(prompts))):
        if plan["limit_seconds"] - clock.elapsed_monotonic() < 3.0:
            break
        pool.entry(prompts[p]["text"], prompts[p]["phrase"], plan["pool"] - 1)
        got_ids = [e["ids"] for e in pool.entries[prompts[p]["text"], prompts[p]["phrase"]]]
        ref_ids = [e["ids"] for e in choices["prompts"][str(p)]["pool"]]
        again[str(p)] = got_ids == ref_ids
    write("repeat.json", {"same candidates in the reverse order of prompts": again})
    log(f"done: {done} images")
    return 0


def pack(run_dir: Path, target: Path, plan: Mapping, size: int = 768) -> str:
    rows = [(run_dir / r["path"], r["sha256"], r["prompt_id"]) for r in records.load("image", run_dir / "images.jsonl") if r["path"]]
    return control_images.blind(
        rows,
        run_dir,
        target,
        plan["evaluation"]["image_seeds"][0],
        {k: plan["prompts"][int(k[1 : k.index(".")])]["text"] for _, _, k in rows},
        size,
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "run", "pack", "answers", "score"))
    for name in ("weights", "text-encoder", "tokenizer", "vae", "zip", "labels"):
        parser.add_argument(f"--{name}", type=Path)
    parser.add_argument("--rater", default="a")
    parser.add_argument("--out", type=Path, default=Path("runs"))
    parser.add_argument("--started", type=float)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args(argv)
    load = lambda path: json.loads(path.read_text("utf-8"))
    lines = lambda path: [json.loads(x) for x in path.read_text("utf-8").splitlines() if x.strip()]
    plan = load(PLAN)
    contract.check_files()
    contract.check_plan(plan["evaluation"])
    if {p["category"] for p in plan["prompts"]} & residual.reserved(relations.load(relations.ENTRIES)):
        raise ValueError("a reserved category would be read")
    needed = {
        "prepare": ("weights", "text_encoder", "vae"),
        "run": ("weights", "text_encoder", "tokenizer", "vae"),
        "pack": ("zip",),
        "answers": ("labels",),
        "score": ("labels",),
    }[args.command]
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
        (args.labels / "blind-answers.jsonl").write_text(
            "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in phrase_fresh.shown(load(args.labels / "choices.json"), plan)),
            "utf-8",
        )
    else:
        label = last.read_labels(lines(args.labels / f"answer-labels-{args.rater}.jsonl"), lines(args.labels / "blind-answers.jsonl"))
        rows = [lines(args.labels / f"rater-{args.rater}-pass-{k}.jsonl") for k in (1, 2)]
        print(json.dumps(s3.score_3arm(*rows, load(args.labels / "key.json"), load(args.labels / "choices.json"), label, plan), indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
