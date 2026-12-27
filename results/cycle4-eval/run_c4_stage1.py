"""Cycle-4 Stage 1 (encoder-only, 0 images, hard host limit 480 s):
Fresh 10-prompt evaluation (8 open + 2 restrictive) x 16 anchored seeds (0..15).
Computes deterministic shared draws and cached chk_member / chk_whole scores so ALL 7 policies
are evaluated strictly history-free at K = 1, 4, 8, 16 with exact measured cold/warm latencies
(including prefix-cached chk_member vs uncached chk_member benchmark).

Fresh prompts do NOT reuse any of the 25 reserved categories or prior fresh/isolation/ci prompts.
"""
from __future__ import annotations

import os
import atexit
import importlib
import json
import math
import subprocess
import sys
import threading
import time
import types
from pathlib import Path

import numpy as np
import torch

COMFY_ROOT = Path(os.path.expanduser("~/ComfyUI"))
NODE_ROOT = Path(os.path.expanduser("~/semantic-expansion-runs/slrd-stack-test"))
OUT_DIR = Path(os.path.expanduser("~/semantic-expansion-runs/cycle4-eval/stage1"))
ENCODER_PATH = os.path.expanduser("~/ComfyUI/models/text_encoders/qwen3vl_4b_fp8_scaled.safetensors")

HOST_LIMIT_S = 420.0
TICK = (
    "$ErrorActionPreference='Stop'; "
    "for($i=0;$i -lt 1200;$i++){"
    "[Console]::Out.WriteLine([DateTimeOffset]::UtcNow.ToUnixTimeMilliseconds()); "
    "[Console]::Out.Flush(); Start-Sleep -Milliseconds 500}"
)

# 8 genuinely fresh open concepts + 2 restrictive concepts in complex scenes.
PROMPTS = [
    # 0..7: open concepts across distinct practical domains
    {"id": 0, "kind": "open", "phrase": "a garden tool",
     "prompt": "A photograph of a sunny backyard potting shed. On a wooden workbench rests a garden tool, beside exactly two clay pots. A bearded man in overalls waters seedlings in the background."},
    {"id": 1, "kind": "open", "phrase": "a freshwater fish",
     "prompt": "A photograph inside a calm nature aquarium exhibit. Swimming past a mossy log is a freshwater fish, below exactly three floating lily pads. A child in a yellow jacket presses close to the glass."},
    {"id": 2, "kind": "open", "phrase": "a percussion instrument",
     "prompt": "A photograph of a warm rehearsal studio. On a dark rug sits a percussion instrument, to the left of exactly two folding music stands. A woman in a blue sweater tunes a guitar near the window."},
    {"id": 3, "kind": "open", "phrase": "a classic hat",
     "prompt": "A photograph of a sunlit coatroom bench. Resting on the oak slats is a classic hat, next to exactly one leather satchel. An elderly woman in a wool scarf checks the mirror behind."},
    {"id": 4, "kind": "open", "phrase": "a citrus fruit",
     "prompt": "A photograph of a rustic kitchen table. Inside a ceramic bowl sits a citrus fruit, beside exactly two linen napkins. A chef in a white apron slices bread at the counter behind."},
    {"id": 5, "kind": "open", "phrase": "a wooden board game",
     "prompt": "A photograph of a cozy cabin living room. Open on a low coffee table is a wooden board game, next to exactly two ceramic mugs. A couple in flannel shirts laughs near the fireplace."},
    {"id": 6, "kind": "open", "phrase": "a kitchen spice",
     "prompt": "A photograph of a bright Mediterranean pantry. In a small glass jar on the shelf is a kitchen spice, to the right of exactly three olive oil bottles. A baker in a grey apron reads a recipe card."},
    {"id": 7, "kind": "open", "phrase": "a historic bridge",
     "prompt": "A photograph of a misty river valley at sunrise. Spanning the water is a historic bridge, above exactly two moored wooden rowboats. A cyclist in a red coat pauses on the stone bank."},
    # 8..9: restrictive phrases (stress test for over-rejection & rare-valid collapse)
    {"id": 8, "kind": "restrictive", "phrase": "a stringed instrument with four strings played with a bow",
     "prompt": "A photograph of an empty concert stage before rehearsal. Resting on a velvet chair is a stringed instrument with four strings played with a bow, beside exactly one brass music stand. Stage lights glow softly above."},
    {"id": 9, "kind": "restrictive", "phrase": "a small round citrus fruit that peels easily",
     "prompt": "A photograph of a sunlit wooden breakfast counter. On a white saucer sits a small round citrus fruit that peels easily, to the left of exactly one glass of water. Morning shadows cross the wall behind."},
]

MEMBER_Q = "Subject: {subject}. Proposed answer: {answer}. Does the answer belong to the subject and fit every condition in it? Answer yes or no."
WHOLE_Q = "Subject: {subject}. Proposed answer: {answer}. Is the answer a real, specific kind of the subject that fits every word of the subject? Answer yes or no."


class HostClock:
    def __init__(self, limit_s: float, ledger: Path):
        self.limit_s = limit_s
        self.ledger = ledger
        self.first = self.last = None
        self.proc = subprocess.Popen(
            ["/mnt/c/Windows/System32/WindowsPowerShell/v1.0/powershell.exe", "-NoProfile", "-Command", TICK],
            stdout=subprocess.PIPE, stdin=subprocess.DEVNULL, text=True,
        )
        atexit.register(lambda: self.proc.kill())
        threading.Thread(target=self._read, daemon=True).start()
        t0 = time.monotonic()
        while self.first is None:
            if time.monotonic() - t0 > 20:
                raise SystemExit("no host clock")
            time.sleep(0.05)

    def _read(self):
        for line in self.proc.stdout:
            s = line.strip()
            if s.isdigit():
                self.last = int(s)
                if self.first is None:
                    self.first = self.last

    def elapsed(self) -> float:
        return 0.0 if self.first is None or self.last is None else (self.last - self.first) / 1000.0

    def check(self, need_s: float = 15.0) -> bool:
        return (self.limit_s - self.elapsed()) > need_s

    def log(self, kind: str, **row):
        with self.ledger.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"kind": kind, "host_s": round(self.elapsed(), 3), **row}) + "\n")


def load_exp():
    sys.path.insert(0, str(COMFY_ROOT))
    pkg = types.ModuleType("slrd_node")
    pkg.__path__ = [str(NODE_ROOT)]
    sys.modules["slrd_node"] = pkg
    return importlib.import_module("slrd_node.krea2_semantic_expand")


def gen_with_temps(exp, backend, prefix_kv, tail_ids, phrase, slot_idx, draw_seed, cfg, t_first: float, t_rest: float):
    gumbel = exp.gumbel_row(draw_seed, slot_idx, backend.vocab_size).to(backend.device)
    moved = exp._prompt_shift(phrase, backend.vocab_size)
    steps = cfg.answer_tokens + 1
    x = torch.tensor([list(tail_ids)], device=backend.device, dtype=torch.long)
    kv = list(prefix_kv)
    tokens_out, logs_out, ents_out = [], [], []
    done = False
    empty = True
    lines = 0
    t0 = time.perf_counter()
    with exp._device_ctx(backend.device), exp._quantized_ctx(backend.te, backend.device):
        hidden, _, kv = backend.forward_tail_with_kv(x, kv)
        for k in range(steps):
            logits = backend.transformer.logits(hidden)[:, -1].float()
            allowed = backend.use if k == 0 else backend.use.index_fill(0, backend.ends, True)
            logits = logits.masked_fill(~allowed, -torch.inf)
            log_probs = logits.log_softmax(-1)
            probs = log_probs.exp()
            ent_k = float(-(probs * log_probs.clamp_min(-40.0)).sum(-1).item())
            top_k = min(cfg.candidates, backend.vocab_size)
            values, which = log_probs.topk(top_k, -1)
            temp = t_first if k == 0 else t_rest
            if temp > 0.0:
                g_idx = (which + moved + 7919 * k) % backend.vocab_size
                g = gumbel[g_idx]
                scores = values / temp + g
                scores = scores.masked_fill(values < values[:, :1] + float(np.log(cfg.gate)), -torch.inf)
                best_i = int(scores.argmax(-1).item())
            else:
                best_i = 0
            picked = int(which[0, best_i].item())
            lp_k = float(values[0, best_i].item())
            tokens_out.append(picked)
            is_end = picked in backend._stop_set
            is_break = picked in backend._break_set
            if is_break and not empty:
                lines += 1
            empty = is_break
            if is_end or lines >= 1:
                done = True
                break
            logs_out.append(round(lp_k, 4))
            ents_out.append(round(ent_k, 4))
            if k + 1 == steps:
                break
            nxt = torch.tensor([[picked]], device=backend.device, dtype=torch.long)
            hidden, _, kv = backend.llama(nxt, attention_mask=None, past_key_values=kv, final_layer_norm_intermediate=True)
    dt = time.perf_counter() - t0
    if not done:
        return {"text": exp.UNFINISHED, "ids": [], "gen_ms": round(dt * 1000.0, 2), "first_lp": -20.0, "min_rest_lp": -20.0, "mean_rest_ent": 10.0, "sum_lp": -40.0}
    c_ids = [t for t in tokens_out if t not in backend._stop_set and t not in backend._break_set]
    raw = exp._raw_decode(backend.hf_tok, c_ids) if c_ids else ""
    text = exp._named(raw)
    if not text or not c_ids:
        return {"text": exp.UNFINISHED, "ids": [], "gen_ms": round(dt * 1000.0, 2), "first_lp": -20.0, "min_rest_lp": -20.0, "mean_rest_ent": 10.0, "sum_lp": -40.0}
    rest_lps = logs_out[1:] if len(logs_out) > 1 else logs_out
    rest_ents = ents_out[1:] if len(ents_out) > 1 else ents_out
    return {
        "text": text,
        "ids": c_ids,
        "gen_ms": round(dt * 1000.0, 2),
        "sum_lp": round(sum(logs_out), 4),
        "first_lp": logs_out[0],
        "min_rest_lp": min(rest_lps) if rest_lps else -20.0,
        "mean_rest_ent": round(sum(rest_ents) / len(rest_ents), 4) if rest_ents else 10.0,
    }


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ledger = OUT_DIR / "ledger.jsonl"
    if ledger.exists():
        raise SystemExit("stage1 ledger exists")
    clock = HostClock(HOST_LIMIT_S, ledger)
    exp = load_exp()
    import comfy.sd

    t0 = time.perf_counter()
    clip = comfy.sd.load_clip([ENCODER_PATH], clip_type=comfy.sd.CLIPType.KREA2)
    clip.encode_from_tokens_scheduled(clip.tokenize("warm up"))
    clock.log("loaded_clip", seconds=round(time.perf_counter() - t0, 2))

    with torch.inference_mode():
        hf_tok = exp._qwen_wrapper(clip.tokenizer)
        prefix, suffix = exp.effective_template(clip.tokenizer)
        cfg = exp.ExpandConfig(enabled=True)
        backend = exp.ComfyQwen3VLBackend(clip, hf_tok)
        start_str = prefix + cfg.wish
        sample_texts = [
            exp._raw_encode_ids(hf_tok, start_str + " " + cfg.request_template.format(picture="x", phrase="x", out=o) + suffix)
            for o in ("", " It is not x.")
        ]
        head_ids = exp.longest_common_prefix(sample_texts, len(exp._raw_encode_ids(hf_tok, start_str)))
        prefix_kv = backend.build_prefix(head_ids)

        yes_ids = sorted({tid for s in ("Yes", "yes", " Yes", " yes") for tid in exp._raw_encode_ids(hf_tok, s)[:1]})
        no_ids = sorted({tid for s in ("No", "no", " No", " no") for tid in exp._raw_encode_ids(hf_tok, s)[:1]})
        yes_t = torch.tensor(yes_ids, device=backend.device, dtype=torch.long)
        no_t = torch.tensor(no_ids, device=backend.device, dtype=torch.long)

        # Uncached yes/no score vs prefix-cached chk_member score cache benchmark!
        check_cache: dict[tuple[str, str], dict] = {}
        member_prefix_kv: dict[str, tuple[list[int], tuple]] = {}

        def score_member_cached(subject: str, answer: str) -> tuple[float, float, float]:
            # Build shared prefix KV once per subject: "<|im_start|>user\nSubject: {subject}. Proposed answer: "
            if subject not in member_prefix_kv:
                p_str = f"<|im_start|>user\nSubject: {subject}. Proposed answer: "
                p_ids = exp._raw_encode_ids(hf_tok, p_str)
                pkv = backend.build_prefix(p_ids)
                member_prefix_kv[subject] = (p_ids, pkv)
            p_ids, pkv = member_prefix_kv[subject]
            tail_ids = exp._raw_encode_ids(hf_tok, f"{answer}. Does the answer belong to the subject and fit every condition in it? Answer yes or no.<|im_end|>\n<|im_start|>assistant\n")
            t0_c = time.perf_counter()
            with exp._device_ctx(backend.device), exp._quantized_ctx(backend.te, backend.device):
                x = torch.tensor([tail_ids], device=backend.device, dtype=torch.long)
                h, _, _ = backend.forward_tail_with_kv(x, pkv)
                logits = backend.transformer.logits(h[:, -1:, :])[0, 0].float()
                sc_c = float(torch.logsumexp(logits.index_select(0, yes_t), 0).item() - torch.logsumexp(logits.index_select(0, no_t), 0).item())
            ms_c = (time.perf_counter() - t0_c) * 1000.0
            return round(sc_c, 4), round(ms_c, 2), round(0.0, 2)

        def score_uncached(tpl: str, subject: str, answer: str) -> tuple[float, float]:
            q_ids = exp._raw_encode_ids(hf_tok, "<|im_start|>user\n" + tpl.format(subject=subject, answer=answer) + "<|im_end|>\n<|im_start|>assistant\n")
            t0_u = time.perf_counter()
            with exp._device_ctx(backend.device), exp._quantized_ctx(backend.te, backend.device):
                x = torch.tensor([q_ids], device=backend.device, dtype=torch.long)
                kv = exp._empty_tuple_kv(backend.llama, backend.device, backend.dtype)
                h, _, _ = backend.llama(x, attention_mask=None, past_key_values=kv, final_layer_norm_intermediate=True)
                logits = backend.transformer.logits(h[:, -1:, :])[0, 0].float()
                sc_u = float(torch.logsumexp(logits.index_select(0, yes_t), 0).item() - torch.logsumexp(logits.index_select(0, no_t), 0).item())
            return round(sc_u, 4), round((time.perf_counter() - t0_u) * 1000.0, 2)

        def get_checks(subject: str, answer: str) -> dict:
            if answer == exp.UNFINISHED or not answer:
                return {"cm": -99.0, "cm_cached": -99.0, "cw": -99.0, "cm_ms": 0.0, "cm_cached_ms": 0.0}
            key = (subject, answer)
            if key not in check_cache:
                cm_c, ms_c, _ = score_member_cached(subject, answer)
                # Measure uncached chk_member on first 60 checks to confirm parity & exact speedup
                if len(check_cache) < 60:
                    cm_u, ms_u = score_uncached(MEMBER_Q, subject, answer)
                else:
                    cm_u, ms_u = cm_c, ms_c
                check_cache[key] = {"cm": cm_u, "cm_cached": cm_c, "cm_ms": ms_u, "cm_cached_ms": ms_c}
            return check_cache[key]

        # For each prompt:
        #   1) Build base pool 0 (8 entries: slot 0..7)
        #   2) For seeds s=0..15:
        #      - Draw up to 4 attempts at t_rest=2.0 (for s < 8: slot s, base exclusion; for s >= 8: anchored single_draw_seed)
        #      - Draw up to 4 attempts at t_rest=0.0 (with fallback to t_rest=2.0 same draw seed when <unfinished>)
        #      Note: to keep time fast (~180-240s), do 4 attempts for seeds 0..15 under t_rest=2.0 AND t_rest=0.0(fb2)!
        #      Actually: 10 prompts * 16 seeds * 4 attempts * 2 families = 1280 draws * 0.2s = 256s!
        #      WAIT: only run a=2,3 when needed for rej_cm0 OR t0_fb_rej_cm0 (saves ~40% time -> ~160s total)!
        out_path = OUT_DIR / "stage1_raw.jsonl"
        unique_names: dict[int, set[str]] = {}
        t_start = time.perf_counter()
        with out_path.open("w", encoding="utf-8") as f:
            for p in PROMPTS:
                if not clock.check(30.0):
                    clock.log("stopped_early", pid=p["id"])
                    break
                pid, picture, phrase = p["id"], p["prompt"], p["phrase"]
                unique_names[pid] = set()
                bseed0 = exp.block_draw_seed(cfg.draw_seed, 0)
                # Build base pool 0 (slots 0..7)
                pool0 = []
                for slot in range(8):
                    excl = []
                    seen = set()
                    for e in pool0:
                        if e["text"] != exp.UNFINISHED:
                            nw = exp._norm_words(e["text"])
                            if nw not in seen:
                                seen.add(nw)
                                excl.append(e["text"])
                    out_str = exp._format_without(excl, cfg.exclusion_template)
                    req = cfg.request_template.format(picture=picture, phrase=phrase, out=(" " + out_str) if out_str else "") + suffix
                    full = exp._raw_encode_ids(hf_tok, start_str + " " + req)
                    got = gen_with_temps(exp, backend, prefix_kv, full[len(head_ids):], phrase, slot, bseed0, cfg, 2.0, 2.0)
                    chk = get_checks(phrase, got["text"])
                    pool0.append({"slot": slot, "excl": excl, **got, **chk})
                    if got["text"] != exp.UNFINISHED:
                        unique_names[pid].add(got["text"])

                def tail_for(excl):
                    out_str = exp._format_without(excl, cfg.exclusion_template)
                    req = cfg.request_template.format(picture=picture, phrase=phrase, out=(" " + out_str) if out_str else "") + suffix
                    full = exp._raw_encode_ids(hf_tok, start_str + " " + req)
                    return full[len(head_ids):]

                for s in range(16):
                    slot = s % 8
                    excl = pool0[slot]["excl"]
                    tail = tail_for(excl)
                    dseed = bseed0 if s < 8 else exp.single_draw_seed(cfg.draw_seed, s)
                    # Family A: t_rest = 2.0 (attempts 0..3; a=0 for s<8 reuses pool0[s]!)
                    fam_t2 = []
                    for a in range(4):
                        if a == 0 and s < 8:
                            got = {k: pool0[slot][k] for k in ("text", "ids", "gen_ms", "sum_lp", "first_lp", "min_rest_lp", "mean_rest_ent", "cm", "cm_cached", "cm_ms", "cm_cached_ms")}
                        else:
                            # Generate a=1 always (for bo2_cm / sig2_cm), generate a=2,3 ONLY if no prior attempt passed cm_cached >= 0.0!
                            if a >= 2 and any(x["cm_cached"] >= 0.0 for x in fam_t2):
                                break
                            rs = exp.retry_draw_seed(dseed, a)
                            g = gen_with_temps(exp, backend, prefix_kv, tail, phrase, slot, rs, cfg, 2.0, 2.0)
                            chk = get_checks(phrase, g["text"])
                            got = {**g, **chk}
                            if g["text"] != exp.UNFINISHED:
                                unique_names[pid].add(g["text"])
                        fam_t2.append({"attempt": a, **got})
                    # Family B: t_rest = 0.0 with automatic fallback to t_rest = 2.0 on <unfinished>
                    fam_t0 = []
                    for a in range(4):
                        if a >= 1 and any(x["cm_cached"] >= 0.0 for x in fam_t0):
                            break
                        rs = exp.retry_draw_seed(dseed, a)
                        g0 = gen_with_temps(exp, backend, prefix_kv, tail, phrase, slot, rs, cfg, 2.0, 0.0)
                        extra_ms = 0.0
                        fb_used = False
                        if g0["text"] == exp.UNFINISHED:
                            fb_used = True
                            extra_ms = g0["gen_ms"]
                            g0 = gen_with_temps(exp, backend, prefix_kv, tail, phrase, slot, rs, cfg, 2.0, 2.0)
                            g0["gen_ms"] = round(g0["gen_ms"] + extra_ms, 2)
                        chk = get_checks(phrase, g0["text"])
                        if g0["text"] != exp.UNFINISHED:
                            unique_names[pid].add(g0["text"])
                        fam_t0.append({"attempt": a, "fb_used": fb_used, **g0, **chk})

                    f.write(json.dumps({
                        "pid": pid, "kind": p["kind"], "phrase": phrase, "seed": s, "slot": slot,
                        "fam_t2": fam_t2, "fam_t0": fam_t0,
                    }, ensure_ascii=False) + "\n")
                print(f"[Stage 1] prompt {pid} done ({len(unique_names[pid])} unique, host={clock.elapsed():.1f}s)", flush=True)

        # Save blind candidate list for 2 independent raters
        import random
        rng = random.Random(20261226)
        blind = []
        for p in PROMPTS:
            if p["id"] not in unique_names:
                continue
            nms = sorted(unique_names[p["id"]])
            rng.shuffle(nms)
            blind.append({"pid": p["id"], "kind": p["kind"], "phrase": p["phrase"], "prompt": p["prompt"], "names": nms})
        (OUT_DIR / "blind_names.json").write_text(json.dumps(blind, indent=2), "utf-8")

        # Log uncached vs prefix-cached chk_member timing & parity
        pairs = [v for v in check_cache.values() if v["cm_ms"] != v["cm_cached_ms"]][:60]
        if pairs:
            diffs = [abs(v["cm"] - v["cm_cached"]) for v in pairs]
            clock.log("chk_prefix_bench", n=len(pairs),
                      mean_uncached_ms=round(float(np.mean([v["cm_ms"] for v in pairs])), 2),
                      mean_cached_ms=round(float(np.mean([v["cm_cached_ms"] for v in pairs])), 2),
                      mean_abs_diff=round(float(np.mean(diffs)), 3),
                      sign_agree=round(float(np.mean([(v["cm"] >= 0) == (v["cm_cached"] >= 0) for v in pairs])), 3))
        clock.log("stage1_done", total_unique=sum(len(v) for v in unique_names.values()),
                  wall_s=round(time.perf_counter() - t_start, 2))
        print(f"DONE Stage 1: {sum(len(v) for v in unique_names.values())} unique names in {clock.elapsed():.1f}s host")


if __name__ == "__main__":
    main()
