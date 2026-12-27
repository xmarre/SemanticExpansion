"""Cycle-3 unified single-load GPU experiment:
  Stage A (Priority 3, 0 images): Continuation-token logprobs/entropy + yes/no self-check
      on 128 candidate-instructions base draws (16 prompts) + 48 phrase-fresh draws (6 prompts).
  Stage B (Priority 2, 16 images): Bakery style-change crossover (1024x1024, Turbo 8 steps).
  Stage C (Priority 1, 24 images): Scale-Locked 2048x2048 restart noise, steps, pure-white,
      1.05 MP single-stage, and ghosting across 2 scenes x 2 seeds.

Budget: hard Windows host wall-clock cap 1080 s (authorized 1200 s), max 40 images (authorized 60).
All models load outside inference_mode; all inference runs under torch.inference_mode().
"""
from __future__ import annotations

import atexit
import importlib
import importlib.util
import json
import math
import os
import subprocess
import sys
import threading
import time
import types
from pathlib import Path

import numpy as np
import torch
from PIL import Image

COMFY_ROOT = Path(os.path.expanduser("~/ComfyUI"))
NODE_ROOT = Path(os.path.expanduser("~/semantic-expansion-runs/slrd-stack-test"))
SE_RESULTS = Path(os.path.expanduser("~/semantic-expansion-runs/se-pr5/results"))
RUNS_ROOT = Path(os.path.expanduser("~/semantic-expansion-runs"))
OUT_DIR = RUNS_ROOT / "cycle3-eval"

ENCODER_PATH = os.path.expanduser("~/ComfyUI/models/text_encoders/qwen3vl_4b_fp8_scaled.safetensors")
TURBO_PATH = os.path.expanduser("~/ComfyUI/models/unet/krea2_turbo_bf16.safetensors")
VAE_PATH = os.path.expanduser("~/ComfyUI/models/vae/qwen_image_vae.safetensors")

HOST_LIMIT_S = 1070.0
MAX_IMAGES = 40

TICK = (
    "$ErrorActionPreference='Stop'; "
    "for($i=0;$i -lt 3000;$i++){"
    "[Console]::Out.WriteLine([DateTimeOffset]::UtcNow.ToUnixTimeMilliseconds()); "
    "[Console]::Out.Flush(); Start-Sleep -Milliseconds 500}"
)


class HostClock:
    def __init__(self, limit_s: float, ledger_path: Path):
        self.limit_s = limit_s
        self.ledger_path = ledger_path
        self.first = self.last = None
        self.seen = time.monotonic()
        self.images = 0
        self.proc = subprocess.Popen(
            ["/mnt/c/Windows/System32/WindowsPowerShell/v1.0/powershell.exe", "-NoProfile", "-Command", TICK],
            stdout=subprocess.PIPE,
            stdin=subprocess.DEVNULL,
            text=True,
        )
        atexit.register(self._kill)
        threading.Thread(target=self._read, daemon=True).start()
        t0 = time.monotonic()
        while self.first is None:
            if time.monotonic() - t0 > 20:
                raise SystemExit("no Windows host clock; aborting before loading")
            time.sleep(0.05)

    def _kill(self):
        try:
            self.proc.kill()
        except Exception:
            pass

    def _read(self):
        for line in self.proc.stdout:
            s = line.strip()
            if s.isdigit():
                self.last = int(s)
                self.seen = time.monotonic()
                if self.first is None:
                    self.first = self.last

    def elapsed(self) -> float:
        if self.first is None or self.last is None:
            return 0.0
        return (self.last - self.first) / 1000.0

    def remaining(self) -> float:
        return self.limit_s - self.elapsed()

    def check(self, need_s: float = 10.0) -> bool:
        if time.monotonic() - self.seen > 15.0:
            raise RuntimeError("Windows host clock stopped reporting")
        return self.remaining() > need_s

    def log(self, kind: str, **row):
        rec = {
            "kind": kind,
            "host_s": round(self.elapsed(), 3),
            "images": self.images,
            **row,
        }
        with self.ledger_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        return rec


def load_slrd_pkg():
    sys.path.insert(0, str(COMFY_ROOT))
    pkg = types.ModuleType("slrd_node")
    pkg.__path__ = [str(NODE_ROOT)]
    sys.modules["slrd_node"] = pkg
    exp = importlib.import_module("slrd_node.krea2_semantic_expand")
    nodes = importlib.import_module("slrd_node.semantic_nodes")
    slrd_nodes = importlib.import_module("slrd_node.nodes")
    slrd_core = importlib.import_module("slrd_node.slrd_core")
    slrd_rt = importlib.import_module("slrd_node.slrd_runtime")
    return exp, nodes, slrd_nodes, slrd_core, slrd_rt


def norm_words(text: str) -> str:
    import re
    t = re.sub("['\u2019]", "", text.lower())
    ws = "".join(c if c.isalnum() else " " for c in t).split()
    kept = [w for w in ws if w not in ("a", "an", "the")] or ws
    return "".join(w[:-1] if len(w) > 3 and w.endswith("s") and not w.endswith("ss") else w for w in kept)


def decode_to_pil(vae, latent) -> tuple[Image.Image, bool]:
    pixels = vae.decode(latent)
    has_grad = bool(latent.requires_grad or pixels.requires_grad)
    pixels = pixels.reshape(-1, *pixels.shape[-3:])[0]
    arr = (pixels.float().cpu().numpy() * 255.0).clip(0, 255).round().astype(np.uint8)
    return Image.fromarray(arr), has_grad


def vram_info() -> dict:
    return {
        "alloc_mb": round(torch.cuda.memory_allocated() / 1e6, 1),
        "res_mb": round(torch.cuda.memory_reserved() / 1e6, 1),
        "peak_mb": round(torch.cuda.max_memory_allocated() / 1e6, 1),
    }


def latent_grid_stats(x: torch.Tensor) -> dict:
    """Measure period-2 (16 px) and period-1 (8 px) FFT energy directly on a 4D latent tensor."""
    t = x.detach().float()
    if t.ndim == 5:
        t = t.squeeze(2)
    # Channel-averaged 2D power spectrum normalized by neighboring frequencies
    f = torch.fft.fft2(t - t.mean(dim=(-2, -1), keepdim=True)).abs().pow(2).mean(dim=(0, 1)).cpu().numpy()
    h, w = f.shape
    # Row/col modes at Nyquist (period 2 latent = 16 px) and half-Nyquist (period 4 latent = 32 px)
    ny_x = float(f[:, w // 2].mean())
    nb_x = float(0.5 * (f[:, w // 2 - 4:w // 2 - 1].mean() + f[:, w // 2 + 2:w // 2 + 5].mean()))
    ny_y = float(f[h // 2, :].mean())
    nb_y = float(0.5 * (f[h // 2 - 4:h // 2 - 1, :].mean() + f[h // 2 + 2:h // 2 + 5, :].mean()))
    return {
        "shape": list(t.shape),
        "std": round(float(t.std()), 4),
        "nyq_x_ratio": round(ny_x / max(1e-9, nb_x), 3),
        "nyq_y_ratio": round(ny_y / max(1e-9, nb_y), 3),
        "diag_nyq_vs_mean": round(float(f[h // 2, w // 2] / max(1e-9, f.mean())), 3),
    }


def run_stage_a(clock: HostClock, exp, clip):
    """Encoder-only: continuation-token metrics + yes/no self-check on 176 labeled names."""
    out_path = OUT_DIR / "stage_a_scores.jsonl"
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
    # Yes/no token IDs matching Qwen3 tokenizer (both plain and capitalized / leading-space variants)
    yes_ids = sorted({tid for s in ("Yes", "yes", " Yes", " yes") for tid in exp._raw_encode_ids(hf_tok, s)[:1]})
    no_ids = sorted({tid for s in ("No", "no", " No", " no") for tid in exp._raw_encode_ids(hf_tok, s)[:1]})
    yes_t = torch.tensor(yes_ids, device=backend.device, dtype=torch.long)
    no_t = torch.tensor(no_ids, device=backend.device, dtype=torch.long)

    questions = {
        "whole": "Subject: {subject}. Proposed answer: {answer}. Is the answer a real, specific kind of the subject that fits every word of the subject? Answer yes or no.",
        "member": "Subject: {subject}. Proposed answer: {answer}. Does the answer belong to the subject and fit every condition in it? Answer yes or no.",
        "real": 'Is "{answer}" a real, established name? Answer yes or no.',
        "specific": "Subject: {subject}. Proposed answer: {answer}. Is the answer more specific than the subject? Answer yes or no.",
    }

    # Build item list: candidate-instructions base (128 draws, 16 prompts) + phrase-fresh pool (48 draws, 6 prompts)
    items = []
    ci_prompts = {json.loads(l)["id"]: json.loads(l) for l in (SE_RESULTS / "krea2-candidate-instructions/names.jsonl").read_text().splitlines() if l.strip()}
    ci_draws = [json.loads(l) for l in (SE_RESULTS / "krea2-candidate-instructions/draws.jsonl").read_text().splitlines() if l.strip()]
    by_p = {}
    for d in ci_draws:
        if d.get("kind") == "instructions" and d.get("arm") == "base":
            by_p.setdefault(d["prompt"], []).append(d)
    for pid in sorted(by_p):
        pinfo = ci_prompts[pid]
        excl = []
        seen_n = set()
        for d in sorted(by_p[pid], key=lambda x: x["place"]):
            ans = d["answer"]
            if not d.get("unfinished") and ans:
                ids = exp._raw_encode_ids(hf_tok, ans)
                items.append({
                    "ds": "ci_base", "pid": pid, "place": d["place"],
                    "picture": pinfo["prompt"], "phrase": pinfo["phrase"],
                    "excluded": list(excl), "answer": ans, "ids": ids,
                })
                nw = norm_words(ans)
                if nw not in seen_n:
                    seen_n.add(nw)
                    excl.append(ans)

    pf = json.loads((RUNS_ROOT / "phrase-fresh/runs/krea2-phrase-fresh.turbo/choices.json").read_text())["prompts"]
    for pid in sorted(pf, key=int):
        pinfo = pf[pid]
        excl = []
        seen_n = set()
        for pos, e in enumerate(pinfo["pool"]):
            ans = e["answer"]
            ids = list(e.get("ids") or [])
            if ans and ans != "<unfinished>" and ids:
                items.append({
                    "ds": "fresh", "pid": int(pid), "place": pos,
                    "picture": pinfo["prompt"], "phrase": pinfo["phrase"],
                    "excluded": list(excl), "answer": ans, "ids": ids,
                })
                nw = norm_words(ans)
                if nw not in seen_n:
                    seen_n.add(nw)
                    excl.append(ans)

    clock.log("stage_a_start", n_items=len(items), yes_ids=yes_ids, no_ids=no_ids, **vram_info())

    def tf_metrics(picture: str, phrase: str, excluded: list[str], ans_ids: list[int]) -> dict:
        out_str = exp._format_without(excluded, cfg.exclusion_template)
        req = cfg.request_template.format(picture=picture, phrase=phrase, out=(" " + out_str) if out_str else "") + suffix
        full = exp._raw_encode_ids(hf_tok, start_str + " " + req)
        tail = full[len(head_ids):]
        seq = tail + ans_ids + [151645]  # append <|im_end|>
        t0 = time.perf_counter()
        with exp._device_ctx(backend.device), exp._quantized_ctx(backend.te, backend.device):
            x = torch.tensor([seq], device=backend.device, dtype=torch.long)
            h, _, _ = backend.forward_tail_with_kv(x, prefix_kv)
            # Predict ans_ids[k] from position len(tail) - 1 + k
            start_pos = len(tail) - 1
            pred_h = h[:, start_pos:start_pos + len(ans_ids), :]
            logits = torch.cat(
                [backend.transformer.logits(pred_h[:, k:k + 1, :]) for k in range(len(ans_ids))],
                dim=1,
            )[0].float()
            logits[:, ~backend.use] = -torch.inf
            logp = torch.log_softmax(logits, dim=-1)
            probs = logp.exp()
            ent = -(probs * logp.clamp_min(-40.0)).sum(dim=-1)
            tok_lps = []
            tok_margins = []
            for k, tid in enumerate(ans_ids):
                lp_k = float(logp[k, tid].item())
                tok_lps.append(round(lp_k, 4))
                row = logp[k].clone()
                row[tid] = -torch.inf
                tok_margins.append(round(lp_k - float(row.max().item()), 4))
            ents = [round(float(v), 4) for v in ent.tolist()]
        dt_ms = (time.perf_counter() - t0) * 1000.0
        rest_lps = tok_lps[1:]
        rest_ents = ents[1:]
        rest_margins = tok_margins[1:]
        return {
            "tf_ms": round(dt_ms, 2),
            "n_toks": len(ans_ids),
            "tok_lps": tok_lps,
            "tok_ents": ents,
            "tok_margins": tok_margins,
            "sum_lp": round(sum(tok_lps), 4),
            "mean_lp": round(sum(tok_lps) / len(tok_lps), 4),
            "first_lp": tok_lps[0],
            "first_ent": ents[0],
            "first_margin": tok_margins[0],
            "min_rest_lp": min(rest_lps) if rest_lps else tok_lps[0],
            "mean_rest_lp": round(sum(rest_lps) / len(rest_lps), 4) if rest_lps else tok_lps[0],
            "max_rest_ent": max(rest_ents) if rest_ents else ents[0],
            "mean_rest_ent": round(sum(rest_ents) / len(rest_ents), 4) if rest_ents else ents[0],
            "min_rest_margin": min(rest_margins) if rest_margins else tok_margins[0],
        }

    def yes_no_score(q_text: str) -> tuple[float, float]:
        q_ids = exp._raw_encode_ids(hf_tok, "<|im_start|>user\n" + q_text + "<|im_end|>\n<|im_start|>assistant\n")
        t0 = time.perf_counter()
        with exp._device_ctx(backend.device), exp._quantized_ctx(backend.te, backend.device):
            x = torch.tensor([q_ids], device=backend.device, dtype=torch.long)
            kv = exp._empty_tuple_kv(backend.llama, backend.device, backend.dtype)
            h, _, _ = backend.llama(x, attention_mask=None, past_key_values=kv, final_layer_norm_intermediate=True)
            logits = backend.transformer.logits(h[:, -1:, :])[0, 0].float()
            y_val = float(torch.logsumexp(logits.index_select(0, yes_t), dim=0).item())
            n_val = float(torch.logsumexp(logits.index_select(0, no_t), dim=0).item())
        return round(y_val - n_val, 4), round((time.perf_counter() - t0) * 1000.0, 2)

    print(f"[Stage A] scoring {len(items)} items...", flush=True)
    t_stage = time.perf_counter()
    with out_path.open("w", encoding="utf-8") as f:
        for idx, it in enumerate(items):
            if not clock.check(30.0):
                clock.log("stage_a_stopped_early", done=idx)
                break
            tm = tf_metrics(it["picture"], it["phrase"], it["excluded"], it["ids"])
            checks = {}
            chk_ms = {}
            for qname, qtpl in questions.items():
                qt = qtpl.format(subject=it["phrase"], answer=it["answer"])
                sc, ms = yes_no_score(qt)
                checks[qname] = sc
                chk_ms[qname] = ms
            rec = {
                "ds": it["ds"], "pid": it["pid"], "place": it["place"],
                "phrase": it["phrase"], "answer": it["answer"],
                **tm, "checks": checks, "chk_ms": chk_ms,
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    dt_a = round(time.perf_counter() - t_stage, 2)
    print(f"[Stage A] done in {dt_a}s (host={clock.elapsed():.1f}s)", flush=True)
    clock.log("stage_a_done", n_items=len(items), wall_s=dt_a, **vram_info())


def make_bakery_cond(clip, exp, hf_tok, prefix, suffix, base_text, markers, answers, *, splice: bool):
    """Build conditioning for the bakery scene either by direct token-ID splicing or plain text."""
    parsed = exp.parse_markers(base_text)
    if not splice:
        text = base_text
        for m_str, ans in zip(markers, answers):
            text = text.replace(m_str, m_str[2:-2] + ", " + ans + ",")
        # match comma rule cleanly
        text = text.replace(",,", ",").replace(",.", ".")
        tokens = clip.tokenize(text)
        ids = [t[0] for t in tokens["qwen3vl_4b"][0]]
        cond = clip.encode_from_tokens_scheduled(tokens)
        return cond, text, ids, []
    chosen = []
    for ans in answers:
        a_ids = tuple(exp._raw_encode_ids(hf_tok, ans))
        chosen.append((ans, a_ids))
    spliced_ids, expanded_text, insertions, p_spans, c_spans = exp._splice_tokens_direct(
        hf_tok, prefix, suffix, parsed.clean_text, parsed.markers, chosen
    )
    tokens = {"qwen3vl_4b": [[(int(t), 1.0) for t in spliced_ids]]}
    cond = clip.encode_from_tokens_scheduled(tokens)
    return cond, expanded_text, spliced_ids, [len(c[1]) for c in chosen]


def run_stage_b(clock: HostClock, exp, clip, turbo, vae):
    """Priority 2: 16-image bakery style-change crossover (1024x1024, Turbo 8 steps)."""
    import comfy.sample
    import comfy.utils

    b_dir = OUT_DIR / "stage_b"
    b_dir.mkdir(parents=True, exist_ok=True)
    hf_tok = exp._qwen_wrapper(clip.tokenizer)
    prefix, suffix = exp.effective_template(clip.tokenizer)

    base = (
        "A quiet bakery in the morning. On a white plate on the counter lies [[a pastry]], "
        "to the left of [[a kitchen appliance]]. Exactly two yellow cups stand in front, "
        "and a baker in a red apron reads a newspaper in the background."
    )
    photo_base = (
        "A photograph of a quiet bakery in the morning. On a white plate on the counter lies [[a pastry]], "
        "to the left of [[a kitchen appliance]]. Exactly two yellow cups stand in front, "
        "and a baker in a red apron reads a newspaper in the background."
    )
    markers = ["[[a pastry]]", "[[a kitchen appliance]]"]

    # Check exact token lengths for neutral control matching
    sc_ids = exp._raw_encode_ids(hf_tok, "Scones")
    to_ids = exp._raw_encode_ids(hf_tok, "Toaster")
    lg_ids = exp._raw_encode_ids(hf_tok, "Lemon Glazed Donut")
    pb_ids = exp._raw_encode_ids(hf_tok, "Pastry Blender")
    clock.log("stage_b_tok_check",
              scones=len(sc_ids), toaster=len(to_ids),
              lemon_glazed=len(lg_ids), pastry_blender=len(pb_ids),
              plain_item=len(exp._raw_encode_ids(hf_tok, "plain item")),
              standard_unit=len(exp._raw_encode_ids(hf_tok, "standard unit")),
              simple_baked_item=len(exp._raw_encode_ids(hf_tok, "simple baked item here")),
              ordinary_device=len(exp._raw_encode_ids(hf_tok, "ordinary device")))
    # Construct token-count matched neutral insertions (no identity info, no style words!)
    def find_neutral(target_len, pool):
        for cand in pool:
            if len(exp._raw_encode_ids(hf_tok, cand)) == target_len:
                return cand
        return pool[0]

    n1_d2 = find_neutral(len(sc_ids), ["item", "type", "kind", "plain item", "common type"])
    n2_d2 = find_neutral(len(to_ids), ["unit", "type", "item", "device", "model"])
    n1_d3 = find_neutral(len(lg_ids), ["regular food item here", "simple baked good here", "ordinary plated item here", "standard food piece here", "common baked item here"])
    n2_d3 = find_neutral(len(pb_ids), ["regular unit", "standard item", "common device", "plain kitchen unit", "ordinary device"])

    jobs = [
        # (id, base_prompt, answers, diff_seed, splice, note)
        ("repro_d2_anch1", base, ["Scones", "Toaster"], 2202, True, "repro s1-d2-anchored1 (was drawn clear)"),
        ("repro_d2_exp",   base, ["Apple Fritter", "Mixing Bowls"], 2202, True, "repro s1-d2-expanded (was photo clear)"),
        ("rev_scones_d0",  base, ["Scones", "Toaster"], 2200, True, "drawn@d2 moved to photo d0"),
        ("rev_scones_d1",  base, ["Scones", "Toaster"], 2201, True, "drawn@d2 moved to photo d1"),
        ("rev_lemon_d0",   base, ["Lemon Glazed Donut", "Pastry Blender"], 2200, True, "drawn@d3 moved to photo d0"),
        ("rev_lemon_d1",   base, ["Lemon Glazed Donut", "Pastry Blender"], 2201, True, "drawn@d3 moved to photo d1"),
        ("fwd_crois_d2",   base, ["Croissant", "Toaster"], 2202, True, "photo@d0 (has Toaster) moved to d2"),
        ("fwd_danpat_d3",  base, ["Danish Patty", "Toaster"], 2203, True, "photo@d1 (has Toaster) moved to d3"),
        ("neut_d2",        base, [n1_d2, n2_d2], 2202, True, "length-matched neutral insertion @ d2"),
        ("neut_d3",        base, [n1_d3, n2_d3], 2203, True, "length-matched neutral insertion @ d3"),
        ("text_scones_d2", base, ["Scones", "Toaster"], 2202, False, "plain-text tokenization @ d2"),
        ("text_ltart_d3",  base, ["Lemon drop tart", "Rolling Pin"], 2203, False, "plain-text tokenization @ d3"),
        ("photo_d2_anch0", photo_base, ["Danish", "Toaster"], 2202, True, "explicit photograph prefix"),
        ("photo_d2_anch1", photo_base, ["Scones", "Toaster"], 2202, True, "explicit photograph prefix"),
        ("photo_d3_anch0", photo_base, ["Lemon Glazed Donut", "Pastry Blender"], 2203, True, "explicit photograph prefix"),
        ("photo_d3_anch1", photo_base, ["Lemon drop tart", "Rolling Pin"], 2203, True, "explicit photograph prefix"),
    ]

    # Compare direct-splice vs plain-text token IDs and conditioning vectors before sampling!
    def neg(c):
        return [[torch.zeros_like(c[0][0]), {k: v for k, v in c[0][1].items() if k != "pooled_output"}]]

    log_path = b_dir / "stage_b.jsonl"
    cond_cache = {}
    with log_path.open("w", encoding="utf-8") as f:
        for jid, btext, ans, dseed, splice, note in jobs:
            if not clock.check(20.0) or clock.images >= MAX_IMAGES:
                clock.log("stage_b_stopped_early", job=jid)
                break
            c, expanded_text, ids, ans_lens = make_bakery_cond(clip, exp, hf_tok, prefix, suffix, btext, markers, ans, splice=splice)
            # Check diff vs repro_d2_anch1 when text variant runs
            diff_note = {}
            if jid in ("text_scones_d2",):
                c0, _, ids0, _ = cond_cache["repro_d2_anch1"]
                diff_note = {
                    "same_len": len(ids) == len(ids0),
                    "same_ids": ids == ids0,
                    "cond_max_diff": round(float((c[0][0] - c0[0][0]).abs().max().item()), 6) if c[0][0].shape == c0[0][0].shape else None,
                }
            cond_cache[jid] = (c, expanded_text, ids, ans_lens)
            latent = comfy.sample.fix_empty_latent_channels(turbo, torch.zeros(1, 16, 128, 128))
            noise = comfy.sample.prepare_noise(latent, dseed)
            t0 = time.perf_counter()
            x = comfy.sample.sample(turbo, noise, 8, 1.0, "euler", "simple", c, neg(c), latent, seed=dseed, disable_pbar=True)
            img, has_grad = decode_to_pil(vae, x)
            dt = time.perf_counter() - t0
            out_file = b_dir / f"{jid}.png"
            img.save(out_file)
            clock.images += 1
            # Repro check vs saved original PNGs
            repro_mae = None
            orig_map = {
                "repro_d2_anch1": RUNS_ROOT / "pr35-hardening/out/anchored/images/s1-d2-anchored1.png",
                "repro_d2_exp": RUNS_ROOT / "pr35-hardening/out/images/s1-d2-expanded.png",
            }
            if jid in orig_map and orig_map[jid].exists():
                a = np.asarray(Image.open(orig_map[jid]), np.float32)
                b = np.asarray(img, np.float32)
                repro_mae = round(float(np.abs(a - b).mean()), 4)
            rec = {
                "id": jid, "file": str(out_file), "answers": ans, "diff_seed": dseed,
                "splice": splice, "n_ids": len(ids), "ans_lens": ans_lens,
                "seconds": round(dt, 3), "grad": has_grad, "repro_mae": repro_mae,
                "diff_note": diff_note, "note": note, "expanded_text": expanded_text,
                "tok_ids_tail": ids[-12:],
                **vram_info(),
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            print(f"[Stage B] {jid} {dt:.2f}s repro_mae={repro_mae} (host={clock.elapsed():.1f}s)", flush=True)
            clock.log("stage_b_img", id=jid, seconds=round(dt, 2), repro_mae=repro_mae, n_ids=len(ids))


def run_stage_c(clock: HostClock, exp, clip, turbo, vae, slrd_nodes, slrd_rt):
    """Priority 1: Scale-Locked 2048x2048 restart noise, steps, pure-white, 1.05 MP, and ghosting."""
    c_dir = OUT_DIR / "stage_c"
    c_dir.mkdir(parents=True, exist_ok=True)
    log_path = c_dir / "stage_c.jsonl"

    SCENES = {
        "s0": (
            "Late afternoon light on a stone terrace. In a clay pot grows a flowering shrub, "
            "and on the low wall beside it sits a small bird. Exactly one blue watering can stands "
            "on the floor, and an old man in a straw hat sleeps in a chair in the background."
        ),
        "sG": (
            "Sharp daylight portrait of a middle-aged woman in a finely striped blue-and-white linen shirt "
            "standing in front of an old red brick wall with dark wrought-iron window railings and wooden "
            "louvered shutters. Crisp eyes, hair strands, clean edges, natural photography."
        ),
    }

    def neg(c):
        return [[torch.zeros_like(c[0][0]), {k: v for k, v in c[0][1].items() if k != "pooled_output"}]]

    conds = {}
    for sk, text in SCENES.items():
        conds[sk] = clip.encode_from_tokens_scheduled(clip.tokenize(text))

    # Matrix: (id, scene, seed, planner_mp, lock_sigma, restart_noise_arm, stage_steps)
    # restart_noise_arm in {"coupled", "independent", "white"}
    # stage_steps: None -> default (2+2 for 1.0MP, 2 for 1.05MP, 3+3 for 0.66), else int for both first & restart
    jobs = [
        # s0 d=2201 (4 new; reusing large1..4, large6, s0-d1-plain-2048 from pr35-hardening!)
        ("s0_d2201_indep_33",  "s0", 2201, 1.00, 0.60, "independent", 3),
        ("s0_d2201_indep_44",  "s0", 2201, 1.00, 0.60, "independent", 4),
        ("s0_d2201_white_22",  "s0", 2201, 1.00, 0.60, "white",       None),
        ("s0_d2201_white_44",  "s0", 2201, 1.00, 0.60, "white",       4),
        # s0 d=2202 (7 new)
        ("s0_d2202_coup_22",   "s0", 2202, 1.00, 0.60, "coupled",     None),
        ("s0_d2202_coup_44",   "s0", 2202, 1.00, 0.60, "coupled",     4),
        ("s0_d2202_indep_22",  "s0", 2202, 1.00, 0.60, "independent", None),
        ("s0_d2202_indep_33",  "s0", 2202, 1.00, 0.60, "independent", 3),
        ("s0_d2202_indep_44",  "s0", 2202, 1.00, 0.60, "independent", 4),
        ("s0_d2202_105mp_2",   "s0", 2202, 1.05, 0.60, "coupled",     None),
        ("s0_d2202_066_33",    "s0", 2202, 1.00, 0.66, "coupled",     None),
        # sG d=2201 (8 new)
        ("sG_d2201_coup_22",   "sG", 2201, 1.00, 0.60, "coupled",     None),
        ("sG_d2201_coup_44",   "sG", 2201, 1.00, 0.60, "coupled",     4),
        ("sG_d2201_indep_22",  "sG", 2201, 1.00, 0.60, "independent", None),
        ("sG_d2201_indep_33",  "sG", 2201, 1.00, 0.60, "independent", 3),
        ("sG_d2201_indep_44",  "sG", 2201, 1.00, 0.60, "independent", 4),
        ("sG_d2201_white_44",  "sG", 2201, 1.00, 0.60, "white",       4),
        ("sG_d2201_105mp_2",   "sG", 2201, 1.05, 0.60, "coupled",     None),
        ("sG_d2201_066_33",    "sG", 2201, 1.00, 0.66, "coupled",     None),
        # sG d=2202 (5 new)
        ("sG_d2202_coup_44",   "sG", 2202, 1.00, 0.60, "coupled",     4),
        ("sG_d2202_indep_22",  "sG", 2202, 1.00, 0.60, "independent", None),
        ("sG_d2202_indep_44",  "sG", 2202, 1.00, 0.60, "independent", 4),
        ("sG_d2202_105mp_2",   "sG", 2202, 1.05, 0.60, "coupled",     None),
        ("sG_d2202_066_33",    "sG", 2202, 1.00, 0.66, "coupled",     None),
    ]

    orig_build = slrd_rt._build_highres_noise
    saved_planners = set()
    node = slrd_nodes.Krea2TurboFlowAlignedRegenerate()

    with log_path.open("w", encoding="utf-8") as f:
        for jid, sk, seed, pmp, lock_s, rn_arm, st_steps in jobs:
            if not clock.check(35.0) or clock.images >= MAX_IMAGES:
                clock.log("stage_c_stopped_early", job=jid)
                break
            kw = {"steps": 8, "composition_lock_sigma": lock_s}
            if st_steps is not None:
                kw["first_stage_steps"] = st_steps
                kw["restart_stage_steps"] = st_steps
            if rn_arm == "independent":
                kw["restart_noise"] = "independent"
            elif rn_arm == "white":
                kw["restart_noise"] = "independent"

            stage_noise_logs = []

            def wrapped_build(highres_latent, lowres_noise, seed, hf_strength, mode="legacy", _rn=rn_arm):
                hs = tuple(highres_latent["samples"].shape)
                if _rn == "white" and hs[-2:] == (256, 256):
                    g = torch.Generator(device="cpu").manual_seed((int(seed) ^ 0x5EED_CAFE) & 0xFFFFFFFFFFFFFFFF)
                    z = torch.randn(hs, generator=g, dtype=torch.float32, device="cpu")
                    out = z.to(device=highres_latent["samples"].device, dtype=highres_latent["samples"].dtype)
                    stage_noise_logs.append({"stage_hw": list(hs[-2:]), "mode": "pure_white_2048"})
                    return out
                out = orig_build(highres_latent, lowres_noise, seed, hf_strength, mode=mode)
                stage_noise_logs.append({"stage_hw": list(hs[-2:]), "mode": mode})
                return out

            slrd_rt._build_highres_noise = wrapped_build
            try:
                t0 = time.perf_counter()
                res = node.sample(
                    turbo, conds[sk], neg(conds[sk]),
                    {"samples": torch.zeros(1, 16, 256, 256)},
                    seed, pmp, 0.0, 0.0, **kw
                )
                dt = time.perf_counter() - t0
            finally:
                slrd_rt._build_highres_noise = orig_build

            final_lat = res[0]["samples"]
            plan_lat = res[1]["samples"]
            lat_stats = latent_grid_stats(final_lat)
            img, has_grad = decode_to_pil(vae, final_lat)
            out_file = c_dir / f"{jid}.png"
            img.save(out_file)
            clock.images += 1

            pkey = (sk, seed, pmp)
            plan_file = None
            if pkey not in saved_planners:
                p_img, _ = decode_to_pil(vae, plan_lat)
                plan_file = str(c_dir / f"planner_{sk}_d{seed}_{int(round(pmp*100))}.png")
                p_img.save(plan_file)
                saved_planners.add(pkey)

            rec = {
                "id": jid, "file": str(out_file), "planner_file": plan_file,
                "scene": sk, "seed": seed, "planner_mp": pmp, "lock_sigma": lock_s,
                "restart_noise_arm": rn_arm, "stage_steps": st_steps,
                "seconds": round(dt, 3), "grad": has_grad,
                "lat_stats": lat_stats, "noise_logs": stage_noise_logs,
                **vram_info(),
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            print(f"[Stage C] {jid} {dt:.2f}s nyq=({lat_stats['nyq_x_ratio']},{lat_stats['nyq_y_ratio']}) (host={clock.elapsed():.1f}s)", flush=True)
            clock.log("stage_c_img", id=jid, seconds=round(dt, 2), nyq_x=lat_stats["nyq_x_ratio"], nyq_y=lat_stats["nyq_y_ratio"])


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ledger = OUT_DIR / "ledger.jsonl"
    if ledger.exists():
        raise SystemExit(f"{ledger} already exists; refusing to overwrite")
    clock = HostClock(HOST_LIMIT_S, ledger)
    exp, nodes, slrd_nodes, slrd_core, slrd_rt = load_slrd_pkg()
    import comfy.sd
    import comfy.utils

    clock.log("start", limit_s=HOST_LIMIT_S, max_images=MAX_IMAGES, torch=torch.__version__)
    # Load models OUTSIDE inference_mode!
    t0 = time.perf_counter()
    clip = comfy.sd.load_clip([ENCODER_PATH], clip_type=comfy.sd.CLIPType.KREA2)
    clip.encode_from_tokens_scheduled(clip.tokenize("warm up"))
    t_clip = time.perf_counter() - t0
    print(f"[Load] CLIP ready in {t_clip:.2f}s (host={clock.elapsed():.1f}s)", flush=True)
    clock.log("loaded_clip", clip_s=round(t_clip, 2), **vram_info())

    with torch.inference_mode():
        run_stage_a(clock, exp, clip)

    # Load Turbo + VAE outside inference_mode (matches prior safe pattern).
    t0 = time.perf_counter()
    vae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(VAE_PATH))
    turbo = comfy.sd.load_diffusion_model(TURBO_PATH)
    t_tv = time.perf_counter() - t0
    print(f"[Load] Turbo+VAE ready in {t_tv:.2f}s (host={clock.elapsed():.1f}s)", flush=True)
    clock.log("loaded_turbo_vae", turbo_vae_s=round(t_tv, 2), **vram_info())

    with torch.inference_mode():
        run_stage_b(clock, exp, clip, turbo, vae)
        run_stage_c(clock, exp, clip, turbo, vae, slrd_nodes, slrd_rt)

    clock.log("complete", total_images=clock.images, **vram_info())
    print(f"DONE: {clock.images} images in {clock.elapsed():.1f}s (Windows host clock)")


if __name__ == "__main__":
    main()
