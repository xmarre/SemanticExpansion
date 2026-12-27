"""Stage D follow-up (single load, hard host limit 300 s, max 8 Turbo images):
  D1 (Priority 3, 0 images): Continuation-temperature test (T_first=2.0, T_rest in {2.0, 0.7, 0.0})
      on held-out candidate-instructions prompts 8..15 (8 prompts x 8 slots x 3 arms = 192 draws).
  D2 (Priority 1, 8 images): Single-stage 1.05 MP (1024->2048) with first_stage_steps in {3, 4}
      on s0 & sG x seeds {2201, 2202}.
"""
from __future__ import annotations

import os
import atexit
import importlib
import json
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
OUT_DIR = Path(os.path.expanduser("~/semantic-expansion-runs/cycle3-eval/stage_d"))

ENCODER_PATH = os.path.expanduser("~/ComfyUI/models/text_encoders/qwen3vl_4b_fp8_scaled.safetensors")
TURBO_PATH = os.path.expanduser("~/ComfyUI/models/unet/krea2_turbo_bf16.safetensors")
VAE_PATH = os.path.expanduser("~/ComfyUI/models/vae/qwen_image_vae.safetensors")

HOST_LIMIT_S = 300.0
MAX_IMAGES = 8

TICK = (
    "$ErrorActionPreference='Stop'; "
    "for($i=0;$i -lt 1000;$i++){"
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
            stdout=subprocess.PIPE, stdin=subprocess.DEVNULL, text=True,
        )
        atexit.register(lambda: self.proc.kill())
        threading.Thread(target=self._read, daemon=True).start()
        t0 = time.monotonic()
        while self.first is None:
            if time.monotonic() - t0 > 20:
                raise SystemExit("no Windows host clock")
            time.sleep(0.05)

    def _read(self):
        for line in self.proc.stdout:
            s = line.strip()
            if s.isdigit():
                self.last = int(s)
                self.seen = time.monotonic()
                if self.first is None:
                    self.first = self.last

    def elapsed(self) -> float:
        return 0.0 if self.first is None or self.last is None else (self.last - self.first) / 1000.0

    def check(self, need_s: float = 15.0) -> bool:
        return (self.limit_s - self.elapsed()) > need_s

    def log(self, kind: str, **row):
        with self.ledger_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"kind": kind, "host_s": round(self.elapsed(), 3), "images": self.images, **row}) + "\n")


def load_slrd_pkg():
    sys.path.insert(0, str(COMFY_ROOT))
    pkg = types.ModuleType("slrd_node")
    pkg.__path__ = [str(NODE_ROOT)]
    sys.modules["slrd_node"] = pkg
    return (
        importlib.import_module("slrd_node.krea2_semantic_expand"),
        importlib.import_module("slrd_node.nodes"),
    )


def gen_split_temp(exp, backend, prefix_kv, tail_ids, phrase, slot_idx, draw_seed, cfg, t_rest: float):
    """Exact ComfyQwen3VLBackend.generate loop, changing only temperature for k >= 1."""
    gumbel = exp.gumbel_row(draw_seed, slot_idx, backend.vocab_size).to(backend.device)
    moved = exp._prompt_shift(phrase, backend.vocab_size)
    steps = cfg.answer_tokens + 1
    x = torch.tensor([list(tail_ids)], device=backend.device, dtype=torch.long)
    kv = list(prefix_kv)
    tokens_out = []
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
            top_k = min(cfg.candidates, backend.vocab_size)
            values, which = log_probs.topk(top_k, -1)
            temp = cfg.heat if k == 0 else t_rest
            if temp > 0.0:
                g_idx = (which + moved + 7919 * k) % backend.vocab_size
                g = gumbel[g_idx]
                scores = values / temp + g
                scores = scores.masked_fill(values < values[:, :1] + float(np.log(cfg.gate)), -torch.inf)
                best_i = int(scores.argmax(-1).item())
            else:
                best_i = 0
            picked = int(which[0, best_i].item())
            tokens_out.append(picked)
            is_end = picked in backend._stop_set
            is_break = picked in backend._break_set
            if is_break and not empty:
                lines += 1
            empty = is_break
            if is_end or lines >= 1:
                done = True
                break
            if k + 1 == steps:
                break
            nxt = torch.tensor([[picked]], device=backend.device, dtype=torch.long)
            hidden, _, kv = backend.llama(nxt, attention_mask=None, past_key_values=kv, final_layer_norm_intermediate=True)
    dt = time.perf_counter() - t0
    if not done:
        return {"text": exp.UNFINISHED, "ids": [], "seconds": round(dt, 4)}
    content_ids = [t for t in tokens_out if t not in backend._stop_set and t not in backend._break_set]
    raw = exp._raw_decode(backend.hf_tok, content_ids) if content_ids else ""
    text = exp._named(raw)
    if not text or not content_ids:
        return {"text": exp.UNFINISHED, "ids": [], "seconds": round(dt, 4)}
    return {"text": text, "ids": content_ids, "seconds": round(dt, 4)}


def run_d1(clock: HostClock, exp, clip):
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

    prompts = [json.loads(l) for l in (SE_RESULTS / "krea2-candidate-instructions/names.jsonl").read_text().splitlines() if l.strip()]
    heldout = [p for p in prompts if p["id"] >= 8]  # 8 held-out prompts (8..15)
    arms = [("t2.0", 2.0), ("t0.7", 0.7), ("t0.0", 0.0)]
    out_path = OUT_DIR / "d1_split_temp.jsonl"
    print(f"[D1] {len(heldout)} prompts x 8 slots x {len(arms)} arms...", flush=True)
    t_s = time.perf_counter()
    with out_path.open("w", encoding="utf-8") as f:
        for p in heldout:
            pid, picture, phrase = p["id"], p["prompt"], p["phrase"]
            dseed = exp.block_draw_seed(cfg.draw_seed, 0)
            for arm_name, t_rest in arms:
                if not clock.check(30.0):
                    clock.log("d1_stopped_early", pid=pid, arm=arm_name)
                    return
                excluded, seen = [], set()
                for slot in range(8):
                    out_str = exp._format_without(excluded, cfg.exclusion_template)
                    req = cfg.request_template.format(picture=picture, phrase=phrase, out=(" " + out_str) if out_str else "") + suffix
                    full = exp._raw_encode_ids(hf_tok, start_str + " " + req)
                    got = gen_split_temp(exp, backend, prefix_kv, full[len(head_ids):], phrase, slot, dseed, cfg, t_rest)
                    ans = got["text"]
                    f.write(json.dumps({"pid": pid, "phrase": phrase, "arm": arm_name, "slot": slot, "answer": ans, "n_toks": len(got["ids"]), "seconds": got["seconds"]}, ensure_ascii=False) + "\n")
                    if ans != exp.UNFINISHED and ans:
                        nw = exp._norm_words(ans)
                        if nw not in seen:
                            seen.add(nw)
                            excluded.append(ans)
    dt = round(time.perf_counter() - t_s, 2)
    print(f"[D1] done in {dt}s (host={clock.elapsed():.1f}s)", flush=True)
    clock.log("d1_done", seconds=dt)


def run_d2(clock: HostClock, clip, turbo, vae, slrd_nodes):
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
    neg = lambda c: [[torch.zeros_like(c[0][0]), {k: v for k, v in c[0][1].items() if k != "pooled_output"}]]
    conds = {k: clip.encode_from_tokens_scheduled(clip.tokenize(v)) for k, v in SCENES.items()}
    node = slrd_nodes.Krea2TurboFlowAlignedRegenerate()
    jobs = [
        ("s0_d2201_105mp_3", "s0", 2201, 3),
        ("s0_d2201_105mp_4", "s0", 2201, 4),
        ("s0_d2202_105mp_3", "s0", 2202, 3),
        ("s0_d2202_105mp_4", "s0", 2202, 4),
        ("sG_d2201_105mp_3", "sG", 2201, 3),
        ("sG_d2201_105mp_4", "sG", 2201, 4),
        ("sG_d2202_105mp_3", "sG", 2202, 3),
        ("sG_d2202_105mp_4", "sG", 2202, 4),
    ]
    d2_dir = OUT_DIR / "d2"
    d2_dir.mkdir(parents=True, exist_ok=True)
    with (d2_dir / "d2.jsonl").open("w", encoding="utf-8") as f:
        for jid, sk, seed, fst in jobs:
            if not clock.check(25.0) or clock.images >= MAX_IMAGES:
                break
            t0 = time.perf_counter()
            res = node.sample(
                turbo, conds[sk], neg(conds[sk]),
                {"samples": torch.zeros(1, 16, 256, 256)},
                seed, 1.05, 0.0, 0.0,
                steps=8, composition_lock_sigma=0.60, first_stage_steps=fst,
            )
            dt = time.perf_counter() - t0
            pix = vae.decode(res[0]["samples"]).reshape(-1, 2048, 2048, 3)[0]
            arr = (pix.float().cpu().numpy() * 255.0).clip(0, 255).round().astype(np.uint8)
            fp = d2_dir / f"{jid}.png"
            Image.fromarray(arr).save(fp)
            clock.images += 1
            f.write(json.dumps({"id": jid, "file": str(fp), "scene": sk, "seed": seed, "first_stage_steps": fst, "seconds": round(dt, 3)}) + "\n")
            print(f"[D2] {jid} {dt:.2f}s (host={clock.elapsed():.1f}s)", flush=True)
            clock.log("d2_img", id=jid, seconds=round(dt, 2))


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ledger = OUT_DIR / "ledger.jsonl"
    if ledger.exists():
        raise SystemExit("stage_d ledger exists")
    clock = HostClock(HOST_LIMIT_S, ledger)
    exp, slrd_nodes = load_slrd_pkg()
    import comfy.sd, comfy.utils
    clip = comfy.sd.load_clip([ENCODER_PATH], clip_type=comfy.sd.CLIPType.KREA2)
    clip.encode_from_tokens_scheduled(clip.tokenize("warm up"))
    with torch.inference_mode():
        run_d1(clock, exp, clip)
    vae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(VAE_PATH))
    turbo = comfy.sd.load_diffusion_model(TURBO_PATH)
    with torch.inference_mode():
        run_d2(clock, clip, turbo, vae, slrd_nodes)
    clock.log("complete", total_images=clock.images)
    print(f"DONE D: {clock.images} images in {clock.elapsed():.1f}s (Windows host clock)")


if __name__ == "__main__":
    main()
