"""Tiny encoder-only GPU smoke test (~15 s, 0 images, hard host cap 60 s):
Verifies production ComfyQwen3VLBackend.member_score + resolve_and_tokenize(..., member_check=True)
on slrd-stack-test (with 451fe5b + opt-in member_check cherry-picked), checking:
1) Exact parity against Stage 1 uncached cm scores (Garden ruler, Flameback, Garden clamshell, Garden rake).
2) Disabled member_check=False vs enabled member_check=True cache isolation and latency.
3) End-to-end member_check retry behavior on a real FP8 Qwen3-VL load under torch.inference_mode().
"""
import os
import atexit, importlib, json, subprocess, sys, threading, time, types
from pathlib import Path
import torch

COMFY_ROOT = Path(os.path.expanduser("~/ComfyUI"))
NODE_ROOT = Path(os.path.expanduser("~/semantic-expansion-runs/slrd-stack-test"))
ENCODER_PATH = os.path.expanduser("~/ComfyUI/models/text_encoders/qwen3vl_4b_fp8_scaled.safetensors")
OUT = Path(os.path.expanduser("~/semantic-expansion-runs/cycle4-eval/pr35_member_check_smoke.json"))

TICK = "$ErrorActionPreference='Stop'; for($i=0;$i -lt 300;$i++){[Console]::Out.WriteLine([DateTimeOffset]::UtcNow.ToUnixTimeMilliseconds()); [Console]::Out.Flush(); Start-Sleep -Milliseconds 500}"
first = last = None
proc = subprocess.Popen(["/mnt/c/Windows/System32/WindowsPowerShell/v1.0/powershell.exe", "-NoProfile", "-Command", TICK], stdout=subprocess.PIPE, stdin=subprocess.DEVNULL, text=True)
atexit.register(lambda: proc.kill())
def _rd():
    global first, last
    for ln in proc.stdout:
        s = ln.strip()
        if s.isdigit():
            last = int(s)
            if first is None: first = last
threading.Thread(target=_rd, daemon=True).start()
t0 = time.monotonic()
while first is None:
    if time.monotonic() - t0 > 20: raise SystemExit("no host clock")
    time.sleep(0.05)
elapsed = lambda: 0.0 if first is None or last is None else (last - first) / 1000.0

sys.path.insert(0, str(COMFY_ROOT))
pkg = types.ModuleType("slrd_node"); pkg.__path__ = [str(NODE_ROOT)]; sys.modules["slrd_node"] = pkg
exp = importlib.import_module("slrd_node.krea2_semantic_expand")
import comfy.sd

tl = time.perf_counter()
clip = comfy.sd.load_clip([ENCODER_PATH], clip_type=comfy.sd.CLIPType.KREA2)
clip.encode_from_tokens_scheduled(clip.tokenize("warm up"))
load_s = round(time.perf_counter() - tl, 2)

# Expected uncached cm from Stage 1
expected = [
    ("a garden tool", "Garden ruler", +1.000),
    ("a garden tool", "Garden clamshell", -6.249),
    ("a garden tool", "Garden rake", +17.250),
    ("a freshwater fish", "Flameback", -9.750),
]

res = {}
with torch.inference_mode():
    hf_tok = exp._qwen_wrapper(clip.tokenizer)
    backend = exp.ComfyQwen3VLBackend(clip, hf_tok)
    checks = []
    for ph, ans, exp_sc in expected:
        sc, dt = backend.member_score(ph, ans)
        checks.append({"phrase": ph, "answer": ans, "score": round(sc, 3), "stage1_uncached": exp_sc, "diff": round(sc - exp_sc, 3), "ms": round(dt * 1000, 1)})
    # Run resolve_and_tokenize on p0 s=5 (Stage 1: Garden clamshell -> Garden rake!)
    prompt = "A photograph of a sunny backyard potting shed. On a wooden workbench rests [[a garden tool]], beside exactly two clay pots. A bearded man in overalls waters seedlings in the background."
    exp.clear_caches()
    _, _, rep_off = exp.resolve_and_tokenize(clip, prompt, exp.ExpandConfig(enabled=True, semantic_seed=5, member_check=False))
    _, _, rep_on = exp.resolve_and_tokenize(clip, prompt, exp.ExpandConfig(enabled=True, semantic_seed=5, member_check=True))
    # Warm hit check
    _, _, rep_on_warm = exp.resolve_and_tokenize(clip, prompt, exp.ExpandConfig(enabled=True, semantic_seed=5, member_check=True))
    res = {
        "load_s": load_s,
        "host_s": round(elapsed(), 2),
        "checks": checks,
        "p0_s5_off": {"answer": rep_off.entries[0].answer, "attempts": rep_off.entries[0].attempts, "s": round(rep_off.total_candidate_seconds, 3)},
        "p0_s5_on": {"answer": rep_on.entries[0].answer, "attempts": rep_on.entries[0].attempts, "member_rejected": rep_on.entries[0].member_rejected, "score": rep_on.entries[0].member_check_score, "s": round(rep_on.total_candidate_seconds, 3)},
        "p0_s5_on_warm_hit": bool(rep_on_warm.cache_hits == 1),
        "alloc_mb": round(torch.cuda.memory_allocated() / 1e6, 1),
        "peak_mb": round(torch.cuda.max_memory_allocated() / 1e6, 1),
    }
OUT.write_text(json.dumps(res, indent=2), "utf-8")
print(json.dumps(res, indent=2))
