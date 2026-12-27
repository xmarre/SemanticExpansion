"""D2b (4 Turbo images, hard host limit 180 s): 1.05 MP single-stage (1024->2048) with steps=12, lock=0.60 (release 0.513)."""
import os
import atexit, importlib, json, subprocess, sys, threading, time, types
from pathlib import Path
import numpy as np, torch
from PIL import Image

COMFY_ROOT = Path(os.path.expanduser("~/ComfyUI"))
NODE_ROOT = Path(os.path.expanduser("~/semantic-expansion-runs/slrd-stack-test"))
OUT_DIR = Path(os.path.expanduser("~/semantic-expansion-runs/cycle3-eval/stage_d2b"))
ENCODER_PATH = os.path.expanduser("~/ComfyUI/models/text_encoders/qwen3vl_4b_fp8_scaled.safetensors")
TURBO_PATH = os.path.expanduser("~/ComfyUI/models/unet/krea2_turbo_bf16.safetensors")
VAE_PATH = os.path.expanduser("~/ComfyUI/models/vae/qwen_image_vae.safetensors")
TICK = "$ErrorActionPreference='Stop'; for($i=0;$i -lt 600;$i++){[Console]::Out.WriteLine([DateTimeOffset]::UtcNow.ToUnixTimeMilliseconds()); [Console]::Out.Flush(); Start-Sleep -Milliseconds 500}"

class HostClock:
    def __init__(self, limit_s):
        self.limit_s = limit_s; self.first = self.last = None
        self.proc = subprocess.Popen(["/mnt/c/Windows/System32/WindowsPowerShell/v1.0/powershell.exe", "-NoProfile", "-Command", TICK], stdout=subprocess.PIPE, stdin=subprocess.DEVNULL, text=True)
        atexit.register(lambda: self.proc.kill())
        threading.Thread(target=self._read, daemon=True).start()
        t0 = time.monotonic()
        while self.first is None:
            if time.monotonic() - t0 > 20: raise SystemExit("no host clock")
            time.sleep(0.05)
    def _read(self):
        for line in self.proc.stdout:
            if line.strip().isdigit():
                self.last = int(line)
                if self.first is None: self.first = self.last
    def elapsed(self): return 0.0 if self.first is None or self.last is None else (self.last - self.first) / 1000.0

def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    clock = HostClock(180.0)
    sys.path.insert(0, str(COMFY_ROOT))
    pkg = types.ModuleType("slrd_node"); pkg.__path__ = [str(NODE_ROOT)]; sys.modules["slrd_node"] = pkg
    slrd_nodes = importlib.import_module("slrd_node.nodes")
    import comfy.sd, comfy.utils, comfy.samplers
    clip = comfy.sd.load_clip([ENCODER_PATH], clip_type=comfy.sd.CLIPType.KREA2)
    clip.encode_from_tokens_scheduled(clip.tokenize("warm up"))
    vae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(VAE_PATH))
    turbo = comfy.sd.load_diffusion_model(TURBO_PATH)
    SCENES = {
        "s0": "Late afternoon light on a stone terrace. In a clay pot grows a flowering shrub, and on the low wall beside it sits a small bird. Exactly one blue watering can stands on the floor, and an old man in a straw hat sleeps in a chair in the background.",
        "sG": "Sharp daylight portrait of a middle-aged woman in a finely striped blue-and-white linen shirt standing in front of an old red brick wall with dark wrought-iron window railings and wooden louvered shutters. Crisp eyes, hair strands, clean edges, natural photography.",
    }
    neg = lambda c: [[torch.zeros_like(c[0][0]), {k: v for k, v in c[0][1].items() if k != "pooled_output"}]]
    node = slrd_nodes.Krea2TurboFlowAlignedRegenerate()
    rows = []
    with torch.inference_mode():
        conds = {k: clip.encode_from_tokens_scheduled(clip.tokenize(v)) for k, v in SCENES.items()}
        for sk in ("s0", "sG"):
            for seed in (2201, 2202):
                jid = f"{sk}_d{seed}_105mp_12s_060"
                t0 = time.perf_counter()
                res = node.sample(turbo, conds[sk], neg(conds[sk]), {"samples": torch.zeros(1, 16, 256, 256)}, seed, 1.05, 0.0, 0.0, steps=12, composition_lock_sigma=0.60)
                dt = time.perf_counter() - t0
                pix = vae.decode(res[0]["samples"]).reshape(-1, 2048, 2048, 3)[0]
                fp = OUT_DIR / f"{jid}.png"
                Image.fromarray((pix.float().cpu().numpy() * 255.0).clip(0, 255).round().astype(np.uint8)).save(fp)
                rows.append({"id": jid, "file": str(fp), "scene": sk, "seed": seed, "seconds": round(dt, 3), "host_s": round(clock.elapsed(), 2)})
                print(f"[D2b] {jid} {dt:.2f}s (host={clock.elapsed():.1f}s)", flush=True)
    (OUT_DIR / "d2b.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    print(f"DONE D2b: 4 images in {clock.elapsed():.1f}s")

if __name__ == "__main__":
    main()
