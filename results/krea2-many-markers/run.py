"""Measure expansion with many markers on the real encoder, and draw the pictures of ``experiments/marked-phrases.json``.

    python run.py failures --comfy DIR --node DIR --encoder FILE --out DIR --limit SECONDS
    python run.py speed    ... (same options)
    python run.py images   ... --turbo FILE --vae FILE
    python run.py all      ... --turbo FILE --vae FILE --account SECONDS
    python run.py summary  --out DIR

``all`` measures the speed and then draws the pictures. It starts only on an idle GPU, continues after a stop with what is
missing, and never spends more than ``--account`` seconds over all runs with the same ``--out``. It ends with a summary and with
``blind.zip``, which holds the pictures under neutral names; ``key.json`` next to it holds the key.

The clock and its limit come from ``krea2-node-hardening/run.py``. Every row is appended to ``<out>/<part>.jsonl`` at once.
"""
import argparse
import collections
import dataclasses
import hashlib
import importlib.util
import json
import random
import secrets
import statistics
import subprocess
import sys
import time
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("node_hardening_run", HERE.parent / "krea2-node-hardening" / "run.py")
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)
PLAN = json.loads((HERE.parents[1] / "experiments" / "marked-phrases.json").read_text("utf-8"))
SCENES = {s["id"]: s for s in PLAN["scenes"]}


def random_seeds(scene: str, n: int) -> list[int]:
    return [random.Random(f"many-markers-{scene}-{k}").randrange(8, 1 << 50) for k in range(n)]


def first_marks(text: str, keep: int) -> str:
    """``text`` with only the first ``keep`` phrases marked."""
    parts = text.split("[[")
    return "[[".join(parts[: keep + 1]) + "".join(p.replace("]]", "", 1) for p in parts[keep + 1:])


def failures(exp, clip, save, timed):
    """How often a first answer is unusable, what it holds, and what each way to recover gives."""
    import torch

    hf = exp._qwen_wrapper(clip.tokenizer)
    calls = []

    class Recorder(exp.ComfyQwen3VLBackend):
        def generate_rows(self, prefix_kv, rows, cfg):
            got = super().generate_rows(prefix_kv, rows, cfg)
            if cfg.heat:
                calls.append((self, prefix_kv, rows, got))
            return got

    def raw(g):
        return {"text": g["text"], "ids": g["ids"], "raw": hf.decode(g["ids"])}

    bad, first = [], {}
    for name, scene in SCENES.items():
        for mode, seed in (("fixed_8", 7), *(("anchored", s) for s in random_seeds(name, 8))):
            calls.clear()
            torch.cuda.reset_peak_memory_stats()
            held = torch.cuda.memory_allocated()
            # Without new draws every call with noise holds only first answers.
            (_, _, rep), sec = timed(lambda: exp.resolve_and_tokenize(
                clip, scene["prompt"], exp.ExpandConfig(enabled=True, semantic_seed=seed, pool_mode=mode, recovery_draws=0),
                backend_factory=lambda c, t: Recorder(c, t)))
            rows = [(b, kv, r, g) for b, kv, rr, gg in calls
                    for r, g in zip(rr, gg)]
            first.setdefault(name, calls[0])
            for b, kv, r, g in rows:
                if g["text"] == exp.UNFINISHED:
                    bad.append((name, mode, seed, b, kv, r, g))
            save("draws", scene=name, mode=mode, semantic_seed=seed, seconds=sec, calls=len(calls),
                 passes=sum(c[3][0]["passes"] for c in calls), rows=[len(c[2]) for c in calls],
                 peak=torch.cuda.max_memory_allocated() - held, held=held,
                 answers=[[r[1], r[2], g["text"], len(g["ids"])] for _, _, r, g in rows])
    for at in range(0, len(bad), 16):
        part = bad[at:at + 16]
        b, kv = part[0][3], part[0][4]
        rows, cfg = [p[5] for p in part], exp.ExpandConfig(enabled=True)
        longer = b.generate_rows(kv, rows, dataclasses.replace(cfg, answer_tokens=32))
        rest = b.generate_rows(kv, [((*r[0], *p[6]["ids"]), *r[1:]) for r, p in zip(rows, part)],
                               dataclasses.replace(cfg, answer_tokens=24, heat=0.0))
        likely = b.generate_rows(kv, rows, dataclasses.replace(cfg, heat=0.0))
        redraws = [b.generate_rows(kv, [(*r[:3], exp.retry_draw_seed(r[3], a)) for r in rows], cfg) for a in (1, 2, 3)]
        for k, (name, mode, seed, _, _, r, g) in enumerate(part):
            save("failure", scene=name, mode=mode, semantic_seed=seed, phrase=r[1], slot=r[2], cut=raw(g), longer=raw(longer[k]),
                 rest=raw(rest[k]), likely=raw(likely[k]), redraws=[raw(x[k]) for x in redraws])
    # Layout: the first group against single rows, against other company and against a smaller group.
    for name, (b, kv, rows, got) in first.items():
        cfg = exp.ExpandConfig(enabled=True)
        single, one_s = timed(lambda: [b.generate(kv, *r, cfg) for r in rows])
        again, group_s = timed(lambda: b.generate_rows(kv, rows, cfg))
        other = next(v for k, v in first.items() if k != name)[2]
        mixed = b.generate_rows(kv, [*rows[:8], *other[8:16]], cfg)[:8]
        moved = b.generate_rows(kv, rows[::-1], cfg)[::-1]
        small = b.generate_rows(kv, rows[:5], cfg)
        logs = lambda x: x.get("token_log_probs")
        same = lambda x, y: [sum(p["ids"] == q["ids"] for p, q in zip(x, y)), sum(logs(p) == logs(q) for p, q in zip(x, y)), len(y)]
        save("layout", scene=name, tails=[len(r[0]) for r in rows], other_tails=[len(r[0]) for r in other],
             single=[g["text"] for g in single], grouped=[g["text"] for g in got], single_seconds=one_s, group_seconds=group_s,
             equal_answers_and_scores={"single": same(got, single), "again": same(got, again), "other company": same(got, mixed),
                                       "other place": same(got, moved), "five rows": same(got, small)})


def speed(exp, clip, save, timed):
    """Latency, memory, passes and answers at several marker counts, with the finished node functions."""
    import torch

    def resolve(text, seed, mode="anchored", **kw):
        torch.cuda.reset_peak_memory_stats()
        held = torch.cuda.memory_allocated()
        cfg = exp.ExpandConfig(enabled=True, semantic_seed=seed, pool_mode=mode, **kw)
        (tokens, _, rep), sec = timed(lambda: exp.resolve_and_tokenize(clip, text, cfg))
        return tokens, rep.to_dict(), {"seconds": sec, "peak": torch.cuda.max_memory_allocated() - held,
                                       "retained": torch.cuda.memory_allocated() - held}

    def short(report):
        return {k: report[k] for k in ("markers", "encoder_passes", "cache_hits", "initially_unusable", "recovered", "unexpanded",
                                       "text_rows", "warnings")}

    def answers(report):
        return [[e["phrase"], e["slot"], e["answer"], len(e["answer_ids"]), e["recovery_method"], e["attempts"],
                 [x["answer"] for x in e["attempt_log"] if x["result"] in ("unfinished", "unsafe", "empty")]] for e in report["entries"]]

    text = SCENES["garden"]["prompt"] + " " + SCENES["market"]["prompt"]
    resolve(first_marks(text, 1), 1)
    for count in (1, 4, 5, 8, 16, 32, 51):
        prompt = first_marks(text, count)
        seeds = random_seeds("speed", 4)
        for mode in ("anchored", "fixed_8"):
            exp.clear_caches()
            for use, seed in (("cold", seeds[0]), ("same seed", seeds[0]), *(("new seed", s) for s in seeds[1:])):
                tokens, rep, cost = resolve(prompt, seed, mode)
                save("speed", count=count, mode=mode, use=use, semantic_seed=seed, **cost, **short(rep))
        _, s = timed(lambda: clip.encode_from_tokens_scheduled(tokens))
        save("encode", count=count, seconds=s)
    # The same answers after an empty cache, other seeds first, and an evicted pool.
    prompt = SCENES["study"]["prompt"]
    first = {seed: answers(resolve(prompt, seed)[1]) for seed in random_seeds("study", 4)}
    exp.clear_caches()
    small = exp.PoolCache(max_entries=1)
    for seed in reversed(first):
        got = answers(resolve(prompt, seed)[1])
        cfg = exp.ExpandConfig(enabled=True, semantic_seed=seed, pool_mode="anchored")
        evicted = answers(exp.resolve_and_tokenize(clip, prompt, cfg, pool_cache=small)[2].to_dict())
        save("repeat", semantic_seed=seed, same=got == first[seed], same_evicted=evicted == first[seed])
    # Group against single rows with the shared prompt rows, and the time of one group.
    calls = []

    class Recorder(exp.ComfyQwen3VLBackend):
        def generate_rows(self, *args):
            calls.append((self, args))
            return super().generate_rows(*args)

    for name, scene in SCENES.items():
        calls.clear()
        cfg = exp.ExpandConfig(enabled=True)
        exp.resolve_and_tokenize(clip, scene["prompt"], cfg, pool_cache=exp.PoolCache(), backend_factory=Recorder)
        b, args = calls[0]
        got, group = timed(lambda: b.generate_rows(*args))
        one, single = timed(lambda: [b.generate(args[0], *r, args[2]) for r in args[1]])
        save("layout", scene=name, rows=len(one), same=sum(x["ids"] == y["ids"] for x, y in zip(got, one)), group_seconds=group,
             single_seconds=single, passes=got[0]["passes"])
    # Names over many seeds for each scene.
    for name, scene in SCENES.items():
        for mode, seeds in (("anchored", [*scene["semantic_seeds"], *random_seeds(name, 10)]), ("fixed_8", range(8))):
            for seed in seeds:
                _, rep, cost = resolve(scene["prompt"], seed, mode)
                save("names", scene=name, mode=mode, semantic_seed=seed, **cost, **short(rep), answers=answers(rep))


def images(a, exp, nodes, clip, save, timed, clock, out):
    """The pictures of the plan. All names are computed and stored before the first picture."""
    import numpy as np
    import torch
    import comfy.sample
    import comfy.sd
    import comfy.utils
    from PIL import Image

    pictures = out / "images"
    pictures.mkdir(exist_ok=True)
    todo = [(d, name, arm, k) for d, name, arm, k in picture_list() if not (pictures / file_name(name, d, arm, k)).exists()]
    if not todo:
        return
    hf = exp._qwen_wrapper(clip.tokenizer)
    prefix, suffix = exp.effective_template(clip.tokenizer)
    encode = lambda ids: clip.encode_from_tokens_scheduled({exp.TOKENIZER_KEY: [[(int(t), 1.0) for t in ids]]})
    conds = {}
    for name, scene in SCENES.items():
        text = scene["prompt"]
        plain = first_marks(text, 0)
        conds[name, "plain", None] = clip.encode_from_tokens_scheduled(clip.tokenize(plain))
        for k, seed in enumerate(scene["semantic_seeds"]):
            cfg = exp.ExpandConfig(enabled=True, semantic_seed=seed, pool_mode=PLAN["pool_mode"])
            tokens, expanded, rep = exp.resolve_and_tokenize(clip, text, cfg)
            conds[name, "all", k] = clip.encode_from_tokens_scheduled(tokens)
            save("names", scene=name, arm="all", semantic_seed=seed, text=expanded, report=rep.to_dict())
            if k == 0:
                markers = exp.parse_markers(text).markers
                chosen = [(e.raw_answer, e.answer_ids) if e.index < 4 and not e.falls_back else None for e in rep.entries]
                ids, expanded, *_ = exp._splice_tokens_direct(hf, prefix, suffix, plain, markers, chosen)
                conds[name, "first-four", 0] = encode(ids)
                save("names", scene=name, arm="first-four", semantic_seed=seed, text=expanded, names=[c and c[0] for c in chosen])
    (vae, turbo), s = timed(lambda: (
        comfy.sd.VAE(sd=comfy.utils.load_torch_file(a.vae)), comfy.sd.load_diffusion_model(a.turbo)))
    save("load", what="transformer and VAE", seconds=s)
    width, height = PLAN["width"], PLAN["height"]
    for d, name, arm, k in todo:
        c = conds[name, arm, k]
        negative = [[torch.zeros_like(c[0][0]), {x: y for x, y in c[0][1].items() if x != "pooled_output"}]]
        latent = comfy.sample.fix_empty_latent_channels(turbo, torch.zeros(1, 16, height // 8, width // 8))
        noise = comfy.sample.prepare_noise(latent, d)
        x, s = timed(lambda: comfy.sample.sample(turbo, noise, PLAN["steps"], 1.0, "euler", "simple", c, negative, latent,
                                                 seed=d, disable_pbar=True))
        pixels = vae.decode(x)
        pixels = pixels.reshape(-1, *pixels.shape[-3:])[0]
        file = file_name(name, d, arm, k)
        partial = pictures / (file + ".part")
        Image.fromarray((pixels.float().cpu().numpy() * 255).clip(0, 255).round().astype(np.uint8)).save(partial, format="PNG")
        partial.rename(pictures / file)
        clock.images += 1
        save("image", file=file, size=list(pixels.shape[:2]), scene=name, arm=arm, choice=k, diffusion_seed=d, seconds=s)


def picture_list():
    for d in PLAN["evaluation"]["image_seeds"]:
        for arm, k in (("plain", None), ("all", 0), ("first-four", 0), ("all", 1)):
            for name in SCENES:
                yield d, name, arm, k


def file_name(name, d, arm, k):
    return f"{name}-{d}-{arm}{'' if k is None else k}.png"


def blind_zip(out: Path):
    """The pictures under neutral names, with the key in a separate file. A repeated call keeps the names."""
    file = out / "key.json"
    key = json.loads(file.read_text("utf-8")) if file.exists() else {}
    for picture in sorted((out / "images").glob("*.png")):
        key.setdefault(picture.name, secrets.token_hex(4) + ".png")
    file.write_text(json.dumps(key, indent=1), "utf-8")
    with zipfile.ZipFile(out / "blind.zip", "w") as z:
        for picture, neutral in sorted(key.items(), key=lambda x: x[1]):
            z.write(out / "images" / picture, neutral)
    print("blind.zip:", len(key), "pictures, sha256", hashlib.sha256((out / "blind.zip").read_bytes()).hexdigest())


def rows(file: Path):
    return [json.loads(x) for x in file.read_text("utf-8").splitlines()] if file.exists() else []


def spent(ledger: Path) -> float:
    """Host seconds of all runs in the ledger. A run without an end counts with its full limit."""
    runs = {}
    for r in rows(ledger):
        runs[r["host_start_ms"]] = r["limit"] if r["state"] == "started" else r["host_seconds"]
    return sum(runs.values())


def require_idle_gpu():
    for _ in range(3):
        try:
            text = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.free", "--format=csv,noheader,nounits"],
                                  capture_output=True, text=True, check=True, timeout=20).stdout
            use, free = (int(x) for x in text.splitlines()[0].split(","))
        except (OSError, subprocess.SubprocessError, ValueError, IndexError) as e:
            sys.exit(f"the GPU use cannot be read ({type(e).__name__}); nothing was loaded")
        if use >= 20 or free < 48000:
            sys.exit(f"the GPU is in use ({use} %, {free} MiB free); nothing was loaded")
        time.sleep(2)


def summary(out: Path):
    data = rows(out / "all.jsonl") or rows(out / "speed.jsonl")
    end = next((i for i, r in enumerate(data) if r["kind"] == "speed done"), len(data))  # the measurement without an interruption
    start = max((i for i, r in enumerate(data[:end]) if r["kind"] == "load"), default=0)
    data = data[start:end]
    groups = collections.defaultdict(list)
    for r in data:
        if r["kind"] == "speed":
            groups[r["count"], r["mode"], r["use"]].append(r)
        elif r["kind"] in ("encode", "repeat", "layout"):
            print(json.dumps({k: v for k, v in r.items() if k != "host_seconds"}))
    print("count mode use | seconds | passes | peak MB | retained MB | unusable recovered unexpanded")
    for (count, mode, use), g in groups.items():
        print(count, mode, use, "|", " ".join(f"{r['seconds']:.2f}" for r in g), "|", " ".join(str(r["encoder_passes"]) for r in g), "|",
              round(max(r["peak"] for r in g) / 1e6), "|", round(max(r["retained"] for r in g) / 1e6), "|",
              *(sum(r[k] for r in g) for k in ("initially_unusable", "recovered", "unexpanded")))
    groups = collections.defaultdict(list)
    for r in data:
        if r["kind"] == "names":
            groups[r["scene"], r["mode"]].append(r)
    for (scene, mode), g in groups.items():
        named = [a for r in g for a in r["answers"] if a[2]]
        kinds = collections.defaultdict(list)
        for a in named:
            kinds[a[0]].append(a[2].casefold())
        twice = sum(sum(n - 1 for n in collections.Counter(a[2].casefold() for a in r["answers"] if a[2]).values()) for r in g)
        print(scene, mode, len(g), "seeds |", sum(r["markers"] for r in g), "markers, unusable", sum(r["initially_unusable"] for r in g),
              "recovered", sum(r["recovered"] for r in g), "unexpanded", sum(r["unexpanded"] for r in g), "| different names per phrase",
              round(statistics.mean(len(set(v)) for v in kinds.values()), 1), "| name used twice in one prompt", twice,
              "| lengths", dict(sorted(collections.Counter(a[3] for a in named).items())), "| seconds, median",
              round(statistics.median(r["seconds"] for r in g), 2))
        print("  repaired:", "; ".join(sorted({f"{a[0]}: {a[6]} > {a[2]} ({a[4]})" for r in g for a in r["answers"] if a[4]})))
    for part in ("speed", "images", "all"):
        file = out / f"{part}.jsonl"
        if file.exists():
            print(file.name, hashlib.sha256(file.read_bytes()).hexdigest())
    print("account:", round(spent(out / "ledger.jsonl"), 1), "s,", len(list((out / "images").glob("*.png"))), "pictures")


def main():
    a = argparse.ArgumentParser()
    a.add_argument("part", choices=("failures", "speed", "images", "all", "summary"))
    a.add_argument("--out", required=True)
    for name in ("comfy", "node", "encoder"):
        a.add_argument("--" + name)
    a.add_argument("--limit", type=float)
    a.add_argument("--account", type=float)
    a.add_argument("--turbo")
    a.add_argument("--vae")
    a, parser = a.parse_args(), a
    out = Path(a.out)
    if a.part == "summary":
        return summary(out)
    needed = ["comfy", "node", "encoder", "limit"] + {"images": ["turbo", "vae"], "all": ["turbo", "vae", "account"]}.get(a.part, [])
    if missing := [x for x in needed if getattr(a, x) is None]:
        parser.error("missing: " + ", ".join(missing))
    if files := [x for x in (a.comfy, a.node, a.encoder, a.turbo, a.vae) if x and not Path(x).exists()]:
        parser.error("not found: " + ", ".join(files))
    out.mkdir(parents=True, exist_ok=True)
    ledger = out / "ledger.jsonl"
    if a.account is not None:
        a.limit = min(a.limit, a.account - spent(ledger))
        if a.limit < 60:
            sys.exit(f"{a.limit:.0f} s of the account are left; nothing was loaded")
    if a.part == "all":
        require_idle_gpu()
    clock = base.HostClock(a.limit, ledger, a.part)
    with ledger.open("a", encoding="utf-8") as f:
        f.write(json.dumps({"part": a.part, "state": "started", "host_start_ms": clock.first, "limit": a.limit}) + "\n")
    sys.path.insert(0, a.comfy)
    sink = (out / f"{a.part}.jsonl").open("a", encoding="utf-8")

    def save(kind, **row):
        sink.write(json.dumps({"kind": kind, "host_seconds": round(clock.seconds(), 2), **row}, ensure_ascii=False) + "\n")
        sink.flush()

    import torch
    import comfy.sd

    exp, nodes = base.load_node(a.node)

    def timed(fn):
        torch.cuda.synchronize()
        t = time.perf_counter()
        r = fn()
        torch.cuda.synchronize()
        return r, round(time.perf_counter() - t, 4)

    with torch.inference_mode():
        clip, s = timed(lambda: comfy.sd.load_clip([a.encoder], clip_type=comfy.sd.CLIPType.KREA2))
        _, w = timed(lambda: clip.encode_from_tokens_scheduled(clip.tokenize("warm up")))
        save("load", what="encoder", seconds=[s, w], torch=torch.__version__)
        if a.part == "failures":
            failures(exp, clip, save, timed)
        elif a.part == "speed":
            speed(exp, clip, save, timed)
        elif a.part == "images":
            images(a, exp, nodes, clip, save, timed, clock, out)
        else:
            if not any(r["kind"] == "speed done" for r in rows(out / "all.jsonl")):
                speed(exp, clip, save, timed)
                save("speed done")
            exp.clear_caches()
            images(a, exp, nodes, clip, save, timed, clock, out)
    save("done")
    clock.close("complete")
    print("complete", clock.seconds(), "s on the host clock,", clock.images, "images")
    if a.part == "all":
        sink.close()
        summary(out)
        blind_zip(out)


if __name__ == "__main__":
    main()
