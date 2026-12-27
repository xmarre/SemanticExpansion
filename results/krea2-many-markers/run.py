"""Measure expansion with many markers on the real encoder, and draw the pictures of ``experiments/marked-phrases.json``.

    python run.py failures --comfy DIR --node DIR --encoder FILE --out DIR --limit SECONDS
    python run.py speed    ... (same options)
    python run.py images   ... --turbo FILE --vae FILE

The clock and its limit come from ``krea2-node-hardening/run.py``. Every row is appended to ``<out>/<part>.jsonl`` at once.
"""
import argparse
import dataclasses
import importlib.util
import json
import random
import sys
import time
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


def main():
    a = argparse.ArgumentParser()
    a.add_argument("part", choices=("failures", "speed", "images"))
    for name in ("comfy", "node", "encoder", "out"):
        a.add_argument("--" + name, required=True)
    a.add_argument("--limit", type=float, required=True)
    a.add_argument("--turbo")
    a.add_argument("--vae")
    a = a.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    clock = base.HostClock(a.limit, out / "ledger.jsonl", a.part)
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
    save("done")
    clock.close("complete")
    print("complete", clock.seconds(), "s on the host clock,", clock.images, "images")


if __name__ == "__main__":
    main()
