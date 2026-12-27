"""Measure the ``anchored`` mode of the ComfyUI node over long sequences of semantic seeds, and draw its choices.

    python run.py text   --comfy DIR --node DIR --encoder FILE --out DIR --limit SECONDS [--first FILE --share SECONDS]
    python run.py images ... --turbo FILE --vae FILE [--other FILE]

``--first`` names a Python file with ``run(clip, exp, save, seconds_left)`` that uses the same loaded encoder first.
The clock, the prompts and the scenes come from ``krea2-node-hardening/run.py``.

Anchored seeds with one exclusion list share their request. ``Tree`` keeps the encoder states of every token path, so
each path is computed once, alone and in the layout of the node. The answers are therefore the ones of the node.
"""
import argparse
import importlib.util
import json
import random
import sys
import time
from collections import OrderedDict
from pathlib import Path

HERE = Path(__file__).resolve().parent


def load_file(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


base = load_file(HERE.parent / "krea2-node-hardening" / "run.py", "node_hardening_run")
LONG = 64


def random_seeds(i: int, n: int = LONG) -> list[int]:
    """The random seeds of the first test, continued."""
    return base.random_seeds(i, n)


def tree(exp, clip):
    """A backend of the node that computes every request and every token path once."""
    import torch

    hf = exp._qwen_wrapper(clip.tokenizer)

    class States(list):
        path = ()

    class Step:
        """Stands for the language model in the one-token steps of ``generate``."""
        def __init__(self, owner, llama):
            self.owner, self.llama = owner, llama

        def __getattr__(self, name):
            return getattr(self.llama, name)

        def __call__(self, x, past_key_values=None, **kw):
            path = getattr(past_key_values, "path", None)
            if not path:
                return self.llama(x, past_key_values=past_key_values, **kw)
            return self.owner.once(path + (int(x),), lambda: self.llama(x, past_key_values=list(past_key_values), **kw))

    class Tree(exp.ComfyQwen3VLBackend):
        def __init__(self):
            super().__init__(clip, hf)
            self.plain, self.requests, self.nodes, self.computed = self.llama, OrderedDict(), 0, 0
            self.llama = Step(self, self.plain)

        def once(self, path, compute):
            known = self.requests.setdefault(path[0], {})
            self.requests.move_to_end(path[0])
            if path not in known:
                hidden, _, kv = compute()
                kv = States(kv)
                kv.path = path
                known[path] = hidden, kv
                self.nodes += 1
                self.computed += 1
                while self.nodes > 800 and len(self.requests) > 1:
                    self.nodes -= len(self.requests.popitem(last=False)[1])
            hidden, kv = known[path]
            return hidden, None, kv

        def forward_tail_with_kv(self, token_ids, prefix_kv):
            forward = super().forward_tail_with_kv
            self.llama = self.plain
            try:
                return self.once((tuple(token_ids[0].tolist()),), lambda: forward(token_ids, prefix_kv))
            finally:
                self.llama = Step(self, self.plain)

    return Tree()


def main():
    a = argparse.ArgumentParser()
    a.add_argument("part", choices=("text", "images"))
    for name in ("comfy", "node", "encoder", "out"):
        a.add_argument("--" + name, required=True)
    a.add_argument("--limit", type=float, required=True)
    a.add_argument("--first")
    a.add_argument("--share", type=float, default=0)
    a.add_argument("--turbo")
    a.add_argument("--vae")
    a.add_argument("--other", help="JSON file with wish, exclusion and one_branch: draw fixed_8 with this request instead of the second anchored set")
    a = a.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    clock = base.HostClock(a.limit, out / "ledger.jsonl", a.part)
    sys.path.insert(0, a.comfy)

    def writer(name):
        sink = (out / name).open("a")

        def save(kind, **row):
            sink.write(json.dumps({"kind": kind, "host_seconds": round(clock.seconds(), 2), **row}, ensure_ascii=False) + "\n")
            sink.flush()
        return save

    save = writer(f"{a.part}.jsonl")
    import torch
    import comfy.sd

    exp, nodes = base.load_node(a.node)

    def timed(fn):
        torch.cuda.synchronize()
        t = time.perf_counter()
        r = fn()
        torch.cuda.synchronize()
        return r, round(time.perf_counter() - t, 4)

    def choose(text, semantic_seed, mode, draw_seed=exp.DEFAULT_DRAW_SEED, **kw):
        cfg = exp.ExpandConfig(enabled=True, semantic_seed=semantic_seed, pool_mode=mode, draw_seed=draw_seed)
        (_, _, rep), s = timed(lambda: exp.resolve_and_tokenize(clip, text, cfg, **kw))
        return [[e.slot, e.answer] for e in rep.entries], s

    with torch.inference_mode():
        clip, s = timed(lambda: comfy.sd.load_clip([a.encoder], clip_type=comfy.sd.CLIPType.KREA2))
        clip.encode_from_tokens_scheduled(clip.tokenize("warm up"))
        save("load", what="encoder", seconds=s)
        if a.part == "text":
            if a.first:
                end = clock.seconds() + a.share
                load_file(a.first, "first_part").run(clip, exp, writer("first.jsonl"), lambda: end - clock.seconds())
                save("first part done")
            measure(a, clock, save, exp, clip, choose)
        else:
            draw(a, clock, save, exp, nodes, clip, timed, out)
    save("done")
    clock.close("complete")
    print("complete", clock.seconds(), "s on the host clock,", clock.images, "images")


def measure(a, clock, save, exp, clip, choose):
    prompts = list(base.saved_prompts())
    backend = tree(exp, clip)
    memory = dict(prefix_cache=exp.PrefixKVCache(), pool_cache=exp.PoolCache(max_entries=100000), backend_factory=lambda *_: backend)

    def sequence(kind, mode, name, seeds, text, draw_seed, **row):
        before, start, drawn = backend.computed, clock.seconds(), {}
        for semantic_seed in sorted(seeds, key=lambda s: s % 8) if mode == "anchored" else seeds:
            drawn[semantic_seed] = choose(text, semantic_seed, mode, draw_seed, **memory)[0]
        save(kind, mode=mode, seeds=name, semantic_seeds=seeds, entries=[drawn[s] for s in seeds],
             computed=backend.computed - before, took=round(clock.seconds() - start, 2), **row)

    order = random.Random("anchored-order").sample(range(len(prompts)), len(prompts))
    for i in order[:4]:  # time of the node itself: nothing known, then the next random seeds
        p = prompts[i]
        for mode in ("anchored", "independent_blocks"):
            exp.clear_caches()
            for k, semantic_seed in enumerate(random_seeds(i)[:3]):
                e, s = choose(p["text"], semantic_seed, mode, p["draw_seed"])
                save("time", prompt=i, mode=mode, use=k, semantic_seed=semantic_seed, slot=e[0][0], answer=e[0][1], seconds=s)
    # Every round is complete for all prompts before the next one starts.
    counted = list(range(LONG))
    for i in order:
        p = prompts[i]
        sequence("sequence", "anchored", "counted", counted, p["text"], p["draw_seed"], prompt=i)
        sequence("sequence", "independent_blocks", "counted", counted[:32], p["text"], p["draw_seed"], prompt=i)
    for i, text in enumerate(base.SCENES):  # two markers take their names from one seed
        sequence("two markers", "anchored", "counted", counted, text, exp.DEFAULT_DRAW_SEED, scene=i)
    for i in order:
        sequence("sequence", "anchored", "random", random_seeds(i), prompts[i]["text"], prompts[i]["draw_seed"], prompt=i)
    for i in order:
        sequence("sequence", "independent_blocks", "counted", counted[32:], prompts[i]["text"], prompts[i]["draw_seed"], prompt=i)


def image_seed(scene: int, diffusion: int, k: int) -> int:
    return random.Random(f"anchored-image-{scene}-{diffusion}-{k}").randrange(8, 1 << 50)


# The missing cells of the large-image test: scene, changed inputs. All other inputs are the ones of the saved images.
LARGE = [
    (0, dict(steps=12, composition_lock_sigma=0.60)),
    (0, dict(steps=8, composition_lock_sigma=0.60, first_stage_steps=4, restart_stage_steps=4)),
    (0, dict(steps=8, composition_lock_sigma=0.66)),
    (0, dict(steps=8, composition_lock_sigma=0.60, restart_noise="independent")),
    (2, dict(steps=8, composition_lock_sigma=0.60, first_stage_steps=4, restart_stage_steps=4)),
    (0, dict(steps=8, composition_lock_sigma=0.60, planner_megapixels=1.05)),
]


def other_request(exp, arm):
    """Give the node another request. Used only in this process, after the choices of the first set."""
    import functools
    exp.clear_caches()
    exp.ExpandConfig = functools.partial(exp.ExpandConfig, wish=arm["wish"], exclusion_template=arm.get("exclusion", exp.DEFAULT_EXCLUSION))
    if arm.get("one_branch"):
        arms = load_file(HERE.parent / "krea2-candidate-instructions" / "arms.py", "instruction_arms")
        exp.ComfyQwen3VLBackend = arms.one_branch_backend(exp)


def draw(a, clock, save, exp, nodes, clip, timed, out):
    import logging
    import numpy as np
    import torch
    import comfy.sample
    import comfy.samplers
    import comfy.sd
    import comfy.utils
    from PIL import Image

    pictures = out / "images"
    pictures.mkdir(exist_ok=True)
    encoder = nodes.Krea2SemanticTextEncode()

    def encode(text, semantic_seed=0, on=True, mode="anchored"):
        r = encoder.encode(clip, text, "", True, True, "all", "none", "", semantic_expand=on, semantic_seed=semantic_seed,
                           expand_pool_mode=mode)
        r = r["result"] if isinstance(r, dict) else r
        return r[0], [e["answer"] for e in json.loads(r[2]).get("semantic_expansion", {}).get("entries", [])]

    conds, plain = {}, {}
    for i, text in enumerate(base.SCENES):
        plain[i] = encode(text.replace("[[", "").replace("]]", ""), on=False)[0]
    plan = [("anchored0", "anchored"), ("other", "fixed_8") if a.other else ("anchored1", "anchored")]
    for k, (name, mode) in enumerate(plan):
        if name == "other":
            other_request(exp, json.loads(Path(a.other).read_text("utf-8")))
        for i, text in enumerate(base.SCENES):
            for d in range(4):
                semantic_seed = d if mode == "fixed_8" else image_seed(i, d, k)
                (c, answers), s = timed(lambda: encode(text, semantic_seed, mode=mode))
                conds[i, d, name] = c, answers, semantic_seed
                save("encoded", set=name, scene=i, semantic_seed=semantic_seed, answers=answers, seconds=s)
    (vae, turbo), s = timed(lambda: (
        comfy.sd.VAE(sd=comfy.utils.load_torch_file(a.vae)), comfy.sd.load_diffusion_model(a.turbo)))
    save("load", what="transformer and VAE", seconds=s)

    def write(name, latent, count=1, **row):
        pixels = vae.decode(latent)
        pixels = pixels.reshape(-1, *pixels.shape[-3:])[0]
        Image.fromarray((pixels.float().cpu().numpy() * 255).clip(0, 255).round().astype(np.uint8)).save(pictures / name)
        clock.images += count
        save("image", file=name, size=list(pixels.shape[:2]), **row)

    def negative(c):
        return [[torch.zeros_like(c[0][0]), {k: v for k, v in c[0][1].items() if k != "pooled_output"}]]

    def small(name):
        for d in range(4):
            for i in range(len(base.SCENES)):
                c, answers, semantic_seed = conds[i, d, name]
                latent = comfy.sample.fix_empty_latent_channels(turbo, torch.zeros(1, 16, 128, 128))
                noise = comfy.sample.prepare_noise(latent, 2200 + d)
                x, s = timed(lambda: comfy.sample.sample(turbo, noise, 8, 1.0, "euler", "simple", c, negative(c), latent,
                                                         seed=2200 + d, disable_pbar=True))
                write(f"s{i}-d{d}-{name}.png", x, scene=i, diffusion_seed=2200 + d, semantic_seed=semantic_seed,
                      answers=answers, seconds=s)

    class Lines(logging.Handler):
        def emit(self, record):
            if "resolution stage" in record.getMessage():
                save("log", text=record.getMessage())

    small(plan[0][0])
    core = importlib.import_module("slrd_node.slrd_core")
    sampling = turbo.get_model_object("model_sampling")
    for steps in (8, 12):
        sigmas = comfy.samplers.calculate_sigmas(sampling, "simple", steps).tolist()
        save("sigmas", steps=steps, sigmas=sigmas, locked={str(x): core.full_lock_prefix_length(sigmas, x) for x in (0.60, 0.65, 0.66)})
    node = importlib.import_module("slrd_node.nodes")
    for name in ("slrd_node", "root"):
        logging.getLogger(None if name == "root" else name).setLevel(logging.INFO)
    logging.getLogger().addHandler(Lines(logging.INFO))
    for n, (i, changed) in enumerate(LARGE):
        inputs = {"planner_megapixels": 1.0, **changed}
        megapixels = inputs.pop("planner_megapixels")
        r, s = timed(lambda: node.Krea2TurboFlowAlignedRegenerate().sample(
            turbo, plain[i], negative(plain[i]), {"samples": torch.zeros(1, 16, 256, 256)}, 2201, megapixels, 0.0, 0.0, **inputs))
        write(f"large{n + 1}.png", r[0]["samples"], scene=i, diffusion_seed=2201, inputs=changed, seconds=s)
        write(f"large{n + 1}-planner.png", r[1]["samples"], count=0, scene=i)
    small(plan[1][0])


if __name__ == "__main__":
    main()
