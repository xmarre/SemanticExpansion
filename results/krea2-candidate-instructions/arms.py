"""Draw the names of all arms in ``experiments/candidate-instructions.json`` with the ComfyUI node's own functions.

``run(clip, exp, save, seconds_left)`` is called by the runner that holds the loaded encoder. ``exp`` is the node module
``krea2_semantic_expand``. All arms of one prompt are finished before the next prompt starts.
"""
import json
from pathlib import Path

import numpy as np
import torch

PLAN = json.loads((Path(__file__).resolve().parents[2] / "experiments" / "candidate-instructions.json").read_text("utf-8"))


def one_branch_backend(exp):
    """The node's sampler, but every token after the first one that is not the strongest is the strongest."""

    class OneBranch(exp.ComfyQwen3VLBackend):
        @torch.inference_mode()
        def generate(self, prefix_kv, tail_ids, phrase, slot_idx, draw_seed, cfg):
            noise = exp.gumbel_row(draw_seed, slot_idx, self.vocab_size).to(self.device)
            moved = exp._prompt_shift(phrase, self.vocab_size)
            x = torch.tensor([list(tail_ids)], device=self.device)
            tokens, logs, tops = [], [], []
            done = branched = False
            with exp._device_ctx(self.device), exp._quantized_ctx(self.te, self.device):
                hidden, _, kv = self.forward_tail_with_kv(x, list(prefix_kv))
                for k in range(cfg.answer_tokens + 1):
                    logits = self.transformer.logits(hidden)[:, -1].float()
                    allowed = self.use if k == 0 else self.use.index_fill(0, self.ends, True)
                    values, which = logits.masked_fill(~allowed, -torch.inf).log_softmax(-1).topk(
                        min(cfg.candidates, self.vocab_size), -1)
                    best = 0
                    if cfg.heat and not branched:
                        scores = values / cfg.heat + noise[(which + moved + 7919 * k) % self.vocab_size]
                        best = int(scores.masked_fill(values < values[:, :1] + float(np.log(cfg.gate)), -torch.inf).argmax(-1))
                        branched = best != 0
                    token = int(which[0, best])
                    tokens.append(token)
                    logs.append(float(values[0, best]))
                    tops.append(float(values[0, 0]))
                    text_so_far = any(t not in self._break_set for t in tokens)
                    if token in self._stop_set or token in self._break_set and text_so_far:
                        done = True
                        break
                    if k < cfg.answer_tokens:
                        hidden, _, kv = self.llama(torch.tensor([[token]], device=self.device), attention_mask=None,
                                                   past_key_values=kv, final_layer_norm_intermediate=True)
            out = exp._extract_single_line(self.hf_tok, tokens, logs, tops, done, self._stop_set, self._break_set)
            return {**out, "seconds": 0.0}

    return OneBranch


def answers(places: int = PLAN["places"]) -> int:
    return len(PLAN["prompts"]) * sum(places - bool(a.get("skip_first")) for a in PLAN["arms"].values())


def run(clip, exp, save, seconds_left, reserve: float = 1.5, prompts=None) -> bool:
    """Return True when every prompt is complete. ``reserve`` is the time kept back, as a multiple of the slowest prompt."""
    import time

    branch, caches = one_branch_backend(exp), {name: exp.PoolCache() for name in PLAN["arms"]}
    slowest = 0.0
    for p in prompts or PLAN["prompts"]:
        if seconds_left() < reserve * slowest:
            save("instructions stopped", before_prompt=p["id"])
            return False
        started = time.perf_counter()
        for name, arm in PLAN["arms"].items():
            for place in range(bool(arm.get("skip_first")), PLAN["places"]):
                cfg = exp.ExpandConfig(enabled=True, semantic_seed=place, draw_seed=PLAN["draw_seed"], wish=arm["wish"],
                                       exclusion_template=arm.get("exclusion", exp.DEFAULT_EXCLUSION))
                t = time.perf_counter()
                # The pool key does not hold the sampler, so every arm has its own cache.
                _, _, report = exp.resolve_and_tokenize(clip, p["text"], cfg, pool_cache=caches[name],
                                                        backend_factory=branch if arm.get("one_branch") else None)
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                e = report.entries[0]
                if e.cache_hit or e.slot != place:
                    raise RuntimeError(f"{name}, prompt {p['id']}, place {place}: not a new draw of this place")
                save("instructions", prompt=p["id"], arm=name, place=place, answer=e.answer, unfinished=e.falls_back,
                     wall=round(time.perf_counter() - t, 4))
        slowest = max(slowest, time.perf_counter() - started)
    return True
