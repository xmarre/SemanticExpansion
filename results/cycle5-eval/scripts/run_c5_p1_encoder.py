"""Cycle-5 Priority 1 encoder-only comparison (0 images, hard host cap 540 s):
1. Recompute exact full-string member_score for ALL 244 unique (pid, text) pairs in Cycle-4 stage1_raw.jsonl.
2. Matched comparison on Cycle-4's 10 original prompts x 16 anchored seeds (0..15):
   - A (off): actual PR #35 resolve_and_tokenize with member_check=False
   - B (exp_exact): Cycle-4 experimental policy using exact full-string member_score and unchecked pool0 exclusions
   - C (prod_pr35): actual PR #35 resolve_and_tokenize with member_check=True (sequential checked exclusions)
   - D (prod_drop_neg): sequential checked exclusions, returning <unfinished> when all 4 attempts score < 0
3. Matched comparison on 10 FRESH held-out prompts (6 open/challenging, 2 restrictive, 2 multi-marker = 12 marker slots) x 16 seeds.
4. Production determinism checks: forward / reverse / randomized seed order, cache eviction, cold vs warm latency.

Does NOT touch any of the 25 reserved research categories.
"""
from __future__ import annotations

import os
import atexit
import importlib
import json
import random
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
S4_RAW = Path(os.path.expanduser("~/semantic-expansion-runs/se-pr5/results/cycle4-eval/stage1_raw.jsonl"))
OUT_DIR = Path(os.path.expanduser("~/semantic-expansion-runs/cycle5-eval/p1_encoder"))
ENCODER_PATH = os.path.expanduser("~/ComfyUI/models/text_encoders/qwen3vl_4b_fp8_scaled.safetensors")

HOST_LIMIT_S = 540.0
TICK = (
    "$ErrorActionPreference='Stop'; "
    "for($i=0;$i -lt 1600;$i++){"
    "[Console]::Out.WriteLine([DateTimeOffset]::UtcNow.ToUnixTimeMilliseconds()); "
    "[Console]::Out.Flush(); Start-Sleep -Milliseconds 500}"
)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_c4_stage1 import PROMPTS as ORIG_PROMPTS

# 10 fresh held-out prompts: 6 open/difficult + 2 restrictive + 2 multi-marker
FRESH_PROMPTS = [
    {"id": 10, "kind": "open", "markers": ["a traditional pasta shape"],
     "prompt": "A photograph of a flour-dusted Italian kitchen counter. In a shallow wooden bowl sits a traditional pasta shape, beside exactly two fresh tomatoes. A cook in a striped apron rolls dough behind."},
    {"id": 11, "kind": "open", "markers": ["a classic camera type"],
     "prompt": "A photograph of a quiet repair shop table. Resting on green felt is a classic camera type, to the left of exactly two brass loupes. A technician in a grey cardigan examines a lens near the window."},
    {"id": 12, "kind": "open", "markers": ["a wooden sailing vessel"],
     "prompt": "A photograph of a calm sunlit harbor at low tide. Moored beside a stone pier is a wooden sailing vessel, next to exactly two coiled hemp ropes on the bollards. A harbor master in a navy coat walks along the quay."},
    {"id": 13, "kind": "open", "markers": ["a faceted gemstone"],
     "prompt": "A photograph of a jeweler's dark velvet tray. Placed in the center is a faceted gemstone, beside exactly two silver tweezers. A lamp casts warm directional light from the left."},
    {"id": 14, "kind": "open", "markers": ["an aged European cheese"],
     "prompt": "A photograph of a rustic stone cellar board. Resting on parchment paper is an aged European cheese, next to exactly three walnuts. A cellar keeper in a brown apron carries a crate behind."},
    {"id": 15, "kind": "open", "markers": ["a traditional Japanese craft item"],
     "prompt": "A photograph of a serene tatami room alcove. Displayed on a dark lacquered stand is a traditional Japanese craft item, beside exactly one folding paper screen. Soft daylight enters through shoji doors."},
    {"id": 16, "kind": "restrictive", "markers": ["a valved brass wind instrument"],
     "prompt": "A photograph of a quiet brass band practice room. Resting on a red velvet stand is a valved brass wind instrument, next to exactly one wooden metronome. Folded sheet music lies on a chair behind."},
    {"id": 17, "kind": "restrictive", "markers": ["a small blue or purple berry that grows in clusters"],
     "prompt": "A photograph of a sunlit farmhouse table. Inside a white enamel cup sits a small blue or purple berry that grows in clusters, beside exactly one silver teaspoon. Linen curtains sway gently behind."},
    {"id": 18, "kind": "multi", "markers": ["a vintage wristwatch", "a classic writing pen"],
     "prompt": "A photograph of a leather desk blotter near a tall window. On the left lies a vintage wristwatch, beside a classic writing pen and exactly one closed clothbound notebook. Warm afternoon light crosses the oak desk."},
    {"id": 19, "kind": "multi", "markers": ["a ceramic vase", "a wooden desk clock"],
     "prompt": "A photograph of a minimalist oak mantelpiece. On the left stands a ceramic vase, to the right of a wooden desk clock and exactly two beeswax tapers in brass holders. A framed charcoal sketch hangs above."},
]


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
        for ln in self.proc.stdout:
            s = ln.strip()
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


def mark_prompt(p: dict) -> str:
    txt = p["prompt"]
    markers = p.get("markers") or [p["phrase"]]
    for m in markers:
        assert m in txt, f"marker {m!r} missing in p{p['id']}"
        txt = txt.replace(m, f"[[{m}]]", 1)
    return txt


def load_exp():
    sys.path.insert(0, str(COMFY_ROOT))
    pkg = types.ModuleType("slrd_node")
    pkg.__path__ = [str(NODE_ROOT)]
    sys.modules["slrd_node"] = pkg
    return importlib.import_module("slrd_node.krea2_semantic_expand")


def run_policy_manual(exp, backend, hf_tok, prefix, suffix, prefix_kv, head_ids, start_str,
                      picture: str, phrase: str, cfg, *, mode: str, score_fn):
    """Run 16 anchored seeds under:
      mode='exp_exact'     : unchecked pool0 exclusions + exact full-string score_fn (>=0, keep best on fail)
      mode='prod_drop_neg' : sequential checked exclusions + drop to <unfinished> when all 4 fail (<0)
    """
    bseed0 = exp.block_draw_seed(cfg.draw_seed, 0)
    pool0 = []
    out_records = []

    def make_tail(excl_list):
        out_str = exp._format_without(excl_list, cfg.exclusion_template)
        req = cfg.request_template.format(picture=picture, phrase=exp._escape_roundtrip(phrase), out=(" " + out_str) if out_str else "") + suffix
        full = exp._raw_encode_ids(hf_tok, start_str + " " + req)
        return full[len(head_ids):]

    def single_entry(slot, dseed, excl_list, *, do_check: bool, drop_neg: bool):
        tail = make_tail(excl_list)
        max_att = 1 + (cfg.member_check_retries if do_check else 0)
        best = None
        last = None
        m_rej = 0
        saw_unf = False
        tot_s = 0.0
        local_sc = {}
        for att in range(max_att):
            got = backend.generate(prefix_kv, tail, phrase, slot, exp.retry_draw_seed(dseed, att), cfg)
            tot_s += float(got.get("seconds", 0.0))
            ans = str(got.get("text", exp.UNFINISHED))
            ids = [int(t) for t in got.get("ids", ())]
            raw = str(got.get("raw_text", exp._raw_decode(hf_tok, ids) if ids else ""))
            finished = ans != exp.UNFINISHED and bool(ids)
            safe = finished and all(t < exp.SPECIAL_ID_MIN for t in ids) and exp._usable_text(raw)
            usable = safe and bool(exp._norm_words(ans))
            sc = None
            ok = usable
            if do_check and usable:
                if ans in local_sc:
                    sc = local_sc[ans]
                else:
                    sc, dt = score_fn(phrase, ans)
                    tot_s += dt
                    local_sc[ans] = sc
                if best is None or sc > best["score"]:
                    best = {"answer": ans, "raw_answer": raw, "ids": ids, "unfinished": False, "score": sc, "att": att + 1}
                if sc >= 0.0:
                    last = {"answer": ans, "raw_answer": raw, "ids": ids, "unfinished": False, "score": sc, "att": att + 1, "exhausted": False}
                    break
                m_rej += 1
                ok = False
            elif not do_check:
                last = {"answer": ans if usable else exp.UNFINISHED, "raw_answer": raw if usable else "",
                        "ids": ids if usable else [], "unfinished": not usable, "score": None, "att": att + 1, "exhausted": False}
                break
            if not usable:
                saw_unf = True
        else:
            if do_check and not drop_neg and best is not None:
                last = {**best, "att": max_att, "exhausted": True}
            else:
                last = {"answer": exp.UNFINISHED, "raw_answer": "", "ids": [], "unfinished": True,
                        "score": best["score"] if best is not None else None, "att": max_att, "exhausted": True}
        last["member_rejected"] = m_rej
        last["saw_unfinished"] = saw_unf
        last["seconds"] = round(tot_s, 4)
        last["excl"] = list(excl_list)
        return last

    # Build pool0 (slots 0..7)
    for slot in range(8):
        seen = set(); excl = []
        for e in pool0:
            if not e["unfinished"]:
                nw = exp._norm_words(e["answer"])
                if nw not in seen:
                    seen.add(nw); excl.append(e["answer"])
        if mode == "exp_exact":
            # Unchecked entry defines pool0 exclusion list!
            e0 = single_entry(slot, bseed0, excl, do_check=False, drop_neg=False)
            pool0.append(e0)
        else:
            # Sequential checked exclusion (drop_neg)
            ec = single_entry(slot, bseed0, excl, do_check=True, drop_neg=True)
            pool0.append(ec)

    for s in range(16):
        slot = s % 8
        excl = pool0[slot]["excl"]
        dseed = bseed0 if s < 8 else exp.single_draw_seed(cfg.draw_seed, s)
        if mode == "exp_exact":
            if s < 8:
                # Re-evaluate slot s using unchecked excl, WITH exact member_check
                rec = single_entry(slot, dseed, excl, do_check=True, drop_neg=False)
            else:
                rec = single_entry(slot, dseed, excl, do_check=True, drop_neg=False)
        else:
            rec = pool0[s] if s < 8 else single_entry(slot, dseed, excl, do_check=True, drop_neg=True)
        out_records.append({"seed": s, "slot": slot, **rec})
    return out_records


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ledger = OUT_DIR / "ledger.jsonl"
    if ledger.exists():
        raise SystemExit("cycle5 p1 ledger exists")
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
        cfg_off = exp.ExpandConfig(enabled=True, pool_mode="anchored", member_check=False)
        cfg_on = exp.ExpandConfig(enabled=True, pool_mode="anchored", member_check=True)
        backend = exp.ComfyQwen3VLBackend(clip, hf_tok)
        start_str = prefix + cfg_on.wish
        sample_texts = [
            exp._raw_encode_ids(hf_tok, start_str + " " + cfg_on.request_template.format(picture="x", phrase="x", out=o) + suffix)
            for o in ("", " It is not x.")
        ]
        head_ids = exp.longest_common_prefix(sample_texts, len(exp._raw_encode_ids(hf_tok, start_str)))
        prefix_kv = backend.build_prefix(head_ids)

        # Shared score memo for identical (phrase, answer) exact full-string evaluations
        score_memo: dict[tuple[str, str], tuple[float, float]] = {}
        def cached_exact_score(phrase: str, answer: str) -> tuple[float, float]:
            k = (phrase, answer)
            if k not in score_memo:
                sc, dt = backend.member_score(phrase, answer)
                score_memo[k] = (round(float(sc), 4), float(dt))
            return score_memo[k]

        # STEP 1: Recompute exact full-string member_score for ALL 244 Cycle-4 Stage 1 unique (pid, text)
        s4_rows = [json.loads(l) for l in S4_RAW.read_text("utf-8").splitlines() if l.strip()]
        seen_c4 = {}
        for r in s4_rows:
            for fam in ("fam_t2", "fam_t0"):
                for a in r[fam]:
                    if a["text"] != "<unfinished>":
                        k = (r["pid"], r["phrase"], a["text"])
                        if k not in seen_c4:
                            seen_c4[k] = (a["cm"], a["cm_cached"], a["cm_ms"], a["cm_cached_ms"])
        recomp = []
        flips_vs_cached = []
        dual_max_diff = 0.0
        for (pid, ph, ans), (cm_old, cm_c, ms_u, ms_c) in sorted(seen_c4.items()):
            sc, dt = cached_exact_score(ph, ans)
            was_dual = (ms_u != ms_c) or (cm_old != cm_c)
            if was_dual:
                dual_max_diff = max(dual_max_diff, abs(sc - cm_old))
            if (sc >= 0.0) != (cm_c >= 0.0):
                flips_vs_cached.append({"pid": pid, "phrase": ph, "answer": ans, "exact": sc, "cm_cached": cm_c, "was_dual": was_dual})
            recomp.append({"pid": pid, "phrase": ph, "answer": ans, "exact": sc, "cm_cached": cm_c, "cm_saved": cm_old, "was_dual": was_dual, "ms": round(dt * 1000, 2)})
        (OUT_DIR / "c4_recomputed_exact_scores.json").write_text(json.dumps(recomp, indent=2), "utf-8")
        clock.log("recomputed_c4_244", n=len(recomp), dual_max_diff=round(dual_max_diff, 4), flips_vs_cached=flips_vs_cached)
        print(f"[Step 1] Recomputed {len(recomp)} C4 scores: dual_max_diff={dual_max_diff:.4f}, flips_vs_cached={len(flips_vs_cached)}", flush=True)
        for fl in flips_vs_cached:
            print("  FLIP vs cm_cached:", fl, flush=True)

        # STEP 2: Full matched comparison on 10 original + 10 fresh prompts
        all_prompts = [*ORIG_PROMPTS, *FRESH_PROMPTS]
        out_path = OUT_DIR / "p1_comparison.jsonl"
        unique_names: dict[int, set[str]] = {}
        orig_phrases = {p["id"]: p.get("markers") or [p["phrase"]] for p in all_prompts}

        # Wrap backend.member_score with exact score memo inside resolve_and_tokenize ONLY for timing consistency?
        # No: use REAL un-memoized backend.member_score in Arm C latency timing check, and clear caches cleanly between arms!
        with out_path.open("w", encoding="utf-8") as f:
            for p in all_prompts:
                if not clock.check(30.0):
                    clock.log("stopped_early", pid=p["id"])
                    break
                pid = p["id"]
                marked = mark_prompt(p)
                phrases = orig_phrases[pid]
                unique_names.setdefault(pid, set())

                # Arm A: real PR #35 member_check=False (cold first, then 0..15)
                exp.clear_caches()
                arm_a_rows = []
                t_a0 = time.perf_counter()
                for s in range(16):
                    c = exp.ExpandConfig(enabled=True, semantic_seed=s, pool_mode="anchored", member_check=False)
                    _, _, rep = exp.resolve_and_tokenize(clip, marked, c)
                    ents = []
                    for e in rep.entries:
                        if not e.falls_back:
                            unique_names[pid].add(f"{e.index}||{e.answer}")
                        ents.append({"index": e.index, "phrase": e.phrase, "slot": e.slot, "answer": exp.UNFINISHED if e.falls_back else e.answer,
                                     "ids": list(e.answer_ids), "attempts": e.attempts, "seconds": round(e.seconds, 4), "cache_hit": e.cache_hit})
                    arm_a_rows.append({"seed": s, "entries": ents})
                t_a = time.perf_counter() - t_a0

                # Arm C: real PR #35 member_check=True (cold first, then 0..15)
                exp.clear_caches()
                arm_c_rows = []
                t_c0 = time.perf_counter()
                for s in range(16):
                    c = exp.ExpandConfig(enabled=True, semantic_seed=s, pool_mode="anchored", member_check=True)
                    _, _, rep = exp.resolve_and_tokenize(clip, marked, c)
                    ents = []
                    for e in rep.entries:
                        if not e.falls_back:
                            unique_names[pid].add(f"{e.index}||{e.answer}")
                        ents.append({"index": e.index, "phrase": e.phrase, "slot": e.slot, "answer": exp.UNFINISHED if e.falls_back else e.answer,
                                     "ids": list(e.answer_ids), "attempts": e.attempts, "seconds": round(e.seconds, 4),
                                     "cache_hit": e.cache_hit, "member_check_score": e.member_check_score,
                                     "member_rejected": e.member_rejected, "retries_exhausted": e.retries_exhausted})
                    arm_c_rows.append({"seed": s, "entries": ents})
                t_c = time.perf_counter() - t_c0

                # Warm cache latency check on p0 & p18
                warm_a_ms = warm_c_ms = None
                if pid in (0, 18):
                    tw0 = time.perf_counter()
                    _, _, rwa = exp.resolve_and_tokenize(clip, marked, exp.ExpandConfig(enabled=True, semantic_seed=5, pool_mode="anchored", member_check=True))
                    warm_c_ms = round((time.perf_counter() - tw0) * 1000.0, 2)
                    assert rwa.cache_hits == len(phrases)
                    _, _, rwa2 = exp.resolve_and_tokenize(clip, marked, exp.ExpandConfig(enabled=True, semantic_seed=5, pool_mode="anchored", member_check=False))
                    # Re-populate A s=5
                    tw1 = time.perf_counter()
                    _, _, rwa3 = exp.resolve_and_tokenize(clip, marked, exp.ExpandConfig(enabled=True, semantic_seed=5, pool_mode="anchored", member_check=False))
                    warm_a_ms = round((time.perf_counter() - tw1) * 1000.0, 2)
                    assert rwa3.cache_hits == len(phrases)

                # Arm B (exp_exact) & Arm D (prod_drop_neg) per marker phrase (same picture = clean prompt)
                parsed = exp.parse_markers(marked)
                arm_b_by_m, arm_d_by_m = [], []
                for mi, m in enumerate(parsed.markers):
                    br = run_policy_manual(exp, backend, hf_tok, prefix, suffix, prefix_kv, head_ids, start_str,
                                           parsed.clean_text, m.phrase, cfg_on, mode="exp_exact", score_fn=cached_exact_score)
                    for x in br:
                        if not x["unfinished"]:
                            unique_names[pid].add(f"{mi}||{x['answer']}")
                    arm_b_by_m.append(br)
                    # Only run Arm D separately on prompts where Arm C had any retries_exhausted with score < 0 (else mathematically identical to Arm C!)
                    has_all_neg = any(er["retries_exhausted"] and (er["member_check_score"] is None or er["member_check_score"] < 0.0)
                                      for r in arm_c_rows for er in r["entries"] if er["index"] == mi)
                    if has_all_neg:
                        dr = run_policy_manual(exp, backend, hf_tok, prefix, suffix, prefix_kv, head_ids, start_str,
                                               parsed.clean_text, m.phrase, cfg_on, mode="prod_drop_neg", score_fn=cached_exact_score)
                        for x in dr:
                            if not x["unfinished"]:
                                unique_names[pid].add(f"{mi}||{x['answer']}")
                        arm_d_by_m.append({"same_as_c": False, "rows": dr})
                    else:
                        arm_d_by_m.append({"same_as_c": True, "rows": []})

                rec = {
                    "pid": pid, "kind": p["kind"], "markers": phrases, "prompt": p["prompt"],
                    "t_arm_a_s": round(t_a, 2), "t_arm_c_s": round(t_c, 2),
                    "warm_a_ms": warm_a_ms, "warm_c_ms": warm_c_ms,
                    "arm_a": arm_a_rows, "arm_b_by_m": arm_b_by_m, "arm_c": arm_c_rows, "arm_d_by_m": arm_d_by_m,
                }
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                print(f"[P1] p{pid:2d}({p['kind'][:4]}) A={t_a:.1f}s C={t_c:.1f}s uniq={len(unique_names[pid])} host={clock.elapsed():.1f}s", flush=True)

        # STEP 3: Determinism checks on actual PR #35 resolve_and_tokenize (p0 & p18 multi-marker)
        det_ok = True
        det_notes = []
        for pid_det in (0, 18):
            p = next(x for x in all_prompts if x["id"] == pid_det)
            marked = mark_prompt(p)
            def sweep(seeds):
                out = {}
                for s in seeds:
                    _, _, r = exp.resolve_and_tokenize(clip, marked, exp.ExpandConfig(enabled=True, semantic_seed=s, pool_mode="anchored", member_check=True))
                    out[s] = [e.answer if not e.falls_back else exp.UNFINISHED for e in r.entries]
                return out
            exp.clear_caches()
            fwd = sweep(list(range(16)))
            exp.clear_caches()
            rev = sweep(list(range(15, -1, -1)))
            rng = random.Random(77)
            perm = list(range(16)); rng.shuffle(perm)
            exp.clear_caches()
            rnd = sweep(perm)
            # Evict between every single seed for seeds 0, 5, 9, 15
            evict = {}
            for s in (0, 5, 9, 15):
                exp.clear_caches()
                _, _, r = exp.resolve_and_tokenize(clip, marked, exp.ExpandConfig(enabled=True, semantic_seed=s, pool_mode="anchored", member_check=True))
                evict[s] = [e.answer if not e.falls_back else exp.UNFINISHED for e in r.entries]
            ok_p = (fwd == rev == rnd) and all(evict[s] == fwd[s] for s in evict)
            det_ok = det_ok and ok_p
            det_notes.append({"pid": pid_det, "fwd_eq_rev": fwd == rev, "fwd_eq_rnd": fwd == rnd, "evict_eq_fwd": all(evict[s] == fwd[s] for s in evict)})
        clock.log("determinism", ok=det_ok, notes=det_notes)
        print(f"[Step 3] Determinism ok={det_ok}: {det_notes}", flush=True)

        # Save blind candidate names per (pid, marker_idx) — shuffle deterministically, no policy/score info!
        rng_b = random.Random(20261227)
        blind = []
        for p in all_prompts:
            pid = p["id"]
            if pid not in unique_names:
                continue
            markers = orig_phrases[pid]
            for mi, ph in enumerate(markers):
                nms = sorted({x.split("||", 1)[1] for x in unique_names[pid] if x.startswith(f"{mi}||")})
                rng_b.shuffle(nms)
                blind.append({"key": f"{pid}_{mi}", "pid": pid, "marker_idx": mi, "kind": p["kind"], "phrase": ph, "prompt": p["prompt"], "names": nms})
        (OUT_DIR / "blind_names.json").write_text(json.dumps(blind, indent=2), "utf-8")
        clock.log("p1_done", total_unique=sum(len(v) for v in unique_names.values()), prompts_done=len(unique_names))
        print(f"DONE Cycle-5 P1 encoder: {len(unique_names)} prompts, {sum(len(v) for v in unique_names.values())} unique (pid,m,name) in {clock.elapsed():.1f}s host")


if __name__ == "__main__":
    main()
