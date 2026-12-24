"""Independent pure-Python statistical audit of non-latent-kinds SemanticExpansion artifacts.

Checks (across PR 4, PR 3, PR 2, PR 1 snapshots passed via arguments):
  1. krea2-gap-check (v1 & v2 blind_labels, ti-plant discrepancy, Wilson/Clopper-Pearson CIs,
     uniform-without-replacement reference, evaluator FP/FN sensitivity grid).
  2. krea2-second-gap-check (landforms & plants of the tropics).
  3. krea2-scene-repetition (spread across groups, bright_top, concept vs visual correlation).
  4. krea2-scene-settings (counts, coconut-palm exclusion impact under lenient).
  5. krea2-early-composition (paired McNemar exact tests, control='weak' masking damaged=7,
     seen vs not_seen, pineapple check).
  6. krea2-name-space (encoder.turbo.json), krea2-amplify (spread.turbo.json),
     krea2-place (geometry.turbo.json, attention.place-strength.turbo.json, place McNemar checks).
  7. Upstream Krea 2 shifted_sigmas & bfloat16 timestep rounding vs F16/krea2-turbo-sda.
"""

from __future__ import annotations

import json
import math
import random
import struct
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from npz_reader import load_npz


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n) / denom
    return max(0.0, center - half), min(1.0, center + half)


def clopper_pearson_one_sided_upper(k: int, n: int, alpha: float = 0.05) -> float:
    if k >= n:
        return 1.0
    # Find p such that P(Bin(n, p) <= k) = alpha via bisection
    lo, hi = 0.0, 1.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        cdf = sum(math.comb(n, i) * (mid**i) * ((1.0 - mid) ** (n - i)) for i in range(k + 1))
        if cdf > alpha:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def clopper_pearson_one_sided_lower(k: int, n: int, alpha: float = 0.05) -> float:
    return 1.0 - clopper_pearson_one_sided_upper(n - k, n, alpha)


def exact_mcnemar(only_first: int, only_second: int) -> tuple[float, float]:
    n = only_first + only_second
    if n == 0:
        return 1.0, 1.0
    tail_first = sum(math.comb(n, i) for i in range(only_first, n + 1)) / (2**n)
    tail_max = sum(math.comb(n, i) for i in range(max(only_first, only_second), n + 1)) / (2**n)
    return tail_first, min(1.0, 2.0 * tail_max)


def exact_sign_binomial(k: int, n: int, p0: float = 0.5) -> tuple[float, float]:
    p_hi = sum(math.comb(n, i) * (p0**i) * ((1 - p0) ** (n - i)) for i in range(k, n + 1))
    p_lo = sum(math.comb(n, i) * (p0**i) * ((1 - p0) ** (n - i)) for i in range(0, k + 1))
    return p_hi, min(1.0, 2.0 * min(p_hi, p_lo))


def float_to_bf16_roundtrip(x: float) -> float:
    b = struct.unpack("<I", struct.pack("<f", x))[0]
    # round-to-nearest-even to top 16 bits
    rounding_bias = 0x7FFF + ((b >> 16) & 1)
    bf16 = ((b + rounding_bias) >> 16) & 0xFFFF
    return struct.unpack("<f", struct.pack("<I", bf16 << 16))[0]


def shifted_sigmas(steps: int, mu: float) -> list[float]:
    out = []
    for i in range(steps):
        t = 1.0 - i / steps
        s = math.exp(mu) / (math.exp(mu) + (1.0 / t - 1.0)) if t > 0 else 0.0
        out.append(s)
    out.append(0.0)
    return out


def calculate_shift(seq_len: int, base_seq: int = 256, max_seq: int = 4096, base_s: float = 0.5, max_s: float = 1.15) -> float:
    # Matches krea2 diffusers/krea2_sampling; note diffusers config uses max_image_seq_len=6400 vs base 4096!
    m = (max_s - base_s) / (max_seq - base_seq)
    return seq_len * m + (base_s - m * base_seq)


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def audit_gap_check(pr4: Path) -> None:
    print("=== 1. KREA2-GAP-CHECK (v1 & v2) + TI-PLANT DISCREPANCY + EVALUATOR ERROR SENSITIVITY ===")
    gc = pr4 / "results" / "krea2-gap-check"
    key = json.loads((gc / "blind_key.json").read_text())
    imgs = {r["image_id"]: r for r in read_jsonl(gc / "images.jsonl")} if (gc / "images.jsonl").exists() else {}
    prompts = {r["prompt_id"]: r for r in read_jsonl(gc / "prompts.jsonl")}
    # Map image_id -> condition/concept via blind_key
    print(f"  blind_key len={len(key)}, sample={list(key.items())[:2]}")

    # blind_key maps run/prompt key -> blind image_id; invert it
    inv_key = {v: k for k, v in key.items()} if isinstance(next(iter(key.values())), str) else key
    for fn, field in [("blind_labels.jsonl", "clear"), ("blind_labels_v2.jsonl", "confirmed")]:
        rows = read_jsonl(gc / fn)
        gen_rows = []
        named_rows = []
        for r in rows:
            info = inv_key.get(r["image_id"], key.get(r["image_id"], "UNKNOWN"))
            tag = info if isinstance(info, str) else json.dumps(info)
            if "generic" in tag:
                gen_rows.append(r)
            else:
                named_rows.append((tag, r))
        c_counts = Counter(c for r in gen_rows for c in r[field])
        p_counts = Counter(c for r in gen_rows for c in r.get("possible" if field == "clear" else "probable", []))
        a_counts = Counter(c for r in gen_rows for c in r.get("ambiguous", []))
        print(f"\n  {fn} (field={field}): generic={len(gen_rows)}, named={len(named_rows)}")
        print(f"    generic {field}: {dict(c_counts.most_common())}")
        print(f"    generic prob/poss: {dict(p_counts.most_common())}")
        if a_counts:
            print(f"    generic ambiguous ti-plant={a_counts.get('tropical-plants.ti-plant', 0)}, monstera={a_counts.get('tropical-plants.monstera', 0)}")
        print(f"    generic banana_like_plant: {sum(bool(r.get('banana_like_plant')) for r in gen_rows)}/{len(gen_rows)}")

    # Evaluator error sensitivity for gap-check v2 primary (drawn_by_name=18, generic clear counts)
    v2_prim = json.loads((gc / "analysis_v2.primary.json").read_text())
    v1_an = json.loads((gc / "analysis.json").read_text())
    print("\n  Stored v1 analysis:", {k: v1_an[k] for k in ["concepts", "generic_images", "generic_labels_of_drawn_concepts", "verdict"] if k in v1_an})
    print("  Stored v2 primary:", {k: v2_prim[k] for k in ["concepts", "generic_images", "generic_labels_of_drawn_concepts", "verdict"] if k in v2_prim})
    for name, an in [("v1", v1_an), ("v2_primary", v2_prim)]:
        print(f"    {name} drawn={len(an['drawn_by_name'])}, distinct_generic={len(an['shown_by_default'])}, keys={list(an.keys())}")

    # Sensitivity simulation: what if blind VLM has FN rate on generic scenes (small/occluded) up to 0.63 (human-check upper CI on 0/3 absent)?
    rng = random.Random(42)
    print("\n  Evaluator FN sensitivity (if generic images truly drew uniformly from 18 accessible plants with avg m plants/img):")
    n_imgs = 24
    for m_true in [1, 2, 3]:
        for recall in [1.0, 0.7, 0.5, 0.37]:
            distincts = []
            max_single = []
            for _ in range(2000):
                counts = Counter()
                for _i in range(n_imgs):
                    chosen = rng.sample(range(18), m_true)
                    for c in chosen:
                        if rng.random() < recall:
                            counts[c] += 1
                distincts.append(len(counts))
                max_single.append(max(counts.values()) if counts else 0)
            p_le_2 = sum(d <= 2 for d in distincts) / len(distincts)
            p_ge_14 = sum(ms >= 14 for ms in max_single) / len(max_single)
            print(f"    m_true={m_true}, recall={recall:.2f} -> E[distinct]={sum(distincts)/len(distincts):.1f} (P<=2: {p_le_2:.3f}), E[max_single]={sum(max_single)/len(max_single):.1f} (P>=14: {p_ge_14:.4f})")

    # Exact human-check binomial CIs (0/15 FP, 0/3 FN)
    print("\n  Human-check upper 95% one-sided Clopper-Pearson error bounds:")
    print(f"    0/15 confirmed wrong -> upper bound FP rate = {clopper_pearson_one_sided_upper(0, 15):.3f}")
    print(f"    0/3  absent missed   -> upper bound FN rate = {clopper_pearson_one_sided_upper(0, 3):.3f}")
    print(f"    Two-sided Wilson 0/15: {[round(x, 3) for x in wilson_ci(0, 15)]}")
    print(f"    Two-sided Wilson 0/3:  {[round(x, 3) for x in wilson_ci(0, 3)]}")
    print(f"    Exact upper 95% CP for 0/24 generic occurrences: {clopper_pearson_one_sided_upper(0, 24):.3f}")
    print(f"    Exact upper 95% CP for 0/64 generic occurrences: {clopper_pearson_one_sided_upper(0, 64):.3f}")


def audit_second_gap_and_settings(pr4: Path) -> None:
    print("\n=== 2. KREA2-SECOND-GAP-CHECK & KREA2-SCENE-SETTINGS ===")
    sg = pr4 / "results" / "krea2-second-gap-check"
    for fn in ["analysis.landforms.primary.json", "analysis.landforms.lenient.json", "analysis.wording.primary.json", "analysis.wording.lenient.json"]:
        d = json.loads((sg / fn).read_text())
        print(f"  {fn}: drawn={len(d['drawn_by_name'])}, generic_clear={d['generic_clear']}, verdict={d.get('verdict')}")
    # Check coconut-palm impact in krea2-scene-settings
    ss = pr4 / "results" / "krea2-scene-settings"
    ss_rows = read_jsonl(ss / "blind_labels.jsonl")
    key = json.loads((ss / "blind_key.json").read_text())
    inv_ss = {v: k for k, v in key.items()} if isinstance(next(iter(key.values())), str) else key
    coconut_conf = Counter()
    coconut_prob = Counter()
    for r in ss_rows:
        info = inv_ss.get(r["image_id"], key.get(r["image_id"], "UNKNOWN"))
        ctx = info.split(".")[0] if isinstance(info, str) else info.get("context", str(info))
        if "tropical-plants.coconut-palm" in r.get("confirmed", []):
            coconut_conf[ctx] += 1
        if "tropical-plants.coconut-palm" in r.get("probable", []):
            coconut_prob[ctx] += 1
    print(f"  scene-settings coconut-palm confirmed={dict(coconut_conf)}, probable={dict(coconut_prob)}")
    ss_an = json.loads((ss / "analysis.json").read_text())
    print(f"  scene-settings verdict={ss_an['verdict']}, missing_in_settings={ss_an['missing_plants_in_settings']}, sens={ss_an['sensitivity']}")


def audit_scene_repetition(pr4: Path) -> None:
    print("\n=== 3. KREA2-SCENE-REPETITION (NPZ RECHECK) ===")
    sr = pr4 / "results" / "krea2-scene-repetition"
    an = json.loads((sr / "analysis.json").read_text())
    idx = read_jsonl(sr / "index.jsonl")
    npz = load_npz(sr / "distances.npz")
    shape, _, flat = npz["distances"]
    n = shape[0]
    assert n == len(idx)
    print(f"  matrix shape={shape}, index len={len(idx)}")
    groups: dict[str, list[int]] = {}
    for i, r in enumerate(idx):
        g = f"{r['arm']}.{r['form']}" + (f".{r['concept']}" if r.get("concept") else "")
        groups.setdefault(g, []).append(i)
    for g in ["turbo.generic", "raw.generic", "raw-g0.generic", "raw-then-turbo.generic", "turbo.bare.monstera-deliciosa", "turbo.bare.heliconia-rostrata"]:
        rows = groups.get(g, [])
        if len(rows) >= 2:
            vals = [flat[i * n + j] for a, i in enumerate(rows) for j in rows[a + 1 :]]
            mean = sum(vals) / len(vals)
            stored = an["spread"].get(g, {}).get("mean")
            print(f"  {g:30s} (n={len(rows):2d}): recomputed={mean:.2f}, stored={stored}")
    # Check landform spread if present
    for g in sorted(groups):
        if "landform" in g:
            rows = groups[g]
            if len(rows) >= 2:
                vals = [flat[i * n + j] for a, i in enumerate(rows) for j in rows[a + 1 :]]
                print(f"  {g:30s} (n={len(rows):2d}): recomputed={sum(vals)/len(vals):.2f}")
    # Check top-level keys of analysis.json for correlation/Fisher summary
    for k in ["generic_correlation", "fisher", "scene_axes", "correlations", "repetition_test"]:
        if k in an:
            print(f"  stored {k}: {json.dumps(an[k])[:240]}")


def audit_early_composition(pr4: Path) -> None:
    print("\n=== 4. KREA2-EARLY-COMPOSITION (EXACT MCNEMAR + BUG CHECK) ===")
    ec = pr4 / "results" / "krea2-early-composition"
    an = json.loads((ec / "analysis.json").read_text())
    plan = json.loads((pr4 / "experiments" / "early-composition.json").read_text())
    print(f"  control: {an['control']}  <-- BUG: ratio={an['control']['distance_ratio']} < 0.5 short-circuits damaged={an['control']['damaged_images']} >= 4!")
    print(f"  verdict: {an['verdict']}")
    print(f"  seen={plan['seen']}")
    for lvl in ["confirmed", "with_probable"]:
        for name, comp in an["comparisons"][lvl].items():
            p1, p2 = exact_mcnemar(comp["only_first"], comp["only_second"])
            print(f"  [{lvl:13s}] {name:35s}: ({comp['only_first']}, {comp['only_second']}) -> p1={p1:.4f} (stored {comp['p_first']}), p2={p2:.4f} (stored {comp['p_two_sided']})")
    # Check random arm excluding seen (calathea, ti-plant, heliconia, croton)
    seen = set(plan["seen"])
    r_new = an["arms"]["random"]["confirmed"]["new_by_seed"]
    r_unseen = {s: [p for p in ps if p not in seen] for s, ps in r_new.items()}
    r_unseen_hits = sum(1 for ps in r_unseen.values() if ps)
    print(f"  random confirmed new_by_seed={r_new}")
    print(f"  random confirmed NOT in seen={r_unseen} (images={r_unseen_hits}/16)")
    # Check pineapple in plants arm
    p_texts = plan["early_texts"]["plants"]
    pineapple_idx = [i for i, t in enumerate(p_texts) if "pineapple" in t.lower()]
    print(f"  plants arm includes 'pineapple' at indices {pineapple_idx}: {[p_texts[i] for i in pineapple_idx]}")
    print(f"  plants confirmed new_by_seed={an['arms']['plants']['confirmed']['new_by_seed']}")


def audit_pr3_interventions(pr3: Path) -> None:
    print("\n=== 5. PR 3 INTERVENTIONS: GEOMETRY, AMPLIFY, NAME-SPACE, EXACT MCNEMAR ===")
    enc = json.loads((pr3 / "results" / "krea2-name-space" / "encoder.turbo.json").read_text())
    print(f"  encoder.turbo.json keys: {list(enc.keys())}")
    print(f"  left_out_plants median_captured: {enc['left_out_plants']['median_captured']}")
    if "advantage" in enc:
        print(f"  advantage: {str(enc['advantage'])[:200]}")

    spr = json.loads((pr3 / "results" / "krea2-amplify" / "spread.turbo.json").read_text())
    for row in spr["spread"]:
        print(f"  amplify spread: {row['site']} step {row['step']}: dev/len={row['deviation_over_length']:.4f}, mean_cos={row['mean_cosine_between_seeds']:.5f}")

    geo = json.loads((pr3 / "results" / "krea2-place" / "geometry.turbo.json").read_text())
    print(f"  geometry.turbo.json sites/steps ({len(geo['places'])}):")
    for pl in geo["places"]:
        if pl["normalization"] == "raw":
            nat = pl.get("natural", [])
            nat_m = sum(nat) / len(nat) if nat else 0
            # Find named/unrelated/random keys
            extra = {k: (round(sum(v)/len(v), 3) if isinstance(v, list) and v and isinstance(v[0], (int, float)) else v) for k, v in pl.items() if k in ("named_in_space", "unrelated_in_space", "random_in_space", "mean_named_length")}
            print(f"    {pl['site']} s{pl['step']}: dim={pl['dimension']}, PR={pl['participation_ratio']:.2f}, H_rank={pl['entropy_rank']:.2f}, nat_in_space={nat_m:.3f}, {extra}")

    # Exact paired/binomial tests on reported place & added-token counts (with pseudoreplication caveat!)
    print("\n  Exact tests on reported PR 3 counts (NOTE: n=8 = 4 plants x 2 seeds, NOT 8 independent units!):")
    for label, a, b in [
        ("taps s2-7 (7/8) vs s0-1 (1/8) [assuming max pairing]", 6, 0),
        ("block07 s2-7 (5/8) vs block14 s2-7 (0/8) [assuming max pairing]", 5, 0),
        ("added tokens (15/16) vs generic (0/8) [Fisher exact]", -1, -1),
        ("place-late s2-3 (2/8) vs s0-1 (1/8) [assuming 1 discordant]", 1, 0),
    ]:
        if a >= 0:
            p1, p2 = exact_mcnemar(a, b)
            print(f"    {label}: p1={p1:.4f}, p2={p2:.4f}")
    # Also Wilson CIs for 15/16, 7/8, 5/8, 2/8, 1/8
    for name, k, n in [("15/16", 15, 16), ("7/8", 7, 8), ("5/8", 5, 8), ("2/8", 2, 8), ("1/8", 1, 8), ("0/8", 0, 8)]:
        lo, hi = wilson_ci(k, n)
        print(f"    Wilson 95% CI for {name}: [{lo:.3f}, {hi:.3f}]")


def audit_schedules_and_bf16() -> None:
    print("\n=== 6. SCHEDULES, RAW-THEN-TURBO HANDOVER vs F16/krea2-turbo-sda, & BF16 TIMESTEP SHIFT ===")
    mu_raw_krea = calculate_shift(4096, base_seq=256, max_seq=6400, base_s=0.5, max_s=1.15)
    print(f"  krea2_sampling / diffusers calculate_shift(4096, x1=256, x2=6400) = {mu_raw_krea:.5f}")
    turbo = shifted_sigmas(8, 1.15)
    raw52 = shifted_sigmas(52, mu_raw_krea)
    print(f"  Turbo 8 (mu=1.15): {[round(x, 5) for x in turbo]}")
    print(f"  Raw 52 (mu={mu_raw_krea:.5f}) first 14: {[round(x, 5) for x in raw52[:14]]}")
    print(f"  Key handover check: raw-then-turbo stops at sigma=0.957 -> BEFORE Turbo step 1 (sigma={turbo[1]:.5f}),")
    print(f"    which is the SOLE active training node of F16/krea2-turbo-sda (sigma=0.9567, gate=2 runs steps 0 & 1)!")
    print("  Turbo bfloat16 timestep shift (sigma * 1000):")
    for i, s in enumerate(turbo[:-1]):
        f32 = s * 1000.0
        bf = float_to_bf16_roundtrip(s) * 1000.0
        print(f"    step {i}: sigma={s:.6f} -> f32*1000={f32:7.3f}, bf16_sigma*1000={bf:7.3f}, diff={bf - f32:+.3f}")


def main(pr1: Path, pr2: Path, pr3: Path, pr4: Path) -> None:
    audit_gap_check(pr4)
    audit_second_gap_and_settings(pr4)
    audit_scene_repetition(pr4)
    audit_early_composition(pr4)
    audit_pr3_interventions(pr3)
    audit_schedules_and_bf16()
    # Quick PR1 blind-64 check
    b64 = read_jsonl(pr1 / "results" / "krea2-blind-64" / "blind_labels.jsonl")
    print(f"\n=== 7. PR 1 krea2-blind-64 CHECK ===")
    print(f"  rows={len(b64)}, blind_values={Counter(r.get('blind') for r in b64)}, labeler={Counter(r.get('labeler') for r in b64)}")
    rec_extra = sum(1 for r in b64 if r.get("extra", {}).get("recognized") is True)
    print(f"  extra.recognized==True: {rec_extra}/{len(b64)}")


if __name__ == "__main__":
    base = Path(sys.argv[1])
    main(base / "pr1", base / "pr2", base / "pr3", base / "pr4")
