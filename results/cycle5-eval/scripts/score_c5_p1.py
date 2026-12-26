"""Cycle-5 Priority 1 scorer: compares Arm A (off), B (exp_exact), C (prod_pr35), D (prod_drop_neg)
across 10 original prompts (p0..p9) + 10 fresh prompts (p10..p19: 6 open, 2 restrictive, 2 multi-marker)
using TWO independent blind raters per part.
"""
import json, math, re
from collections import Counter
from pathlib import Path
import numpy as np

P1 = Path("/home/toor/semantic-expansion-runs/cycle5-eval/p1_encoder")
WIN = Path("/mnt/c/Users/marre/.gemini/antigravity/brain/3b41a441-36f9-4898-9617-be946cabab3a/scratch")

def norm(t):
    t = re.sub("['\u2019]", "", t.lower())
    ws = "".join(c if c.isalnum() else " " for c in t).split()
    kept = [w for w in ws if w not in ("a", "an", "the")] or ws
    return "".join(w[:-1] if len(w) > 3 and w.endswith("s") and not w.endswith("ss") else w for w in kept)

def eff_k(ks):
    if not ks: return 0.0
    c = Counter(ks); tot = sum(c.values())
    return math.exp(-sum((v / tot) * math.log(v / tot) for v in c.values()))

# Merge part1 + part2 labels for Rater A and Rater B
la = {**json.loads((WIN / "c5_p1_labels_p1_a.json").read_text("utf-8")),
      **json.loads((WIN / "c5_p1_labels_p2_a.json").read_text("utf-8"))}
lb = {**json.loads((WIN / "c5_p1_labels_p1_b.json").read_text("utf-8")),
      **json.loads((WIN / "c5_p1_labels_p2_b.json").read_text("utf-8"))}
(P1 / "labels_a.json").write_text(json.dumps(la, indent=2), "utf-8")
(P1 / "labels_b.json").write_text(json.dumps(lb, indent=2), "utf-8")

# Inter-rater binary V agreement
ag = tot = 0
for k in sorted(la):
    for nm, v in la[k].items():
        b = lb[k][nm]
        ag += int((v[0] == "V") == (b[0] == "V"))
        tot += 1
print(f"Inter-rater binary V agreement: {ag}/{tot} ({ag/tot:.3f})")

rows = [json.loads(l) for l in (P1 / "p1_comparison.jsonl").read_text("utf-8").splitlines() if l.strip()]

def get_arm(rec, arm, mi):
    if arm == "A":
        return [{"seed": r["seed"], "answer": e["answer"], "ids": e["ids"], "attempts": e["attempts"], "seconds": e["seconds"]}
                for r in rec["arm_a"] for e in r["entries"] if e["index"] == mi]
    if arm == "C":
        return [{"seed": r["seed"], "answer": e["answer"], "ids": e["ids"], "attempts": e["attempts"], "seconds": e["seconds"],
                 "score": e["member_check_score"], "m_rej": e["member_rejected"], "exhausted": e["retries_exhausted"]}
                for r in rec["arm_c"] for e in r["entries"] if e["index"] == mi]
    if arm == "B":
        return [{"seed": x["seed"], "answer": x["answer"], "ids": x["ids"], "attempts": x["att"], "seconds": x["seconds"],
                 "score": x["score"], "m_rej": x["member_rejected"], "exhausted": x["exhausted"]}
                for x in rec["arm_b_by_m"][mi]]
    d = rec["arm_d_by_m"][mi]
    if d["same_as_c"]:
        return get_arm(rec, "C", mi)
    return [{"seed": x["seed"], "answer": x["answer"], "ids": x["ids"], "attempts": x["att"], "seconds": x["seconds"],
             "score": x["score"], "m_rej": x["member_rejected"], "exhausted": x["exhausted"]}
            for x in d["rows"]]

def eval_slice(name, items, K, lm):
    """items: list of (rec, mi)."""
    print(f"\n=== {name} (K={K}, {len(items)} marker pools) ===")
    print(f"{'Arm':10s} {'Valid':>6s} {'Kinds':>6s} {'EffK':>5s} {'Dup':>5s} {'Top1':>5s} {'Rare':>5s} {'W':>5s} {'U':>5s} {'G':>5s} {'UNF':>5s} {'att':>4s} {'ms':>5s} {'K/10s(1k)':>9s} {'K/60s(2k)':>9s}")
    # Rare kinds defined from Arm A over all 16 draws
    rare = {}
    for rec, mi in items:
        key = f"{rec['pid']}_{mi}"
        vc = Counter()
        for e in get_arm(rec, "A", mi):
            if e["answer"] != "<unfinished>":
                t, ck = lm[key][e["answer"]]
                if t == "V": vc[ck] += 1
        rare[key] = {k for k, c in vc.items() if c == 1}
    for arm in ("A", "B", "C", "D"):
        vs, ks, efs, ds, t1s, rcs, atts, mss = [], [], [], [], [], [], [], []
        tags = Counter(); n_tot = 0
        for rec, mi in items:
            key = f"{rec['pid']}_{mi}"
            picks = get_arm(rec, arm, mi)[:K]
            vk = []
            for pk in picks:
                ans = pk["answer"]
                atts.append(pk["attempts"])
                mss.append(pk["seconds"] * 1000.0)
                if ans == "<unfinished>":
                    tags["UNF"] += 1
                else:
                    t, ck = lm[key][ans]
                    tags[t] += 1
                    if t == "V": vk.append(ck)
                n_tot += 1
            vs.append(len(vk) / K); ks.append(len(set(vk))); efs.append(eff_k(vk))
            ds.append(1.0 - len({norm(p["answer"]) for p in picks if p["answer"] != "<unfinished>"}) / K)
            if vk: t1s.append(Counter(vk).most_common(1)[0][1] / len(vk))
            if rare[key]: rcs.append(len(set(vk) & rare[key]) / len(rare[key]))
        enc_ms = float(np.mean(mss)); km = float(np.mean(ks))
        k10 = km / (K * (4.0 + enc_ms / 1000.0)) * 10.0
        k60 = km / (K * (13.2 + enc_ms / 1000.0)) * 60.0
        print(f"{arm:10s} {np.mean(vs):6.3f} {km:6.2f} {np.mean(efs):5.2f} {np.mean(ds):5.3f} {np.mean(t1s) if t1s else 0:5.3f} {np.mean(rcs) if rcs else 0:5.3f} {tags['W']/n_tot:5.3f} {tags['U']/n_tot:5.3f} {tags['G']/n_tot:5.3f} {tags['UNF']/n_tot:5.3f} {np.mean(atts):4.2f} {enc_ms:5.0f} {k10:9.3f} {k60:9.3f}")

def pool_items(pred):
    return [(r, mi) for r in rows if pred(r) for mi in range(len(r["markers"]))]

slices = [
    ("ORIG OPEN p0..p7", pool_items(lambda r: r["pid"] < 8)),
    ("ORIG REST p8..p9", pool_items(lambda r: r["pid"] in (8, 9))),
    ("FRESH OPEN p10..p15", pool_items(lambda r: 10 <= r["pid"] <= 15)),
    ("FRESH REST p16..p17", pool_items(lambda r: r["pid"] in (16, 17))),
    ("FRESH MULTI p18..p19", pool_items(lambda r: r["pid"] >= 18)),
    ("ALL OPEN+MULTI (18 pools)", pool_items(lambda r: r["kind"] != "restrictive")),
    ("ALL REST (4 pools)", pool_items(lambda r: r["kind"] == "restrictive")),
    ("ALL 22 pools", pool_items(lambda r: True)),
]
for nm, it in slices:
    for K in (8, 16):
        if nm in ("ORIG OPEN p0..p7", "ALL OPEN+MULTI (18 pools)", "ALL 22 pools") or K == 16:
            eval_slice(f"{nm} [Rater A]", it, K, la)
    if nm in ("ORIG OPEN p0..p7", "ALL OPEN+MULTI (18 pools)", "ALL 22 pools"):
        eval_slice(f"{nm} [Rater B]", it, 16, lb)
        eval_slice(f"{nm} [Rater B]", it, 8, lb)

# Per-prompt K=16 A vs B vs C vs D delta (Rater A)
print("\n=== PER-POOL K=16 VALID KINDS (VALID) [Rater A] ===")
for r in rows:
    for mi, ph in enumerate(r["markers"]):
        key = f"{r['pid']}_{mi}"
        parts = [f"{key}({r['kind'][:1]}) {ph[:22]:22s}:"]
        for arm in ("A", "B", "C", "D"):
            vk = [la[key][p["answer"]][1] for p in get_arm(r, arm, mi) if p["answer"] != "<unfinished>" and la[key][p["answer"]][0] == "V"]
            parts.append(f"{arm}={len(set(vk)):2d}({len(vk):2d}V)")
        print("  " + " ".join(parts))

# Warm latency report
print("\n=== WARM CACHE LATENCY ===")
for r in rows:
    if r["warm_a_ms"] is not None:
        print(f"  p{r['pid']} ({len(r['markers'])} markers): A(off)={r['warm_a_ms']}ms C(prod)={r['warm_c_ms']}ms | cold_16 A={r['t_arm_a_s']}s C={r['t_arm_c_s']}s")
