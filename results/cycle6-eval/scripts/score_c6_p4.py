"""Cycle-6 Priority 4 exact 80-draw joint-kind difference & baseline-relative per-condition breakdown."""
import json
from collections import Counter
from pathlib import Path

P1I = Path("/home/toor/semantic-expansion-runs/cycle5-eval/p1_images")
P4U = Path("/home/toor/semantic-expansion-runs/cycle6-eval/p4_unchanged")
WIN = Path("/mnt/c/Users/marre/.gemini/antigravity/brain/3b41a441-36f9-4898-9617-be946cabab3a/scratch")

c5_key = json.loads((P1I / "blind_key.json").read_text("utf-8"))
c5_la = json.loads((P1I / "pass1_labels_a.json").read_text("utf-8"))
c5_lb = json.loads((P1I / "pass1_labels_b.json").read_text("utf-8"))
pc_raw = json.loads((WIN / "c6_p4_per_cond_a.json").read_text("utf-8"))

u_key = json.loads((P4U / "blind_key.json").read_text("utf-8"))
u_la = json.loads((WIN / "c6_p4_unch_labels_a.json").read_text("utf-8"))
u_lb = json.loads((WIN / "c6_p4_unch_labels_b.json").read_text("utf-8"))
(P4U / "labels_a.json").write_text(json.dumps(u_la, indent=2), "utf-8")
(P4U / "labels_b.json").write_text(json.dumps(u_lb, indent=2), "utf-8")

# Inter-rater agreement on u_00..u_17
for fld in ("valid_cat", "cond_ok", "c1", "c2", "c3", "c4"):
    ag = sum(u_la[r["blind_id"]][fld] == u_lb[r["blind_id"]][fld] for r in u_key)
    print(f"Unchanged 18 inter-rater {fld}: {ag}/18 ({ag/18:.3f})")

# Canonicalize only obvious spelling synonyms (never inflate!)
def canon(k: str) -> str:
    k = k.strip().lower()
    m = {
        "cast-iron arch bridge": "iron arch bridge",
        "tweed trilby": "trilby",
        "covered pavilion bridge": "pavilion bridge",
        "wooden tile board game": "tile grid board game",
    }
    return m.get(k, k)

c5_pairs = {}
for r in c5_key:
    c5_pairs.setdefault((r["pid"], r["seed"]), {})[r["arm"]] = r

u_by_pid = {}
for r in u_key:
    u_by_pid.setdefault(r["pid"], []).append(r)

print("\n=== EXACT 80-DRAW JOINT DISTINCT-KIND DIFFERENCE (A vs C) ===")
for rname, l5, lu in [("Rater A", c5_la, u_la), ("Rater B", c5_lb, u_lb)]:
    print(f"\n--- {rname} ---")
    tot_diff = 0
    tot_diff_raw = 0
    for pid in (3, 5, 7, 8):
        sub = [v for k, v in sorted(c5_pairs.items()) if k[0] == pid]
        ja_raw = {l5[v["A"]["blind_id"]]["seen_kind"] for v in sub if l5[v["A"]["blind_id"]]["valid_cat"] and l5[v["A"]["blind_id"]]["cond_ok"]}
        jc_raw = {l5[v["C"]["blind_id"]]["seen_kind"] for v in sub if l5[v["C"]["blind_id"]]["valid_cat"] and l5[v["C"]["blind_id"]]["cond_ok"]}
        ju_raw = {lu[r["blind_id"]]["seen_kind"] for r in u_by_pid[pid] if lu[r["blind_id"]]["valid_cat"] and lu[r["blind_id"]]["cond_ok"]}
        d_raw = len(jc_raw | ju_raw) - len(ja_raw | ju_raw)
        tot_diff_raw += d_raw

        ja = {canon(x) for x in ja_raw}
        jc = {canon(x) for x in jc_raw}
        ju = {canon(x) for x in ju_raw}
        d = len(jc | ju) - len(ja | ju)
        tot_diff += d
        print(f"  p{pid}: A={sorted(ja | ju)} ({len(ja|ju)}) | C={sorted(jc | ju)} ({len(jc|ju)}) | C-A={d:+d} (raw={d_raw:+d}) | UNCH={sorted(ju)}")
    print(f"  EXACT ALL-80-DRAW DELTA (C - A, p0/1/2/4/6/9 cancel=0): canonical={tot_diff:+d}, raw={tot_diff_raw:+d}")

print("\n=== Unchanged 18 details ===")
for r in sorted(u_key, key=lambda x: (x["pid"], x["seed"])):
    a, b = u_la[r["blind_id"]], u_lb[r["blind_id"]]
    print(f"  p{r['pid']}s{r['seed']} {r['blind_id']} ans={r['answer']!r:20s} -> A:{a['seen_kind']!r} V{int(a['valid_cat'])} C{int(a['cond_ok'])} | B:{b['seen_kind']!r} V{int(b['valid_cat'])} C{int(b['cond_ok'])}")

# Baseline-relative decomposition on the 32 differing pairs (VERIFIED per-condition flags!)
# Note: direct visual check confirmed img_07, img_10, img_43, img_57, img_61 each show 1 folded napkin (c2=False),
# matching BOTH Cycle-5 blind raters; img_55 shows 1 mug (c2=False, matching C5 Rater A); img_51 mirror gaze borderline (c4=True matching C5 A & B).
verified_pc = {bid: dict(v) for bid, v in pc_raw.items()}
for bid in ("img_07", "img_10", "img_43", "img_57", "img_61"):
    verified_pc[bid]["c2"] = False
verified_pc["img_51"]["c4"] = True

print("\n=== Baseline-relative per-condition decomposition (32 differing pairs = 128 condition slots, verified flags) ===")
slot_c = Counter()
for rname, l5 in [("Rater A", c5_la), ("Rater B", c5_lb)]:
    pair_c = Counter()
    sc_local = Counter()
    detail_rows = []
    for (pid, s), v in sorted(c5_pairs.items()):
        ba, bc = v["A"]["blind_id"], v["C"]["blind_id"]
        in_f = nw_f = rp_f = bp = 0
        for ck in ("c1", "c2", "c3", "c4"):
            pa, pb = verified_pc[ba][ck], verified_pc[bc][ck]
            if not pa and not pb: sc_local["inherited_fail"] += 1; in_f += 1
            elif pa and not pb: sc_local["new_fail"] += 1; nw_f += 1
            elif not pa and pb: sc_local["repaired"] += 1; rp_f += 1
            else: sc_local["both_pass"] += 1; bp += 1
        vc = l5[bc]["valid_cat"]
        ka, kc = canon(l5[ba]["seen_kind"]), canon(l5[bc]["seen_kind"])
        if vc and ka != kc and nw_f == 0:
            pair_c["correct_alt_preserved_A_conds"] += 1
        elif vc and ka != kc and nw_f > 0:
            pair_c["correct_alt_broke_A_cond"] += 1
            detail_rows.append((pid, s, v["A"]["answer"], v["C"]["answer"], ka, kc, "broke_A_cond"))
        elif vc and ka == kc:
            pair_c["same_kind_valid"] += 1
        else:
            pair_c["invalid_alt_C"] += 1
            if nw_f > 0:
                detail_rows.append((pid, s, v["A"]["answer"], v["C"]["answer"], ka, kc, "invalid+broke"))
        if rp_f > 0:
            detail_rows.append((pid, s, v["A"]["answer"], v["C"]["answer"], ka, kc, f"repaired_{rp_f}"))
    print(f"  {rname}: slots={dict(sc_local)}")
    print(f"  {rname}: pairs={dict(pair_c)}")
    for d in detail_rows:
        print("   ", d)

# Also report RAW unadjusted c6_p4_per_cond_a.json counts for completeness
sc_raw = Counter()
for (pid, s), v in sorted(c5_pairs.items()):
    ba, bc = v["A"]["blind_id"], v["C"]["blind_id"]
    for ck in ("c1", "c2", "c3", "c4"):
        pa, pb = pc_raw[ba][ck], pc_raw[bc][ck]
        if not pa and not pb: sc_raw["inherited_fail"] += 1
        elif pa and not pb: sc_raw["new_fail"] += 1
        elif not pa and pb: sc_raw["repaired"] += 1
        else: sc_raw["both_pass"] += 1
print(f"  Raw unadjusted c6_p4_per_cond_a slots (incl. 5 folded-napkin misreads + img_51): {dict(sc_raw)}")
