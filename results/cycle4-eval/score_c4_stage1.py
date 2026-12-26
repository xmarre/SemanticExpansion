"""Frozen Cycle-4 Stage 1 scorer: evaluates ALL 7 strictly history-free deterministic policies
on 10 fresh prompts (8 open + 2 restrictive) x 16 anchored seeds (K=1, 4, 8, 16), using
blind labels from TWO independent isolated raters.
"""
import hashlib, json, math, pathlib, re
from collections import Counter
import numpy as np

S1 = pathlib.Path('/home/toor/semantic-expansion-runs/cycle4-eval/stage1')
WIN = pathlib.Path('/mnt/c/Users/marre/.gemini/antigravity/brain/3b41a441-36f9-4898-9617-be946cabab3a/scratch')

def norm(t):
    t = re.sub("['\u2019]", '', t.lower())
    ws = ''.join(c if c.isalnum() else ' ' for c in t).split()
    kept = [w for w in ws if w not in ('a', 'an', 'the')] or ws
    return ''.join(w[:-1] if len(w) > 3 and w.endswith('s') and not w.endswith('ss') else w for w in kept)

def eff_k(ks):
    if not ks: return 0.0
    c = Counter(ks); tot = sum(c.values())
    return math.exp(-sum((v / tot) * math.log(v / tot) for v in c.values()))

def det_u01(pid: int, seed: int) -> float:
    h = hashlib.blake2b(f"c4-soft:{pid}:{seed}".encode(), digest_size=8).digest()
    return int.from_bytes(h, "little") / (1 << 64)

la = json.loads((WIN / 'c4_s1_labels_a.json').read_text())
lb = json.loads((WIN / 'c4_s1_labels_b.json').read_text())
(S1 / 'labels_a.json').write_text(json.dumps(la, indent=2))
(S1 / 'labels_b.json').write_text(json.dumps(lb, indent=2))

# Inter-rater agreement
ag = tot = 0
for pid in sorted(la):
    for nm, a in la[pid].items():
        b = lb[pid][nm]
        ag += int((a[0] == 'V') == (b[0] == 'V'))
        tot += 1
print(f"Inter-rater binary V agreement: {ag}/{tot} ({ag/tot:.3f})")

rows = [json.loads(l) for l in (S1 / 'stage1_raw.jsonl').read_text().splitlines() if l.strip()]
by_p = {}
for r in rows:
    by_p.setdefault(r['pid'], []).append(r)
for pid in by_p:
    by_p[pid].sort(key=lambda x: x['seed'])

# Rare valid definition: valid canonical kind appearing at most once across raw_anc 16 draws OR across all rated draws (compute across raw_anc for clean baseline-anchored rarity)
def pick_policy(pol: str, rec: dict) -> tuple[dict, float, int]:
    """Return (chosen_attempt_dict, total_encoder_ms, n_checks_run)."""
    f2, f0 = rec['fam_t2'], rec['fam_t0']
    if pol == 'raw_anc':
        return f2[0], f2[0]['gen_ms'], 0
    if pol == 't0_fb':
        return f0[0], f0[0]['gen_ms'], 0
    if pol == 'rej_cm0':
        gen_ms = chk_ms = 0.0; n_c = 0
        best = f2[0]
        for a in f2:
            gen_ms += a['gen_ms']; chk_ms += a['cm_cached_ms']; n_c += 1
            if a['cm_cached'] > best['cm_cached']: best = a
            if a['cm_cached'] >= 0.0:
                return a, gen_ms + chk_ms, n_c
        return best, gen_ms + chk_ms, n_c
    if pol == 'bo2_cm':
        a0, a1 = f2[0], f2[1]
        ms = a0['gen_ms'] + a1['gen_ms'] + a0['cm_cached_ms'] + a1['cm_cached_ms']
        return (a0 if a0['cm_cached'] >= a1['cm_cached'] else a1), ms, 2
    if pol == 'bo2_e_cm0':
        a0 = f2[0]
        ms = a0['gen_ms'] + a0['cm_cached_ms']
        if a0['cm_cached'] >= 0.0:
            return a0, ms, 1
        a1 = f2[1]
        ms += a1['gen_ms'] + a1['cm_cached_ms']
        return (a0 if a0['cm_cached'] >= a1['cm_cached'] else a1), ms, 2
    if pol == 'sig2_cm':
        a0, a1 = f2[0], f2[1]
        ms = a0['gen_ms'] + a1['gen_ms'] + a0['cm_cached_ms'] + a1['cm_cached_ms']
        w0 = 1.0 / (1.0 + math.exp(-max(-20, min(20, a0['cm_cached'] / 4.0))))
        w1 = 1.0 / (1.0 + math.exp(-max(-20, min(20, a1['cm_cached'] / 4.0))))
        p0 = w0 / max(1e-9, w0 + w1)
        return (a0 if det_u01(rec['pid'], rec['seed']) < p0 else a1), ms, 2
    if pol == 'bo2_mr_0chk':
        a0, a1 = f2[0], f2[1]
        ms = a0['gen_ms'] + a1['gen_ms']
        return (a0 if a0['min_rest_lp'] >= a1['min_rest_lp'] else a1), ms, 0
    if pol == 'bo2_cm_mr':
        a0, a1 = f2[0], f2[1]
        ms = a0['gen_ms'] + a1['gen_ms'] + a0['cm_cached_ms'] + a1['cm_cached_ms']
        s0 = a0['cm_cached'] + 2.0 * a0['min_rest_lp']
        s1 = a1['cm_cached'] + 2.0 * a1['min_rest_lp']
        return (a0 if s0 >= s1 else a1), ms, 2
    if pol == 't0_fb_rej_cm0':
        gen_ms = chk_ms = 0.0; n_c = 0
        best = f0[0]
        for a in f0:
            gen_ms += a['gen_ms']; chk_ms += a['cm_cached_ms']; n_c += 1
            if a['cm_cached'] > best['cm_cached']: best = a
            if a['cm_cached'] >= 0.0:
                return a, gen_ms + chk_ms, n_c
        return best, gen_ms + chk_ms, n_c
    raise ValueError(pol)

POLS = ['raw_anc', 't0_fb', 'rej_cm0', 'bo2_e_cm0', 'bo2_cm', 'sig2_cm', 'bo2_mr_0chk', 'bo2_cm_mr', 't0_fb_rej_cm0']

def eval_subset(pids, K, lbl_map, *, tag_name):
    print(f"\n=== {tag_name} (K={K} rendered images, {len(pids)} prompts) ===")
    print(f"{'Policy':15s} {'Valid':>6s} {'Kinds':>6s} {'EffK':>5s} {'P>=1':>5s} {'Dup':>5s} {'Top1':>5s} {'Rare':>5s} {'W':>5s} {'U':>5s} {'G':>5s} {'UNF':>4s} {'encMs':>6s} {'K/10s(1k)':>9s} {'K/60s(2k)':>9s}")
    # Define rare kinds from raw_anc across all 16 draws
    rare_by_p = {}
    for pid in pids:
        vc = Counter()
        for rec in by_p[pid]:
            ans = rec['fam_t2'][0]['text']
            if ans != '<unfinished>':
                tg, ck = lbl_map[str(pid)][ans]
                if tg == 'V': vc[ck] += 1
        rare_by_p[pid] = {k for k, c in vc.items() if c == 1}
    for pol in POLS:
        vs, ks, efs, p1, ds, t1s, rcs, ems = [], [], [], [], [], [], [], []
        tags = Counter(); tot = 0
        for pid in pids:
            recs = by_p[pid][:K]
            picks, ms_tot = [], 0.0
            for rec in recs:
                pk, ms, _ = pick_policy(pol, rec)
                picks.append(pk); ms_tot += ms
            vk = []
            for pk in picks:
                ans = pk['text']
                if ans == '<unfinished>':
                    tags['UNF'] += 1
                else:
                    tg, ck = lbl_map[str(pid)][ans]
                    tags[tg] += 1
                    if tg == 'V': vk.append(ck)
                tot += 1
            vs.append(len(vk) / K); ks.append(len(set(vk))); efs.append(eff_k(vk))
            p1.append(int(len(vk) > 0))
            ds.append(1.0 - len({norm(pk['text']) for pk in picks if pk['text'] != '<unfinished>'}) / K)
            if vk: t1s.append(Counter(vk).most_common(1)[0][1] / len(vk))
            if rare_by_p[pid]:
                rcs.append(len(set(vk) & rare_by_p[pid]) / len(rare_by_p[pid]))
            ems.append(ms_tot / K)
        enc_ms = float(np.mean(ems)); km = float(np.mean(ks))
        k10_1k = km / (K * (4.0 + enc_ms / 1000.0)) * 10.0
        k60_2k = km / (K * (13.2 + enc_ms / 1000.0)) * 60.0
        print(f"{pol:15s} {np.mean(vs):6.3f} {km:6.2f} {np.mean(efs):5.2f} {np.mean(p1):5.3f} {np.mean(ds):5.3f} {np.mean(t1s) if t1s else 0:5.3f} {np.mean(rcs) if rcs else 0:5.3f} {tags['W']/tot:5.3f} {tags['U']/tot:5.3f} {tags['G']/tot:5.3f} {tags['UNF']/tot:4.2f} {enc_ms:6.0f} {k10_1k:9.3f} {k60_2k:9.3f}")

open_p = list(range(8))
rest_p = [8, 9]
eval_subset(open_p, 8, la, tag_name="OPEN Rater A")
eval_subset(open_p, 16, la, tag_name="OPEN Rater A")
eval_subset(open_p, 16, lb, tag_name="OPEN Rater B")
eval_subset(rest_p, 16, la, tag_name="RESTRICTIVE Rater A")
eval_subset(open_p, 4, la, tag_name="OPEN Rater A")
eval_subset(open_p, 1, la, tag_name="OPEN Rater A")
print("\n=== PER-PROMPT K=16 VALID KINDS (OPEN 0..7, Rater A): raw_anc vs rej_cm0 vs bo2_cm vs t0_fb vs t0_fb_rej_cm0 ===")
for pid in list(range(10)):
    line = [f"p{pid:d}({'O' if pid<8 else 'R'}):"]
    for pol in ('raw_anc', 't0_fb', 'rej_cm0', 'bo2_e_cm0', 'bo2_cm', 't0_fb_rej_cm0'):
        vk = []
        for rec in by_p[pid][:16]:
            pk, _, _ = pick_policy(pol, rec)
            if pk['text'] != '<unfinished>':
                tg, ck = la[str(pid)][pk['text']]
                if tg == 'V': vk.append(ck)
        line.append(f"{pol}={len(set(vk)):2d}({len(vk):2d}V)")
    print("  " + " ".join(line))
