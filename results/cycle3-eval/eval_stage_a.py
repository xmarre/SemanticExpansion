"""Frozen leak-free evaluation of Stage A (encoder-only candidate validity signals)."""
import os
import json, math, pathlib, re
from collections import Counter, defaultdict
import numpy as np

RUNS = pathlib.Path(os.path.expanduser('~/semantic-expansion-runs'))
SE = RUNS / 'se-pr5' / 'results'
SC = RUNS / 'cycle3-eval' / 'stage_a_scores.jsonl'

def roc_auc(y, s):
    y, s = np.asarray(y, float), np.asarray(s, float)
    m = np.isfinite(y) & np.isfinite(s)
    y, s = y[m], s[m]
    p, n = s[y == 1], s[y == 0]
    if not len(p) or not len(n):
        return float('nan')
    d = p[:, None] - n[None, :]
    return float(((d > 0).sum() + 0.5 * (d == 0).sum()) / (len(p) * len(n)))

def norm(t):
    t = re.sub("['\u2019]", '', t.lower())
    ws = ''.join(c if c.isalnum() else ' ' for c in t).split()
    kept = [w for w in ws if w not in ('a', 'an', 'the')] or ws
    return ''.join(w[:-1] if len(w) > 3 and w.endswith('s') and not w.endswith('ss') else w for w in kept)

def eff_k(ks):
    if not ks: return 0.0
    c = Counter(ks); tot = sum(c.values())
    return math.exp(-sum((v / tot) * math.log(v / tot) for v in c.values()))

# Load blind ground-truth labels (TWO raters for both ci_base and fresh!)
ci_names = {json.loads(l)['id']: json.loads(l)['names'] for l in (SE / 'krea2-candidate-instructions/names.jsonl').read_text().splitlines() if l.strip()}
ci_la = {json.loads(l)['id']: json.loads(l)['labels'] for l in (SE / 'krea2-candidate-instructions/labels-a.jsonl').read_text().splitlines() if l.strip()}
ci_lb = {json.loads(l)['id']: json.loads(l)['labels'] for l in (SE / 'krea2-candidate-instructions/labels-b.jsonl').read_text().splitlines() if l.strip()}
ci_map_a, ci_map_b = {}, {}
for pid, nms in ci_names.items():
    for nm, a, b in zip(nms, ci_la[pid], ci_lb[pid]):
        ci_map_a[(pid, nm.strip().lower())] = (a[0], a[0] == 'V' and nm or '')
        ci_map_b[(pid, nm.strip().lower())] = (b[0], b[0] == 'V' and nm or '')

fr_bl = {int(json.loads(l)['id']): json.loads(l)['answers'] for l in (SE / 'krea2-phrase-fresh/blind-answers.jsonl').read_text().splitlines() if l.strip()}
fr_la = {int(json.loads(l)['id']): json.loads(l)['labels'] for l in (SE / 'krea2-phrase-fresh/answer-labels-a.jsonl').read_text().splitlines() if l.strip()}
fr_lb = {int(json.loads(l)['id']): json.loads(l)['labels'] for l in (SE / 'krea2-phrase-fresh/answer-labels-b.jsonl').read_text().splitlines() if l.strip()}
fr_map_a, fr_map_b = {}, {}
for pid, nms in fr_bl.items():
    for nm, a, b in zip(nms, fr_la[pid], fr_lb[pid]):
        fr_map_a[(pid, norm(nm))] = (a[0], a[1] if a[0] == 'V' else '')
        fr_map_b[(pid, norm(nm))] = (b[0], b[1] if b[0] == 'V' else '')

rows = []
for line in SC.read_text().splitlines():
    if not line.strip(): continue
    r = json.loads(line)
    ds, pid, ans = r['ds'], r['pid'], r['answer']
    if ds == 'ci_base':
        la = ci_map_a.get((pid, ans.strip().lower()))
        lb = ci_map_b.get((pid, ans.strip().lower()))
        if la is None or lb is None: continue
        split = 'dev' if pid < 8 else 'eval'
    else:
        la = fr_map_a.get((pid, norm(ans)))
        lb = fr_map_b.get((pid, norm(ans)))
        if la is None or lb is None: continue
        split = 'fresh'
    ch = r['checks']
    rows.append({
        'ds': ds, 'split': split, 'pid': f"{ds}_{pid}", 'place': r['place'],
        'answer': ans, 'tag_a': la[0], 'tag_b': lb[0],
        'va': int(la[0] == 'V'), 'vb': int(lb[0] == 'V'), 'kind_a': la[1],
        'n_toks': r['n_toks'], 'sum_lp': r['sum_lp'], 'mean_lp': r['mean_lp'],
        'first_lp': r['first_lp'], 'neg_first_ent': -r['first_ent'], 'first_margin': r['first_margin'],
        'min_rest_lp': r['min_rest_lp'], 'mean_rest_lp': r['mean_rest_lp'],
        'neg_max_rest_ent': -r['max_rest_ent'], 'neg_mean_rest_ent': -r['mean_rest_ent'],
        'min_rest_margin': r['min_rest_margin'],
        'chk_whole': ch['whole'], 'chk_member': ch['member'], 'chk_real': ch['real'], 'chk_specific': ch['specific'],
        'chk_min': min(ch.values()), 'chk_wmr': min(ch['whole'], ch['member'], ch['real']),
        'chk_wm': min(ch['whole'], ch['member']), 'chk_mr': 0.5 * (ch['member'] + ch['real']),
        'tf_ms': r['tf_ms'], 'chk_ms_tot': sum(r['chk_ms'].values()),
        'chk_ms_wm': r['chk_ms']['whole'] + r['chk_ms']['member'],
    })

print(f"Total joined: {len(rows)} | " + ", ".join(f"{s}={sum(r['split']==s for r in rows)}(vA={np.mean([r['va'] for r in rows if r['split']==s]):.3f})" for s in ('dev','eval','fresh')))
print(f"Mean latency: tf={np.mean([r['tf_ms'] for r in rows]):.1f} ms, chk_wm={np.mean([r['chk_ms_wm'] for r in rows]):.1f} ms, chk_all4={np.mean([r['chk_ms_tot'] for r in rows]):.1f} ms")

feats = [
    'sum_lp', 'mean_lp', 'first_lp', 'neg_first_ent', 'first_margin',
    'min_rest_lp', 'mean_rest_lp', 'neg_max_rest_ent', 'neg_mean_rest_ent', 'min_rest_margin',
    'chk_whole', 'chk_member', 'chk_real', 'chk_specific', 'chk_wm', 'chk_wmr', 'chk_mr', 'chk_min',
]
print(f"\n{'Feature':18s} {'DevA':>6s} {'EvalA':>6s} {'EvalB':>6s} {'FrshA':>6s} {'FrshB':>6s} {'WP(ev+fr)':>9s}")
for f in feats:
    vals = []
    for sp, yk in [('dev','va'),('eval','va'),('eval','vb'),('fresh','va'),('fresh','vb')]:
        sub = [r for r in rows if r['split'] == sp]
        vals.append(roc_auc([r[yk] for r in sub], [r[f] for r in sub]))
    ef = [r for r in rows if r['split'] in ('eval', 'fresh')]
    waucs = []
    for pid in sorted({r['pid'] for r in ef}):
        sub = [r for r in ef if r['pid'] == pid]
        w = roc_auc([r['va'] for r in sub], [r[f] for r in sub])
        if math.isfinite(w): waucs.append(w)
    print(f"{f:18s} {vals[0]:6.3f} {vals[1]:6.3f} {vals[2]:6.3f} {vals[3]:6.3f} {vals[4]:6.3f} {np.mean(waucs):9.3f}")

# Failure-class breakdown for min_rest_lp, chk_whole, chk_member on eval+fresh
ef_rows = [r for r in rows if r['split'] in ('eval', 'fresh')]
print("\nMean by tag (eval+fresh, rater A):")
for tg in sorted({r['tag_a'] for r in ef_rows}):
    sub = [r for r in ef_rows if r['tag_a'] == tg]
    print(f"  {tg} (n={len(sub):2d}): sum_lp={np.mean([r['sum_lp'] for r in sub]):6.2f} first_lp={np.mean([r['first_lp'] for r in sub]):5.2f} min_rest={np.mean([r['min_rest_lp'] for r in sub]):5.2f} whole={np.mean([r['chk_whole'] for r in sub]):6.2f} member={np.mean([r['chk_member'] for r in sub]):6.2f} real={np.mean([r['chk_real'] for r in sub]):6.2f}")

# Dev-calibrated rejection on held-out eval + fresh (14 prompts!)
print("\nDev-calibrated thresholds (q10 & q20 of dev valid) applied to held-out eval+fresh (14 prompts, 8 draws/prompt):")
for f in ('min_rest_lp', 'sum_lp', 'chk_whole', 'chk_wm', 'chk_wmr'):
    dv = sorted(r[f] for r in rows if r['split'] == 'dev' and r['va'] == 1)
    for q in (0.10, 0.20):
        thr = dv[int(q * (len(dv) - 1))]
        kept = [r for r in ef_rows if r[f] >= thr]
        rej_v = sum(1 for r in ef_rows if r[f] < thr and r['va'] == 1)
        tot_v = sum(1 for r in ef_rows if r['va'] == 1)
        rej_i = sum(1 for r in ef_rows if r[f] < thr and r['va'] == 0)
        tot_i = sum(1 for r in ef_rows if r['va'] == 0)
        v_rate = np.mean([r['va'] for r in kept]) if kept else 0.0
        # Mean valid kinds remaining per prompt (out of 8)
        ks_all = [len({r['kind_a'] for r in ef_rows if r['pid'] == p and r['va'] == 1}) for p in sorted({r['pid'] for r in ef_rows})]
        ks_kp = [len({r['kind_a'] for r in kept if r['pid'] == p and r['va'] == 1}) for p in sorted({r['pid'] for r in ef_rows})]
        print(f"  {f:12s} q{int(q*100):02d} (t={thr:6.2f}): kept={len(kept):3d}/{len(ef_rows)} valid={v_rate:.3f} (base {np.mean([r['va'] for r in ef_rows]):.3f}) rej_inv={rej_i}/{tot_i} ({rej_i/max(1,tot_i):.0%}) rej_val={rej_v}/{tot_v} ({rej_v/max(1,tot_v):.0%}) kinds={np.mean(ks_kp):.2f}/{np.mean(ks_all):.2f}")
