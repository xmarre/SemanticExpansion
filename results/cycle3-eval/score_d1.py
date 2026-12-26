import json, pathlib
from collections import Counter
import numpy as np

D_DIR = pathlib.Path('/home/toor/semantic-expansion-runs/cycle3-eval/stage_d')
WIN = pathlib.Path('/mnt/c/Users/marre/.gemini/antigravity/brain/3b41a441-36f9-4898-9617-be946cabab3a/scratch')
la = json.loads((WIN / 'd1_labels_a.json').read_text())
lb = json.loads((WIN / 'd1_labels_b.json').read_text())
# Freeze copies into run dir
(D_DIR / 'd1_labels_a.json').write_text(json.dumps(la, indent=2))
(D_DIR / 'd1_labels_b.json').write_text(json.dumps(lb, indent=2))

rows = [json.loads(l) for l in (D_DIR / 'd1_split_temp.jsonl').read_text().splitlines() if l.strip()]
# Inter-rater agreement
agree = tot = 0
for pid in sorted(la):
    for nm, a in la[pid].items():
        b = lb[pid][nm]
        agree += int((a[0] == 'V') == (b[0] == 'V'))
        tot += 1
print(f"Inter-rater binary V agreement: {agree}/{tot} ({agree/tot:.3f})")

print("\n=== D1 CONTINUATION-TEMPERATURE TEST (held-out prompts 8..15, 8 draws/prompt) ===")
for arm in ('t2.0', 't0.7', 't0.0'):
    sub = [r for r in rows if r['arm'] == arm]
    va_all, vb_all, ka_p, kb_p, dups_p, tags_a = [], [], [], [], [], Counter()
    for pid in range(8, 16):
        ps = [r for r in sub if r['pid'] == pid]
        ka, kb, seen_a = set(), set(), set()
        dups = 0
        for r in ps:
            ans = r['answer']
            if ans == '<unfinished>':
                va_all.append(0); vb_all.append(0); tags_a['UNF'] += 1; continue
            ta, ca = la[str(pid)][ans]
            tb, cb = lb[str(pid)][ans]
            va_all.append(int(ta == 'V')); vb_all.append(int(tb == 'V')); tags_a[ta] += 1
            if ta == 'V':
                if ca in ka: dups += 1
                ka.add(ca)
            if tb == 'V': kb.add(cb)
        ka_p.append(len(ka)); kb_p.append(len(kb)); dups_p.append(dups)
    print(f"  {arm}: valid A={np.mean(va_all):.3f} B={np.mean(vb_all):.3f} | kinds/8 A={np.mean(ka_p):.2f} B={np.mean(kb_p):.2f} | valid_dups/8={np.mean(dups_p):.2f} | tags_A={dict(tags_a)}")
    print(f"        per-prompt kinds A={ka_p} B={kb_p}")

# Paired diffs vs t2.0
for arm in ('t0.7', 't0.0'):
    da, db = [], []
    for pid in range(8, 16):
        def kc(arm_, lb_):
            return len({lb_[str(pid)][r['answer']][1] for r in rows if r['arm']==arm_ and r['pid']==pid and r['answer']!='<unfinished>' and lb_[str(pid)][r['answer']][0]=='V'})
        da.append(kc(arm, la) - kc('t2.0', la))
        db.append(kc(arm, lb) - kc('t2.0', lb))
    print(f"  {arm} - t2.0 kinds: A={da} (mean {np.mean(da):+.2f}), B={db} (mean {np.mean(db):+.2f})")
