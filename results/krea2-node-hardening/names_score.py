"""Valid names and different valid kinds for each way of picking seeds. Run: ``python names_score.py``."""
import json
from pathlib import Path
from collections import Counter
from itertools import combinations
load=lambda f: [json.loads(x) for x in (Path(__file__).parent/f).read_text('utf-8').splitlines()]
N,L,A=load('names.jsonl'),load('names-labels.jsonl'),load('answers.jsonl')
pools=[a['pool'] for a in A]
anch,ib=[[[(e['slot'],e['answer']) for e in a[m]] for a in A] for m in ('anchored','independent_blocks')]
lab=[]
for n,l in zip(N,L):
    assert n['id']==l['id'] and len(n['names'])==len(l['labels']); lab.append({a:(b[1].lower() if b[0]=='V' else None) for a,b in zip(n['names'],l['labels'])})
g=lambda i,x: lab[i].get(x) if x else None
mean=lambda v: round(sum(v)/len(v),3)
res={}
for nm,arr in (('pool, seeds 0-7',[[x for x in p] for p in pools]),('anchored',[[x for _,x in p] for p in anch]),('independent_blocks',[[x for _,x in p] for p in ib])):
    k=[[g(i,x) for x in p] for i,p in enumerate(arr)]
    kinds=[len(set(p)-{None}) for p in k]
    three=[mean([len({p[a] for a in c}-{None}) for c in combinations(range(8),3)]) for p in k]
    res[nm]=dict(valid=mean([x is not None for p in k for x in p]),valid_by_prompt=[sum(x is not None for x in p) for p in k],kinds8=mean(kinds),kinds_by_prompt=kinds,kinds3=mean(three))
k=[[g(i,x) for x in p] for i,p in enumerate(pools)]
free=lambda n: mean([sum(1-(1-c/8)**n for q,c in Counter(p).items() if q) for p in k])
res['fixed_8, random seeds (expected)']=dict(kinds8=free(8),kinds3=free(3))
for nm,arr in (('anchored',anch),('independent_blocks',ib)):
    a=[g(i,x) is not None for i,p in enumerate(arr) for s,x in p if s==0]; b=[g(i,x) is not None for i,p in enumerate(arr) for s,x in p if s]
    res[nm]['valid slot 0']=[sum(a),len(a)]; res[nm]['valid slots 1-7']=[sum(b),len(b)]
res['two markers']={N[i]['phrase']:[sum(v is not None for v in lab[i].values()),len(lab[i])] for i in range(12,18)}
print(json.dumps(res,indent=1))
