"""Exploratory tables: every name with both letters, by phrase, by place, and redundant kinds. Not part of the decision."""
import statistics as st
from collections import Counter, defaultdict

import score as S

got=S.draws();names={n['id']:n for n in S.lines('names.jsonl')}
lab={}
for r in 'ab':
    lab[r]={l['id']:{S.key(n):tuple(x) for n,x in zip(names[l['id']]['names'],l['labels'])} for l in S.lines(f'labels-{r}.jsonl')}
L=lambda r,p,x:('unf','') if x['unfinished'] else lab[r][p][S.key(x['answer'])]
G={p['id']:p['group'] for p in S.PLAN['prompts']}
for p in got:
    print('\n#',p,G[p],names[p]['phrase'])
    for a in S.ARMS: print('  ',a,':',' | '.join(f"{x['answer'] or '-'}[{L('a',p,x)[0]}{L('b',p,x)[0]}]" for _,x in sorted(got[p][a].items())))
for r in 'ab':
    g=defaultdict(list)
    for p in got:
        for a in S.ARMS:
            for x in got[p][a].values(): g[G[p],a].append(L(r,p,x)[0]=='V')
    print(r,{k:round(st.mean(v),2) for k,v in g.items()})
    base=[len({L(r,p,got[p]['base'][k])[1] for k in range(1,8) if L(r,p,got[p]['base'][k])[0]=='V'}) for p in got]
    fr=[len({L(r,p,got[p][S.FREE][k])[1] for k in range(1,8) if L(r,p,got[p][S.FREE][k])[0]=='V'}) for p in got]
    d=[x-y for x,y in zip(base,fr)];print(r,'kinds places1-7 base/free',st.mean(base),st.mean(fr),S.flip(d))
    # valid by phrase over five candidate arms+base ; failure letters
    print(r,'valid share by phrase',{names[p]['phrase']:round(st.mean(L(r,p,x)[0]=='V' for a in S.ARMS for x in got[p][a].values()),2) for p in got})
    c=Counter(L(r,p,x)[0] for p in got for a in S.ARMS for x in got[p][a].values());print(r,c)
    # base by place
    print(r,'base by place',[sum(L(r,p,got[p]['base'][k])[0]=='V' for p in got) for k in range(8)])
    ks=[len({L(r,p,x)[1] for a in S.ARMS for x in got[p][a].values() if L(r,p,x)[0]=='V'}) for p in got]; print(r,'kinds by all arms',ks)
    # redundancy: valid minus distinct
    print(r,'valid but redundant',{a:(sum(sum(L(r,p,x)[0]=='V' for x in got[p][a].values()) for p in got),sum(len({L(r,p,x)[1] for x in got[p][a].values() if L(r,p,x)[0]=='V'}) for p in got)) for a in S.ARMS})
    for a in S.ARMS[1:6]:
        d=[sum(L(r,p,x)[0]=='V' for x in got[p][a].values())/8-sum(L(r,p,x)[0]=='V' for x in got[p]['base'].values())/8 for p in got]
        k=[len({L(r,p,x)[1] for x in got[p][a].values() if L(r,p,x)[0]=='V'})-len({L(r,p,x)[1] for x in got[p]['base'].values() if L(r,p,x)[0]=='V'}) for p in got]
        print(r,a,'valid diff',round(st.mean(d),3),'se',round(st.stdev(d)/4,3),S.flip(d),'| kinds',round(st.mean(k),2),'se',round(st.stdev(k)/4,2))
