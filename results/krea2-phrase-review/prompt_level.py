import json,itertools
from collections import defaultdict,Counter
L=lambda f:[json.loads(l) for l in open(f) if l.strip()]
vk=lambda x:(x["kind"].strip().lower() if x and x["in_category"]=="yes" and x["valid"] and x["level"] in("confirmed","probable") and not x["invented"] and not x["hybrid"] and x["kind"] else None)
ok=lambda x:all(v=="yes" for v in x["conditions"].values())
def flip(d):
    d=[x for x in d if x]; o=sum(d); n=2**len(d)
    s=[sum(a*b for a,b in zip(t,d)) for t in itertools.product((1,-1),repeat=len(d))]
    return sum(x>=o for x in s)/n, sum(abs(x)>=abs(o) for x in s)/n
pooled=defaultdict(list)
for exp,arms in(("fresh",["plain","pool"]),("isolation",["plain","neutral","pool"])):
    d=f"results/krea2-phrase-{exp}/"; key=json.load(open(d+"key.json"))["images"]; ch=json.load(open(d+"choices.json"))["prompts"]
    for r in "ab":
        P={key[x["image_id"]]["prompt_id"]:x for x in L(d+f"rater-{r}-pass-1.jsonl")}
        full=[(p,i) for p in range(6) for i in(1,2,3) if all(f"p{p}.{a}{i}" in P for a in arms)]
        D={}
        for a in arms:
            D[a]={m:[len({vk(P[f"p{q}.{a}{i}"]) for q,i in full if q==p and (m=="any" or ok(P[f"p{q}.{a}{i}"]))}-{None}) if m!="place" else sum(P[f"p{q}.{a}{i}"]["conditions"]["place"]=="yes" for q,i in full if q==p) for p in range(6)] for m in("all4","any","place")}
        for x,y in itertools.combinations(arms[::-1],2):
            for m in("all4","any","place"):
                df=[u-v for u,v in zip(D[x][m],D[y][m])]
                loo=[sum(df)-z for z in df]
                print(exp,r,f"{x}-{y}",m,df,sum(df),"signflip 1s/2s",flip(df),"LOO min",min(loo))
                if x=="pool" and y=="plain": pooled[r,m]+=df
        # specificity of rec in non-matching arms
        P2={}
        for x in L(d+f"rater-{r}-pass-2.jsonl"): P2[key[x["image_id"]]["prompt_id"],x["name"].strip().lower()]=x["recognizable"]
        names=defaultdict(set)
        for (k,n) in P2: names[k[:2]].add(n)
        lab={}
        print({k:len(v) for k,v in names.items()})
        c=defaultdict(Counter)
        for p in range(6):
            for i in(1,2,3):
                n=ch[str(p)]["draws"][i-1]["answer"].strip().lower()
                for a in arms:
                    for j in(1,2,3):
                        v=P2.get((f"p{p}.{a}{j}",n))
                        if v is None: continue
                        t="own" if a=="pool" and j==i else f"{a}-{'same seed' if i==j else 'other'}"
                        c[t][v]+=1
                own=P2.get((f"p{p}.pool{i}",n)); pl=[P2.get((f"p{p}.{a}{j}",n)) for a in arms[:-1] for j in(1,2,3)]
                if own: print("   ",r,p,i,n,"own",own,"| non-pool",pl)
        print(exp,r,{k:dict(v) for k,v in c.items()})
for k,v in pooled.items(): print("POOLED pool-plain",k,v,sum(v),flip(v))
