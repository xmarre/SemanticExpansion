import json,sys
L=lambda f:[json.loads(l) for l in open(f) if l.strip()]
for exp,arms in(("fresh",["plain","pool"]),("isolation",["plain","neutral","pool"])):
    d=f"results/krea2-phrase-{exp}/"
    key=json.load(open(d+"key.json"))["images"]; ch=json.load(open(d+"choices.json"))["prompts"]
    P={r:{key[x["image_id"]]["prompt_id"]:x for x in L(d+f"rater-{r}-pass-1.jsonl")} for r in "ab"}
    P2={r:{(key[x["image_id"]]["prompt_id"],x["name"].lower()):x for x in L(d+f"rater-{r}-pass-2.jsonl")} for r in "ab"}
    print("=====",exp)
    for p in range(6):
        print("--",p,ch[str(p)]["phrase"])
        for i in (1,2,3):
            for a in arms:
                k=f"p{p}.{a}{i}"
                dr=ch[str(p)]["draws"][i-1]
                n=dr["answer"] if a=="pool" else dr.get("neutral",{}).get("phrase","") if a=="neutral" else ""
                out=[]
                for r in "ab":
                    x=P[r].get(k)
                    if not x: out.append("MISSING");continue
                    c=x["conditions"]
                    out.append(f"{x['kind']}|{x['level'][:4]}|{'V' if x['valid'] else '-'}|{'h' if x['hybrid'] else ''}|{','.join(q+'='+v for q,v in c.items() if v!='yes')}")
                    if a=="pool":
                        out.append("rec="+str(P2[r].get((k,n.lower()),{}).get("recognizable")))
                print(f"  {k:12} {n:32} "+" || ".join(out))
    if len(sys.argv)>1:
        for r in "ab":
            for k,x in sorted(P[r].items()):
                print(r,k,x["note"])
