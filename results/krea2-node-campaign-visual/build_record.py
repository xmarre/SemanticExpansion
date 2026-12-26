"""Join frozen labels to intended names; write record.json and sheet.jpg. Usage: build.py REVIEW_PRIVATE IMAGES RESULTS OUT"""
import json,sys,textwrap,hashlib,shutil
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
priv,imgs,res,out=map(Path,sys.argv[1:]); out.mkdir(exist_ok=True)
frozen=priv/'frozen'
L={x['id']:x for x in json.loads((frozen/'labels.json').read_text('utf-8'))}
K=json.loads((priv/'key.json').read_text())['items']
R={x['name']:x for x in json.loads(res.read_text('utf-8'))['images']}
# Outcome per phrase under comparison-rules.md, in answer order
V={'trop_s0_d42':['exact'],'trop_s1_d42':['exact'],'trop_s2_d42':['exact'],'scale_locked_trop_s2_d42':['exact'],
'trop_s4_d101':['exact'],'trop_ib_62bit_d42':['exact'],'trop_s3_d42':['unscorable'],'trop_s5_d102':['unscorable'],'trop_ib_1e9_7_d42':['mismatch'],
'bird_s0_d42':['exact'],'bird_s1_d42':['exact'],'bird_s2_d42':['exact'],'bird_s3_d42':['exact'],'bird_s4_d101':['exact'],'bird_s5_d102':['compatible'],
'bird_ib_1e9_7_d42':['exact'],'bird_ib_62bit_d42':['exact'],
'chair_s0_d42':['exact'],'chair_s1_d42':['unscorable'],'chair_s2_d42':['exact'],
'multi_s0_d42':['compatible','exact'],'multi_s1_d42':['mismatch','exact'],'multi_s2_d42':['exact','exact']}
rec=[]
for k in sorted(K,key=lambda k:(['trop','bird','chair','multi'].index(k['scene']),'plain' not in k['name'],k['name'])):
    r=R[k['name']];a=L[k['id']]
    assert hashlib.sha256((imgs/(k['name']+'.png')).read_bytes()).hexdigest()==k['source_sha256']
    o=V.get(k['name'],[]); assert len(o)==len(r['answers'])
    rec.append(dict(id=k['id'],name=k['name'],scene=k['scene'],expanded=r['enabled'],semantic_seed=r['semantic_seed'] if r['enabled'] else None,
      pool_mode=r['pool_mode'],diffusion_seed=r['diffusion_seed'],intended=r['answers'],blind=[s['kind'] for s in a['subjects']],
      confidence=[s['confidence'] for s in a['subjects']],outcome=o,not_yes={c:v for c,v in a['conditions'].items() if v!='yes'},
      quality=a['quality'],appeal=a['appeal'],source_sha256=k['source_sha256']))
(out/'comparison.json').write_text(json.dumps(rec,indent=1,ensure_ascii=False)+'\n','utf-8',newline='\n')
for f in ('labels.json','sets.json'): shutil.copyfile(frozen/f,out/f)
shutil.copyfile(priv/'comparison-rules.md',out/'comparison-rules.md')
F=lambda n:ImageFont.truetype('arial.ttf',n)
T,C,H=360,5,132; x=y=10; rows=[]; 
for s in ('trop','bird','chair','multi'):
    g=[r for r in rec if r['scene']==s]
    rows+=[(s,g[i:i+C]) for i in range(0,len(g),C)]
im=Image.new('RGB',(C*(T+10)+10,len(rows)*(T+H)+10),'white'); d=ImageDraw.Draw(im)
for n,(s,g) in enumerate(rows):
    for c,r in enumerate(g):
        x,y=10+c*(T+10),10+n*(T+H)
        im.paste(Image.open(imgs/(r['name']+'.png')).convert('RGB').resize((T,T),Image.LANCZOS),(x,y))
        t=[f"{r['id']}  "+(('ordinary' if not r['expanded'] else ('two-stage ' if 'scale' in r['name'] else '')+f"semantic {r['semantic_seed']}")+f", diffusion {r['diffusion_seed']}")]
        if r['expanded']: t.append('Chosen: '+'; '.join(r['intended']))
        t.append('Blind: '+'; '.join(r['blind']))
        if r['outcome']: t.append('Match: '+'; '.join(r['outcome']))
        if r['not_yes']: t.append('Not met/unclear: '+', '.join(c.replace('_',' ') for c in r['not_yes']))
        yy=y+T+3
        for l in t:
            for w in textwrap.wrap(l,52)[:2]:
                d.text((x,yy),w,fill='black',font=F(14)); yy+=16
im.save(out/'sheet.jpg',quality=85); print(im.size,(out/'sheet.jpg').stat().st_size)
from collections import Counter
print(Counter(o for r in rec for o in r['outcome']))
for s in ('trop','bird','chair','multi'):
  for e in (0,1):
    g=[r for r in rec if r['scene']==s and r['expanded']==bool(e)]
    print(s,'expanded' if e else 'ordinary',len(g),'all met',sum(not r['not_yes'] for r in g),'any no',sum('no' in r['not_yes'].values() for r in g),'q',sum(r['quality'] for r in g)/len(g),'appeal',sum(r['appeal'] for r in g)/len(g))
