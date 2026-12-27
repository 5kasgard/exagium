import ctypes as C, hashlib, json, math, pathlib, time, subprocess, sys
import numpy as np
p=pathlib.Path(__file__).resolve().parent
data=pathlib.Path(sys.argv[1])
card=json.loads((p/'card.json').read_text())
def sha(b): return hashlib.sha256(b).hexdigest()
def read(name,width):
 b=(data/name).read_bytes()
 assert sha(b)==card['data'][name], name
 a=np.frombuffer(b,dtype=np.uint8).reshape(-1,width+4)
 assert np.all(a[:,:4]==[width,0,0,0])
 return a[:,4:].copy()
x=read('train.in',14); y=read('train.key',1).ravel()
assert len(x)==len(y)==26048 and set(y)=={0,1}
n=len(y); cut=n-math.ceil(n*.2)
ordinals=[0,2,4,10,11,12]
features=[(0,j,0) for j in ordinals]+[(1,j,int(v)) for j in range(14) if j not in ordinals for v in np.unique(x[:cut,j])]
def bins(fit,x):
 out=[]; edges=[]
 for kind,j,v in features:
  if kind==0:
   e=np.unique(np.quantile(fit[:,j],np.arange(1,64)/64,method='inverted_cdf')).astype(np.uint8)
   b=np.searchsorted(e,x[:,j],side='left').astype(np.uint8)
  else: e=np.array([0],dtype=np.uint8); b=(x[:,j]==v).astype(np.uint8)
  out.append(b); edges.append(e)
 return np.ascontiguousarray(out),edges
subprocess.run(['gcc','-O3','-shared','-fPIC',str(p/'gb.c'),'-lm','-o',str(p/'gb.so')],check=True)
train=C.CDLL(str(p/'gb.so')).train
ptr=np.ctypeslib.ndpointer(flags='C_CONTIGUOUS')
train.argtypes=[ptr,ptr,ptr,C.c_int,C.c_int,ptr,C.c_int,C.c_int,C.c_int,C.c_double,C.c_double,ptr,ptr,ptr,ptr,ptr,ptr]
train.restype=C.c_int
fold=np.ones(n,np.uint8);fold[cut:]=0
B,edges=bins(x[:cut],x)
def fit(cfg,T,D,B,hold):
 f=np.array(cfg['features'],dtype=np.int32); s=np.zeros(n); sf=np.zeros(T*D,np.int32); sb=sf.copy(); leaf=np.zeros((T,16)); acc=np.zeros(T); ll=np.zeros(T)
 t=time.monotonic()
 assert train(B,y,fold,hold,n,f,len(f),T,D,cfg['lr'],cfg['lam'],s,sf,sb,leaf,acc,ll)==0
 return s,sf,sb,leaf,time.monotonic()-t
def run(cfg,T,D):
 s,_,_,_,dt=fit(cfg,T,D,B,0); z=s[cut:]; yy=y[cut:]; return {**cfg,'val_correct':int(np.sum((z>0)==yy)),'val_logloss':float(np.logaddexp(0,np.where(yy==1,-z,z)).mean()),'seconds':dt}
def rank(r):return (r['val_correct'],-r['val_logloss'])
rng=np.random.default_rng(20261227)
def fresh(k):
 return {'features':sorted(map(int,rng.choice(len(features),k,replace=False))),'lr':float(rng.choice([.15,.3,.45])),'lam':int(rng.choice([2,10,30]))}
def mutate(best):
 f=set(best['features']); v=sorted(f); m=max(1,len(f)//4); f-=set(map(int,rng.choice(v,m,replace=False))); f|=set(map(int,rng.choice(sorted(set(range(len(features)))-f),m,replace=False)))
 return {'features':sorted(f),'lr':float(rng.choice([best['lr'],.15,.3,.45])),'lam':int(rng.choice([best['lam'],2,10,30]))}
records=[]; chosen=[]
for T,D,k in [(8,2,12),(16,2,24),(24,3,40)]:
 configs=[fresh(k) for _ in range(8)]
 shared=[run(c,T,D) for c in configs[:4]]
 rr=shared+[run(c,T,D) for c in configs[4:]]
 aa=shared.copy()
 for _ in range(4):aa.append(run(mutate(max(aa,key=rank)),T,D))
 for arm,rows in [('random',rr),('adaptive',aa)]:
  best=max(rows,key=rank); chosen.append({'arm':arm,'T':T,'D':D,**best}); records.append({'arm':arm,'T':T,'D':D,'rows':rows})
 print(T,D,[(i['arm'],i['val_correct']) for i in chosen[-2:]],flush=True)
control={'features':list(range(len(features))),'lr':.3,'lam':10}
chosen.append({'arm':'all','T':24,'D':3,**run(control,24,3)})
frozen={'rule_sha256':sha((p/'RULE.md').read_bytes()),'card_sha256':sha((p/'card.json').read_bytes()),'source_sha256':{f:sha((p/f).read_bytes()) for f in ['gb.c','search.py']},'train_rows':n,'validation_rows':n-cut,'features':features,'records':records,'chosen':chosen}
(p/'frozen.json').write_text(json.dumps(frozen,indent=2)+'\n')
print('FROZEN',sha((p/'frozen.json').read_bytes()),flush=True)
# Refit frozen choices, emitting executable model weights; no dev access here.
B,edges=bins(x,x); models=[]
for i,c in enumerate(chosen):
 T,D=c['T'],c['D']; s,sf,sb,leaf,dt=fit(c,T,D,B,-1)
 # Convert bin split into raw comparison; b > threshold iff raw > edge; unused bins never pass.
 splits=[]
 for pos,bb in zip(sf,sb):
  fid=c['features'][int(pos)]; kind,j,v=features[fid]; e=edges[fid]
  if kind==1: splits.append([1,j,v] if bb==0 else [2,j,0])
  else: splits.append([0,j,int(e[bb])] if bb<len(e) else [2,j,0])
 bias=math.log(float(y.mean())/(1-float(y.mean())))
 w={'T':T,'D':D,'bias':bias,'splits':splits,'leaf':leaf[:,:1<<D].tolist()}
 # Check raw threshold conversion and refit's training scores against the C trainer.
 z=np.full(n,bias)
 for t in range(T):
  l=np.zeros(n,np.int32)
  for d,(kind,j,v) in enumerate(splits[t*D:(t+1)*D]):
   q=(x[:,j]>v) if kind==0 else (x[:,j]==v) if kind==1 else np.zeros(n,bool)
   l|=q.astype(np.int32)<<d
  z+=leaf[t,l]
 assert np.allclose(z,s,atol=1e-10,rtol=0)
 path=p/f'model{i}.json';path.write_text(json.dumps(w,separators=(',',':'))+'\n')
 models.append({'model':path.name,'sha256':sha(path.read_bytes()),'fit_seconds':dt,'train_correct':int(np.sum((z>0)==y)),**{key:c[key] for key in ['arm','T','D','val_correct','val_logloss']}})
(p/'models.json').write_text(json.dumps(models,indent=2)+'\n')
