"""Fit and freeze on exact training inputs only."""
import argparse, base64, hashlib, json, math, pathlib, struct, time
import numpy as np
from trunk import tree_grow,tree_inside
P=pathlib.Path(__file__).resolve().parent
TASKS=('adult','optdigits','text','anomaly')
def sha(b):return hashlib.sha256(b).hexdigest()
def read(data,card,name,w):
 b=(data/name).read_bytes()
 if sha(b)!=card['data'][name]:raise ValueError(name+' hash mismatch')
 a=np.frombuffer(b,np.uint8).reshape(-1,w+4)
 if not np.all(a[:,:4]==np.frombuffer(struct.pack('<I',w),np.uint8)):raise ValueError('bad frame')
 return a[:,4:].copy()
def routes(splits,X):
 ids=np.zeros(len(X),np.int32)
 for node,cond,a,b in splits:
  rows=np.flatnonzero(ids==node)
  ids[rows]=np.where(tree_inside(X[rows],cond),a,b)
 return ids
def transforms(X,types):
 out=[]
 for j,kind in enumerate(types):
  if kind=='categorical': b=np.arange(256,dtype=np.int32)
  else:
   e=np.unique(np.quantile(X[:,j],np.arange(1,16)/16,method='inverted_cdf'))
   b=np.searchsorted(e,np.arange(256),side='left').astype(np.int32)
  out.append(b)
 return np.array(out)
def select(X,y,B,C):
 # Plug-in MI (exploratory feature criterion, never reads validation or dev).
 out=[]
 for j in range(X.shape[1]):
  v=B[j,X[:,j]]; n=int(B[j].max())+1
  h=np.bincount(v*C+y,minlength=n*C).reshape(n,C).astype(float)
  ix,iy=np.nonzero(h); total=len(y)
  mi=np.sum(h[ix,iy]/total*np.log(h[ix,iy]*total/(h.sum(1)[ix]*h.sum(0)[iy])))
  out.append(float(mi))
 return sorted(range(len(out)),key=lambda j:(-out[j],j))[:4]
def expert(X,y,B,C,cols):
 counts=np.bincount(y,minlength=C); classes=np.flatnonzero(counts)
 prior=np.rint(1024*np.log((counts[classes]+1)/(len(y)+len(classes)))).astype(np.int32)
 tables=[]
 for j in cols:
  v=B[j,X[:,j]]; n=int(B[j].max())+1
  h=np.bincount(v*C+y,minlength=n*C).reshape(n,C)[:,classes]
  # Pre-expand into direct byte indexed table; no runtime binning.
  q=np.rint(1024*np.log((h+1)/(counts[classes]+n))).astype(np.int32)
  tables.append(q[B[j]])
 return {'classes':classes.tolist(),'prior':prior.tolist(),'cols':list(map(int,cols)),'table':np.array(tables).tolist()}
def pred(e,X):
 c=np.array(e['classes']); s=np.tile(np.array(e['prior']),(len(X),1))
 for j,t in zip(e['cols'],e['table']):s+=np.array(t)[X[:,j]]
 return c[s.argmax(1)]
def pval(w,l):
 # Stable exact tail in float, only small validation leaves. Summing logs avoids huge binomial integers.
 n=w+l
 if w<=l:return 1.
 return min(1.,sum(math.exp(math.lgamma(n+1)-math.lgamma(k+1)-math.lgamma(n-k+1)-n*math.log(2)) for k in range(w,n+1)))
def main():
 a=argparse.ArgumentParser();a.add_argument('data',type=pathlib.Path); args=a.parse_args()
 for task in TASKS:
  t=time.monotonic(); card=json.loads((P/(task+'-card.json')).read_text()); D=card['input']['bytes']; C=card['classes']; types=card['input']['types']
  X=read(args.data/task,card,'train.in',D); y=read(args.data/task,card,'train.key',1).ravel().astype(np.int32)
  assert len(X)==len(y)==card['items']['train'] and np.all(y<C)
  cut=len(X)-int(.2*len(X)); f=X[:cut]; fy=y[:cut]; v=X[cut:]; vy=y[cut:]
  B=transforms(f,types); splits=tree_grow(f,fy,C,np.array([k=='categorical' for k in types]),16)
  # JSON integers (some NumPy ints from tree_split).
  splits=[[int(k),list(map(int,cond)),int(a),int(b)] for k,cond,a,b in splits]
  fitids=routes(splits,f); validids=routes(splits,v); allids=routes(splits,X)
  ids=sorted(set(fitids.tolist())); regional={}; gates={}
  for r in ids:
   fi=fitids==r; vi=validids==r; fx=f[fi]; yy=fy[fi]; cols=select(fx,yy,B,C)
   e=expert(fx,yy,B,C,cols); truth=vy[vi]
   majority=int(np.bincount(yy,minlength=C).argmax()); b=truth==majority; h=pred(e,v[vi])==truth
   w=int((h&~b).sum()); l=int((b&~h).sum()); p=pval(w,l); active=p<=.05/len(ids)
   ai=allids==r
   regional[str(r)]={'majority':int(np.bincount(y[ai],minlength=C).argmax()),'expert':expert(X[ai],y[ai],B,C,cols)}
   gates[str(r)]={'fit_n':int(fi.sum()),'validation_n':int(vi.sum()),'cols':cols,'wins':w,'losses':l,'p':p,'active':active}
  global_cols=select(f,fy,B,C)
  frozen={'task':task,'cut':cut,'rows':len(X),'card_sha256':sha((P/(task+'-card.json')).read_bytes()),'rule_sha256':sha((P/'RULE.md').read_bytes()),'source_sha256':{k:sha((P/k).read_bytes()) for k in ['train.py','trunk.py']},'splits':splits,'binmaps':B.tolist(),'gates':gates,'global_cols':global_cols}
  (P/f'{task}-frozen.json').write_text(json.dumps(frozen,separators=(',',':'))+'\n')
  # Refit occurs only using full train and frozen settings; no dev path is read.
  model={'D':D,'C':C,'splits':splits,'regional':regional,'global':expert(X,y,B,C,global_cols),'gates':{k:g['active'] for k,g in gates.items()}}
  (P/f'{task}-model.json').write_text(json.dumps(model,separators=(',',':'))+'\n')
  print(task,'leaves',len(ids),'active',sum(g['active'] for g in gates.values()),'val cases among active',sum(g['validation_n'] for g in gates.values() if g['active']),'fit seconds',round(time.monotonic()-t,3),flush=True)
if __name__=='__main__':main()
