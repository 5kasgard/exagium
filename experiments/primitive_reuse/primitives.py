"""Build a bounded predicate alphabet from fitted source growth; recombine without executing source."""
import argparse,base64,gzip,hashlib,json,pathlib,sys
from collections import defaultdict
import numpy as np
P=pathlib.Path(__file__).resolve().parent
MODES=('direct','core','tail','all','random','mixed','random_mixed')
def sha(b):return hashlib.sha256(b).hexdigest()
def rawtest(x,a):
 j,lo,span,sign=a;q=(x[:,j]>=lo)&(x[:,j]<=lo+span)
 return q if sign else ~q
def mat(x,lib):
 return np.ascontiguousarray(np.column_stack([np.logical_and.reduce([rawtest(x,a) for a in p]) for p in lib]).astype(np.uint8)) if lib else np.empty((len(x),0),np.uint8)
def uniq(seq):return list(dict.fromkeys(seq))
def atom(test,sign=True):return (*map(int,test),int(sign))
def canon(a,b):return tuple(sorted((a,b)))
def primitive_lib(f,splits,cat,rng):
 core=uniq((atom(s[1]),) for s in splits[:15]);allp=uniq((atom(s[1]),) for s in splits);tail=[a for a in allp if a not in core]
 # derive parent incoming signed edge from the growth topology (not path labels)
 incoming={a:atom(test,True) for _,test,a,b in splits};incoming.update({b:atom(test,False) for _,test,a,b in splits})
 comp=[]
 for node,test,_,_ in splits:
  if node not in incoming:continue
  parent=incoming[node]
  for sign in [True,False]:
   a=atom(test,sign)
   if a[:3]==parent[:3]:continue
   p=canon(parent,a)
   if p in comp:continue
   v=rawtest(f,p[0])&rawtest(f,p[1])
   if v.any() and not v.all():comp.append(p)
   if len(comp)>=len(allp):break
  if len(comp)>=len(allp):break
 # exact matched column/type counts and no replacement inside each group
 groups=defaultdict(int)
 for ((j,lo,span,_),) in allp:groups[(j,'eq' if lo>0 else 'le')]+=1
 random=[]
 for (j,k),n in sorted(groups.items()):
  values=np.unique(f[:,j]).tolist()
  opts=[(atom((j,int(v),0)),) for v in values if v>0] if k=='eq' else [(atom((j,0,int(v))),) for v in values[:-1]]
  assert len(opts)>=n,(j,k,n,len(opts))
  indices=rng.choice(len(opts),size=n,replace=False).tolist();random.extend(opts[i] for i in indices)
 assert len(random)==len(allp)==len(set(random))
 rndcomp=[];patterns=[(p[0][3],p[1][3]) for p in comp]
 for _ in range(4096):
  if len(rndcomp)>=len(comp) or len(random)<2:break
  i,j=map(int,rng.choice(len(random),2,replace=False));s,t=patterns[int(rng.integers(len(patterns)))]
  p=canon((*random[i][0][:3],s),(*random[j][0][:3],t))
  if p in rndcomp:continue
  v=rawtest(f,p[0])&rawtest(f,p[1])
  if v.any() and not v.all():rndcomp.append(p)
 cap=min(len(comp),len(rndcomp));comp=comp[:cap];rndcomp=rndcomp[:cap]
 return {'core':core,'tail':tail,'all':allp,'random':random,'mixed':allp+comp,'random_mixed':random+rndcomp}
def serial(m):return {'root':int(m['root']),'C':int(m['C']),'nodes':[[int(x) for x in row] for row in m['nodes']]}
def walk(m,X,lib,tail):
 n=len(X);k=np.full(n,m['root'],np.int32);vis=np.zeros(n,np.int32);checks=np.zeros(n,np.int32);tailcalls=np.zeros(n,np.int32);used=set()
 T=np.array(m['nodes'],dtype=np.int32).reshape(-1,5)
 while (k>=0).any():
  # group by node, evaluate each only for its actual routed rows
  for node in np.unique(k[k>=0]):
   on=np.flatnonzero(k==node)
   if not len(on):continue
   j,lo,span,a,b=T[node];j=int(j);vis[on]+=1
   if lib is None:
    q=(X[on,j]>=lo)&(X[on,j]<=lo+span);checks[on]+=1
   else:
    p=lib[j];used.add(j);q=rawtest(X[on],p[0]);checks[on]+=1
    if (tuple((*p[0][:3],1)),) in tail:tailcalls[on]+=1
    if len(p)==2:
     active=np.flatnonzero(q);q[active]=rawtest(X[on[active]],p[1]);checks[on[active]]+=1
     if (tuple((*p[1][:3],1)),) in tail:tailcalls[on[active]]+=1
    q=((q.astype(np.uint8)>=lo)&(q.astype(np.uint8)<=lo+span))
   k[on]=np.where(q,a,b)
 return ~k,vis,checks,tailcalls,used
def main():
 ap=argparse.ArgumentParser();ap.add_argument('regional',type=pathlib.Path);ap.add_argument('pooled',type=pathlib.Path);ap.add_argument('data',type=pathlib.Path);a=ap.parse_args()
 reg=a.regional.resolve();sys.path.insert(0,str(reg))
 from train import TASKS,read
 from trunk import tree_grow,tree_model,tree_predict
 from evaluate import paired
 prevraw=gzip.decompress((a.pooled/'result.json.gz').read_bytes());prev=json.loads(prevraw)
 out={'rule_sha256':sha((P/'RULE.md').read_bytes()),'code_sha256':sha((P/'primitives.py').read_bytes()),'regional_source':{f:sha((reg/f).read_bytes()) for f in ['train.py','trunk.py','evaluate.py','RULE.md']},'pooled_result_sha256':sha(prevraw),'tasks':{}}
 for ti,t in enumerate(TASKS):
  card=json.loads((reg/(t+'-card.json')).read_text());D=card['input']['bytes'];C=card['classes'];cat=np.array([k=='categorical' for k in card['input']['types']])
  X=read(a.data/t,card,'train.in',D);y=read(a.data/t,card,'train.key',1).ravel().astype(np.int32);n=len(y);assert n==len(X)==card['items']['train'] and np.all(y<C)
  pred={m:np.full(n,-1,np.int32) for m in MODES};visits={m:0 for m in MODES};checks={m:0 for m in MODES};tails={m:0 for m in MODES};folds=[]
  for fold,hold in enumerate(np.array_split(np.arange(n),5)):
   outer=np.setdiff1d(np.arange(n),hold,assume_unique=True);cut=len(outer)-int(.2*len(outer));fit=outer[:cut];assert not np.intersect1d(hold,outer).size
   source=tree_grow(X[fit],y[fit],C,cat,64);source=[[int(k),list(map(int,test)),int(l),int(r)] for k,test,l,r in source]
   assert source[:15]==prev['tasks'][t]['folds'][fold]['split'][:15]
   lib=primitive_lib(X[fit],source,cat,np.random.default_rng(20261227+ti*100+fold));tail=set(lib['tail'])
   fr={'fold':fold,'range':[int(hold[0]),int(hold[-1])+1],'n':len(hold),'source_growth':source,'libraries':lib,'random_overlap':len(set(lib['all'])&set(lib['random'])),'rows':{}}
   for mode in MODES:
    L=None if mode=='direct' else lib[mode]
    if L is None:
     Y=X[outer];V=X[hold];c=cat
    else:Y=mat(X[outer],L);V=mat(X[hold],L);c=np.zeros(len(L),bool)
    if Y.shape[1]:
     m=tree_model(tree_grow(Y,y[outer],C,c,31),Y,y[outer],C)
    else:m={'root':~int(np.bincount(y[outer],minlength=C).argmax()),'nodes':[],'C':C}
    p,v,q,h,used=walk(m,X[hold],L,tail);assert np.array_equal(p,tree_predict(m,V))
    assert np.all(pred[mode][hold]==-1);pred[mode][hold]=p;visits[mode]+=int(v.sum());checks[mode]+=int(q.sum());tails[mode]+=int(h.sum())
    selected=set(j for j,*_ in m['nodes']);struct_tail=sum(1 for j in selected if L is not None and any((tuple((*a[:3],1)),) in tail for a in L[j]))
    fr['rows'][mode]={'model':serial(m),'correct':int((p==y[hold]).sum()),'visits':int(v.sum()),'raw_checks':int(q.sum()),'tail_checks':int(h.sum()),'selected_feature_ids':sorted(map(int,selected)),'used_feature_ids':sorted(map(int,used)),'selected_tail_features':struct_tail}
   folds.append(fr)
  rows={m:{'correct':int((p==y).sum()),'accuracy':float((p==y).mean()),'node_visits':visits[m],'raw_checks':checks[m],'checks_per_item':checks[m]/n,'tail_checks':tails[m],'labels_base64':base64.b64encode(p.astype(np.uint8).tobytes()).decode(),'labels_sha256':sha(p.astype(np.uint8).tobytes())} for m,p in pred.items()}
  c={m:p==y for m,p in pred.items()}
  pairs={f'{u}-v-{v}':paired(c[u],c[v]) for u,v in [('all','random'),('mixed','all'),('mixed','random_mixed'),('tail','core'),('all','direct'),('mixed','direct'),('tail','direct'),('core','direct'),('random_mixed','random')]}
  out['tasks'][t]={'n':n,'data_sha256':{k:card['data'][k] for k in ['train.in','train.key']},'rows':rows,'folds':folds,'pairs':pairs}
  print(t,{m:(r['correct'],round(r['checks_per_item'],3),r['tail_checks']) for m,r in rows.items()},flush=True)
  (P/'result.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
