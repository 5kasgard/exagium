"""Fixed cross-fitted residual task reframing; no dev/test reads."""
import argparse,base64,gzip,hashlib,json,pathlib,sys
import numpy as np
P=pathlib.Path(__file__).resolve().parent
MODES=('base','direct_prefix','direct_full','direct_stack','residual_stack','error_gate')
def sha(b):return hashlib.sha256(b).hexdigest()
def main():
 ap=argparse.ArgumentParser();ap.add_argument('regional',type=pathlib.Path);ap.add_argument('pooled',type=pathlib.Path);ap.add_argument('data',type=pathlib.Path);a=ap.parse_args()
 reg=a.regional.resolve();sys.path.insert(0,str(reg))
 from train import TASKS,read
 from trunk import tree_grow,tree_model,tree_predict
 from evaluate import paired
 prevraw=gzip.decompress((a.pooled/'result.json.gz').read_bytes());prev=json.loads(prevraw)
 def fit(X,y,C,cat,N):
  splits=tree_grow(X,y,C,cat,N)
  return tree_model(splits,X,y,C)
 def evaluate(m,X):
  """Independently count actual tree decisions; assert Q104 reference predictions."""
  k=np.full(len(X),m['root'],np.int32);vis=np.zeros(len(X),np.int32);T=np.array(m['nodes'],dtype=np.int32).reshape(-1,5)
  while (k>=0).any():
   on=np.flatnonzero(k>=0);t=T[k[on]];v=X[on,t[:,0]];k[on]=np.where((v>=t[:,1])&(v<=t[:,1]+t[:,2]),t[:,3],t[:,4]);vis[on]+=1
  p=~k;assert np.array_equal(p,tree_predict(m,X))
  return p,vis
 def serial(m):return {'root':int(m['root']),'C':int(m['C']),'nodes':[[int(x) for x in q] for q in m['nodes']]}
 out={'rule_sha256':sha((P/'RULE.md').read_bytes()),'source_sha256':sha((P/'reframe.py').read_bytes()),'regional_source':{f:sha((reg/f).read_bytes()) for f in ['train.py','trunk.py','evaluate.py','RULE.md']},'pooled_result_sha256':sha(prevraw),'tasks':{}}
 for t in TASKS:
  card=json.loads((reg/(t+'-card.json')).read_text());D=card['input']['bytes'];C=card['classes'];cat=np.array([k=='categorical' for k in card['input']['types']])
  X=read(a.data/t,card,'train.in',D);y=read(a.data/t,card,'train.key',1).ravel().astype(np.int32);n=len(y)
  assert n==len(X)==card['items']['train'] and np.all(y<C) and C<255
  preds={m:np.full(n,-1,np.int32) for m in MODES};visits={m:0 for m in MODES};changes={m:0 for m in MODES};folds=[]
  for fold,hold in enumerate(np.array_split(np.arange(n),5)):
   outer=np.setdiff1d(np.arange(n),hold,assume_unique=True);cut=len(outer)-int(.2*len(outer));fitid=outer[:cut];corr=outer[cut:];assert not np.intersect1d(fitid,corr).size and not np.intersect1d(outer,hold).size
   trunk=fit(X[fitid],y[fitid],C,cat,16);p0,n0=evaluate(trunk,X[hold]);pc,_=evaluate(trunk,X[corr])
   Aug=np.column_stack((X[corr],pc.astype(np.uint8)));H=np.column_stack((X[hold],p0.astype(np.uint8)));ca=np.r_[cat,True]
   residual=np.where(pc==y[corr],0,y[corr]+1)
   direct=fit(Aug,y[corr],C,ca,16);rmodel=fit(Aug,residual,C+1,ca,16);gate=fit(Aug,(pc!=y[corr]).astype(np.int32),2,ca,16)
   prefix=fit(X[fitid],y[fitid],C,cat,31);full=fit(X[outer],y[outer],C,cat,31)
   pp,nprefix=evaluate(prefix,X[hold]);pf,nfull=evaluate(full,X[hold]);ds,nd=evaluate(direct,H);rs,nr=evaluate(rmodel,H);g,ng=evaluate(gate,H)
   # Gate calls direct stack only on predicted errors; visit count reflects conditional routing, even though reference evaluates ds vector once here.
   pe=np.where(g==1,ds,p0);pr=np.where(rs==0,p0,rs-1)
   ppred={'base':p0,'direct_prefix':pp,'direct_full':pf,'direct_stack':ds,'residual_stack':pr,'error_gate':pe}
   nv={'base':n0,'direct_prefix':nprefix,'direct_full':nfull,'direct_stack':n0+nd,'residual_stack':n0+nr,'error_gate':n0+ng+np.where(g==1,nd,0)}
   sizes={k:len(m['nodes']) for k,m in [('base',trunk),('direct_prefix',prefix),('direct_full',full),('direct_second',direct),('residual_second',rmodel),('error_second',gate)]}
   frow={'fold':fold,'range':[int(hold[0]),int(hold[-1])+1],'n':len(hold),'fit_n':len(fitid),'correction_n':len(corr),'correction_training_errors':int((pc!=y[corr]).sum()),'split_nodes':sizes,'models':{k:serial(m) for k,m in [('base',trunk),('direct_prefix',prefix),('direct_full',full),('direct_second',direct),('residual_second',rmodel),('error_second',gate)]},'residual_keep':int((rs==0).sum()),'gate_calls':int((g==1).sum()),'correct':{},'visits':{},'changes':{}}
   for mode,p in ppred.items():
    assert np.all((p>=0)&(p<C)) and np.all(preds[mode][hold]==-1)
    preds[mode][hold]=p;v=int(nv[mode].sum());ch=int((p!=p0).sum());visits[mode]+=v;changes[mode]+=ch
    frow['correct'][mode]=int((p==y[hold]).sum());frow['visits'][mode]=v;frow['changes'][mode]=ch
   folds.append(frow)
  rows={}
  for mode,p in preds.items():
   assert np.all(p>=0);b=p.astype(np.uint8).tobytes();rows[mode]={'correct':int((p==y).sum()),'accuracy':float((p==y).mean()),'node_visits':visits[mode],'visits_per_item':visits[mode]/n,'changes_vs_base':changes[mode],'labels_base64':base64.b64encode(b).decode(),'labels_sha256':sha(b)}
  corr0={k:v==y for k,v in preds.items()}
  pairs={f'{m}-v-{b}':paired(corr0[m],corr0[b]) for m in MODES for b in ['base','direct_stack','direct_full'] if m!=b}
  out['tasks'][t]={'n':n,'data_sha256':{k:card['data'][k] for k in ['train.in','train.key']},'rows':rows,'folds':folds,'pairs':pairs}
  print(t,{m:(r['correct'],round(r['visits_per_item'],3)) for m,r in rows.items()},flush=True)
 (P/'result.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
