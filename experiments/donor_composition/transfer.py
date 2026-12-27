"""Fixed cross-fitted recipient/donor composition; train data only."""
import argparse,base64,gzip,hashlib,json,math,pathlib,sys
import numpy as np
P=pathlib.Path(__file__).resolve().parent
TAU=16
MODES=('local','equal_mass','outside','sibling','near','far')
def sha(b):return hashlib.sha256(b).hexdigest()
def counts(X,y,B,C):
 c=np.bincount(y,minlength=C)
 h=[]
 for j in range(X.shape[1]):
  v=B[j,X[:,j]];V=int(B[j].max())+1
  h.append(np.bincount(v*C+y,minlength=V*C).reshape(V,C))
 return c,h
def distance(rec,don,cols):
 rc,rh=rec;dc,dh=don;cs=np.flatnonzero(rc);weights=rc[cs]/rc.sum();s=0.
 for j in cols:
  V=rh[j].shape[0]
  p=(rh[j][:,cs]+1)/(rc[cs]+V);q=(dh[j][:,cs]+1)/(dc[cs]+V)
  z=np.clip(1-np.sqrt(p*q).sum(0),0,1)
  z=np.where(dc[cs]==0,1.,z);s+=float(z@weights)
 return s/len(cols)
def sumcounts(parts,template):
 if not parts:return np.zeros_like(template[0]),[np.zeros_like(h) for h in template[1]]
 return sum((p[0] for p in parts),np.zeros_like(template[0])),[sum((p[1][j] for p in parts),np.zeros_like(h)) for j,h in enumerate(template[1])]
def model(rec,don,B,cols,mode):
 rc,rh=rec;dc,dh=don;cs=np.flatnonzero(rc);prior=np.rint(1024*np.log((rc[cs]+1)/(rc.sum()+len(cs)))).astype(np.int32)
 tables=[]
 for j in cols:
  V=rh[j].shape[0]
  if mode=='local':q=(rh[j][:,cs]+1)/(rc[cs]+V)
  else:
   p=(dh[j][:,cs]+1)/(dc[cs]+V)
   # For equal-mass donor all counts zero; any absent donor class uniform.
   q=(rh[j][:,cs]+1+TAU*p)/(rc[cs]+V+TAU)
  assert np.allclose(q.sum(0),1,rtol=0,atol=1e-12)
  tables.append(np.rint(1024*np.log(q)).astype(np.int32)[B[j]])
 return {'classes':cs.tolist(),'prior':prior.tolist(),'cols':cols,'table':np.array(tables).tolist()}
def main():
 a=argparse.ArgumentParser();a.add_argument('regional',type=pathlib.Path);a.add_argument('pooled',type=pathlib.Path);a.add_argument('data',type=pathlib.Path);args=a.parse_args()
 reg=args.regional.resolve();sys.path.insert(0,str(reg))
 from train import TASKS,read,routes,transforms,select,expert,pred
 from trunk import tree_grow
 from evaluate import paired
 prevraw=gzip.decompress((args.pooled/'result.json.gz').read_bytes());prev=json.loads(prevraw)
 out={'rule_sha256':sha((P/'RULE.md').read_bytes()),'source_sha256':sha((P/'transfer.py').read_bytes()),'regional_source':{f:sha((reg/f).read_bytes()) for f in ['train.py','trunk.py','evaluate.py','RULE.md']},'pooled_result_sha256':sha(prevraw),'tau':TAU,'tasks':{}}
 for t in TASKS:
  card=json.loads((reg/(t+'-card.json')).read_text());D=card['input']['bytes'];C=card['classes'];ty=card['input']['types']
  X=read(args.data/t,card,'train.in',D);y=read(args.data/t,card,'train.key',1).ravel().astype(np.int32);n=len(X)
  assert n==len(y)==card['items']['train'] and np.all(y<C)
  preds={m:np.full(n,-1,np.int32) for m in MODES};folds=[]
  for fold,hold in enumerate(np.array_split(np.arange(n),5)):
   outer=np.setdiff1d(np.arange(n),hold,assume_unique=True);cut=len(outer)-int(.2*len(outer));fit=outer[:cut]
   assert np.intersect1d(outer,hold).size==0
   B=transforms(X[fit],ty);splits=tree_grow(X[fit],y[fit],C,np.array([k=='categorical' for k in ty]),16)
   splits=[[int(k),list(map(int,test)),int(l),int(r)] for k,test,l,r in splits]
   assert splits==prev['tasks'][t]['folds'][fold]['split']
   fi,oi,hi=[routes(splits,X[z]) for z in [fit,outer,hold]]
   leaves=sorted(set(fi.tolist()));children={k:(l,r) for k,_,l,r in splits};parent={c:k for k,p in children.items() for c in p}
   def desc(k):return desc(children[k][0])+desc(children[k][1]) if k in children else [k]
   F={j:counts(X[fit][fi==j],y[fit][fi==j],B,C) for j in leaves}
   choice={};allcols={}
   for j in leaves:
    fx=X[fit][fi==j];fy=y[fit][fi==j];cols=select(fx,fy,B,C);allcols[j]=cols
    if j in parent:
     p=parent[j];other=children[p][1] if children[p][0]==j else children[p][0];sib=sorted(desc(other))
    else:sib=[]
    outside=[k for k in leaves if k!=j];dd={k:distance(F[j],F[k],cols) for k in outside}
    near=[min(dd,key=lambda k:(dd[k],k))] if dd else []
    far=[min(dd,key=lambda k:(-dd[k],k))] if dd else []
    choice[j]={'local':[],'equal_mass':[],'outside':outside,'sibling':sib,'near':near,'far':far,'distance':dd,'cols':cols}
    assert all(j not in choice[j][mode] for mode in MODES)
   # Pre-refit choices independent of outer holdout.
   O={j:counts(X[outer][oi==j],y[outer][oi==j],B,C) for j in leaves}
   fpr={mode:np.full(len(hold),-1,np.int32) for mode in MODES};details=[];payload=work=0
   for j in leaves:
    rc,rh=O[j];h=hi==j;cls=np.flatnonzero(rc);cols=allcols[j];px=X[hold][h];N=int(h.sum());payload+=4*256*len(cls)*4;work+=N*len(cls)
    detail={'region':j,'fit_n':int((fi==j).sum()),'outer_n':int((oi==j).sum()),'held_n':N,'classes':cls.tolist(),'recipient_counts':rc.tolist(),'choice':choice[j],'donor_support':{},'correct':{}}
    for mode in MODES:
     group=choice[j][mode];don=sumcounts([O[k] for k in group],O[j])
     e=model(O[j],don,B,cols,mode)
     if mode=='local':assert e==expert(X[outer][oi==j],y[outer][oi==j],B,C,cols)
     assert e['classes']==cls.tolist() and e['cols']==cols
     py=pred(e,px);fpr[mode][h]=py
     detail['donor_support'][mode]=don[0].tolist()
     detail['correct'][mode]=int((py==y[hold][h]).sum())
    details.append(detail)
   row={'fold':fold,'range':[int(hold[0]),int(hold[-1])+1],'n':len(hold),'split':splits,'regions':details,'payload_bytes_per_mode':payload,'class_scores_per_mode':work,'correct':{}}
   for mode,p in fpr.items():
    assert np.all((p>=0)&(p<C)) and np.all(preds[mode][hold]==-1)
    preds[mode][hold]=p;row['correct'][mode]=int((p==y[hold]).sum())
   folds.append(row)
  rows={}
  for mode,p in preds.items():
   assert np.all(p>=0);b=p.astype(np.uint8).tobytes();rows[mode]={'correct':int((p==y).sum()),'accuracy':float((p==y).mean()),'labels_base64':base64.b64encode(b).decode(),'labels_sha256':sha(b)}
  assert rows['local']['labels_sha256']==prev['tasks'][t]['rows']['uniform']['labels_sha256']
  corr={k:v==y for k,v in preds.items()}
  pairs={f'{m}-v-{b}':paired(corr[m],corr[b]) for m in MODES for b in ['local','equal_mass'] if m!=b and not(m=='local' and b=='equal_mass')}
  for m,b in [('near','far'),('near','sibling'),('sibling','outside')]:pairs[f'{m}-v-{b}']=paired(corr[m],corr[b])
  out['tasks'][t]={'n':n,'data_sha256':{k:card['data'][k] for k in ['train.in','train.key']},'rows':rows,'folds':folds,'pairs':pairs}
  print(t,{m:r['correct'] for m,r in rows.items()},flush=True)
 (P/'result.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
