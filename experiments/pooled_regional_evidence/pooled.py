"""Five-fold paired train-only comparison; original dev evidence untouched."""
import argparse,base64,hashlib,json,pathlib,sys
import numpy as np
# Dependency exactly versioned in #876; supply its directory explicitly.
P=pathlib.Path(__file__).resolve().parent
a=argparse.ArgumentParser();a.add_argument('regional',type=pathlib.Path);a.add_argument('data',type=pathlib.Path); args=a.parse_args()
sys.path.insert(0,str(args.regional.resolve()))
from train import TASKS,read,routes,transforms,select,expert,pred,pval
from trunk import tree_grow
from evaluate import paired
def sha(b):return hashlib.sha256(b).hexdigest()
reg=args.regional.resolve()
MODES=('trunk','uniform','local','root_pool','hierarchy')
out={'rule_sha256':sha((P/'RULE.md').read_bytes()),'source_sha256':sha((P/'pooled.py').read_bytes()),'regional_source':{f:sha((reg/f).read_bytes()) for f in ['train.py','trunk.py','evaluate.py','RULE.md']},'tasks':{}}
for task in TASKS:
 card=json.loads((reg/(task+'-card.json')).read_text());D=card['input']['bytes'];C=card['classes'];types=card['input']['types']
 X=read(args.data/task,card,'train.in',D);y=read(args.data/task,card,'train.key',1).ravel().astype(np.int32);n=len(y)
 assert n==len(X)==card['items']['train'] and np.all(y<C)
 foldids=np.empty(n,np.uint8);allpred={m:np.full(n,-1,np.int32) for m in MODES};folds=[]
 calls={m:0 for m in MODES}; classes={m:0 for m in MODES}
 for fold,hold in enumerate(np.array_split(np.arange(n),5)):
  foldids[hold]=fold;outer=np.setdiff1d(np.arange(n),hold,assume_unique=True)
  cut=len(outer)-int(.2*len(outer));fit=outer[:cut];val=outer[cut:]
  assert not np.intersect1d(outer,hold).size and len(fit)+len(val)+len(hold)==n
  f,fy=X[fit],y[fit];V,vy=X[val],y[val];B=transforms(f,types)
  splits=tree_grow(f,fy,C,np.array([k=='categorical' for k in types]),16)
  splits=[[int(k),list(map(int,test)),int(l),int(r)] for k,test,l,r in splits]
  fi,vi,ai,hi=[routes(splits,X[ix]) for ix in [fit,val,outer,hold]]
  leaves=sorted(set(fi.tolist()));gate={};cols={}
  for leaf in leaves:
   fiton=fi==leaf;von=vi==leaf;fx,yy=f[fiton],fy[fiton]
   cols[leaf]=select(fx,yy,B,C);e=expert(fx,yy,B,C,cols[leaf])
   b=(vy[von]==int(np.bincount(yy,minlength=C).argmax()));h=vy[von]==pred(e,V[von])
   w=int((h&~b).sum());l=int((b&~h).sum());gate[leaf]={'wins':w,'losses':l,'p':pval(w,l),'val_n':int(von.sum()),'cols':cols[leaf]}
  local={r for r,g in gate.items() if g['p']<=.05/len(leaves)}
  pos={r for r,g in gate.items() if g['wins']>g['losses']}
  children={k:(l,r) for k,_,l,r in splits}
  def desc(k):
   if k in children:return desc(children[k][0])+desc(children[k][1])
   return [k]
  audits=[]
  def walk(k,depth):
   if k not in children:return set()
   ds=desc(k);w=sum(gate[r]['wins'] for r in ds);l=sum(gate[r]['losses'] for r in ds)
   p=pval(w,l); alpha=.025/4**depth;take=p<=alpha
   audits.append({'node':k,'depth':depth,'leaves':ds,'wins':w,'losses':l,'p':p,'alpha':alpha,'active':take})
   if take:return set(ds)&pos
   left,right=children[k];return walk(left,depth+1)|walk(right,depth+1)
  w=sum(g['wins'] for g in gate.values());l=sum(g['losses'] for g in gate.values())
  root_pool=(pos if pval(w,l)<=.025 else set())|local
  hierarchy=walk(0,0)|local
  active={'trunk':set(),'uniform':set(leaves),'local':local,'root_pool':root_pool,'hierarchy':hierarchy}
  # All policies frozen before refit. No outer labels accessed above this line.
  modepred={m:np.empty(len(hold),np.int32) for m in MODES}
  fcalls={m:0 for m in MODES};fclasses={m:0 for m in MODES}
  for leaf in leaves:
   oo=ai==leaf;hh=hi==leaf
   yy=y[outer][oo];major=int(np.bincount(yy,minlength=C).argmax())
   e=expert(X[outer][oo],yy,B,C,cols[leaf]);pp=pred(e,X[hold][hh])
   # same predicted output used by every mode whenever expert active
   for m in MODES:
    on=leaf in active[m];modepred[m][hh]=pp if on else major
    if on:fcalls[m]+=int(hh.sum());fclasses[m]+=int(hh.sum())*len(e['classes'])
  foldrow={'fold':fold,'range':[int(hold[0]),int(hold[-1])+1],'n':len(hold),'split':splits,'gates':gate,'root':{'wins':w,'losses':l,'p':pval(w,l)},'nodes_considered':audits,'active':{m:sorted(active[m]) for m in MODES},'correct':{},'calls':fcalls,'class_scores':fclasses}
  for m,p in modepred.items():
   assert np.all(allpred[m][hold]==-1) and np.all((p>=0)&(p<C));allpred[m][hold]=p
   foldrow['correct'][m]=int((p==y[hold]).sum());calls[m]+=fcalls[m];classes[m]+=fclasses[m]
  folds.append(foldrow)
 rows={}
 for m,p in allpred.items():
  assert np.all(p>=0);p=p.astype(np.uint8);rows[m]={'correct':int((p==y).sum()),'accuracy':float((p==y).mean()),'expert_calls':calls[m],'class_scores':classes[m],'labels_base64':base64.b64encode(p.tobytes()).decode(),'labels_sha256':sha(p.tobytes())}
 pairs={f'hierarchy-v-{m}':paired(allpred['hierarchy']==y,allpred[m]==y) for m in MODES if m!='hierarchy'}
 pairs.update({'root_pool-v-local':paired(allpred['root_pool']==y,allpred['local']==y),'uniform-v-trunk':paired(allpred['uniform']==y,allpred['trunk']==y)})
 out['tasks'][task]={'n':n,'data':{k:card['data'][k] for k in ['train.in','train.key']},'folds':folds,'rows':rows,'pairs':pairs}
 print(task,{m:(rows[m]['correct'],calls[m],classes[m]) for m in MODES},flush=True)
(P/'result.json').write_text(json.dumps(out,indent=2)+'\n')
