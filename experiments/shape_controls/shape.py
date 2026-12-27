"""Test nested constraints on randomized primitive libraries, cross-fitted train only."""
import argparse,base64,hashlib,json,pathlib,sys
import numpy as np
P=pathlib.Path(__file__).resolve().parent
MODES=('type_only','column','support')
def sha(b):return hashlib.sha256(b).hexdigest()
def metrics(y,p,C):
 cm=np.bincount(y.astype(np.int64)*C+p.astype(np.int64),minlength=C*C).reshape(C,C);support=cm.sum(1);macro=float(np.mean(cm.diagonal()[support>0]/support[support>0]))
 d={'correct':int((p==y).sum()),'accuracy':float((p==y).mean()),'macro_recall':macro,'confusion':cm.tolist()}
 if C==2:
  d.update({'class1_recall':float(cm[1,1]/support[1]),'class0_false_positive':float(cm[0,1]/support[0])})
 return d
def main():
 ap=argparse.ArgumentParser();ap.add_argument('regional',type=pathlib.Path);ap.add_argument('primitive',type=pathlib.Path);ap.add_argument('data',type=pathlib.Path);a=ap.parse_args()
 reg=a.regional.resolve();prim=a.primitive.resolve();sys.path.insert(0,str(reg));sys.path.insert(0,str(prim))
 from train import TASKS,read
 from trunk import tree_grow,tree_model,tree_predict
 from evaluate import paired
 from primitives import mat,walk,rawtest,serial
 original=json.loads((prim/'result.json').read_text());out={'rule_sha256':sha((P/'RULE.md').read_bytes()),'source_sha256':sha((P/'shape.py').read_bytes()),'primitive_result_sha256':sha((prim/'result.json').read_bytes()),'primitive_code_sha256':sha((prim/'primitives.py').read_bytes()),'regional_source':{f:sha((reg/f).read_bytes()) for f in ['train.py','trunk.py','evaluate.py','RULE.md']},'tasks':{}}
 for ti,t in enumerate(TASKS):
  card=json.loads((reg/(t+'-card.json')).read_text());C=card['classes'];D=card['input']['bytes'];cat=[k=='categorical' for k in card['input']['types']]
  X=read(a.data/t,card,'train.in',D);y=read(a.data/t,card,'train.key',1).ravel().astype(np.int32);n=len(y);assert n==len(X)==card['items']['train']
  prev=original['tasks'][t];anchor={}
  for m in ['all','random','direct']:
   p=np.frombuffer(base64.b64decode(prev['rows'][m]['labels_base64']),np.uint8);assert sha(p.tobytes())==prev['rows'][m]['labels_sha256'];anchor[m]=p
  preds={seed:{mode:np.full(n,-1,np.int32) for mode in MODES} for seed in range(1,5)};checks={seed:{mode:0 for mode in MODES} for seed in preds};folds=[]
  for fold,hold in enumerate(np.array_split(np.arange(n),5)):
   outer=np.setdiff1d(np.arange(n),hold,assume_unique=True);fit=outer[:len(outer)-int(.2*len(outer))];assert np.intersect1d(outer,hold).size==0
   f=X[fit];L=[tuple(tuple(q) for q in p) for p in prev['folds'][fold]['libraries']['all']];assert all(len(p)==1 for p in L)
   pools={};groups={}
   for j in range(D):
    vals=np.unique(f[:,j]).tolist();groups[j,'le']=[((j,0,int(v),1),) for v in vals[:-1]]
    if cat[j]:groups[j,'eq']=[((j,int(v),0,1),) for v in vals if v>0]
   for k in ['le','eq']:pools[k]=[p for (j,k0),g in groups.items() if k==k0 for p in g]
   support={p:float(rawtest(f,p[0]).mean()) for p in pools['le']+pools['eq']}
   assert all(p in support for p in L)
   fr={'fold':fold,'n':len(hold),'range':[int(hold[0]),int(hold[-1])+1],'learned_count':len(L),'seeds':{}}
   for seed in preds:
    fr['seeds'][seed]={}
    for pi,mode in enumerate(MODES):
     rng=np.random.default_rng(20261227+ti*100000+fold*1000+seed*10+pi);chosen=[];used=set();records=[]
     for p in L:
      j,lo,span,s=p[0];kind='eq' if lo>0 else 'le';cands=[q for q in (pools[kind] if mode=='type_only' else groups[j,kind]) if q not in used]
      assert cands;nature='unrestricted' if mode=='type_only' else 'column'
      if mode=='support':
       alt=[q for q in cands if q!=p];close=[q for q in alt if abs(support[q]-support[p])<=.05+1e-12]
       if close:cands=close;nature='within_band'
       elif alt:
        best=min(abs(support[q]-support[p]) for q in alt);cands=[q for q in alt if abs(abs(support[q]-support[p])-best)<1e-12];nature='nearest_fallback'
       else:nature='identical_fallback'
      q=cands[int(rng.integers(len(cands)))];chosen.append(q);used.add(q);records.append({'source':p,'chosen':q,'source_support':support[p],'chosen_support':support[q],'selection':nature})
     assert len(chosen)==len(set(chosen))==len(L)
     Y=mat(X[outer],chosen);V=mat(X[hold],chosen);m=tree_model(tree_grow(Y,y[outer],C,np.zeros(len(chosen),bool),31),Y,y[outer],C)
     p,v,q,tail,used1=walk(m,X[hold],chosen,set());assert np.array_equal(p,tree_predict(m,V))
     assert np.all(preds[seed][mode][hold]==-1);preds[seed][mode][hold]=p;checks[seed][mode]+=int(q.sum())
     fr['seeds'][seed][mode]={'library':chosen,'pairs':records,'overlap':len(set(chosen)&set(L)),'exact_matches':sum(r['source']==r['chosen'] for r in records),'mean_support_error':float(np.mean([abs(r['source_support']-r['chosen_support']) for r in records])),'fallbacks':{k:sum(r['selection']==k for r in records) for k in ['within_band','nearest_fallback','identical_fallback']},'model':serial(m),'correct':int((p==y[hold]).sum()),'raw_checks':int(q.sum())}
   folds.append(fr)
  rows={};pairs={}
  for seed,ps in preds.items():
   rows[seed]={};pairs[seed]={}
   for mode,p in ps.items():
    assert np.all((p>=0)&(p<C));b=p.astype(np.uint8).tobytes()
    rows[seed][mode]={**metrics(y,p,C),'checks_per_item':checks[seed][mode]/n,'raw_checks':checks[seed][mode],'labels_base64':base64.b64encode(b).decode(),'labels_sha256':sha(b)}
    pairs[seed][mode+'-v-learned']=paired(p==y,anchor['all']==y)
   pairs[seed]['column-v-type_only']=paired(ps['column']==y,ps['type_only']==y);pairs[seed]['support-v-column']=paired(ps['support']==y,ps['column']==y)
  obj={'n':n,'data_sha256':{f:card['data'][f] for f in ['train.in','train.key']},'anchors':{k:metrics(y,p,C) for k,p in anchor.items()},'seeds':rows,'paired':pairs,'folds':folds}
  out['tasks'][t]=obj
  print(t,{mode:{k:round(float(np.mean([rows[s][mode][k] for s in rows]))*100,3) for k in ['accuracy','macro_recall']} for mode in MODES},flush=True)
  (P/'result.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
