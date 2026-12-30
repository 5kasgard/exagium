"""Measure fixed regional variants on dev, using direct local Cachegrind."""
import argparse, base64, hashlib, json, math, os, pathlib, platform, struct, subprocess, tempfile
import numpy as np
from train import TASKS,read,routes,pred,sha
P=pathlib.Path(__file__).resolve().parent
MODES=('trunk','uniform','gated','global')
def pack(m,mode):
 splits=m['splits'] if mode!='global' else []
 leaves=sorted(map(int,m['regional'])) if mode!='global' else [0]
 at={k:i for i,(k,*_) in enumerate(splits)}; ri={k:~i for i,k in enumerate(leaves)}
 ref=lambda k:at[k] if k in at else ri[k]
 w=[m['D'],m['C'],len(splits),len(leaves),ref(0)]
 for _,(j,l,s),a,b in splits:w.extend([j,l,s,ref(a),ref(b)])
 for r in leaves:
  if mode=='global': e=m['global']; maj=e['classes'][int(np.argmax(e['prior']))]
  else:
   region=m['regional'][str(r)];maj=region['majority']
   e=region['expert'] if mode=='uniform' or (mode=='gated' and m['gates'][str(r)]) else None
  w.extend([maj,len(e['classes']) if e else 0])
  if e:
   w.extend(e['classes']);w.extend(e['prior'])
   for col,t in zip(e['cols'],e['table']):w.append(col);w.extend(np.array(t).ravel().tolist())
 return np.asarray(w,dtype='<i4').tobytes()
def expected(m,mode,X):
 if mode=='global':return pred(m['global'],X),len(X)
 ids=routes(m['splits'],X); yy=np.empty(len(X),np.int32); extra=0
 for r,region in m['regional'].items():
  on=ids==int(r)
  if mode=='uniform' or (mode=='gated' and m['gates'][r]):
   yy[on]=pred(region['expert'],X[on]);extra+=int(on.sum())
  else: yy[on]=region['majority']
 return yy,extra
def paired(a,b):
 s=a.astype(np.int8)-b.astype(np.int8);return {'diff':float(s.mean()),'se':float(s.std(ddof=1)/math.sqrt(len(s))),'wins':int((s==1).sum()),'losses':int((s==-1).sum())}
def main():
 a=argparse.ArgumentParser();a.add_argument('measure',type=pathlib.Path);a.add_argument('valgrind',type=pathlib.Path);a.add_argument('vg_lib',type=pathlib.Path);args=a.parse_args()
 root=args.measure.resolve();vg=args.valgrind.resolve();env={**os.environ,'LC_ALL':'C','VALGRIND_LIB':str(args.vg_lib.resolve())}
 cache=['--I1=32768,8,64','--D1=49152,12,64','--LL=8388608,16,64']
 prior=json.loads((root/'result.json').read_text())['tasks'];binary=P/'infer'
 subprocess.run(['gcc','-O3','-std=c11','-Wall','-Wextra','-Werror',str(P/'infer.c'),'-o',str(binary)],check=True)
 result={'evidence_class':'direct-local-dev-only','rule_sha256':sha((P/'RULE.md').read_bytes()),'source_sha256':{k:sha((P/k).read_bytes()) for k in ['train.py','trunk.py','infer.c','evaluate.py']},'host':platform.platform(),'numpy':np.__version__,'compiler':subprocess.check_output(['gcc','--version'],text=True).splitlines()[0],'valgrind':subprocess.check_output([str(vg),'--version'],text=True,env=env).strip(),'valgrind_sha256':sha(vg.read_bytes()),'cache':cache,'tasks':{}}
 for t in TASKS:
  data=root/t; card=json.loads((P/(t+'-card.json')).read_text()); m=json.loads((P/(t+'-model.json')).read_text()); frozen=json.loads((P/(t+'-frozen.json')).read_text())
  assert frozen['rule_sha256']==result['rule_sha256'] and frozen['card_sha256']==sha((P/(t+'-card.json')).read_bytes())
  assert all(result['source_sha256'][k]==v for k,v in frozen['source_sha256'].items())
  X=read(data,card,'dev.in',m['D']); y=read(data,card,'dev.key',1).ravel(); n=len(y);assert len(X)==n==card['items']['dev']
  rows={};c={}
  def measure(name,b,w,expect=None,extra=None):
   cmd=[str(b),str(w),str(data/'dev.in')]
   raw=subprocess.check_output([*cmd,str(n)]); ar=np.frombuffer(raw,np.uint8).reshape(-1,5)
   assert len(ar)==n and np.all(ar[:,:4]==[1,0,0,0]) and np.all(ar[:,4]<card['classes'])
   yy=ar[:,4];assert expect is None or np.array_equal(yy,expect),(t,name)
   cc=yy==y;c[name]=cc; counts=[]
   for N in (0,n):
    reps=[]
    for _ in range(2):
     with tempfile.TemporaryDirectory() as tmp:
      cg=pathlib.Path(tmp)/'cg';cmd1=[str(vg),'--command-line-only=yes','--tool=cachegrind','--cache-sim=yes','--trace-children=yes',*cache,'--cachegrind-out-file='+str(cg),'--',*cmd,str(N)]
      r=subprocess.run(cmd1,capture_output=True,env=env,check=True);assert r.stdout==(raw if N else b'')
      lines=cg.read_text().splitlines();ev=next(l.split()[1:] for l in lines if l.startswith('events:'));vals=next(list(map(int,l.split()[1:])) for l in lines if l.startswith('summary:'));reps.append(dict(zip(ev,vals)))
    assert reps[0]['Ir']==reps[1]['Ir'];counts.append(reps)
   rows[name]={'correct':int(cc.sum()),'accuracy':float(cc.mean()),'ir_per_item':(counts[1][0]['Ir']-counts[0][0]['Ir'])/n,'weights_bytes':w.stat().st_size,'weights_sha256':sha(w.read_bytes()),'binary_sha256':sha(b.read_bytes()),'pred_sha256':sha(raw),'ordered_labels_base64':base64.b64encode(yy.tobytes()).decode(),'expert_calls':extra,'counts':counts}
   print(t,name,round(cc.mean(),5),round(rows[name]['ir_per_item'],2),'expert calls',extra,flush=True)
  for mode in MODES:
   w=P/f'{t}-{mode}.bin';w.write_bytes(pack(m,mode));yp,extra=expected(m,mode,X);measure(mode,binary,w,yp,extra)
  for name,old in prior[t]['candidates'].items():
   w=data/(name+'.bin');assert sha(w.read_bytes())==old['weights_sha256']
   measure(name,root/name,w);assert rows[name]['pred_sha256']==old['pred_sha256']
  pairs={f'{name}-v-trunk':paired(c[name],c['trunk']) for name in ['gated','uniform','global','label-tree']}
  pairs.update({f'gated-v-{name}':paired(c['gated'],c[name]) for name in rows if name not in ['gated','trunk']})
  dom=[k for k,v in rows.items() if k!='gated' and v['accuracy']>=rows['gated']['accuracy'] and v['ir_per_item']<=rows['gated']['ir_per_item'] and (v['accuracy']>rows['gated']['accuracy'] or v['ir_per_item']<rows['gated']['ir_per_item'])]
  result['tasks'][t]={'rows':rows,'pairs':pairs,'gated_dominated_by':dom,'n':n,'model_sha256':sha((P/(t+'-model.json')).read_bytes()),'frozen_sha256':sha((P/(t+'-frozen.json')).read_bytes()),'data_sha256':{k:card['data'][k] for k in ['train.in','train.key','dev.in','dev.key']}}
  (P/'dev.json').write_text(json.dumps(result,indent=2)+'\n')
if __name__=='__main__':main()
