"""Exploratory P3/K89 follow-up: stateful adaptation under existing drift contract.
Fixed before running: reference SGD (.05) and tuned SGD (calibration lr list)
vs PA-I, normalized LMS, exponentially forgotten correlation, forgotten RLS.
Tune each grid on seed 2026 block 1 using block 0 for initialization. Choose
one alternative on calibration accuracy only (ties smaller grid value then
name). Freeze choices before any dev scoring. Test on block 2 of seed 2026
and five new generator seeds 2027-2031 with frozen settings. No block 3 data
or labels generated/scored. No reset or block-index input during evaluation.
Success >=.01 average accuracy gain vs tuned SGD over six streams, >=4/6
streams strictly better. Report first-200/tail, state size and time diagnostic;
not a cost frontier claim or formal ledger test. Same causal predict->label->update.
"""
import argparse, hashlib, importlib.util, json, math, pathlib, subprocess, sys, time
import numpy as np
ROOT=pathlib.Path(__file__).resolve().parents[2]
CARD=ROOT/'tasks/drift/card.json'
SEEDS=(2026,2027,2028,2029,2030,2031)
GRID={'sgd':(.01,.025,.05,.1,.2,.4),'pa':(.025,.05,.1,.2,1.),
      'nlms':(.05,.1,.2,.4,.8),'correlation':(.95,.98,.99,.995,.999),
      'rls':(.95,.98,.99,.995,.999)}
def sha(b):return hashlib.sha256(b).hexdigest()
def records(rows):return b''.join(len(x).to_bytes(4,'little')+x for x in rows)
def generate_prefix(seed):
    # Exact tasks/drift.generate random draw sequence, but consume and discard
    # fourth rule RNG draw, never construct segment-3 X or any segment-3 labels.
    rng=np.random.default_rng(seed); rules=rng.normal(size=(3,16));rng.normal(size=16)
    rules/=np.linalg.norm(rules,axis=1,keepdims=True)
    raw=rng.normal(size=(6000,16))
    y=np.empty(6000,dtype=np.uint8)
    for i in range(3):
        b=slice(i*2000,(i+1)*2000);y[b]=(raw[b]@rules[i]>0).astype(np.uint8)
    X=np.clip(np.round((raw+4)/8*255),0,255).astype(np.uint8)
    return X,y

def features(X):return np.hstack([X.astype(np.float64)/255*8-4,np.ones((len(X),1))])
def sigmoid(z):
    return 1/(1+np.exp(-np.clip(z,-60,60)))
def static(X,y):
    w=np.zeros(X.shape[1])
    for _ in range(300):w-=.5*X.T@(sigmoid(X@w)-y)/len(X)
    return w
def initialize(name,h,X,y,warm):
    # No information from future stream inputs/labels. Logistic/PA start
    # same warm weights. NLMS/correlation/RLS fit by streaming training records.
    d=X.shape[1]
    if name in ('sgd','pa'):return warm.copy(),None
    w=np.zeros(d)
    P=np.eye(d)*10. if name=='rls' else None
    for x,k in zip(X,y):w,P=update(name,h,w,P,x,float(k),float(x@w))
    return w,P
def update(name,h,w,P,x,y,z):
    target=2*y-1
    if name=='sgd': w-=h*(float(sigmoid(z))-y)*x
    elif name=='pa':
        loss=max(0.,1-target*z);w+=min(h,loss/max(1e-12,float(x@x)))*target*x
    elif name=='nlms':w+=h*(target-z)*x/max(1e-12,float(x@x))
    elif name=='correlation':w=h*w+(1-h)*target*x
    elif name=='rls':
        a=P@x; gain=a/(h+float(x@a));w+=gain*(target-z)
        P=(P-np.outer(gain,a))/h;P=.5*(P+P.T) # floating-point symmetry
    else:raise ValueError(name)
    return w,P
def stream(name,h,Xtrain,ytrain,Xeval,yeval,warm):
    w,P=initialize(name,h,Xtrain,ytrain,warm)
    right=[];pred=[];start=time.perf_counter_ns()
    for x,y in zip(Xeval,yeval):
        # Output before the label can affect state.
        z=float(x@w);p=int(z>0);pred.append(p);right.append(int(p==y))
        w,P=update(name,h,w,P,x,float(y),z)
    ms=(time.perf_counter_ns()-start)/1e6
    r=np.array(right,dtype=np.int8)
    return {'accuracy':float(r.mean()),'first200':float(r[:200].mean()),'tail1000':float(r[-1000:].mean()),
            'state_parameters':w.size+(P.size if P is not None else 0),'python_ms':ms},r,np.array(pred,dtype=np.uint8)
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=pathlib.Path,default=ROOT);p.add_argument('--work',type=pathlib.Path,required=True);a=p.parse_args()
    root=a.root.resolve();wd=a.work.resolve();wd.mkdir(parents=True,exist_ok=True);card=json.loads((root/'tasks/drift/card.json').read_text())
    X0,y0=generate_prefix(2026)
    for name,lo,hi in [('train',0,4000),('dev',4000,6000)]:
        x=records([bytes(x) for x in X0[lo:hi]]); y=records([bytes([int(k)]) for k in y0[lo:hi]])
        for kind,b in [('in',x),('key',y)]:
            assert sha(b)==card['data'][name+'.'+kind],name+'.'+kind
            (wd/(name+'.'+kind)).write_bytes(b)
    X=features(X0)
    warm=static(X[:2000],y0[:2000]); grid=[]
    for name,hs in GRID.items():
        for h in hs:
            r,_,_=stream(name,h,X[:2000],y0[:2000],X[2000:4000],y0[2000:4000],warm)
            grid.append({'name':name,'h':h,**r})
    bestsgd=min((r for r in grid if r['name']=='sgd'),key=lambda r:(-r['accuracy'],r['h']))
    bestalt=min((r for r in grid if r['name']!='sgd'),key=lambda r:(-r['accuracy'],r['h'],r['name']))
    best_family={name:min((r for r in grid if r['name']==name),key=lambda r:(-r['accuracy'],r['h'])) for name in GRID}
    freeze={'sgd':bestsgd,'alternate':bestalt,'best_family':best_family,'grid':grid}
    (wd/'frozen.json').write_text(json.dumps(freeze,indent=2)+'\n')
    print('FROZEN',json.dumps({'sgd':bestsgd,'alternate':bestalt,'best_family':best_family}),flush=True)
    rows=[]; paired=[]
    for seed in SEEDS:
        raw,y=generate_prefix(seed); X=features(raw);warm=static(X[:4000],y[:4000])
        r0,_,p0=stream('sgd',.05,X[:4000],y[:4000],X[4000:],y[4000:],warm)
        rs,s,_=stream('sgd',bestsgd['h'],X[:4000],y[:4000],X[4000:],y[4000:],warm)
        ra,z,pa=stream(bestalt['name'],bestalt['h'],X[:4000],y[:4000],X[4000:],y[4000:],warm)
        row={'seed':seed,'fixed_sgd':r0,'tuned_sgd':rs,'selected_alternative':ra,'gain':float(z.mean()-s.mean()),
             'wins':int(np.sum((z==1)&(s==0))),'losses':int(np.sum((z==0)&(s==1)))}
        rows.append(row);paired.append(z-s)
        print('DEV',seed,json.dumps(row),flush=True)
        if seed==2026:
            # Independently verify existing actual candidate C matches our reference.
            exe=wd/'existing';subprocess.run(['cc','-O3','-std=c11',str(root/'runner/candidates/online-logreg/infer.c'),'-lm','-o',str(exe)],check=True)
            (wd/'warm.bin').write_bytes(warm.astype('<f8').tobytes())
            inter=records([a for j in range(4000,6000) for a in (bytes(raw[j]),bytes([int(y[j])]))])
            (wd/'inter.rec').write_bytes(inter)
            out=subprocess.check_output([str(exe),str(wd/'warm.bin'),str(wd/'inter.rec'),'2000'])
            assert len(out)==10000 and np.array_equal(np.frombuffer(out,dtype=np.uint8)[4::5],p0)
            (wd/'baseline_dev_pred.bin').write_bytes(out)
    gain=float(np.mean([r['gain'] for r in rows]));num_better=sum(r['gain']>0 for r in rows)
    result={'source':'P3/K89 online drift; train,dev pinned for seed 2026; five extra synthetic dev-only streams',
      'baseline_c_agreement':True,'seed_2026_pins_verified':True,'calibration':freeze,'rows':rows,
      'mean_gain_vs_tuned_sgd':gain,'strictly_better_streams':num_better,
      'decision_gate':bool(gain>=.01 and num_better>=4),
      'scope':'synthetic linear abrupt drift, no hardware cost meter, no ledger test block generated/scored'}
    (wd/'result.json').write_text(json.dumps(result,indent=2)+'\n')
    print('RESULT',json.dumps({k:v for k,v in result.items() if k not in ('calibration','rows')}))
if __name__=='__main__':main()
