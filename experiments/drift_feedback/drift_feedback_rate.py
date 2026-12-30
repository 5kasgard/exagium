"""Adaptive rate vs fixed rate (P3/K89 follow-up).
Motivation: earlier 6 dev-only streams show learning-speed vs steady-state
accuracy tradeoff. Freeze on seed2026 block0->block1, evaluate only fresh
generator seeds 2032..2037 block2. No formal test block generated/scored.
Compare fixed .05 and .40 with one selected adaptive method. Candidate
rate-feedback: EWMA of causal errors maps from .05 to high learning rate.
Candidate dual-rate: both SGD experts predict/update; choose from recent
error EWMA, tie slow. Grid fixed; select highest block1 accuracy, tie
smaller state, then stable parameter order. Success >=.01 mean gain vs
BEST fixed-rate aggregate and strictly better on >=4 of six than that
fixed baseline. Report first 200 and tail; no system/hardware claims.
"""
import argparse,json,pathlib,time
import numpy as np
from adaptive_drift import generate_prefix,features,static,stream,sigmoid
GRID=[('rate',h,beta,low,high) for h in (.2,.4) for beta in (.025,.05,.1) for low,high in ((.05,.25),(.1,.3))]
GRID+= [('dual',h,beta,0.,0.) for h in (.2,.4) for beta in (.025,.05,.1)]
SEEDS=(2032,2033,2034,2035,2036,2037)
def adaptive(params,A,y,X,Y,warm):
    kind,h,beta,lo,hi=params
    w=warm.copy();v=warm.copy();err=float(np.mean((A[-200:]@warm>0)!=y[-200:]))
    e0=e1=err; right=[]; rate=[];predictions=[]
    for x,label in zip(X,Y):
        z=float(x@w);p=int(z>0)
        if kind=='dual':
            zz=float(x@v);q=int(zz>0)
            selected=q if e1<e0 else p
            predictions.append(selected);right.append(int(selected==label))
            # Label is used only after selected answer.
            e0=(1-beta)*e0+beta*(p!=label);e1=(1-beta)*e1+beta*(q!=label)
            w-=.05*(float(sigmoid(z))-label)*x
            v-=h*(float(sigmoid(zz))-label)*x
            rate.append(float(e1<e0))
        else:
            predictions.append(p);right.append(int(p==label))
            e0=(1-beta)*e0+beta*(p!=label)
            lr=.05+(h-.05)*float(np.clip((e0-lo)/(hi-lo),0,1))
            w-=lr*(float(sigmoid(z))-label)*x;rate.append(lr)
    r=np.array(right,dtype=np.int8)
    return {'accuracy':float(r.mean()),'first200':float(r[:200].mean()),'tail1000':float(r[-1000:].mean()),
       'state_parameters':len(w)+(len(v)+2 if kind=='dual' else 1),
       'mean_control':float(np.mean(rate)),'first200_mean_control':float(np.mean(rate[:200])),'tail1000_mean_control':float(np.mean(rate[-1000:]))},r,np.array(predictions,dtype=np.uint8)
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--work',type=pathlib.Path,required=True);args=p.parse_args()
    wd=args.work;wd.mkdir(parents=True,exist_ok=True)
    x,y=generate_prefix(2026);X=features(x);warm=static(X[:2000],y[:2000])
    trial=[]
    for params in GRID:
        a,_,_=adaptive(params,X[:2000],y[:2000],X[2000:4000],y[2000:4000],warm);trial.append({'params':params,**a})
    best=min(trial,key=lambda r:(-r['accuracy'],r['state_parameters'],r['params']))
    (wd/'rate_frozen.json').write_text(json.dumps({'candidate':best,'grid':trial},indent=2)+'\n')
    print('FROZEN',json.dumps(best),flush=True)
    rows=[]
    for seed in SEEDS:
        raw,z=generate_prefix(seed);X=features(raw);warm=static(X[:4000],z[:4000])
        fixed={str(h):stream('sgd',h,X[:4000],z[:4000],X[4000:],z[4000:],warm)[0] for h in (.05,.4)}
        ad,r,_=adaptive(best['params'],X[:4000],z[:4000],X[4000:],z[4000:],warm)
        row={'seed':seed,'fixed':fixed,'adaptive':ad};rows.append(row);print('DEV',seed,json.dumps(row),flush=True)
    means={h:float(np.mean([r['fixed'][h]['accuracy'] for r in rows])) for h in ('0.05','0.4')}
    bestfixed=max(means,key=means.get);mean=float(np.mean([r['adaptive']['accuracy'] for r in rows]))
    gain=mean-means[bestfixed];wins=sum(r['adaptive']['accuracy']>r['fixed'][bestfixed]['accuracy'] for r in rows)
    out={'calibration':{'chosen':best,'grid':trial},'fresh_seeds':list(SEEDS),'rows':rows,'mean_fixed':means,
         'best_fixed':bestfixed,'mean_adaptive':mean,'gain_vs_best_fixed':gain,'better_streams':wins,
         'decision_gate':bool(gain>=.01 and wins>=4),'scope':'six fresh synthetic generator seeds; formal test block not generated/scored; no calibrated cost measurement'}
    (wd/'rate_result.json').write_text(json.dumps(out,indent=2)+'\n')
    print('RESULT',json.dumps({k:v for k,v in out.items() if k not in ('calibration','rows')}))
if __name__=='__main__':main()
