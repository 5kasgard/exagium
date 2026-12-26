"""P11/P12 exploratory cross-family gate on pinned text.
Question fixed before scoring: does the existing table-linear model supply
selectable complementary decisions to the exact KNL1 model?
Fit both candidates on first 80% of train (19,200); calibrate on the final
20% of train, excluding any 16-byte overlap at the boundary; refit both
models on all train. Dev untouched until gates frozen. Never sample/test.
Two fixed rivals: input-only last-one/two-byte local evidence; or paired
prediction local evidence (requires both models). Prefer linear on a
region only when it has >=8 discordant wins+losses and one-sided paired
sign p<=.05. Input gate more-specific qualifying suffix, then qualifying
last char, else KNL1. Output-gate condition = (KN output, linear output).
The separate dev split gate (exploratory nominal paired p): >= .005 accuracy gain vs best single, paired
one-sided exact p<=.025 (two rivals); input-only also <=.15 linear traffic.
No wall-time claim from accuracy; if input rule passes, actual composed
C runtime and full cost meter are separate. Negative results count.
"""
import argparse, hashlib, json, math, os, pathlib, subprocess, sys
from collections import defaultdict
import numpy as np

ROOT=pathlib.Path(__file__).resolve().parents[2]
HERE=pathlib.Path(__file__).resolve().parent
CARD=ROOT/'tasks/text/card.json'
M1='label-kn-lut'; M2='label-linear'
EXPECTED='86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed'
def sha(b):return hashlib.sha256(b).hexdigest()
def records(blob):
    i=0; out=[]
    while i<len(blob):
        assert i+4<=len(blob)
        n=int.from_bytes(blob[i:i+4],'little'); i+=4
        assert i+n<=len(blob)
        out.append(blob[i:i+n]);i+=n
    return out
def pack(xs):return b''.join(len(x).to_bytes(4,'little')+x for x in xs)
def sign_p(w,l):
    # Numerically stable exact fair-binomial tail using log-space; no scipy requirement.
    n=w+l
    if not n:return 1.
    if w<=n/2:return 1.0 # sufficient for our one-sided gate, not reported as exact p if <= half
    logs=[math.lgamma(n+1)-math.lgamma(k+1)-math.lgamma(n-k+1)-n*math.log(2) for k in range(w,n+1)]
    hi=max(logs);return min(1.,math.exp(hi)*sum(math.exp(x-hi) for x in logs))
def evidence(xs,y,a,b,region):
    counts=defaultdict(lambda:[0,0,0])
    for x,k,p,q in zip(xs,y,a,b):
        r=region(x,int(p),int(q)); st=counts[r]; st[0]+=1
        st[1]+=int(q==k and p!=k); st[2]+=int(p==k and q!=k)
    return {r:(n,w,l,sign_p(w,l)) for r,(n,w,l) in counts.items()}
def eligible(s):
    return s is not None and s[1]+s[2]>=8 and s[1]>s[2] and s[3]<=.05
def train(root,name,card,inputs,labels,out):
    env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
    subprocess.run([sys.executable,'-s','-P',str(root/'runner/candidates'/name/'train.py'),str(card),str(inputs),str(labels),str(out)],env=env,check=True)
def infer(exe,weights,inp,n):
    b=subprocess.check_output([str(exe),str(weights),str(inp),str(n)])
    pred=records(b)
    assert len(pred)==n and all(len(x)==1 for x in pred)
    return np.array([x[0] for x in pred],dtype=np.int64)
def summary(y,a,b,chosen,route,max_traffic=None):
    ar=a==y; br=b==y; cr=chosen==y
    ref=ar if ar.mean()>=br.mean() else br
    wins=int(np.sum(cr&~ref)); losses=int(np.sum(ref&~cr))
    gain=float(cr.mean()-ref.mean()); traffic=float(route.mean())
    p=sign_p(wins,losses)
    return {'accuracy':float(cr.mean()),'gain_vs_best':gain,'win':wins,'loss':losses,
            'p_one_sided_when_positive':p if wins>losses else None,'alt_fraction':traffic,
            'decision_gate':bool(gain>=.005 and wins>losses and p<=.025 and (max_traffic is None or traffic<=max_traffic))}
def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--records',type=pathlib.Path,required=True,help='directory with pinned train/dev records, no test needed')
    ap.add_argument('--corpus',type=pathlib.Path,required=True)
    ap.add_argument('--work',type=pathlib.Path,required=True)
    ap.add_argument('--root',type=pathlib.Path,default=ROOT)
    args=ap.parse_args(); root=args.root.resolve(); src=args.records.resolve(); work=args.work.resolve();work.mkdir(parents=True,exist_ok=True)
    card=root/'tasks/text/card.json'; data=json.loads(card.read_text()); blobs={}
    for name in ('train.in','train.key','dev.in','dev.key'):
        z=(src/name).read_bytes();assert sha(z)==data['data'][name],name;blobs[name]=z
    tx=records(blobs['train.in']); ty=records(blobs['train.key'])
    raw=args.corpus.read_bytes();assert sha(raw)==EXPECTED
    # Only reconstruct positions sampled in first 90%, not the separate test region.
    cutpos=len(raw)*9//10; pos=np.sort(np.random.default_rng(1).choice(np.arange(16,cutpos),30000,replace=False))
    # Verify positions exactly produce all 24,000 train bytes. Keep no windows intersecting fit targets.
    assert len(tx)==24000 and all(raw[int(p)-16:int(p)]==x for p,x in zip(pos[:24000],tx))
    split=19200; cal_ids=[i for i in range(split,24000) if int(pos[i])-16>int(pos[split-1])]
    print('calibration',len(cal_ids),'overlap excluded',4800-len(cal_ids),flush=True)
    for s,x,y in [('fit',tx[:split],ty[:split]),('cal',[tx[i] for i in cal_ids],[ty[i] for i in cal_ids])]:
        (work/(s+'.in')).write_bytes(pack(x));(work/(s+'.key')).write_bytes(pack(y))
    exes={}
    for model in [M1,M2]:
        e=work/model;subprocess.run(['cc','-O3','-std=c11',str(root/'runner/candidates'/model/'infer.c'),'-o',str(e)],check=True);exes[model]=e
        train(root,model,card,work/'fit.in',work/'fit.key',work/(model+'-fit.bin'))
        print('fit',model,'bytes',(work/(model+'-fit.bin')).stat().st_size,flush=True)
    xs=[tx[i] for i in cal_ids];y=np.array([ty[i][0] for i in cal_ids])
    a,b=[infer(exes[m],work/(m+'-fit.bin'),work/'cal.in',len(xs)) for m in [M1,M2]]
    ev1=evidence(xs,y,a,b,lambda x,p,q:x[-1:]);ev2=evidence(xs,y,a,b,lambda x,p,q:x[-2:]);evp=evidence(xs,y,a,b,lambda x,p,q:(p,q))
    gate1={k for k,s in ev1.items() if eligible(s)};gate2={k for k,s in ev2.items() if eligible(s)};gatep={k for k,s in evp.items() if eligible(s)}
    # Frozen gate in the scratch dir before dev predictions are obtained.
    gate={'one_suffix':[x.hex() for x in sorted(gate1)],'two_suffix':[x.hex() for x in sorted(gate2)],
          'prediction_pairs':[list(x) for x in sorted(gatep)]}
    (work/'frozen_gate.json').write_text(json.dumps(gate,indent=2)+'\n')
    def select(xs,a,b):
        return np.array([x[-2:] in gate2 or x[-1:] in gate1 for x in xs]),np.array([(int(p),int(q)) in gatep for p,q in zip(a,b)])
    g,h=select(xs,a,b)
    cal={'kn_accuracy':float(np.mean(a==y)),'linear_accuracy':float(np.mean(b==y)),
        'oracle':float(np.mean((a==y)|(b==y))),'input':summary(y,a,b,np.where(g,b,a),g,.15),'output':summary(y,a,b,np.where(h,b,a),h)}
    print('calibration summary',json.dumps(cal), 'gate sizes',len(gate1),len(gate2),len(gatep),flush=True)
    for model in [M1,M2]:
        train(root,model,card,src/'train.in',src/'train.key',work/(model+'-full.bin'))
        print('full',model,'bytes',(work/(model+'-full.bin')).stat().st_size,flush=True)
    dx=records(blobs['dev.in']);dy=np.array([r[0] for r in records(blobs['dev.key'])])
    a,b=[infer(exes[m],work/(m+'-full.bin'),src/'dev.in',len(dx)) for m in [M1,M2]]
    g,h=select(dx,a,b)
    r={'dev_n':len(dx),'cal_n':len(xs),'overlap_excluded':4800-len(cal_ids),'pins':'all 4 match',
       'training_calibration':cal,'frozen_gate':gate,'frozen_gate_sha256':sha((work/'frozen_gate.json').read_bytes()),
       'models':{m:{'bytes':(work/(m+'-full.bin')).stat().st_size,'sha256':sha((work/(m+'-full.bin')).read_bytes())} for m in [M1,M2]},
       'dev_kn_accuracy':float(np.mean(a==dy)),'dev_linear_accuracy':float(np.mean(b==dy)),
       'dev_oracle_accuracy':float(np.mean((a==dy)|(b==dy))),
       'dev_linear_only_right':int(np.sum((b==dy)&(a!=dy))),'dev_kn_only_right':int(np.sum((a==dy)&(b!=dy))),
       'dev_input_gate':summary(dy,a,b,np.where(g,b,a),g,.15),'dev_output_gate':summary(dy,a,b,np.where(h,b,a),h),
       'dev_input_gate_regions':len(gate1)+len(gate2),'dev_output_gate_regions':len(gatep),
       'scope':'accuracy/selectivity experiment, not calibrated cost; sealed test split not sampled or scored'}
    (work/'result.json').write_text(json.dumps(r,indent=2)+'\n');print('RESULT',json.dumps(r))
if __name__=='__main__':main()
