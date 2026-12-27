"""P12 score-level complementary composition on the same pinned P11/P19 text slice.
Exploratory follow-up to input/label gate. Select a single fusion rule entirely
on frozen internal calibration (first 80% fit, rest calibration, non-overlap).
Both candidates refit on full train after calibration. No formal test sampling.
Candidate rules: arithmetic/log-opinion pooling, fixed or KN-confidence scaled
linear weight; lambda grid [0,.025,.05,.1,.2,.35,.5,.75,1], linear softmax
temperature [.5,1,2]. Max calibration top-1, then lower NLL, then smaller
lambda and stable order. Dev only evaluates chosen rule and single parts.
Fixed success: >=0.005 absolute gain vs best single and paired one-sided
p<=.025. Reuse of this dev split makes evidence exploratory, not independent
confirmation. No cost claim (teacher score path is costlier than LUT).
"""
import argparse, json, pathlib, subprocess, sys
import numpy as np
from text_region_gate import records,sha,train,infer,sign_p,summary

def softmax(x,t):
    z=x/t; z-=z.max(axis=1,keepdims=True); e=np.exp(z);return e/e.sum(axis=1,keepdims=True)

def fuse(k,l,mode,alpha,adaptive):
    w=alpha*(1-k.max(axis=1,keepdims=True)) if adaptive else alpha
    if mode=='arithmetic': return (1-w)*k+w*l
    z=(1-w)*np.log(np.maximum(k,1e-12))+w*np.log(np.maximum(l,1e-12))
    return softmax(z,1.)

def scores(exe,w,inp,n,C,dtype):
    raw=subprocess.check_output([str(exe),str(w),str(inp),str(n)])
    a=np.frombuffer(raw,dtype=dtype).reshape(n,C)
    assert np.isfinite(a).all();return a.astype(np.float64)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=pathlib.Path,required=True)
    p.add_argument('--records',type=pathlib.Path,required=True)
    p.add_argument('--work',type=pathlib.Path,required=True,help='completed text_region_gate scratch directory')
    a=p.parse_args(); root=a.root.resolve();src=a.records.resolve();w=a.work.resolve()
    card=root/'tasks/text/card.json';cfg=json.loads(card.read_text());C=cfg['classes']
    for f in ('train.in','train.key','dev.in','dev.key'):
        assert sha((src/f).read_bytes())==cfg['data'][f],f
    # Control: copied C arithmetic only changes the output sink, from class byte to full score vector.
    kn=(root/'runner/candidates/label-kn/infer.c').read_text()
    old="        fwrite((unsigned char[]){1, 0, 0, 0}, 1, 4, stdout);\n        fwrite(&best, 1, 1, stdout);"
    assert kn.count(old)==1;kn=kn.replace(old,'        fwrite(prob, sizeof(double), C, stdout);')
    lin=(root/'runner/candidates/label-linear/infer.c').read_text()
    old='        put_rec(stdout, &best, 1);';assert lin.count(old)==1
    lin=lin.replace(old,'        fwrite(sc, sizeof(float), C, stdout);')
    knc=w/'kn_scores.c';knc.write_text(kn);linc=w/'linear_scores.c';linc.write_text(lin)
    ke=w/'kn_scores';le=w/'linear_scores'
    for c,e in [(knc,ke),(linc,le)]:subprocess.run(['cc','-O3','-std=c11',str(c),'-o',str(e)],check=True)
    train(root,'label-kn',card,w/'fit.in',w/'fit.key',w/'kn-teacher-fit.bin')
    def together(stage,split_dir,split,n):
        kn=scores(ke,w/f'kn-teacher-{stage}.bin',split_dir/(split+'.in'),n,C,'<f8')
        lin=scores(le,w/f'label-linear-{stage}.bin',split_dir/(split+'.in'),n,C,'<f4')
        # Ensure score extraction is functionally the same as the exact distilled and original C classifiers.
        knp=infer(w/'label-kn-lut',w/f'label-kn-lut-{stage}.bin',split_dir/(split+'.in'),n)
        linp=infer(w/'label-linear',w/f'label-linear-{stage}.bin',split_dir/(split+'.in'),n)
        assert np.array_equal(kn.argmax(1),knp)
        assert np.array_equal(lin.argmax(1),linp)
        if np.min(kn)<-1e-12:raise ValueError('negative KN probability')
        kn=np.maximum(kn,0);kn/=kn.sum(1,keepdims=True)
        return kn,lin,knp,linp
    y=np.array([x[0] for x in records((w/'cal.key').read_bytes())])
    k,l,ka,la=together('fit',w,'cal',len(y))
    grid=[]
    for mode in ('arithmetic','log'):
        for adaptive in (False,True):
            for t in (.5,1.,2.):
                lp=softmax(l,t)
                for weight in (0,.025,.05,.1,.2,.35,.5,.75,1):
                    v=fuse(k,lp,mode,weight,adaptive)
                    acc=float(np.mean(v.argmax(1)==y))
                    nll=-float(np.log(np.maximum(v[np.arange(len(y)),y],1e-12)).mean())
                    grid.append({'mode':mode,'adaptive':adaptive,'t':t,'weight':weight,'acc':acc,'nll':nll})
    best=min(grid,key=lambda r:(-r['acc'],r['nll'],r['weight'],r['mode'],r['adaptive'],r['t']))
    freeze={'calibration_n':len(y),'chosen':best,'kn_cal_acc':float(np.mean(ka==y)),'linear_cal_acc':float(np.mean(la==y))}
    (w/'fusion_frozen.json').write_text(json.dumps(freeze,indent=2)+'\n');print('FROZEN',json.dumps(freeze),flush=True)
    train(root,'label-kn',card,src/'train.in',src/'train.key',w/'kn-teacher-full.bin')
    dy=np.array([x[0] for x in records((src/'dev.key').read_bytes())])
    k,l,ka,la=together('full',src,'dev',len(dy))
    f=fuse(k,softmax(l,best['t']),best['mode'],best['weight'],best['adaptive']);pred=f.argmax(1)
    base=ka if np.mean(ka==dy)>=np.mean(la==dy) else la
    br=base==dy; pr=pred==dy;win=int(np.sum(pr&~br));loss=int(np.sum(br&~pr))
    gain=float(pr.mean()-br.mean());pval=sign_p(win,loss)
    res={'calibration':freeze,'calibration_grid':grid,'dev_n':len(dy),
         'kn_dev_accuracy':float(np.mean(ka==dy)),'linear_dev_accuracy':float(np.mean(la==dy)),
         'fusion_dev_accuracy':float(pr.mean()),'gain_vs_best_single':gain,'wins':win,'losses':loss,
         'one_sided_p_when_positive':pval if win>loss else None,
         'dev_gate':bool(gain>=.005 and win>loss and pval<=.025),
         'new_correct_neither_argmax':int(np.sum(pr&(ka!=dy)&(la!=dy))),
         'teacher_weights_bytes':(w/'kn-teacher-full.bin').stat().st_size,
         'linear_weights_bytes':(w/'label-linear-full.bin').stat().st_size,
         'all_argmax_controls_equal':True,'pinned_train_dev':'verified','scope':'exploratory dev score fusion, cost unmetered; no test sampled/scored'}
    (w/'fusion_result.json').write_text(json.dumps(res,indent=2)+'\n');print('RESULT',json.dumps({k:v for k,v in res.items() if k!='calibration_grid'}))
if __name__=='__main__': main()
