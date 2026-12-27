"""Direct C realization check, no workflow dispatch or formal test split.
Reproduce frozen Python adaptive rate output on 6 fresh dev-only streams and
pinned 2026 dev. Causality: flip future labels at every cut on pinned dev,
compare prefix through cut. Same interleaved records as runner contract.
"""
import argparse,hashlib,json,os,pathlib,subprocess,sys,time
import numpy as np
from adaptive_drift import generate_prefix,features,static,records
from drift_feedback_rate import adaptive,SEEDS
def sha(b):return hashlib.sha256(b).hexdigest()
def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=pathlib.Path,required=True);p.add_argument('--work',type=pathlib.Path,required=True)
    a=p.parse_args();root=a.root.resolve();work=a.work.resolve();work.mkdir(parents=True,exist_ok=True)
    card=root/'tasks/drift/card.json';cfg=json.loads(card.read_text());cand=pathlib.Path(__file__).resolve().parent/'candidate';ref=root/'runner/candidates/online-logreg'
    exe=work/'adaptive';base=work/'baseline'
    for e,c in [(exe,cand),(base,ref)]:subprocess.run(['cc','-O3','-std=c11','-Wall','-Wextra',str(c/'infer.c'),'-lm','-o',str(e)],check=True)
    env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
    out_rows=[];cutchecks=0;ctrl={}
    for seed in (2026,)+SEEDS:
        raw,y=generate_prefix(seed);X=features(raw); warm=static(X[:4000],y[:4000])
        tr=records([bytes(x) for x in raw[:4000]]);ky=records([bytes([int(y0)]) for y0 in y[:4000]])
        di=records([bytes(x) for x in raw[4000:]]);dk=records([bytes([int(y0)]) for y0 in y[4000:]])
        if seed==2026:
            for n,b in [('train.in',tr),('train.key',ky),('dev.in',di),('dev.key',dk)]:assert sha(b)==cfg['data'][n]
        tp=work/'train.in';kp=work/'train.key';tp.write_bytes(tr);kp.write_bytes(ky)
        wb=work/'adaptive.bin';bb=work/'baseline.bin'
        for w,c in [(wb,cand),(bb,ref)]:subprocess.run([sys.executable,'-s','-P',str(c/'train.py'),str(card),str(tp),str(kp),str(w)],env=env,check=True)
        # Warm state equality to original training model, repeat training once for pinned seed.
        assert wb.read_bytes()[:-8]==bb.read_bytes()
        if seed==2026:
            repro=work/'adaptive-repro.bin';subprocess.run([sys.executable,'-s','-P',str(cand/'train.py'),str(card),str(tp),str(kp),str(repro)],env=env,check=True)
            assert wb.read_bytes()==repro.read_bytes();ctrl['pinned_retrain_byte_identical']=True
        inter=records([u for j in range(4000,6000) for u in (bytes(raw[j]),bytes([int(y[j])]))])
        ip=work/'inter.rec';ip.write_bytes(inter)
        def go(e,w,inp,n):
            return subprocess.check_output([str(e),str(w),str(inp),str(n)])
        expected=go(exe,wb,ip,2000);old=go(base,bb,ip,2000)
        assert len(expected)==10000==len(old);assert all(expected[i:i+4]==b'\1\0\0\0' for i in range(0,len(expected),5))
        r,_,pred=adaptive(('rate',.4,.05,.1,.3),X[:4000],y[:4000],X[4000:],y[4000:],warm)
        pp=np.frombuffer(expected,dtype=np.uint8)[4::5]
        assert np.array_equal(pp,pred),seed
        oldp=np.frombuffer(old,dtype=np.uint8)[4::5]
        out_rows.append({'seed':seed,'adaptive_accuracy':float(np.mean(pp==y[4000:])),'baseline_accuracy':float(np.mean(oldp==y[4000:])), 'adaptive_sha256':sha(expected),'baseline_sha256':sha(old),'adapt_bytes':wb.stat().st_size,'base_bytes':bb.stat().st_size})
        print('C equivalence',out_rows[-1],flush=True)
        if seed==2026:
            # Toy instantiation of the exhaustive existing runner cut method:
            # replace k_j for j >= cut, keep prefix outputs through cut identical.
            bp=work/'flip.rec'
            assert len(inter)==2000*25
            start=time.monotonic()
            for cut in range(2000):
                altered=bytearray(inter)
                for off in range(cut*25+24,len(altered),25):altered[off]^=1
                bp.write_bytes(altered)
                actual=go(exe,wb,bp,2000)
                assert expected[:(cut+1)*5]==actual[:(cut+1)*5],cut
                cutchecks+=1
            ctrl['cut_seconds']=time.monotonic()-start
            # Invalid state and key controls.
            bad=work/'bad.bin';bad.write_bytes(wb.read_bytes()[:-8]+np.array([1.5],dtype='<f8').tobytes())
            pr=subprocess.run([str(exe),str(bad),str(ip),'2000'],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
            assert pr.returncode!=0
            ctrl['invalid_error_state_rejected']=True
            assert go(exe,wb,ip,0)==b''
    result={'all_c_python_predictions_equal':True,'warm_weights_match_reference':True,'scored_dev_cut_checks':cutchecks,'controls':ctrl,
            'rows':out_rows,'scope':'direct local C candidate, not production jail/CI or calibrated timing; no test block generated/scored'}
    (work/'candidate_check.json').write_text(json.dumps(result,indent=2)+'\n');print('RESULT',json.dumps(result))
if __name__=='__main__':main()
