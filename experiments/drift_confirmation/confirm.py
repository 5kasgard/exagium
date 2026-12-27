"""Run only after RULE and this source are committed. No formal test split."""
import argparse,base64,hashlib,json,os,pathlib,subprocess,sys,tempfile
import numpy as np
P=pathlib.Path(__file__).resolve().parent
PIN='267d01bb5b8ff9a5078dc4744904615af2ade05d'
GRID=(.005,.01,.025,.05,.075,.1,.15,.2,.3,.4,.6,.8)
PARAMS=('rate',.4,.05,.1,.3)
N=24
def sha(b):return hashlib.sha256(b).hexdigest()
def seeds():
 return [int.from_bytes(hashlib.sha256(f'exagium-drift-confirmation-v1:{PIN}:{i}'.encode()).digest()[:8],'big') for i in range(N)]
def metric(p,y):
 b=p.astype(np.uint8).tobytes();c=p==y
 return {'correct':int(c.sum()),'first200':int(c[:200].sum()),'tail1000':int(c[-1000:].sum()),'prediction_sha256':sha(b),'predictions_base64':base64.b64encode(b).decode()}
def main():
 a=argparse.ArgumentParser();a.add_argument('archive',type=pathlib.Path);a.add_argument('card',type=pathlib.Path);a.add_argument('out',type=pathlib.Path);a.add_argument('--rule-commit',required=True);args=a.parse_args()
 archive=args.archive.resolve();card=args.card.resolve();sys.path.insert(0,str(archive))
 from adaptive_drift import generate_prefix,features,static,stream,records
 from drift_feedback_rate import adaptive
 source={f:sha((archive/f).read_bytes()) for f in ('adaptive_drift.py','drift_feedback_rate.py','rate_result.json','candidate/train.py','candidate/infer.c')}
 old=json.loads((archive/'rate_result.json').read_text());assert tuple(old['calibration']['chosen']['params'])==PARAMS
 ss=seeds();assert len(set(ss))==N and not set(ss)&set(range(2026,2038))
 rows=[];env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
 with tempfile.TemporaryDirectory() as tmp:
  p=pathlib.Path(tmp);exe=p/'infer';subprocess.run(['cc','-O3','-std=c11','-Wall','-Wextra','-Werror',str(archive/'candidate/infer.c'),'-lm','-o',str(exe)],check=True)
  for seed in ss:
   raw,y=generate_prefix(seed);X=features(raw);assert len(X)==6000
   warm0=static(X[:2000],y[:2000])
   cal={str(h):int(stream('sgd',h,X[:2000],y[:2000],X[2000:4000],y[2000:4000],warm0)[1].sum()) for h in GRID}
   chosen=min(GRID,key=lambda h:(-cal[str(h)],h))
   warm=static(X[:4000],y[:4000]);Y=y[4000:]
   tr=records([bytes(x) for x in raw[:4000]]);ky=records([bytes([int(z)]) for z in y[:4000]]);di=records([bytes(x) for x in raw[4000:]]);dk=records([bytes([int(z)]) for z in Y])
   scores={}
   for h in GRID:
    _,_,pred=stream('sgd',h,X[:4000],y[:4000],X[4000:],Y,warm);scores[str(h)]=metric(pred,Y)
   scores['calibrated']=scores[str(chosen)].copy()
   _,_,pred=adaptive(PARAMS,X[:4000],y[:4000],X[4000:],Y,warm);scores['adaptive']=metric(pred,Y)
   tp=p/'train.in';kp=p/'train.key';wb=p/'model.bin';ip=p/'inter.rec'
   tp.write_bytes(tr);kp.write_bytes(ky);ip.write_bytes(records([v for j in range(4000,6000) for v in (bytes(raw[j]),bytes([int(y[j])]))]))
   subprocess.run([sys.executable,'-s','-P',str(archive/'candidate/train.py'),str(card),str(tp),str(kp),str(wb)],env=env,check=True)
   out=subprocess.check_output([str(exe),str(wb),str(ip),'2000']);assert len(out)==10000 and all(out[i:i+4]==b'\x01\x00\x00\x00' for i in range(0,len(out),5));assert out[4::5]==pred.tobytes()
   rows.append({'seed':seed,'calibration':cal,'chosen_rate':chosen,'data_sha256':{k:sha(b) for k,b in [('train.in',tr),('train.key',ky),('fresh.in',di),('fresh.key',dk)]},'labels_base64':base64.b64encode(Y.tobytes()).decode(),'weights_sha256':sha(wb.read_bytes()),'native_output_sha256':sha(out),'scores':scores})
   print('completed',len(rows),'/',N,flush=True)
 arms=[str(h) for h in GRID]+['calibrated'];cnt={h:sum(r['scores'][h]['correct'] for r in rows) for h in arms+['adaptive']};best=max(arms,key=lambda h:cnt[h]);adv=[r['scores']['adaptive']['correct']-r['scores'][best]['correct'] for r in rows];oracle=sum(max(r['scores'][h]['correct'] for h in arms) for r in rows)
 result={'rule_commit':args.rule_commit,'rule_sha256':sha((P/'RULE.md').read_bytes()),'script_sha256':sha((P/'confirm.py').read_bytes()),'archive_commit':PIN,'archive_sha256':source,'card_sha256':sha(card.read_bytes()),'numpy':np.__version__,'compiler':subprocess.check_output(['cc','--version'],text=True).splitlines()[0],'seeds':ss,'rows':rows,'total_correct':cnt,'best_baseline':best,'mean_gain':(cnt['adaptive']-cnt[best])/(N*2000),'strict_seed_wins':sum(v>0 for v in adv),'oracle_total_correct':oracle,'passed':cnt['adaptive']-cnt[best]>=480 and sum(v>0 for v in adv)>=16,'scope':'fresh synthetic same-generator confirmation; direct native equality; no guarded runner, sealed test or cost measurement'}
 args.out.write_text(json.dumps(result,indent=2)+'\n')
 print(json.dumps({k:v for k,v in result.items() if k not in ('rows','seeds','archive_sha256')}),flush=True)
if __name__=='__main__':main()
