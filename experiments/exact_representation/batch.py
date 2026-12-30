"""Direct local batch stress; exact cyclic regression, not new accuracy evidence."""
import argparse,base64,json,os,pathlib,subprocess,tempfile
import numpy as np
from compact import TASKS,sha
P=pathlib.Path(__file__).resolve().parent
N=32768
def main():
 ap=argparse.ArgumentParser();ap.add_argument('regional',type=pathlib.Path);ap.add_argument('measure',type=pathlib.Path);ap.add_argument('valgrind',type=pathlib.Path);ap.add_argument('vg_lib',type=pathlib.Path);a=ap.parse_args()
 reg=a.regional.resolve();root=a.measure.resolve();vg=a.valgrind.resolve();env={**os.environ,'LC_ALL':'C','VALGRIND_LIB':str(a.vg_lib.resolve())}
 original=json.loads((P/'measured.json').read_text());material=json.loads((P/'materialized.json').read_text());old=json.loads((reg/'dev.json').read_text());assert sha(vg.read_bytes())==original['valgrind_sha256']
 out={'rule_sha256':sha((P/'BATCH_RULE.md').read_bytes()),'source_sha256':sha((P/'batch.py').read_bytes()),'measured_sha256':sha((P/'measured.json').read_bytes()),'materialized_sha256':sha((P/'materialized.json').read_bytes()),'N':N,'tasks':{}}
 for t in TASKS:
  base=original['tasks'][t]['rows']['uniform'];m=material['tasks'][t]['uniform'];card=json.loads((reg/(t+'-card.json')).read_text());d=card['input']['bytes'];n=old['tasks'][t]['n'];raw=(root/t/'dev.in').read_bytes();assert sha(raw)==original['tasks'][t]['dev_in_sha256'] and len(raw)==n*(d+4)
  idx=np.arange(N)%n;data=np.frombuffer(raw,np.uint8).reshape(n,d+4)[idx].tobytes()
  y=np.frombuffer(base64.b64decode(old['tasks'][t]['rows']['uniform']['ordered_labels_base64']),np.uint8);assert len(y)==n
  framed=np.zeros((N,5),np.uint8);framed[:,0]=1;framed[:,4]=y[idx];expected=framed.tobytes()
  rows={}
  with tempfile.TemporaryDirectory() as tmp:
   path=pathlib.Path(tmp)/'batch.in';path.write_bytes(data)
   for name,b,w,bh,wh in [
    ('original',P/'infer_original',reg/f'{t}-uniform.bin',base['original']['binary_sha256'],base['original']['weights_sha256']),
    ('shared',P/'infer_compact',P/f'{t}-uniform-shared_dictionary.bin',base['shared_dictionary']['binary_sha256'],base['shared_dictionary']['weights_sha256']),
    ('materialized',P/'infer_materialized',P/f'{t}-uniform-shared_dictionary.bin',material['binary_sha256'],m['weights_sha256'])]:
    assert sha(b.read_bytes())==bh and sha(w.read_bytes())==wh
    reps=[]
    for j in range(2):
     cg=pathlib.Path(tmp)/f'{name}{j}.cg'
     cmd=[str(vg),'--command-line-only=yes','--tool=cachegrind','--cache-sim=yes','--trace-children=yes',*original['cache'],'--cachegrind-out-file='+str(cg),'--',str(b),str(w),str(path),str(N)]
     z=subprocess.run(cmd,env=env,capture_output=True,check=True);assert z.stdout==expected
     ls=cg.read_text().splitlines();ev=next(x.split()[1:] for x in ls if x.startswith('events:'));vals=next(list(map(int,x.split()[1:])) for x in ls if x.startswith('summary:'));reps.append(dict(zip(ev,vals)))
    assert reps[0]['Ir']==reps[1]['Ir'];rows[name]={'total_Ir':reps[0]['Ir'],'counts':reps,'binary_sha256':bh,'weights_sha256':wh,'pred_sha256':sha(expected)}
  out['tasks'][t]={'input_sha256':sha(data),'source_dev_sha256':sha(raw),'pred_sha256':sha(expected),'rows':rows}
  print(t,{k:r['total_Ir'] for k,r in rows.items()},flush=True)
  (P/'batch.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
