"""Exact shared-file to expanded-runtime pilot; compare measured startup and recurrence."""
import argparse,gzip,json,os,pathlib,subprocess,tempfile
from compact import TASKS,sha
P=pathlib.Path(__file__).resolve().parent
def main():
 ap=argparse.ArgumentParser();ap.add_argument('regional',type=pathlib.Path);ap.add_argument('measure',type=pathlib.Path);ap.add_argument('valgrind',type=pathlib.Path);ap.add_argument('vg_lib',type=pathlib.Path);a=ap.parse_args()
 reg=a.regional.resolve();root=a.measure.resolve();vg=a.valgrind.resolve();env={**os.environ,'LC_ALL':'C','VALGRIND_LIB':str(a.vg_lib.resolve())}
 prior=json.loads((P/'measured.json').read_text());rw=json.loads((P/'rewrite.json').read_text());cache=prior['cache'];assert sha(vg.read_bytes())==prior['valgrind_sha256']
 b=P/'infer_materialized';subprocess.run(['gcc','-O3','-std=c11','-Wall','-Wextra','-Werror',str(P/'infer_materialized.c'),'-o',str(b)],check=True)
 out={'rule_sha256':sha((P/'MATERIALIZE_RULE.md').read_bytes()),'source_sha256':{k:sha((P/k).read_bytes()) for k in ['materialize.py','infer_materialized.c']},'prior_measured_sha256':sha((P/'measured.json').read_bytes()),'binary_sha256':sha(b.read_bytes()),'binary_bytes':b.stat().st_size,'tasks':{}}
 for t in TASKS:
  task=prior['tasks'][t];n=task['n'];data=root/t/'dev.in';assert sha(data.read_bytes())==task['dev_in_sha256'];rows={}
  model=json.loads(gzip.decompress((reg/(t+'-model.json.gz')).read_bytes()))
  for v in ['uniform','gated']:
   baseline=task['rows'][v];original=baseline['original'];shared=baseline['shared_dictionary'];w=P/rw['tasks'][t][v]['shared_dictionary']['file'];assert sha(w.read_bytes())==shared['weights_sha256']
   cmd=[str(b),str(w),str(data)];raw=subprocess.check_output([*cmd,str(n)]);assert sha(raw)==original['pred_sha256']
   counts=[]
   for N in (0,n):
    reps=[]
    for _ in range(2):
     with tempfile.TemporaryDirectory() as tmp:
      cg=pathlib.Path(tmp)/'cg';cmd1=[str(vg),'--command-line-only=yes','--tool=cachegrind','--cache-sim=yes','--trace-children=yes',*cache,'--cachegrind-out-file='+str(cg),'--',*cmd,str(N)]
      z=subprocess.run(cmd1,env=env,capture_output=True,check=True);assert z.stdout==(raw if N else b'')
      ls=cg.read_text().splitlines();ev=next(x.split()[1:] for x in ls if x.startswith('events:'));vals=next(list(map(int,x.split()[1:])) for x in ls if x.startswith('summary:'));reps.append(dict(zip(ev,vals)))
    assert reps[0]['Ir']==reps[1]['Ir'];counts.append(reps)
   expanded=0
   for key,region in model['regional'].items():
    k=len(region['expert']['classes'])
    if k>1 and (v=='uniform' or model['gates'][key]):expanded+=4*256*k*4
   ir=(counts[1][0]['Ir']-counts[0][0]['Ir'])/n
   rows[v]={'weights_sha256':sha(w.read_bytes()),'weights_bytes':w.stat().st_size,'expanded_table_payload_bytes':expanded,'pred_sha256':sha(raw),'ir_per_item':ir,'counts':counts}
   print(t,v,'orig',round(original['ir_per_item'],2),'shared',round(shared['ir_per_item'],2),'materialized',round(ir,2),'Ir0',original['counts'][0][0]['Ir'],shared['counts'][0][0]['Ir'],counts[0][0]['Ir'],flush=True)
  out['tasks'][t]=rows
  (P/'materialized.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
