"""Direct-local regression and replicated Cachegrind measurement. No train/test read."""
import argparse,gzip,hashlib,json,os,pathlib,platform,subprocess,tempfile
import numpy as np
from compact import TASKS,MODES,sha
P=pathlib.Path(__file__).resolve().parent
def main():
 p=argparse.ArgumentParser();p.add_argument('regional',type=pathlib.Path);p.add_argument('measure',type=pathlib.Path);p.add_argument('valgrind',type=pathlib.Path);p.add_argument('vg_lib',type=pathlib.Path);a=p.parse_args()
 reg=a.regional.resolve();measure=a.measure.resolve();vg=a.valgrind.resolve();env={**os.environ,'LC_ALL':'C','VALGRIND_LIB':str(a.vg_lib.resolve())}
 old=json.loads((reg/'dev.json').read_text());rw=json.loads((P/'rewrite.json').read_text())
 assert sha((reg/'dev.json').read_bytes())==rw['source_dev_sha256']
 assert sha((P/'RULE.md').read_bytes())==rw['rule_sha256']
 original=P/'infer_original';compact=P/'infer_compact'
 flags=['gcc','-O3','-std=c11','-Wall','-Wextra','-Werror']
 subprocess.run([*flags,str(reg/'infer.c'),'-o',str(original)],check=True)
 subprocess.run([*flags,str(P/'infer_compact.c'),'-o',str(compact)],check=True)
 cache=['--I1=32768,8,64','--D1=49152,12,64','--LL=8388608,16,64']
 out={'evidence_class':'direct-local-exact-rewrite','rule_sha256':rw['rule_sha256'],'rewrite_sha256':sha((P/'rewrite.json').read_bytes()),'source_sha256':{f:sha((P/f).read_bytes()) for f in ['compact.py','infer_compact.c','measure.py']},'original_infer_sha256':sha((reg/'infer.c').read_bytes()),'prior_dev_sha256':rw['source_dev_sha256'],'host':platform.platform(),'compiler':subprocess.check_output(['gcc','--version'],text=True).splitlines()[0],'valgrind':subprocess.check_output([str(vg),'--version'],env=env,text=True).strip(),'valgrind_sha256':sha(vg.read_bytes()),'cache':cache,'tasks':{}}
 for t in TASKS:
  data=measure/t/'dev.in';datahash=old['tasks'][t]['data_sha256']['dev.in'];assert sha(data.read_bytes())==datahash;n=old['tasks'][t]['n']
  rows={}
  for v in ['uniform','gated']:
   r=old['tasks'][t]['rows'][v];srcw=reg/f'{t}-{v}.bin'
   if not srcw.exists():
    # Reconstitute the original #876 bytes from compressed model, without refitting.
    import sys
    sys.path.insert(0,str(reg))
    from evaluate import pack
    srcw=P/f'{t}-{v}-original.bin';srcw.write_bytes(pack(json.loads(gzip.decompress((reg/(t+'-model.json.gz')).read_bytes())),v))
   assert sha(srcw.read_bytes())==r['weights_sha256']
   rows[v]={}
   for mode in ['original',*MODES]:
    b=original if mode=='original' else compact;w=srcw if mode=='original' else P/rw['tasks'][t][v][mode]['file']
    if mode!='original':assert sha(w.read_bytes())==rw['tasks'][t][v][mode]['sha256']
    cmd=[str(b),str(w),str(data)]
    raw=subprocess.check_output([*cmd,str(n)]);assert sha(raw)==r['pred_sha256'] and len(raw)==5*n,(t,v,mode)
    counts=[]
    for N in (0,n):
     reps=[]
     for _ in range(2):
      with tempfile.TemporaryDirectory() as tmp:
       cg=pathlib.Path(tmp)/'cg';c=[str(vg),'--command-line-only=yes','--tool=cachegrind','--cache-sim=yes','--trace-children=yes',*cache,'--cachegrind-out-file='+str(cg),'--',*cmd,str(N)]
       z=subprocess.run(c,env=env,capture_output=True,check=True);assert z.stdout==(raw if N else b'')
       ls=cg.read_text().splitlines();ev=next(x.split()[1:] for x in ls if x.startswith('events:'));vals=next(list(map(int,x.split()[1:])) for x in ls if x.startswith('summary:'));reps.append(dict(zip(ev,vals)))
     assert reps[0]['Ir']==reps[1]['Ir'],(t,v,mode,reps)
     counts.append(reps)
    ir=(counts[1][0]['Ir']-counts[0][0]['Ir'])/n
    rows[v][mode]={'weights_bytes':w.stat().st_size,'weights_sha256':sha(w.read_bytes()),'executable_bytes':b.stat().st_size,'binary_sha256':sha(b.read_bytes()),'pred_sha256':sha(raw),'ir_per_item':ir,'counts':counts}
    print(t,v,mode,w.stat().st_size,round(ir,2),flush=True)
  out['tasks'][t]={'n':n,'dev_in_sha256':datahash,'rows':rows}
  (P/'measured.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
