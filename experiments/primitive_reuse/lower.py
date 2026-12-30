"""Native code lowering and held-fold prediction regression."""
import argparse,base64,hashlib,json,os,pathlib,platform,subprocess,tempfile
import numpy as np
P=pathlib.Path(__file__).resolve().parent
MODES=('direct','core','tail','all','random','mixed','random_mixed')
def sha(b):return hashlib.sha256(b).hexdigest()
def raw(a):
 j,lo,span,sign=a;q=f'((uint8_t)(x[{j}]-{lo})<={span})'
 return q if sign else f'!{q}'
def tree(m,L):
 T=m['nodes']
 def emit(k,d):
  pad=' '*d
  if k<0:return [f'{pad}return {~k};']
  j,lo,span,a,b=T[k]
  if L is None:q=raw((j,lo,span,1))
  else:
   v=' && '.join(raw(z) for z in L[j]);zero=lo<=0<=lo+span;one=lo<=1<=lo+span;assert zero!=one
   q=f'({v})' if one else f'!({v})'
  return [f'{pad}if ({q}) {{',*emit(a,d+1),f'{pad}}} else {{',*emit(b,d+1),f'{pad}}}']
 return '\n'.join(emit(m['root'],1))
def source(r,mode,D):
 lines=['#include <stdint.h>','#include <stdio.h>','#include <stdlib.h>','#include <errno.h>']
 for f in r['folds']:
  i=f['fold'];L=None if mode=='direct' else f['libraries'][mode]
  lines.append(f'static uint8_t predict{i}(const uint8_t *x) {{\n (void)x;\n'+tree(f['rows'][mode]['model'],L)+'\n}')
 lines+=['int main(int argc,char **argv) {',' if(argc!=3)return 2;',' char *end; errno=0; long N=strtol(argv[2],&end,10);',' if(errno||end==argv[2]||*end||N<0||N>'+str(r['n'])+')return 2;',' FILE *f=fopen(argv[1],"rb"); if(!f)return 3;',f' uint8_t row[{D+4}],out[5]={{1,0,0,0,0}};',f' for(long i=0;i<N;i++){{ if(fread(row,1,{D+4},f)!={D+4}||row[0]!={D}||row[1]||row[2]||row[3])return 3;']
 for i,f in enumerate(r['folds']):
  if i<len(r['folds'])-1:lines.append(('  if' if i==0 else '  else if')+f'(i<{f["range"][1]})out[4]=predict{i}(row+4);')
  else:lines.append(f'  else out[4]=predict{i}(row+4);')
 lines+=['  if(fwrite(out,1,5,stdout)!=5)return 3;',' }',' fclose(f); return 0;','}']
 return '\n'.join(lines)+'\n'
def main():
 ap=argparse.ArgumentParser();ap.add_argument('regional',type=pathlib.Path);ap.add_argument('measure',type=pathlib.Path);ap.add_argument('valgrind',type=pathlib.Path);ap.add_argument('vg_lib',type=pathlib.Path);a=ap.parse_args()
 reg=a.regional.resolve();root=a.measure.resolve();vg=a.valgrind.resolve();env={**os.environ,'LC_ALL':'C','VALGRIND_LIB':str(a.vg_lib.resolve())}
 orig=json.loads((P/'result.json').read_text());cache=['--I1=32768,8,64','--D1=49152,12,64','--LL=8388608,16,64']
 out={'rule_sha256':sha((P/'LOWER_RULE.md').read_bytes()),'code_sha256':sha((P/'lower.py').read_bytes()),'result_sha256':sha((P/'result.json').read_bytes()),'host':platform.platform(),'compiler':subprocess.check_output(['gcc','--version'],text=True).splitlines()[0],'valgrind':subprocess.check_output([str(vg),'--version'],env=env,text=True).strip(),'valgrind_sha256':sha(vg.read_bytes()),'cache':cache,'tasks':{}}
 psrc=P/'native';psrc.mkdir(exist_ok=True)
 for t,r in orig['tasks'].items():
  card=json.loads((reg/(t+'-card.json')).read_text());D=card['input']['bytes'];n=r['n'];data=root/t/'train.in';assert sha(data.read_bytes())==r['data_sha256']['train.in'];rows={}
  for mode in MODES:
   s=source(r,mode,D);src=psrc/f'{t}-{mode}.c';src.write_text(s);b=psrc/f'{t}-{mode}'
   subprocess.run(['gcc','-O3','-std=c11','-Wall','-Wextra','-Werror',str(src),'-o',str(b)],check=True)
   yy=np.frombuffer(base64.b64decode(r['rows'][mode]['labels_base64']),np.uint8);assert len(yy)==n
   frame=np.zeros((n,5),np.uint8);frame[:,0]=1;frame[:,4]=yy;expected=frame.tobytes();cmd=[str(b),str(data)]
   assert subprocess.check_output([*cmd,str(n)])==expected
   counts=[]
   for N in (0,n):
    reps=[]
    for _ in range(2):
     with tempfile.TemporaryDirectory() as tmp:
      cg=pathlib.Path(tmp)/'cg';c=[str(vg),'--command-line-only=yes','--tool=cachegrind','--cache-sim=yes','--trace-children=yes',*cache,'--cachegrind-out-file='+str(cg),'--',*cmd,str(N)]
      z=subprocess.run(c,env=env,capture_output=True,check=True);assert z.stdout==(expected if N else b'')
      ls=cg.read_text().splitlines();ev=next(x.split()[1:] for x in ls if x.startswith('events:'));vals=next(list(map(int,x.split()[1:])) for x in ls if x.startswith('summary:'));reps.append(dict(zip(ev,vals)))
    assert reps[0]['Ir']==reps[1]['Ir'];counts.append(reps)
   ir=(counts[1][0]['Ir']-counts[0][0]['Ir'])/n
   rows[mode]={'source_bytes':src.stat().st_size,'source_sha256':sha(src.read_bytes()),'binary_bytes':b.stat().st_size,'binary_sha256':sha(b.read_bytes()),'pred_sha256':sha(expected),'labels_sha256':r['rows'][mode]['labels_sha256'],'ir_per_item':ir,'counts':counts}
   print(t,mode,round(ir,2),flush=True)
  out['tasks'][t]={'n':n,'rows':rows};(P/'native.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
