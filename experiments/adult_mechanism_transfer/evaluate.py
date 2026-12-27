"""Frozen dev evaluation. Direct local, not official runner; no test input."""
import argparse, hashlib, json, math, os, pathlib, platform, subprocess, tempfile, time, base64
import numpy as np
p=pathlib.Path(__file__).resolve().parent
a=argparse.ArgumentParser(); a.add_argument('measure',type=pathlib.Path); a.add_argument('valgrind',type=pathlib.Path); a.add_argument('vg_lib',type=pathlib.Path); args=a.parse_args()
root=args.measure.resolve(); data=root/'adult'; vg=args.valgrind.resolve()
def sha(b):return hashlib.sha256(b).hexdigest()
def read(name,width):
 b=(data/name).read_bytes(); assert sha(b)==card['data'][name]
 a=np.frombuffer(b,dtype=np.uint8).reshape(-1,width+4); assert np.all(a[:,:4]==[width,0,0,0])
 return a[:,4:].copy()
card=json.loads((p/'card.json').read_text())
frozen=json.loads((p/'frozen.json').read_text()); models=json.loads((p/'models.json').read_text())
assert frozen['rule_sha256']==sha((p/'RULE.md').read_bytes())
assert all(sha((p/f).read_bytes())==h for f,h in frozen['source_sha256'].items())
x=read('dev.in',14); y=read('dev.key',1).ravel(); n=len(y); assert n==6513==len(x)
env={**os.environ,'LC_ALL':'C','VALGRIND_LIB':str(args.vg_lib.resolve())}
cache=['--I1=32768,8,64','--D1=49152,12,64','--LL=8388608,16,64']
rows={}; correctness={}
def unpack(b):
 a=np.frombuffer(b,np.uint8).reshape(-1,5)
 assert len(a)==n and np.all(a[:,:4]==[1,0,0,0]) and np.all(a[:,4]<2)
 return a[:,4]
def score(name,cmd,pred,extra):
 framed=subprocess.check_output([*cmd,str(n)])
 yy=unpack(framed)
 if pred is not None: assert np.array_equal(yy,pred),name
 counts=[]
 for N in (0,n):
  reps=[]
  for _ in range(2):
   with tempfile.TemporaryDirectory() as tmp:
    f=pathlib.Path(tmp)/'cg'
    r=subprocess.run([str(vg),'--command-line-only=yes','--tool=cachegrind','--cache-sim=yes','--trace-children=yes',*cache,'--cachegrind-out-file='+str(f),'--',*cmd,str(N)],env=env,capture_output=True,check=True)
    assert r.stdout==(framed if N else b'')
    lines=f.read_text().splitlines(); ev=next(z.split()[1:] for z in lines if z.startswith('events:')); counts1=next(list(map(int,z.split()[1:])) for z in lines if z.startswith('summary:')); reps.append(dict(zip(ev,counts1)))
  assert reps[0]['Ir']==reps[1]['Ir'];counts.append(reps)
 correct=yy==y; correctness[name]=correct
 rows[name]={**extra,'pred_sha256':sha(framed),'pred_bitpack_base64':base64.b64encode(np.packbits(yy,bitorder='little').tobytes()).decode(),'correct':int(correct.sum()),'accuracy':float(correct.mean()),'ir_per_item':(counts[1][0]['Ir']-counts[0][0]['Ir'])/n,'counts':counts}
 print(name,rows[name]['accuracy'],rows[name]['ir_per_item'],flush=True)
prior=json.loads((root/'result.json').read_text())['tasks']['adult']['candidates']
for baseline in ['label-tree','label-linear','majority']:
 b=root/baseline; w=data/(baseline+'.bin'); assert sha(w.read_bytes())==prior[baseline]['weights_sha256']
 score(baseline,[str(b),str(w),str(data/'dev.in')],None,{'binary_sha256':sha(b.read_bytes()),'weights_sha256':sha(w.read_bytes())})
 assert rows[baseline]['pred_sha256']==prior[baseline]['pred_sha256']
for i,record in enumerate(models):
 mpath=p/record['model']; assert sha(mpath.read_bytes())==record['sha256']; m=json.loads(mpath.read_text()); T,D=m['T'],m['D']
 z=np.full(n,m['bias']); code=['#include <stdio.h>','#include <stdint.h>','#include <stdlib.h>','static unsigned char predict(const unsigned char *x) {',f'double s={float(m["bias"]).hex()};']
 for t in range(T):
  l=np.zeros(n,np.int32); expr=[]
  for d,(kind,j,v) in enumerate(m['splits'][t*D:(t+1)*D]):
   q=(x[:,j]>v) if kind==0 else (x[:,j]==v) if kind==1 else np.zeros(n,bool)
   l|=q.astype(np.int32)<<d
   expr.append(f'((x[{j}]{">" if kind==0 else "=="}{v})<<{d})' if kind!=2 else '0')
  z+=np.array(m['leaf'][t])[l]
  code.append(f'static const double l{t}[]={{'+','.join(float(v).hex() for v in m['leaf'][t])+'};')
  code.append(f's+=l{t}['+'|'.join(expr)+'];')
 code+=['return s>0;}','int main(int argc,char **argv){if(argc!=3)return 2; FILE *f=fopen(argv[1],"rb"); if(!f)return 3; long N=atol(argv[2]); unsigned char a[18],out[5]={1,0,0,0,0};','for(long i=0;i<N;i++){if(fread(a,1,18,f)!=18||a[0]!=14||a[1]||a[2]||a[3])return 3;out[4]=predict(a+4);if(fwrite(out,1,5,stdout)!=5)return 3;}fclose(f);return 0;}']
 src=p/f'model{i}.c';src.write_text('\n'.join(code)+'\n'); binary=p/f'model{i}'
 subprocess.run(['gcc','-O3','-std=c11','-Wall','-Wextra','-Werror',str(src),'-o',str(binary)],check=True)
 score(f'{record["arm"]}-{T}x{D}',[str(binary),str(data/'dev.in')],z>0,{**record,'c_sha256':sha(src.read_bytes()),'binary_sha256':sha(binary.read_bytes())})
def paired(A,B):
 d=correctness[A].astype(np.int8)-correctness[B].astype(np.int8)
 return {'difference':float(d.mean()),'se':float(d.std(ddof=1)/math.sqrt(n)),'a_only':int((d==1).sum()),'b_only':int((d==-1).sum())}
comparisons={f'adaptive-v-random-{t}x{d}':paired(f'adaptive-{t}x{d}',f'random-{t}x{d}') for t,d in [(8,2),(16,2),(24,3)]}
comparisons.update({name+'-v-label-tree':paired(name,'label-tree') for name in rows if name not in prior})
result={'evidence_class':'direct-local-dev-only','rule_sha256':sha((p/'RULE.md').read_bytes()),'frozen_sha256':sha((p/'frozen.json').read_bytes()),'code_sha256':sha((p/'evaluate.py').read_bytes()),'data_sha256':{k:card['data'][k] for k in ['train.in','train.key','dev.in','dev.key']},'n':n,'host':platform.machine(),'platform':platform.platform(),'numpy':np.__version__,'gcc':subprocess.check_output(['gcc','--version'],text=True).splitlines()[0],'valgrind':subprocess.check_output([str(vg),'--version'],env=env,text=True).strip(),'valgrind_sha256':sha(vg.read_bytes()),'cache':cache,'rows':rows,'paired':comparisons}
(p/'dev.json').write_text(json.dumps(result,indent=2)+'\n')
