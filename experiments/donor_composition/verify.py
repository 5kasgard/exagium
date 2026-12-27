"""Read-only byte and outcome arithmetic check (independent fit replay separate)."""
import base64,gzip,hashlib,json,pathlib,sys
import numpy as np
P=pathlib.Path(__file__).resolve().parent
def sha(b):return hashlib.sha256(b).hexdigest()
def main():
 reg,pool,data=map(pathlib.Path,sys.argv[1:]);mf=json.loads((P/'manifest.json').read_text())
 for f,h in mf['files'].items():assert sha((P/f).read_bytes())==h,f
 raw=gzip.decompress((P/'result.json.gz').read_bytes());assert sha(raw)==mf['uncompressed_sha256'];d=json.loads(raw)
 prevraw=gzip.decompress((pool/'result.json.gz').read_bytes());assert sha(prevraw)==d['pooled_result_sha256'];prev=json.loads(prevraw)
 for f,h in d['regional_source'].items():assert sha((reg/f).read_bytes())==h
 nv=npair=0
 for t,r in d['tasks'].items():
  for f,h in r['data_sha256'].items():assert sha((data/t/f).read_bytes())==h
  ky=np.frombuffer((data/t/'train.key').read_bytes(),np.uint8).reshape(-1,5);assert len(ky)==r['n'] and np.all(ky[:,:4]==[1,0,0,0]);y=ky[:,4];corr={}
  for m,z in r['rows'].items():
   b=base64.b64decode(z['labels_base64'],validate=True);assert sha(b)==z['labels_sha256'] and len(b)==len(y)
   c=np.frombuffer(b,np.uint8)==y;corr[m]=c;assert int(c.sum())==z['correct'] and float(c.mean())==z['accuracy'];nv+=1
   end=0
   for f in r['folds']:
    a,b=f['range'];assert a==end and b-a==f['n'] and int(c[a:b].sum())==f['correct'][m];end=b
    assert sum(v['correct'][m] for v in f['regions'])==f['correct'][m]
    for v in f['regions']:assert v['region'] not in v['choice'][m]
   assert end==len(y)
  assert r['rows']['local']['labels_sha256']==prev['tasks'][t]['rows']['uniform']['labels_sha256']
  for k,p in r['pairs'].items():
   a,b=k.split('-v-');s=corr[a].astype(np.int8)-corr[b].astype(np.int8);assert int((s==1).sum())==p['wins'] and int((s==-1).sum())==p['losses'] and abs(s.mean()-p['diff'])<1e-15 and abs(s.std(ddof=1)/np.sqrt(len(s))-p['se'])<1e-15;npair+=1
 print(f'verified {nv} vectors, {npair} paired comparisons, fold and donor exclusion records')
if __name__=='__main__':main()
