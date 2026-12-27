"""Verify native pooled evidence and ordered arithmetic. Not execution attestation."""
import base64,gzip,hashlib,json,pathlib,sys
import numpy as np
P=pathlib.Path(__file__).resolve().parent
def sha(b):return hashlib.sha256(b).hexdigest()
def main():
 reg,data=map(pathlib.Path,sys.argv[1:])
 mf=json.loads((P/'manifest.json').read_text())
 for f,h in mf['files'].items():assert sha((P/f).read_bytes())==h,f
 raw=gzip.decompress((P/'result.json.gz').read_bytes());assert sha(raw)==mf['uncompressed_result_sha256']
 d=json.loads(raw)
 for f,h in d['regional_source'].items():assert sha((reg/f).read_bytes())==h
 nvec=npair=0
 for t,r in d['tasks'].items():
  for f,h in r['data'].items():assert sha((data/t/f).read_bytes())==h
  ky=np.frombuffer((data/t/'train.key').read_bytes(),np.uint8).reshape(-1,5);assert len(ky)==r['n'] and np.all(ky[:,:4]==[1,0,0,0]);y=ky[:,4]
  cc={}
  for m,row in r['rows'].items():
   p=base64.b64decode(row['labels_base64'],validate=True);assert sha(p)==row['labels_sha256'] and len(p)==len(y)
   c=np.frombuffer(p,np.uint8)==y;cc[m]=c;assert int(c.sum())==row['correct'] and float(c.mean())==row['accuracy'];nvec+=1
   assert sum(f['calls'][m] for f in r['folds'])==row['expert_calls'] and sum(f['class_scores'][m] for f in r['folds'])==row['class_scores']
   end=0
   for f in r['folds']:
    a,b=f['range'];assert a==end and b-a==f['n'] and int(c[a:b].sum())==f['correct'][m];end=b
   assert end==len(y)
  for name,v in r['pairs'].items():
   a,b=name.split('-v-');s=cc[a].astype(np.int8)-cc[b].astype(np.int8)
   assert int((s==1).sum())==v['wins'] and int((s==-1).sum())==v['losses'] and abs(s.mean()-v['diff'])<1e-15 and abs(s.std(ddof=1)/np.sqrt(len(s))-v['se'])<1e-15;npair+=1
  assert r['rows']['hierarchy']['labels_sha256']==r['rows']['root_pool']['labels_sha256']
 print(f'verified {nvec} ordered prediction vectors, {npair} paired comparisons, all fold and workload sums, root/hierarchy equality')
if __name__=='__main__':main()
