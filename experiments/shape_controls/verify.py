"""Check preserved shape evidence hashes, ordered vectors and aggregate arithmetic."""
import base64,gzip,hashlib,json,pathlib,sys
import numpy as np
from shape import metrics,MODES,sha
P=pathlib.Path(__file__).resolve().parent
def check():
 reg,prim,data=map(pathlib.Path,sys.argv[1:])
 mf=json.loads((P/'manifest.json').read_text())
 for f,h in mf['files'].items(): assert sha((P/f).read_bytes())==h
 raw=gzip.decompress((P/'result.json.gz').read_bytes());d=json.loads(raw);assert sha(raw)==mf['uncompressed_sha256']
 p0=gzip.decompress((prim/'result.json.gz').read_bytes());old=json.loads(p0)
 assert sha(p0)==d['primitive_result_sha256'] and sha((prim/'primitives.py').read_bytes())==d['primitive_code_sha256']
 for f,h in d['regional_source'].items(): assert sha((reg/f).read_bytes())==h
 assert sha((P/'RULE.md').read_bytes())==d['rule_sha256'] and sha((P/'shape.py').read_bytes())==d['source_sha256']
 vectors=preds=contrasts=0
 for t,r in d['tasks'].items():
  C=json.loads((reg/(t+'-card.json')).read_text())['classes'];n=r['n']
  for f,h in r['data_sha256'].items(): assert sha((data/t/f).read_bytes())==h
  y=np.frombuffer((data/t/'train.key').read_bytes(),np.uint8).reshape(-1,5)[:,4];assert len(y)==n
  a={}
  for mode in ['all','random','direct']:
   b=base64.b64decode(old['tasks'][t]['rows'][mode]['labels_base64'],validate=True);a[mode]=np.frombuffer(b,np.uint8)
   assert metrics(y,a[mode],C)==r['anchors'][mode]
  for seed,rows in r['seeds'].items():
   corr={'learned':a['all']==y}
   for mode in MODES:
    q=rows[mode];b=base64.b64decode(q['labels_base64'],validate=True);p=np.frombuffer(b,np.uint8);assert sha(b)==q['labels_sha256'] and len(p)==n and np.all(p<C)
    for key,v in metrics(y,p,C).items(): assert q[key]==v
    c=p==y;corr[mode]=c;end=0;checks=0
    for f in r['folds']:
     start,stop=f['range'];s=f['seeds'][seed][mode];assert start==end and stop-start==f['n'] and int(c[start:stop].sum())==s['correct']
     checks+=s['raw_checks'];end=stop
    assert end==n and checks==q['raw_checks'] and checks/n==q['checks_per_item']
    vectors+=1;preds+=n
   for key,v in r['paired'][seed].items():
    x,z=key.split('-v-');s=corr[x].astype(np.int8)-corr[z].astype(np.int8)
    assert int((s==1).sum())==v['wins'] and int((s==-1).sum())==v['losses'] and abs(s.mean()-v['diff'])<1e-15 and abs(s.std(ddof=1)/np.sqrt(n)-v['se'])<1e-15;contrasts+=1
 print(f'verified {vectors} vectors, {preds} held labels, {contrasts} paired contrasts')
if __name__=='__main__':check()
