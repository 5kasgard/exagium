"""Verify preserved primitive and native output evidence, arithmetic/source identities."""
import base64,gzip,hashlib,json,pathlib,sys,tarfile
import numpy as np
from lower import source,sha
P=pathlib.Path(__file__).resolve().parent
def main():
 reg,data=map(pathlib.Path,sys.argv[1:]);mf=json.loads((P/'manifest.json').read_text())
 for f,h in mf['files'].items():assert sha((P/f).read_bytes())==h
 raw=gzip.decompress((P/'result.json.gz').read_bytes());d=json.loads(raw);m=json.loads((P/'native.json').read_text());assert sha(raw)==m['result_sha256']==mf['uncompressed_sha256']
 nv=npair=0
 with tarfile.open(P/'native-sources.tar.gz','r:gz') as z:
  for t,r in d['tasks'].items():
   card=json.loads((reg/(t+'-card.json')).read_text());D=card['input']['bytes'];n=r['n']
   for f,h in r['data_sha256'].items():assert sha((data/t/f).read_bytes())==h
   y=np.frombuffer((data/t/'train.key').read_bytes(),np.uint8).reshape(-1,5)[:,4];assert len(y)==n
   corr={}
   for mode,row in r['rows'].items():
    b=base64.b64decode(row['labels_base64'],validate=True);assert sha(b)==row['labels_sha256'] and len(b)==n
    p=np.frombuffer(b,np.uint8);c=p==y;corr[mode]=c;assert int(c.sum())==row['correct'] and float(c.mean())==row['accuracy']
    for k,field in [('visits','node_visits'),('raw_checks','raw_checks'),('tail_checks','tail_checks')]:assert sum(f['rows'][mode][k] for f in r['folds'])==row[field]
    end=0
    for f in r['folds']:
     a,b0=f['range'];assert a==end and b0-a==f['n'] and int(c[a:b0].sum())==f['rows'][mode]['correct'];end=b0
    assert end==n
    nr=m['tasks'][t]['rows'][mode];src=z.extractfile(f'{t}-{mode}.c').read()
    assert src==source(r,mode,D).encode() and sha(src)==nr['source_sha256']
    frame=np.zeros((n,5),np.uint8);frame[:,0]=1;frame[:,4]=p
    assert sha(frame.tobytes())==nr['pred_sha256'] and row['labels_sha256']==nr['labels_sha256']
    counts=nr['counts'];assert all(q[0]['Ir']==q[1]['Ir'] for q in counts) and (counts[1][0]['Ir']-counts[0][0]['Ir'])/n==nr['ir_per_item'];nv+=1
   for k,v in r['pairs'].items():
    a,b=k.split('-v-');s=corr[a].astype(np.int8)-corr[b].astype(np.int8);assert int((s==1).sum())==v['wins'] and int((s==-1).sum())==v['losses'] and abs(s.mean()-v['diff'])<1e-15 and abs(s.std(ddof=1)/np.sqrt(n)-v['se'])<1e-15;npair+=1
 print(f'verified {nv} ordered vectors, native sources and repeated counts; {npair} paired contrasts')
if __name__=='__main__':main()
