"""Read-only replay of native dev evidence; no execution attestation."""
import base64,gzip,hashlib,json,pathlib,sys
import numpy as np
from evaluate import pack,expected,paired
from train import read
P=pathlib.Path(__file__).resolve().parent
def sha(b):return hashlib.sha256(b).hexdigest()
def require(ok,msg):
 if not ok:raise ValueError(msg)
def main():
 data=pathlib.Path(sys.argv[1]); d=json.loads((P/'dev.json').read_text()); manifest=json.loads((P/'manifest.json').read_text())
 for name,h in manifest['files'].items():require(sha((P/name).read_bytes())==h,name)
 nvec=npair=0
 for t,v in d['tasks'].items():
  card=json.loads((P/(t+'-card.json')).read_text())
  require(all(sha((data/t/k).read_bytes())==h==card['data'][k] for k,h in v['data_sha256'].items()),t+' data')
  mraw=gzip.decompress((P/(t+'-model.json.gz')).read_bytes());require(sha(mraw)==v['model_sha256'],t+' model')
  m=json.loads(mraw);require(sha((P/(t+'-frozen.json')).read_bytes())==v['frozen_sha256'],t+' freeze')
  X=read(data/t,card,'dev.in',m['D']);y=read(data/t,card,'dev.key',1).ravel();n=v['n'];require(n==len(X)==len(y),t+' n')
  corr={}
  for name,row in v['rows'].items():
   yy=np.frombuffer(base64.b64decode(row['ordered_labels_base64'],validate=True),np.uint8)
   require(len(yy)==n and np.all(yy<card['classes']),name+' labels')
   framed=np.zeros((n,5),np.uint8);framed[:,0]=1;framed[:,4]=yy
   require(sha(framed.tobytes())==row['pred_sha256'],name+' ordered digest')
   c=yy==y;corr[name]=c
   require(int(c.sum())==row['correct'] and float(c.mean())==row['accuracy'],name+' accuracy')
   if name in ['trunk','uniform','gated','global']:
    yp,calls=expected(m,name,X);w=pack(m,name)
    require(np.array_equal(yp,yy) and calls==row['expert_calls'],name+' model replay')
    require(len(w)==row['weights_bytes'] and sha(w)==row['weights_sha256'],name+' packed weights')
   counts=row['counts'];require(all(z[0]['Ir']==z[1]['Ir'] for z in counts),name+' reps')
   require((counts[1][0]['Ir']-counts[0][0]['Ir'])/n==row['ir_per_item'],name+' Ir')
   nvec+=1
  for name,p in v['pairs'].items():
   a,b=name.split('-v-');require(p==paired(corr[a],corr[b]),name+' paired replay');npair+=1
  g=v['rows']['gated'];dom=[k for k,r in v['rows'].items() if k!='gated' and r['accuracy']>=g['accuracy'] and r['ir_per_item']<=g['ir_per_item'] and (r['accuracy']>g['accuracy'] or r['ir_per_item']<g['ir_per_item'])]
  require(dom==v['gated_dominated_by'],t+' domination')
 print(f'{len(d["tasks"])} tasks, {nvec} ordered outputs, {npair} paired comparisons, all new-model weights and routes verified')
if __name__=='__main__':main()
