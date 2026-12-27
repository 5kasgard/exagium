"""Replay ordered dev evidence, not an attestation of execution or an official score."""
import base64, hashlib, json, pathlib, sys
import numpy as np
p=pathlib.Path(__file__).resolve().parent
def require(condition, msg):
 if not condition: raise ValueError(msg)
def sha(b): return hashlib.sha256(b).hexdigest()
def check_vector(row,n,y):
 raw=base64.b64decode(row['pred_bitpack_base64'],validate=True)
 require(len(raw)==(n+7)//8,'vector length')
 bits=np.unpackbits(np.frombuffer(raw,np.uint8),bitorder='little')
 require(not np.any(bits[n:]),'nonzero padding')
 pred=bits[:n]
 frame=np.zeros((n,5),np.uint8); frame[:,0]=1;frame[:,4]=pred
 require(sha(frame.tobytes())==row['pred_sha256'],'ordered predictions hash')
 c=(pred==y)
 require(int(c.sum())==row['correct'] and float(c.mean())==row['accuracy'],'accuracy')
 return c
def main():
 data=pathlib.Path(sys.argv[1]); d=json.loads((p/'dev.json').read_text()); card=json.loads((p/'card.json').read_text())
 for name,h in d['data_sha256'].items():
  require(h==card['data'][name] and sha((data/name).read_bytes())==h,name)
 for name,h in json.loads((p/'manifest.json').read_text())['files'].items():
  require(sha((p/name).read_bytes())==h,name)
 ky=np.frombuffer((data/'dev.key').read_bytes(),np.uint8).reshape(-1,5); n=d['n']
 require(len(ky)==n and np.all(ky[:,:4]==[1,0,0,0]),'key frame')
 y=ky[:,4]; rows=d['rows']; c={k:check_vector(v,n,y) for k,v in rows.items()}
 for name,row in rows.items():
  counts=row['counts']; require(all(reps[0]['Ir']==reps[1]['Ir'] for reps in counts),name+' repetitions')
  require((counts[1][0]['Ir']-counts[0][0]['Ir'])/n==row['ir_per_item'],name+' Ir')
 for name,r in d['paired'].items():
  if '-v-random-' in name: t=name.rsplit('-',1)[1]; a,b='adaptive-'+t,'random-'+t
  else: a,b=name.removesuffix('-v-label-tree'),'label-tree'
  s=c[a].astype(np.int8)-c[b].astype(np.int8)
  require(int((s==1).sum())==r['a_only'] and int((s==-1).sum())==r['b_only'] and abs(s.mean()-r['difference'])<1e-15 and abs(s.std(ddof=1)/np.sqrt(n)-r['se'])<1e-15,name)
 # Negative control: accuracy alone cannot detect ordered-vector corruption.
 row=rows['label-tree'].copy(); pred=np.unpackbits(np.frombuffer(base64.b64decode(row['pred_bitpack_base64']),np.uint8),bitorder='little')
 i=np.flatnonzero((y==0)&c['label-tree'])[0]; j=np.flatnonzero((y==0)&~c['label-tree'])[0]
 pred[i],pred[j]=pred[j],pred[i]; require(int((pred[:n]==y).sum())==row['correct'],'control same accuracy')
 row['pred_bitpack_base64']=base64.b64encode(np.packbits(pred,bitorder='little').tobytes()).decode()
 try: check_vector(row,n,y)
 except ValueError as e: require(str(e)=='ordered predictions hash','wrong rejection')
 else: raise ValueError('failed to detect same-accuracy corruption')
 print(f'verified {len(rows)} ordered vectors, {len(d["paired"])} paired comparisons, replicated Ir; same-accuracy permutation rejected')
if __name__=='__main__': main()
