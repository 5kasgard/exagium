"""Lossless exact rewrite of #876 models. No training or dev reads."""
import argparse,gzip,hashlib,json,pathlib,struct
import numpy as np
P=pathlib.Path(__file__).resolve().parent
TASKS=('adult','optdigits','text','anomaly')
MODES=('dense_relative','local_dictionary','shared_dictionary')
def sha(b):return hashlib.sha256(b).hexdigest()
def i32(x):return np.asarray(x,dtype='<i4').tobytes()
def i16(a):
 a=np.asarray(a,dtype=np.int64)
 if np.any((a<-32768)|(a>32767)):raise ValueError('delta overflow')
 return a.astype('<i2').tobytes()
def delta(a):
 a=np.asarray(a,dtype=np.int64)
 return a[...,1:]-a[...,:1]
def build(m,variant,mode):
 nodes=m['splits']; leaves=sorted(map(int,m['regional']))
 ix={key:i for i,(key,*_) in enumerate(nodes)};li={key:~i for i,key in enumerate(leaves)}
 ref=lambda key:ix[key] if key in ix else li[key]
 dictionary=mode!='dense_relative';pool=bytearray();seen={};b=bytearray(i32([0x43505231,m['D'],m['C'],len(nodes),len(leaves),ref(0),int(dictionary),0]))
 for _,(j,l,s),a,c in nodes:b+=i32([j,l,s,ref(a),ref(c)])
 stats={'tables':0,'dense_vectors':0,'unique_rows_local':0,'pooled_vectors':0,'pool_bytes':0,'class1_as_constant':0,'delta_max_abs':0}
 for leaf in leaves:
  region=m['regional'][str(leaf)];active=variant=='uniform' or m['gates'][str(leaf)]
  e=region['expert'] if active else None
  major=region['majority']
  if e and len(e['classes'])==1:
   major=e['classes'][0];e=None;stats['class1_as_constant']+=1
  if not e:b+=i32([major,0]);continue
  classes=e['classes'];k=len(classes);b+=i32([major,k]);b+=bytes(classes)
  d=delta(e['prior']);stats['delta_max_abs']=max(stats['delta_max_abs'],int(np.abs(d).max()));b+=i16(d)
  # Verify algebra and exact quantized delta per byte on all four coordinates.
  for j,table in zip(e['cols'],e['table']):
   z=delta(table);stats['delta_max_abs']=max(stats['delta_max_abs'],int(np.abs(z).max()))
   b+=i32([j]);rows=[i16(v) for v in z]
   assert len(rows)==256 and all(len(v)==2*(k-1) for v in rows)
   stats['tables']+=1;stats['dense_vectors']+=256
   uniq=list(dict.fromkeys(rows));stats['unique_rows_local']+=len(uniq)
   if not dictionary:
    b+=b''.join(rows);restored=np.frombuffer(b''.join(rows),'<i2').reshape(256,k-1)
   else:
    ur={r:i for i,r in enumerate(uniq)};ids=bytes(ur[r] for r in rows);offset=[]
    for row in uniq:
     # length is encoded by bytes length, vector numeric slots only; local classes not conflated.
     key=(k-1,row)
     if mode=='shared_dictionary' and key in seen:o=seen[key]
     else:
      o=len(pool);pool+=row;stats['pooled_vectors']+=1
      if mode=='shared_dictionary':seen[key]=o
     offset.append(o)
    b+=i32([len(uniq)]);b+=ids;b+=i32(offset)
    restored=np.array([np.frombuffer(pool[offset[q]:offset[q]+2*(k-1)],'<i2') for q in ids])
   assert np.array_equal(restored,z)
  assert stats['delta_max_abs']*5<2**31
 # pool offset in header; offsets stored relative to pool start.
 struct.pack_into('<i',b,28,len(b));b+=pool;stats['pool_bytes']=len(pool)
 return bytes(b),stats
def main():
 ap=argparse.ArgumentParser();ap.add_argument('regional',type=pathlib.Path);args=ap.parse_args()
 source=args.regional;old=json.loads((source/'dev.json').read_text());out={'rule_sha256':sha((P/'RULE.md').read_bytes()),'source_sha256':sha((P/'compact.py').read_bytes()),'source_dev_sha256':sha((source/'dev.json').read_bytes()),'tasks':{}}
 for t in TASKS:
  raw=gzip.decompress((source/(t+'-model.json.gz')).read_bytes())
  assert sha(raw)==old['tasks'][t]['model_sha256'];m=json.loads(raw);res={}
  for v in ['uniform','gated']:
   res[v]={}
   for mode in MODES:
    w,s=build(m,v,mode);w2,s2=build(m,v,mode);assert w==w2 and s==s2
    name=f'{t}-{v}-{mode}.bin';(P/name).write_bytes(w)
    res[v][mode]={'file':name,'sha256':sha(w),'bytes':len(w),'stats':s}
   print(t,v,old['tasks'][t]['rows'][v]['weights_bytes'],{k:r['bytes'] for k,r in res[v].items()},flush=True)
  out['tasks'][t]=res
 (P/'rewrite.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
