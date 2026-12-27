"""Native evidence verification, including exact trace and original constraint checks."""
import base64,gzip,hashlib,json,pathlib,struct
from sat_reframe import encode,satisfies,recover,eliminate,dpll,sha
P=pathlib.Path(__file__).resolve().parent
def records(raw):
 pos=0;out=[]
 while pos<len(raw):
  assert len(raw)-pos>=4
  n=struct.unpack_from('<I',raw,pos)[0];pos+=4;assert pos+n<=len(raw);out.append(raw[pos:pos+n]);pos+=n
 return out
def unzip(f):return gzip.decompress((P/(f+'.gz')).read_bytes())
def main():
 mf=json.loads((P/'manifest.json').read_text())
 for f,h in mf['files'].items():assert sha((P/f).read_bytes())==h
 r=json.loads(unzip('result.json'));card=json.loads((P/'card.json').read_text());raw=unzip('dev.in');key=unzip('dev.key')
 assert sha(raw)==r['dev_in_sha256']==card['data']['dev.in'] and sha(key)==r['dev_key_sha256']==card['data']['dev.key']
 inp=records(raw);assert len(inp)==len(r['rows'])==len(records(key))==200
 for mode in ['direct','eliminate']:
  o=unzip(mode+'.out');assert sha(o)==r[mode+'_out_sha256'];out=records(o);check=[json.loads(s) for s in unzip(mode+'-check.jsonl').decode().splitlines()]
  assert len(out)==len(check)==len(inp)
  for i,(x,p,v) in enumerate(zip(inp,out,check)):
   n=x[0];m=x[1]|x[2]<<8;assert len(x)==3+3*m and len(p)==n and all(b in [0,1] for b in p)
   lits=struct.unpack(str(3*m)+'b',x[3:]);form=sorted(set(encode(lits[j:j+3]) for j in range(0,len(lits),3)));mask=(1<<n)-1
   z=r['rows'][i]['modes'][mode];assert p==base64.b64decode(z['assignment_base64'],validate=True)
   a=sum(int(b)<<j for j,b in enumerate(p));assert satisfies(form,a,mask) and v['score']==1 and not v['malformed'] and z['status']=='sat'
   assert len(form)==r['rows'][i]['original_clauses']
   if mode=='eliminate':
    new,remaining,trace,stats=eliminate(form,mask)
    assert json.loads(json.dumps(trace))==z['trace'] and stats==z['preprocess'] and remaining.bit_count()==z['remaining_variables'] and len(new)==z['reduced_clauses'] and sum((u|v).bit_count() for u,v in new)==z['reduced_literals']
   else:new,remaining,trace=form,mask,[]
   st,a,s=dpll(new,remaining);assert st==z['status'] and s==z['search'];a=recover(a,trace,mask)
   assert bytes((a>>j)&1 for j in range(n))==p
  print(mode,'200 pinned exact witnesses and all recorded search/transform counters replayed')
if __name__=='__main__':main()
