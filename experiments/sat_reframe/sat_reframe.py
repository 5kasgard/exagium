"""Pure Python exact projected CNF transform and same-solver comparison."""
import base64,hashlib,json,math,pathlib,struct,time
import numpy as np
P=pathlib.Path(__file__).resolve().parent
CAP=100000
def sha(b):return hashlib.sha256(b).hexdigest()
def bits(k):
 while k:
  b=k&-k;yield b;k^=b
def encode(lits):
 p=n=0
 for l in lits:
  l=int(l)
  b=1<<(abs(l)-1)
  if l>0:p|=b
  else:n|=b
 return p,n
def simplify(form,b,val,stats):
 out=[]
 for p,n in form:
  stats['clause_scan']+=1
  if (p if val else n)&b:continue
  out.append((p&~b,n) if not val else (p,n&~b))
 return out
def dpll(form,allmask):
 stats={'nodes':0,'clause_scan':0,'unit':0,'pure':0,'decisions':0}
 def search(form,ones,known):
  if stats['nodes']>=CAP:return 'unknown',0
  stats['nodes']+=1
  while True:
   if not form:return 'sat',ones
   shortest=1000;sc=[];unit=None;P0=N0=0
   for p,n in form:
    stats['clause_scan']+=1
    if not (p|n):return 'unsat',0
    z=(p|n).bit_count();P0|=p;N0|=n
    if z==1 and unit is None:unit=(p|n,bool(p))
    if z<shortest:shortest=z;sc=[(p,n)]
    elif z==shortest:sc.append((p,n))
   if unit:
    b,val=unit;stats['unit']+=1
   elif P0^N0:
    b=(P0^N0)&-(P0^N0);val=bool(P0&b);stats['pure']+=1
   else:break
   assert not known&b
   known|=b
   if val:ones|=b
   form=simplify(form,b,val,stats)
  cand=0
  for p,n in sc:cand|=p|n
  v=list(bits(cand));pc={b:0 for b in v};nc=pc.copy()
  for p,n in form:
   stats['clause_scan']+=1
   for b in bits(p&cand):pc[b]+=1
   for b in bits(n&cand):nc[b]+=1
  b=max(v,key=lambda b:(pc[b]+nc[b],-b));prefer=pc[b]>=nc[b];stats['decisions']+=1
  for val in (prefer,not prefer):
   q,u=search(simplify(form,b,val,stats),ones|b if val else ones,known|b)
   if q!='unsat':return q,u
  return 'unsat',0
 status,ones=search(list(form),0,0);return status,ones&allmask,stats
def eliminate(form,allmask):
 stats={'rounds':0,'formula_scans':0,'candidate_variables':0,'resolvent_pairs':0,'tautologies':0};trace=[];form=sorted(set(form));remain=allmask
 while remain and form:
  best=None
  for b in bits(remain):
   pos=[];neg=[];rest=[]
   stats['candidate_variables']+=1
   for p,n in form:
    stats['formula_scans']+=1
    if p&b:pos.append((p,n))
    elif n&b:neg.append((p,n))
    else:rest.append((p,n))
   if not pos and not neg:continue
   resolvents=set()
   for p1,n1 in pos:
    for p2,n2 in neg:
     stats['resolvent_pairs']+=1
     p=(p1|p2)&~b;n=(n1|n2)&~b
     if p&n:stats['tautologies']+=1;continue
     resolvents.add((p,n))
   new=sorted(set(rest)|resolvents);gain=len(form)-len(new)
   if gain<0:continue
   key=(gain,-b)
   if best is None or key>best[0]:best=(key,b,new,pos+neg)
  if best is None:break
  _,b,new,old=best;trace.append((b,old));remain&=~b;form=new;stats['rounds']+=1
 return form,remain,trace,stats
def satisfies(form,ones,allmask):
 return all((p&ones) or (n&(~ones&allmask)) for p,n in form)
def recover(ones,trace,allmask):
 for b,cs in reversed(trace):
  # Every eliminated clause must be true after choosing b; reconstruct deterministically.
  zeros=ones&~b;one=ones|b
  if satisfies(cs,zeros,allmask):ones=zeros
  elif satisfies(cs,one,allmask):ones=one
  else:raise AssertionError('resolution reconstruction impossible')
 return ones
def brutecheck():
 # deterministic mixed small CNF including SAT/UNSAT; compare complete projection truth tables.
 rng=np.random.default_rng(68117);checks=0
 for i in range(200):
  n=6;mask=(1<<n)-1;form=set()
  for _ in range(int(rng.integers(1,25))):
   vs=rng.choice(n,size=int(rng.integers(1,4)),replace=False)+1;ss=rng.choice([-1,1],size=len(vs));form.add(encode(vs*ss))
  # Normalized original, both arms same.
  form=sorted(form);new,remaining,trace,_=eliminate(form,mask)
  proj={a&remaining for a in range(1<<n) if satisfies(form,a,mask)}
  pred={a&remaining for a in range(1<<n) if satisfies(new,a,mask)}
  assert proj==pred
  for a in pred:assert satisfies(form,recover(a,trace,mask),mask)
  for z in [form,new]:
   s,v,_=dpll(z,mask);assert (s=='sat')==any(satisfies(z,a,mask) for a in range(1<<n));assert s!='unknown'
   if s=='sat':assert satisfies(z,v,mask)
  checks+=1
 return checks
def generate():
 # Exact copy tasks/build.py planted_3sat case 102 only. No other split generated.
 card=json.loads((P/'card.json').read_text());rng=np.random.default_rng(102);N=card['items']['dev'];n=50;m=210;rows=[]
 for _ in range(N):
  truth=rng.integers(0,2,n);clauses=[]
  while len(clauses)<m:
   v=rng.choice(n,3,replace=False);s=rng.integers(0,2,3)
   if any((truth[v[i]]==1)==(s[i]==1) for i in range(3)):clauses.append([int(v[i]+1)*(1 if s[i] else -1) for i in range(3)])
  rows.append(bytes([n,m%256,m//256])+np.array(clauses,dtype=np.int8).ravel().tobytes())
 raw=b''.join(struct.pack('<I',len(x))+x for x in rows);key=b'\0'*4*len(rows)
 assert sha(raw)==card['data']['dev.in'] and sha(key)==card['data']['dev.key']
 return rows,raw,key
def main():
 small=brutecheck();print('small projected equivalence',small,flush=True)
 rows,raw,key=generate();(P/'dev.in').write_bytes(raw);(P/'dev.key').write_bytes(key)
 out={'rule_sha256':sha((P/'RULE.md').read_bytes()),'code_sha256':sha((P/'sat_reframe.py').read_bytes()),'card_sha256':sha((P/'card.json').read_bytes()),'dev_in_sha256':sha(raw),'dev_key_sha256':sha(key),'synthetic_projection_checks':small,'cap':CAP,'rows':[]}
 for i,r in enumerate(rows):
  n,m=r[0],r[1]|r[2]<<8;mask=(1<<n)-1;ls=np.frombuffer(r[3:],np.int8).astype(int).reshape(m,3)
  form=sorted(set(encode(l) for l in ls));rs={'index':i,'original_clauses':len(form),'original_literals':sum((p|q).bit_count() for p,q in form),'modes':{}}
  for mode in ['direct','eliminate']:
   reps=[];measure=[]
   for rep in range(2):
    start=time.process_time_ns()
    if mode=='eliminate':red,remaining,trace,pre=eliminate(form,mask)
    else:red,remaining,trace,pre=form,mask,[],{}
    status,a,stats=dpll(red,remaining)
    if status=='sat':a=recover(a,trace,mask)
    elapsed=time.process_time_ns()-start
    if status=='sat':assert satisfies(form,a,mask)
    # Assignment output only if solved, otherwise zeros for checker contract, status remains unknown/unsat.
    pred=bytes((a>>j)&1 for j in range(n)) if status=='sat' else bytes(n)
    info={'status':status,'assignment_base64':base64.b64encode(pred).decode(),'remaining_variables':remaining.bit_count(),'reduced_clauses':len(red),'reduced_literals':sum((p|q).bit_count() for p,q in red),'trace':[(b,cs) for b,cs in trace],'preprocess':pre,'search':stats}
    reps.append(info);measure.append(elapsed)
   assert reps[0]==reps[1];rs['modes'][mode]={**reps[0],'cpu_ns_reps':measure}
  out['rows'].append(rs)
  if (i+1)%20==0:print('done',i+1,flush=True)
 for mode in ['direct','eliminate']:
  framed=b''.join(struct.pack('<I',50)+base64.b64decode(r['modes'][mode]['assignment_base64']) for r in out['rows']);(P/(mode+'.out')).write_bytes(framed)
  out[mode+'_out_sha256']=sha(framed)
 (P/'result.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
