import collections, pathlib, json, tarfile, hashlib, base64, math, struct, subprocess
import argparse
p=argparse.ArgumentParser()
for arg in ("archive","keys","report","trees","objects","git"):
 p.add_argument(arg,type=pathlib.Path)
args=p.parse_args()
archive=args.archive; keydir=args.keys
expected=json.loads(args.report.read_text()); chosen=expected["reconstructed"]
data=collections.defaultdict(dict); sha=lambda b:hashlib.sha256(b).hexdigest()
assert sha(archive.read_bytes())==expected["archive_sha256"]
trees=json.loads(args.trees.read_text())
for head, tree in trees.items():
 actual=subprocess.check_output(['git','-C',str(args.git),'ls-tree',head,'--',*tree], text=True)
 got={line.split('\t')[1]:line.split()[2] for line in actual.splitlines()}
 assert got==tree,(head, got,tree)
with tarfile.open(archive,'r|gz') as tf:
 for m in tf:
  p=m.name.split('/')
  if not m.isfile() or len(p)<4 or p[2] not in chosen:continue
  if len(p)==4 and p[-1] in ('result.json','peritem.json') or len(p)==5 and p[3]=='records':
   data[p[2]][p[-1]]=tf.extractfile(m).read()
def decode(b):
 out=[]; k=0
 while k<len(b):
  n,=struct.unpack_from('<I',b,k); k+=4
  assert len(b[k:k+n])==n
  out.append(b[k:k+n]);k+=n
 assert k==len(b)
 return out
acc=collections.Counter(); used=collections.Counter(); invalid=[]; costs=collections.Counter(); bools=collections.Counter(); refs=collections.Counter()
for name,row in chosen.items():
 s=json.loads(data[name]['result.json']); item=json.loads(data[name]['peritem.json']); n=item['n']; task=item['task']; assert all(t==sha(data[name][f]) for t,f in [(row['summary_sha256'],'result.json'),(row['peritem_sha256'],'peritem.json')])
 tree=trees[row['head']]; c=json.loads((args.objects/tree[f'tasks/{task}/card.json']).read_bytes()); assert sha((args.objects/tree[f'tasks/{task}/card.json']).read_bytes())==row['card_sha256']
 kbytes=(keydir/task/'dev.key').read_bytes(); assert sha(kbytes)==c['data']['dev.key']; keys=decode(kbytes)
 if 'outputs' in item:
  b=base64.b64decode(item['outputs']); w=item['output_width']; out=[b[j:j+w] for j in range(0,len(b),w)]
 else:out=decode(base64.b64decode(item['output_b64']))
 assert len(keys)==len(out)==n
 v=[int(x==y) for x,y in zip(keys,out)]; scorebits=sum(k<<i for i,k in enumerate(v))
 assert int.from_bytes(base64.b64decode(item['score_bits']),'little')==scorebits
 mean=sum(v)/n; se=math.sqrt(mean*(1-mean)/(n-1))
 assert math.isclose(mean,s['mean'], abs_tol=1e-12) and math.isclose(se,s['se'], abs_tol=1e-12)
 h=sha(b''.join(struct.pack('<I',len(o))+o for o in out))
 rn=[json.loads(b) for f,b in data[name].items() if sha(b)==row['counter_n_sha256']]; r0=[json.loads(b) for f,b in data[name].items() if sha(b)==row['counter_0_sha256']]
 assert len(rn)==len(r0)==1
 a,b=rn[0],r0[0]
 for rec, oh, ih in [(a,h,c['data']['dev.in']),(b,sha(b''),sha(b''))]:
  assert rec['inputs']['in.rec']['sha256']==ih
  assert all(r['stdout_sha256']==oh for r in rec['reps'])
  assert all(x['counts']['Ir']==rec['summary']['Ir']['median'] for x in rec['reps'])
 assert a['inputs']['infer']==b['inputs']['infer'] and a['inputs']['weights.bin']==b['inputs']['weights.bin']
 assert math.isclose((a['reps'][0]['counts']['Ir']-b['reps'][0]['counts']['Ir'])/n,s['ir_per_item'], abs_tol=1e-12)
 if row['run']!=str(item['run_id']):invalid.append(name)
 acc[(task,row['current'])]+=1; bools[(bool(s.get('valid')), bool(s.get('extracted')), s.get('extract',''))]+=1
 if s.get('refs'):refs[task]+=1
 used[(row['run'], name.split('-')[-1])]+=1
 if not s.get('ir_per_item') or s['ir_per_item']<0:costs[task]+=1
print('independent verified',len(chosen),'across',len(trees),'exact git trees',acc)
print('repeats per actual scoring run and slot',sum(v>1 for v in used.values()),'bad run',invalid,'bad costs',costs,'status',bools,'rows with refs',refs)
