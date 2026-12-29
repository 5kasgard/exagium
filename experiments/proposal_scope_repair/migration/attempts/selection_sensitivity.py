"""Read-only replay of allocation's actual selector from exact window counts.
No decay is passed by arms.decide, so the ordered history reduces to these
sufficient statistics. Fixed 50,000 draws per scenario (worst-case sampling
standard error <0.23 percentage points), common seed, no model calls.
"""
import argparse,collections,json,pathlib,random,sys
p=argparse.ArgumentParser()
p.add_argument("audit",type=pathlib.Path);p.add_argument("repo",type=pathlib.Path);p.add_argument("out",type=pathlib.Path)
a=p.parse_args();sys.path.insert(0,str(a.repo.resolve()))
from router import selector
x=json.loads(a.audit.read_text());out={};N=50000
for name in ("vector_only","scalar_plus_vector","candidate_fault_plus_all_measured","source_only_sensitivity","strict_no_candidate_excluded","strict_process_only"):
 d=x[name];w=d["window"];active=[t for t,s in d["arms"].items() if s["active"]]
 candidates=[{"pool":"task","model":t} for t in active]
 outcomes={("propose","task",t):{"passes":d["arms"][t]["hits_last_window"],"fails":min(w,d["arms"][t]["proposals"])-d["arms"][t]["hits_last_window"]} for t in active}
 rng=random.Random("exagium-scope-sensitivity-20261227")
 counts=collections.Counter(selector.order("propose",candidates,outcomes,rng,window=w)[0]["model"] for _ in range(N))
 out[name]={"window":w,"draws":N,"counts":dict(counts),"probability":{t:counts[t]/N for t in active},"sufficient_statistics":{t:outcomes[("propose","task",t)] for t in active}}
 print(name,w,dict(counts))
a.out.write_text(json.dumps(out,indent=2,sort_keys=True)+"\n")
