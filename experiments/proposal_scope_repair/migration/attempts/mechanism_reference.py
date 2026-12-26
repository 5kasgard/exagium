"""Read-only challenger: measured no-LLM anomaly search as additional reference.
Hypothetical only; registered cross-task adoption rule stays unchanged. Use
only existing development scores, no candidate execution/new test scoring.
"""
import argparse,collections as C,hashlib,json,pathlib,random,sys,tarfile
import reconstruct as R
p=argparse.ArgumentParser()
for k in ("archive","audit","trees","objects","repo","out"):p.add_argument(k,type=pathlib.Path)
a=p.parse_args();sys.path.insert(0,str(a.repo.resolve()/"runner/proposals"));import judge,arms
audit=json.loads(a.audit.read_text());evidence=audit["rows"];trees=json.loads(a.trees.read_text())
with a.archive.open("rb") as f:assert hashlib.file_digest(f,"sha256").hexdigest()==R.ARCHIVE_SHA
rows={};replies={}
with tarfile.open(a.archive,"r|gz") as t:
 for m in t:
  ps=m.name.split("/")
  if not m.isfile() or len(ps)!=4 or not ps[2].startswith("prop-"):continue
  name=ps[2]
  if ps[-1]=="result.json":
   raw=t.extractfile(m).read()
   if name in evidence:assert R.sha(raw)==evidence[name]["summary_sha256"]
   rows[name]=dict(json.loads(raw),name=name)
  elif ps[-1]=="reply.md":replies[name]=t.extractfile(m).read(8192).decode(errors="replace")
for name,r in list(rows.items()):
 rows[name]=r=judge.with_reply(r,replies.get(name,"")); ev=evidence.get(name)
 if not ev or ev["class"] not in ("vector","scalar_counter","candidate_fault","generation_no_candidate"):continue
 t=trees[ev["score_head"]];card=json.loads((a.objects/t[f"tasks/{r['task']}/card.json"]).read_bytes())
 scope={"task":r["task"],"data":{k:card["data"][k] for k in R.DATA},"checker_sha256":R.sha((a.objects/t["runner/checkers/label.py"]).read_bytes()),"records_sha256":R.sha((a.objects/t["runner/records.py"]).read_bytes())}
 assert judge.scope_id(scope)==ev["scope_id"]
 rows[name]=dict(r,**{("score_scope" if ev["class"] in ("vector","scalar_counter") else "attempt_scope"):scope})
data=list(rows.values());base=arms.decide(data,0,"history-audit",a.repo)
assert base==audit["candidate_fault_plus_all_measured"],"must reproduce prior scenario before challenger"
f=a.repo/"runner/results/2026-12-24-no-model-search/dev.json";raw=f.read_bytes();dev=json.loads(raw)
want=judge.scope_id(judge.card_scope("anomaly",a.repo));assert judge.scope_id(judge.dev_provenance(dev)["score_scope"])==want
extra=[dict(name=k,task="anomaly",mean=v["mean"],se=v["se"],_c=v["ir_per_item"],source=str(f.relative_to(a.repo))) for k,v in dev["candidates"].items() if k.startswith("search-")]
assert len(extra)==4
baseline_refs=arms.refs
def refs(task,root=arms.ROOT,results=()):
 orig=baseline_refs(task,root,results)
 return orig+extra if task=="anomaly" else orig
arms.refs=refs
try:challenged=arms.decide(data,0,"history-audit",a.repo)
finally:arms.refs=baseline_refs
scored=[dict(r,_c=r["ir_per_item"]) for r in data if r.get("task")=="anomaly" and r.get("valid") and r.get("mean") is not None and r.get("ir_per_item") and judge.record_scope(r)==want]
covered=[r for r in scored if any(arms._covered(r,b) for b in extra)]
strict_covered=[r for r in scored if any(b["mean"]>=r["mean"] and b["_c"]<=r["_c"] for b in extra)]
uncovered=[dict(name=r["name"],mean=r["mean"],se=r["se"],ir_per_item=r["_c"]) for r in scored if not any(arms._covered(r,b) for b in extra)]
def choices(d):
 w=d["window"]; candidates=[{"pool":"task","model":t} for t,s in d["arms"].items() if s["active"]]
 outcomes={("propose","task",t):{"passes":s["hits_last_window"],"fails":min(w,s["proposals"])-s["hits_last_window"]} for t,s in d["arms"].items() if s["active"]}
 rng=random.Random("exagium-scope-sensitivity-20261227")
 c=C.Counter(arms.selector.order("propose",candidates,outcomes,rng,window=w)[0]["model"] for _ in range(50000)) if candidates else C.Counter()
 return dict(c)
out={"source_artifact":str(f.relative_to(a.repo)),"source_sha256":R.sha(raw),"references":extra,"current_valid_anomaly_measured":len(scored),"covered_by_search_under_existing_rule":len(covered),"covered_by_search_without_se_allowance":len(strict_covered),"uncovered":uncovered,"registered_reference_scenario":base,"hypothetical_cross_mechanism_reference_scenario":challenged,"registered_draws":choices(base),"hypothetical_draws":choices(challenged),"note":"Read-only hindsight reference sensitivity. Four same-cohort measured search programs are not admitted by the existing registered cross-task rule. No claim of cross-task generalization or causal comparison."}
a.out.write_text(json.dumps(out,indent=2,sort_keys=True)+"\n")
print("current valid anomaly scored",len(scored),"covered",len(covered),"strict covered",len(strict_covered),"uncovered",len(uncovered))
print("uncovered",uncovered[:12])
print("base",base["window"],base["arms"]["anomaly"],out["registered_draws"])
print("challenged",challenged["window"],challenged["arms"]["anomaly"],out["hypothetical_draws"])
