"""Read-only, hash-bound reconstruction of archived dev scores (not a production backfill).

Only exact, reviewed source blobs and successful first-attempt main score runs
are eligible. Summary, packed score vector, pinned key, archived counter input,
output, cost and timestamps must agree. Never infer a score run from a name.
"""
import argparse, base64, collections, hashlib, json, math, re, statistics, struct, subprocess, sys, tarfile
from pathlib import Path

PIN = "f36ce9b4abd70b47ad1dc98ead4a10c3d14b00f6"
ARCHIVE_SHA = "99bf828ceb02f07d001d8b0cb4846a650746faa576afa94b823aa158f6865e1b"
METADATA_SHA = "91302f9939524a76fbc0286153bcbc73f3cd372840d05c55240430403859ec23"
TREE_SHA = "9888e79af75e7ac1fe64ec85d2d409716c02bf71c1a54a37a658a2dabf363895"
TASKS = ("adult", "anomaly", "optdigits", "text")
DATA = ("train.in", "train.key", "dev.in", "dev.key")
WORKFLOWS = set("""0382f540930f37459b967348b158ecc7e2aa427f 34fac014ffb6d05e5920e4da54ed8a3bb29fbb17
46ea996f45524d00982b19c000cec166e8aa04a1 6e1c29d4369620c25be67f89b902557b13c08666 70389107cc8a32d3a80f56d01d193b32271fb5fe""".split())
RUNNERS = set("""56dbbb1dbd94b5eef582af686ca0ccde18f0076f 68218694bdcf043b86a409952f131ff8988720f9
6b2e723774a0ccbbd62cbe515a34635b6825bf43 9e34cd7bbfa87dbd0ee8226f75f1940cb4f6359d
d26a50dc6465b948c88ebd754a2b57d67e4f2122 f7c5872c175cdd6a918c762d9783c74a797bcb67""".split())
def sha(raw): return hashlib.sha256(raw).hexdigest()
def canonical(obj): return json.dumps(obj,sort_keys=True,separators=(",",":"),ensure_ascii=False).encode()
def records(raw):
    out=[]; i=0
    while i<len(raw):
        if i+4>len(raw): raise ValueError("truncated record")
        n=int.from_bytes(raw[i:i+4],"little"); i+=4
        if i+n>len(raw): raise ValueError("truncated record")
        out.append(raw[i:i+n]); i+=n
    return out
def stream(outs): return b"".join(struct.pack("<I",len(o))+o for o in outs)
def close(a,b):
    return type(a) in (int,float) and type(b) in (int,float) and math.isfinite(a) and math.isfinite(b) and abs(a-b)<=1e-12
def require(ok,why):
    if not ok: raise ValueError(why)
def counter(record,n,input_hash,output_hash,run):
    name, raw, c = record
    body={k:v for k,v in c.items() if k!="digest_sha256"}
    require(sha(canonical(body))==c.get("digest_sha256") and name.endswith(c["digest_sha256"][:16]+".json"),"counter digest")
    require(c.get("command")==["./infer","weights.bin","in.rec",str(n)] and c["inputs"]["in.rec"]["sha256"]==input_hash,"counter input")
    require(run["created_at"]<=c["created_utc"]<=run["updated_at"],"counter time outside score run")
    require(bool(c["tool"].get("confine")),"counter confinement metadata absent")
    reps=c["reps"]; require(len(reps)==2 and all(r["stdout_sha256"]==output_hash and r["processes"]==1 for r in reps),"counter output/process")
    ir=c["summary"]["Ir"]["median"]
    require(all(r["counts"]["Ir"]==ir for r in reps),"counter instruction mismatch")
    return ir,sha(raw),c["inputs"]["infer"]["sha256"],c["inputs"]["weights.bin"]["sha256"]
def read_archive(path):
    rows,items,counts,replies={},{},collections.defaultdict(list),{}
    with tarfile.open(path,"r|gz") as t:
        for m in t:
            a=m.name.split("/")
            if not m.isfile() or len(a)<4 or a[1]!="proposals" or not a[2].startswith("prop-"): continue
            require(a[0]=="exagium-"+PIN,"wrong archive")
            name=a[2]; f=a[-1]
            if len(a)==4 and f in ("result.json","peritem.json"):
                dest=rows if f=="result.json" else items
                require(name not in dest,"duplicate archive row")
                raw=t.extractfile(m).read(); dest[name]=(raw,json.loads(raw))
            elif len(a)==4 and f=="reply.md":
                replies[name]=t.extractfile(m).read(8192).decode(errors="replace")
            elif len(a)==5 and a[3]=="records" and re.fullmatch(re.escape(name)+r"-n\d+-[0-9a-f]{16}\.json",f):
                raw=t.extractfile(m).read(); counts[name].append((f,raw,json.loads(raw)))
    return rows,items,counts,replies
def main():
    p=argparse.ArgumentParser()
    p.add_argument("archive",type=Path);p.add_argument("run_metadata",type=Path)
    p.add_argument("tree_metadata",type=Path);p.add_argument("objects",type=Path)
    p.add_argument("keys",type=Path,help="one directory per task with pinned dev.key only")
    p.add_argument("repo",type=Path,help="exact scoped allocator branch checkout")
    p.add_argument("out",type=Path)
    p.add_argument("--source-git",type=Path,required=True,help="git checkout containing the exact historical heads")
    a=p.parse_args()
    sys.path.insert(0,str(a.repo.resolve()/"runner/proposals"))
    import judge, arms
    meta=json.loads(a.run_metadata.read_text()); trees=json.loads(a.tree_metadata.read_text())
    with a.archive.open("rb") as f: archive_sha=hashlib.file_digest(f,"sha256").hexdigest()
    require(archive_sha==ARCHIVE_SHA,"archive bytes differ from audit pin")
    require(sha(a.run_metadata.read_bytes())==METADATA_SHA and sha(a.tree_metadata.read_bytes())==TREE_SHA,"metadata bytes differ from audit pin")
    for head, paths in trees.items():
        raw=subprocess.check_output(["git","-C",str(a.source_git),"ls-tree",head,"--",*paths],text=True)
        actual={line.split("\t")[1]:line.split()[2] for line in raw.splitlines()}
        require(paths==actual,"tree mapping differs from historical commit")
    objects={}
    for oid in {oid for paths in trees.values() for oid in paths.values()}:
        raw=(a.objects/oid).read_bytes(); require(hashlib.sha1(f"blob {len(raw)}\0".encode()+raw).hexdigest()==oid,"source blob hash")
        objects[oid]=raw
    rows,items,counts,replies=read_archive(a.archive)
    current={t:judge.card_scope(t,a.repo) for t in TASKS}
    keyfiles={t:(a.keys/t/"dev.key").read_bytes() for t in TASKS}
    reconstructed={}; rejected={}; statistics_by_task=collections.defaultdict(collections.Counter)
    replay_rows={name:judge.with_reply(dict(r,name=name),replies.get(name,"")) for name,(_,r) in rows.items()}
    for name,(raw_i,i) in sorted(items.items()):
        task=i.get("task"); s=statistics_by_task[task];s["peritem"]+=1
        try:
            rid=str(i.get("run_id")); run=meta.get(rid,{})
            require(str(run.get("id"))==rid and run.get("head_branch")=="main" and run.get("path")==".github/workflows/propose.yml" and run.get("run_attempt")==1 and run.get("conclusion")=="success","score run not successful first-attempt main")
            head=run["head_sha"]; t=trees[head]; card_raw=objects[t[f"tasks/{task}/card.json"]]; card=json.loads(card_raw)
            require(t[".github/workflows/propose.yml"] in WORKFLOWS and t["runner/run.py"] in RUNNERS and t["runner/proposals/peritem.py"]=="658821248cd1f3996005a35a1b66730222f9f8a6","unreviewed score path")
            scope={"task":task,"data":{k:card["data"][k] for k in DATA},"checker_sha256":sha(objects[t["runner/checkers/label.py"]]),"records_sha256":sha(objects[t["runner/records.py"]])}
            require(card["checker"]=="label" and not card.get("feedback") and judge.scope_id(scope) is not None,"unsupported checker/scope")
            require(scope["checker_sha256"]==current[task]["checker_sha256"] and scope["records_sha256"]==current[task]["records_sha256"],"unreviewed checker or parser")
            raw_r,r=rows[name]
            n=card["items"]["dev"]
            require(i.get("n")==n and i.get("candidate")==name and i.get("split")=="dev" and r.get("name",name)==name and r.get("task")==task and all(i.get(k)==r.get(k) for k in ("mean","se","ir_per_item")),"summary/item identity")
            require(type(n)==int and n>1 and "score_bits" in i and "scores" not in i,"unsupported score encoding")
            bits=base64.b64decode(i["score_bits"],validate=True)
            require(len(bits)==(n+7)//8 and (n%8==0 or bits[-1]>>(n%8)==0),"noncanonical score bits")
            scores=[(bits[j//8]>>(j%8))&1 for j in range(n)]
            if "outputs" in i and "output_b64" not in i:
                b=base64.b64decode(i["outputs"],validate=True); w=i["output_width"]
                require(type(w)==int and w>0 and len(b)==n*w,"malformed packed outputs")
                outs=[b[j*w:(j+1)*w] for j in range(n)]
            elif "output_b64" in i and "outputs" not in i:
                outs=records(base64.b64decode(i["output_b64"],validate=True))
            else: raise ValueError("missing or ambiguous output encoding")
            keys_raw=keyfiles[task];require(sha(keys_raw)==scope["data"]["dev.key"],"no exact dev key")
            keys=records(keys_raw); max_len=max(map(len,keys),default=0)
            require(len(keys)==len(outs)==n and all(len(o)<=max_len for o in outs),"output record shape")
            require(scores==[int(o==k) for o,k in zip(outs,keys)],"score vector disagrees with pinned key")
            require(close(statistics.fmean(scores),r["mean"]) and close(statistics.stdev(scores)/math.sqrt(n),r["se"]),"mean/se mismatch")
            out_hash=sha(stream(outs))
            cn=[c for c in counts[name] if c[0].startswith(f"{name}-n{n}-") and run["created_at"]<=c[2].get("created_utc","")<=run["updated_at"]]
            c0=[c for c in counts[name] if c[0].startswith(f"{name}-n0-") and run["created_at"]<=c[2].get("created_utc","")<=run["updated_at"]]
            require(len(cn)==len(c0)==1,"missing or ambiguous own counters")
            v=counter(cn[0],n,scope["data"]["dev.in"],out_hash,run)
            z=counter(c0[0],0,sha(b""),sha(b""),run)
            require(v[2:]==z[2:] and close((v[0]-z[0])/n,r["ir_per_item"]),"counter pair/cost mismatch")
            compatible=judge.scope_id(scope)==judge.scope_id(current[task])
            reconstructed[name]={"run":rid,"head":head,"card_sha256":sha(card_raw),"summary_sha256":sha(raw_r),"peritem_sha256":sha(raw_i),"counter_n_sha256":v[1],"counter_0_sha256":z[1],"score_vector_sha256":judge.score_fingerprint(scores),"scope_id":judge.scope_id(scope),"current":compatible}
            s["reconstructed"]+=1;s["current" if compatible else "other_scope"]+=1
            replay_rows[name]=dict(replay_rows[name],score_scope=scope)
        except (ValueError,KeyError,TypeError,IndexError,ArithmeticError) as exc:
            why=str(exc) if type(exc)==ValueError else "missing or malformed field: "+type(exc).__name__
            rejected[name]=why;s["rejected"]+=1;s[why]+=1
    runids={str(i.get("run_id")) for _,i in items.values()}
    baseline=arms.decide([judge.with_reply(dict(r,name=name),replies.get(name,"")) for name,(_,r) in rows.items()],0,"read-only",a.repo)
    simulated=arms.decide(list(replay_rows.values()),0,"read-only",a.repo)
    report={"archive_commit":PIN,"archive_sha256":archive_sha,"records":len(rows),"scored":sum("mean" in r for _,r in rows.values()),"peritem":len(items),"scoring_runs":len(runids),"run_metadata_found":len(runids&meta.keys()),"source_checkouts":len(trees),"source_blobs":len(objects),"tasks":statistics_by_task,"reconstructed":reconstructed,"rejected":rejected,"strict_without_backfill":baseline,"measured_only_scenario":simulated,"note":"Source-run reconstruction bound to immutable archive, not raw historical evaluate digests. Re-scoring predictions against pinned dev labels only; no candidate execution, test scoring or production write. Measured-only scenario omits failed/unscored/no-peritem attempts, so is selectively censored and cannot be used to activate allocator."}
    a.out.write_text(json.dumps(report,sort_keys=True,separators=(",",":"))+"\n")
    print("reconstructed",len(reconstructed),"current",sum(x["current"] for x in reconstructed.values()),"rejected",len(rejected))
    for task, stats in statistics_by_task.items():print(task,dict(stats))
    print("simulation",simulated["verdict"],simulated["window"],[(t,s["proposals"],s["hits"],s["active"]) for t,s in simulated["arms"].items()])
if __name__=="__main__":main()
