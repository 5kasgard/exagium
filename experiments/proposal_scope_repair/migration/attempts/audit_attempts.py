"""Audit the full pinned proposal history without running candidates.

Four evidence classes stay distinct: independently checked vectors, source-
and-counter-bound scalar measurements (no vector), confirmed candidate faults,
and exclusions. Only compare read-only allocation scenarios; do not write
scope tags into archived results or activate a policy.
"""
import argparse, collections as C, hashlib, json, math, pathlib, re, subprocess, sys, tarfile
import reconstruct as R
PIN=R.PIN
RUN_SHA="dd9ddfb36cc012b95cab6696e96dd45ca3603f98b25239e7248bb16e2ca80892"
TREE_SHA="94b9edf27e497a0b0e19820b7274d53a7538c45a0ee4b2fd3633c4335c4bbd6b"
VECTOR_SHA="420d39fea1d8bc7cace426e8b5c15b3dec07926182a6a4db7b2d069694e0e9fc"
HISTORY_SHA="fe743cf0c0024029dadc1bada5af3f4538193175516f0d6c887481dde3769eff"
FILES=("result.json","reproduce.txt","dev.txt","prompt.md","reply.md")
TASKS=R.TASKS
PATTERNS=[f":(glob)proposals/prop-*/{f}" for f in FILES]
def require(ok,why):
    if not ok: raise ValueError(why)
def git_blob(raw): return hashlib.sha1(f"blob {len(raw)}\0".encode()+raw).hexdigest()
def git_history(repo):
    raw=subprocess.check_output(["git","-C",str(repo),"log","--first-parent","--format=@%H%x09%aI%x09%s","--raw","--no-abbrev","--no-renames",PIN,"--",*PATTERNS])
    require(R.sha(raw)==HISTORY_SHA,"git result history differs from pinned audit")
    latest={}
    for line in raw.decode().splitlines():
        if line.startswith("@"):
            commit,date,subject=line[1:].split("\t",2)
            m=re.fullmatch(r"proposals: propose-(\d+)",subject)
            current=(commit,date,m.group(1) if m else None)
        elif line:
            attrs,path=line.split("\t",1); parts=attrs.split()
            require(len(parts)==5 and parts[4] in ("A","M","D"),"unexpected git diff")
            latest.setdefault(path,(*current,parts[3]))
    return latest
def archive(path,history):
    rows,peritems,counters,side={},{},C.defaultdict(list),C.defaultdict(dict)
    with tarfile.open(path,"r|gz") as t:
        for m in t:
            a=m.name.split("/")
            if not m.isfile() or len(a)<4 or a[1]!="proposals" or not a[2].startswith("prop-"):continue
            require(a[0]=="exagium-"+PIN,"wrong archive")
            n=a[2];f=a[-1]
            if len(a)==4 and f in FILES:
                raw=t.extractfile(m).read()
                h=history["/".join(a[1:])]
                require(git_blob(raw)==h[3],"archive file differs from latest written git blob")
                require(f not in side[n],"duplicate archive path")
                side[n][f]=(h,R.sha(raw),raw)
                if f=="result.json":rows[n]=json.loads(raw)
            elif len(a)==4 and f=="peritem.json":peritems[n]=json.load(t.extractfile(m))
            elif len(a)==5 and a[3]=="records" and re.fullmatch(re.escape(n)+r"-n\d+-[a-f0-9]{16}\.json",f):
                raw=t.extractfile(m).read();counters[n].append((f,raw,json.loads(raw)))
    require(len(rows)==9254,"wrong row count")
    return rows,peritems,counters,side
def own_fault_text(judge,raw,name):
    # Same first-failed-line rule as current judge. Never interpret later
    # candidate-controlled stderr as a new failure.
    lines=raw.decode(errors="replace")[:200000].splitlines()
    first=next((i for i,l in enumerate(lines) if l.startswith("FAILED: ")),None)
    if first is None:return None
    line=lines[first]
    if not (line.startswith(f"FAILED: {name}:") or line.startswith(f"FAILED: {name} on ")):return None
    if line.endswith(": train.py exited 1:"):
        last=next((l for l in reversed(lines[first+1:]) if l.strip() and not l.startswith("exit ")),"")
        return line[:300] if judge.CODE_ERRORS.match(last) else None
    m=judge.INFER_EXIT.search(line)
    if m:return line[:300] if int(m.group(1)) not in judge.INFRA_STATUS else None
    return line[:300] if any(k in line for k in judge.OWN_FAULT) else None
def prompt_card(raw):
    s=raw.decode(errors="replace");i=s.index("# The task card")
    return json.JSONDecoder().raw_decode(s[s.index("{",i):])[0]
def main():
    p=argparse.ArgumentParser()
    for k in ("archive","runs","trees","objects","repo","source_git","proposals_git","vector_audit","out"):
        p.add_argument(k,type=pathlib.Path)
    a=p.parse_args()
    sys.path.insert(0,str(a.repo.resolve()/"runner/proposals"))
    import judge,arms
    with a.archive.open("rb") as f:require(hashlib.file_digest(f,"sha256").hexdigest()==R.ARCHIVE_SHA,"wrong archive SHA")
    require(R.sha(a.runs.read_bytes())==RUN_SHA and R.sha(a.trees.read_bytes())==TREE_SHA,"wrong run/tree snapshot")
    runs=json.loads(a.runs.read_text());trees=json.loads(a.trees.read_text())
    for head,paths in trees.items():
        raw=subprocess.check_output(["git","-C",str(a.source_git),"ls-tree",head,"--",*paths],text=True)
        require({l.split("\t")[1]:l.split()[2] for l in raw.splitlines()}==paths,"source tree differs")
    objects={oid:(a.objects/oid).read_bytes() for oid in {oid for tr in trees.values() for oid in tr.values()}}
    require(all(git_blob(raw)==oid for oid,raw in objects.items()),"source blob mismatch")
    # Pin exact reviewed source versions via the hashed tree map. Check
    # critical source invariants again: default checkout, exact build/score,
    # judge output and archive commit subject; task() AST unchanged.
    import ast
    for oid in {t[".github/workflows/propose.yml"] for t in trees.values()}:
        s=objects[oid].decode()
        require("runner/run.py evaluate" in s and "--split dev" in s and "tasks/build.py" in s and "runner/proposals/judge.py one" in s and 'commit -qm "proposals: $RUN"' in s and not re.search(r"^\s*ref:",s,re.M),"unreviewed workflow semantics")
    tasks_ast=set()
    for oid in {t["runner/run.py"] for t in trees.values()}:
        fn=next(n for n in ast.parse(objects[oid]).body if isinstance(n,ast.FunctionDef) and n.name=="task")
        tasks_ast.add(ast.dump(fn,include_attributes=False))
    require(len(tasks_ast)==1 and "sha_file" in next(iter(tasks_ast)),"data check differs")
    history=git_history(a.proposals_git)
    rows,items,counters,side=archive(a.archive,history)
    require(R.sha(a.vector_audit.read_bytes())==VECTOR_SHA,"vector audit bytes differ")
    va=json.loads(a.vector_audit.read_text());vec=va["reconstructed"]
    require(va["archive_sha256"]==R.ARCHIVE_SHA and len(vec)==2066,"wrong vector audit")
    current={t:judge.card_scope(t,a.repo) for t in TASKS}
    classes=C.Counter(); metrics=C.defaultdict(C.Counter); recovered={}; misses=C.Counter()
    reasons=C.Counter(); selected={}; summary_rows={}; outcome_rows={}; weak_rows={}; generation_rows={}; generation_exclude={}; extraction_exclude={}
    base={}
    for name,r in rows.items():
        s=side[name];reply=s.get("reply.md",(None,None,b""))[2].decode(errors="replace")
        r=judge.with_reply(dict(r,name=name),reply);task=r.get("task")
        base[name]=r;kind="unresolved"
        result_h,result_hash,_=s["result.json"];commit,date,rid,_=result_h
        run=runs.get(rid,{})
        def finish(k,scope=None,extra=None):
            classes[k]+=1;metrics[str(task)][k]+=1
            if scope:
                compatible=judge.scope_id(scope)==judge.scope_id(current[task])
                metrics[task][k+("_current" if compatible else "_older")]+=1
                recovered[name]={"class":k,"scope_id":judge.scope_id(scope),"current":compatible,"run":rid,"write_commit":commit,"score_head":run["head_sha"],"summary_sha256":result_hash,**(extra or {})}
                if k=="vector":selected[name]=dict(r,score_scope=scope)
                if k in ("vector","scalar_counter"):summary_rows[name]=dict(r,score_scope=scope)
                if k=="scalar_source_only":weak_rows[name]=dict(r,score_scope=scope)
                if k=="candidate_fault":
                    outcome_rows[name]=dict(r,attempt_scope=scope)
                    if extra and extra.get("fault")=="answered extraction":
                        extraction_exclude[name]=dict(r,extract="not scored",not_scored_why="no executable candidate: extraction failure")
                if k=="generation_no_candidate":
                    generation_rows[name]=dict(r,attempt_scope=scope)
                    generation_exclude[name]=dict(r,extract="not scored",not_scored_why="no delivered candidate: generation response missing")
        if str(r.get("not_scored_why","")).startswith("no model reply"):
            finish("provider_no_reply");continue
        if r.get("extract")=="not scored":
            finish("not_scored");continue
        try:
            require(task in TASKS,"unknown task")
            require(str(run.get("id"))==rid and run.get("head_branch")=="main" and run.get("path")==".github/workflows/propose.yml" and run.get("run_attempt")==1 and run.get("conclusion")=="success","run not successful first-attempt main")
            require(run["created_at"]<=date<=run["updated_at"],"result commit outside run")
            t=trees[run["head_sha"]];card_raw=objects[t[f"tasks/{task}/card.json"]];card=json.loads(card_raw)
            scope={"task":task,"data":{k:card["data"][k] for k in R.DATA},"checker_sha256":R.sha(objects[t["runner/checkers/label.py"]]),"records_sha256":R.sha(objects[t["runner/records.py"]])}
            require(card.get("checker")=="label" and not card.get("feedback") and judge.scope_id(scope),"unsupported scope")
            n=card["items"]["dev"]
            if name in vec:
                v=vec[name]
                require(v["run"]==rid and v["head"]==run["head_sha"] and v["summary_sha256"]==result_hash and v["scope_id"]==judge.scope_id(scope),"vector crosscheck")
                finish("vector",scope);continue
            if name in items: raise ValueError("item exists but vector evidence excluded")
            if r.get("mean") is not None:
                # Scalar summaries are NOT item-level recovery. Counter
                # output digest is preserved but can't verify the labels.
                mean=r["mean"];se=r["se"]
                require(r.get("reproduced") is True and 0<=mean<=1 and R.close(mean*n,round(mean*n)) and R.close(se,math.sqrt(mean*(1-mean)/(n-1))),"summary score is not a binary-label measurement")
                cn=[c for c in counters[name] if c[0].startswith(f"{name}-n{n}-") and run["created_at"]<=c[2].get("created_utc","")<=run["updated_at"]]
                cz=[c for c in counters[name] if c[0].startswith(f"{name}-n0-") and run["created_at"]<=c[2].get("created_utc","")<=run["updated_at"]]
                if len(cn)!=1 or len(cz)!=1:
                    finish("scalar_source_only",scope);continue
                oh=cn[0][2]["reps"][0]["stdout_sha256"];require(isinstance(oh,str) and re.fullmatch(r"[a-f0-9]{64}",oh),"invalid output hash")
                iv=R.counter(cn[0],n,scope["data"]["dev.in"],oh,run)
                iz=R.counter(cz[0],0,R.sha(b""),R.sha(b""),run)
                require(iv[2:]==iz[2:] and R.close((iv[0]-iz[0])/n,r["ir_per_item"]),"scalar counter cost mismatch")
                finish("scalar_counter",scope,{"counter_n_sha256":iv[1],"counter_0_sha256":iz[1],"output_sha256":oh});continue
            # No score: verify prompt actually requested this exact data, and
            # never turn a provider outage or unknown process failure into a miss.
            require(r.get("valid") is False,"no-score marked valid")
            pc=prompt_card(s["prompt.md"][2]);require(pc.get("task")==task and all(pc["data"][k]==scope["data"][k] for k in R.DATA),"prompt scope differs")
            reply_h,reply_sha,reply_raw=s["reply.md"];require(bool(reply.strip()) and not judge.no_reply(reply),"no actual reply")
            if not r.get("extracted"):
                require(str(r.get("extract","")).startswith("not extracted:") and "fixes.json does not fit" not in r["extract"],"unknown extraction outcome")
                # Latest result from the original reply run: otherwise a failed
                # rescore may not reflect what the prompt asked.
                require(reply_h[2]==rid,"reply written by different run")
                if reply.startswith("(no reply: status 200:"):
                    # HTTP success is not proof of a delivered candidate.
                    # Decode finish_reason only if the entire archived envelope
                    # parses; do not mistake model reasoning for provider fields.
                    try:
                        envelope,_=json.JSONDecoder().raw_decode(reply[reply.index("{"):])
                        reason=envelope["choices"][0]["finish_reason"]
                        reason=reason if reason in ("stop","length") else "other"
                    except (ValueError,KeyError,TypeError,IndexError):
                        reason="unknown"
                    finish("generation_no_candidate",scope,{"fault":"HTTP 200 no candidate","finish_reason":reason,"reply_sha256":reply_sha,"prompt_sha256":s["prompt.md"][1]})
                else:
                    finish("candidate_fault",scope,{"fault":"answered extraction","reply_sha256":reply_sha,"prompt_sha256":s["prompt.md"][1]})
                continue
            verified=[]
            for f in ("reproduce.txt","dev.txt"):
                if f not in s:continue
                h,digest,raw=s[f]
                if h[2]!=rid:continue
                fault=own_fault_text(judge,raw,name)
                if fault and (not r.get("failed_why") or fault==r["failed_why"]):verified.append((f,digest))
            require(bool(verified),"no same-run candidate fault evidence")
            finish("candidate_fault",scope,{"fault":"same-run log","log":verified,"prompt_sha256":s["prompt.md"][1],"reply_sha256":reply_sha})
        except (ValueError,KeyError,IndexError,TypeError,ArithmeticError) as e:
            why=str(e) if type(e)==ValueError else "missing/malformed evidence: "+type(e).__name__
            reasons[why]+=1;finish("unresolved")
    require(len(selected)==2066,"vector audit did not roundtrip")
    def simulate(*overlays):
        b=dict(base)
        for overlay in overlays:b.update(overlay)
        return arms.decide(list(b.values()),0,"history-audit",a.repo)
    result={"archive_commit":PIN,"classes":dict(classes),"tasks":metrics,"exclusion_reasons":reasons,"rows":recovered,"vector_only":simulate(selected),"scalar_plus_vector":simulate(summary_rows),"candidate_fault_plus_all_measured":simulate(summary_rows,outcome_rows,generation_rows),"source_only_sensitivity":simulate(summary_rows,outcome_rows,generation_rows,weak_rows),"strict_no_candidate_excluded":simulate(summary_rows,outcome_rows,generation_exclude),"strict_process_only":simulate(summary_rows,outcome_rows,generation_exclude,extraction_exclude),"note":"Synthetic historical-summary replay, not live policy. No output vectors fabricated; provider no reply, infra/unknown failures excluded. Scalar counter records prove I/O digest and cost, not exact labels. Archived valid flags preserved."}
    a.out.write_text(json.dumps(result,sort_keys=True,separators=(",",":"))+"\n")
    print("classes",classes)
    print("by task",dict(metrics))
    print("unresolved",reasons)
    for k in ("vector_only","scalar_plus_vector","candidate_fault_plus_all_measured","source_only_sensitivity","strict_no_candidate_excluded","strict_process_only"):
        d=result[k];print(k,d["verdict"],d["window"],[(t,s["proposals"],s["hits"],s["active"],s["unverified_excluded"]) for t,s in d["arms"].items()])
if __name__=="__main__":main()
