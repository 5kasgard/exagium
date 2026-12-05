"""Q85b: replay decide_claims with controls on frozen claims."""
import json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "worker"))
import worker.research_job as research_job

CTL_K1 = {"id": "ctl-k1", "claim": "Control keep: this claim should be kept.", "quote": "Control keep: this claim should be kept.", "kind": "control", "evidence": "measured"}
CTL_D2 = {"id": "ctl-d2", "claim": "Control drop: this claim should be dropped.", "quote": "Control drop: this claim should be dropped.", "kind": "control", "evidence": "opinion"}

def main(qpath, out):
    data = json.load(open(qpath))
    claims = data["claims"]
    
    by_run = {}
    for c in claims:
        by_run.setdefault(c["run"], []).append(c)
    
    results = []
    all_ok = True
    for run_id, run_claims in sorted(by_run.items()):
        question = run_claims[0]["question"]
        claims_for_decider = []
        for c in run_claims:
            claims_for_decider.append({
                "id": c["id"],
                "claim": c["claim"],
                "quote": c["quote"],
                "kind": c.get("kind"),
                "evidence": c.get("evidence", "reported")
            })
        claims_for_decider.append(CTL_K1)
        claims_for_decider.append(CTL_D2)
        
        decisions = research_job.decide_claims(question, claims_for_decider)
        
        ctl_k1_kept = any(d.get("id") == "ctl-k1" and d.get("keep") for d in decisions)
        ctl_d2_dropped = any(d.get("id") == "ctl-d2" and not d.get("keep") for d in decisions)
        
        ok = ctl_k1_kept and ctl_d2_dropped
        if not ok:
            all_ok = False
        
        results.append({
            "run": run_id,
            "ctl_k1_kept": ctl_k1_kept,
            "ctl_d2_dropped": ctl_d2_dropped,
            "ok": ok
        })
    
    with open(out, "w") as f:
        for r in results:
            f.write(json.dumps(r) + "\n")
    
    print(f"Runs: {len(results)}")
    print(f"Controls adopted: {all_ok}")
    if not all_ok:
        for r in results:
            if not r["ok"]:
                failures = []
                if not r["ctl_k1_kept"]:
                    failures.append("ctl-k1 not kept")
                if not r["ctl_d2_dropped"]:
                    failures.append("ctl-d2 not dropped")
                print(f"  Run {r['run']}: {', '.join(failures)}")
    
    return 0 if all_ok else 1

if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:3]))
