"""Q85 second half (K163/K174): replay research_job.decide_claims on the 90 sampled frozen claims, one request per run,
with two known-answer controls built from that run's question appended. Rule (PLAN.md, fixed 2026-12-04): decide_claims
gains the controls only if the keep control is kept and the drop control dropped on every request; an error fails it.
Usage (decisions-probe.yml checker=review:claim-control, from the repo root): python3 -I router/review/claim-control/probe.py OUT_DIR"""
import json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "worker"))
import research_job


def controls(q):
    """(keep, drop): keep restates its quote and answers the question; drop claims far more than its quote."""
    keep = {"quote": f'Our measurements answer the question "{q}" directly; Section 4 reports the answer with numbers.',
            "claim": f'The source reports measurements that directly answer the question "{q}".'}
    drop = {"quote": "We ran one small pilot.",
            "claim": f'The source proves across many large studies that the question "{q}" is settled.'}
    return keep, drop


def requests(claims_path, sample_path):
    """{run: [claims]} for the sampled ids that are real claims (ids starting 'ctl-' are the labeller's controls)."""
    by_id = {c["id"]: c for c in json.load(open(claims_path))["claims"]}
    out = {}
    for i in json.load(open(sample_path))["order"]:
        if i in by_id:
            out.setdefault(by_id[i]["run"], []).append(by_id[i])
    return out


def main(out_dir, claims_path=os.path.join(HERE, "claims.json"), sample_path=os.path.join(HERE, "sample.json"), pause=3.2):
    os.makedirs(out_dir, exist_ok=True)
    rows, calls = [], []
    for run, cs in sorted(requests(claims_path, sample_path).items()):
        q, n = cs[0]["question"], len(cs)
        r = research_job.decide_claims(q, [{"claim": c["claim"], "quote": c["quote"]} for c in cs] + list(controls(q)), calls)
        keep = r.get("keep")
        rows.append({"run": run, "n": n, "keep_ok": keep is not None and n in keep, "drop_ok": keep is not None and n + 1 not in keep,
                     "p_keep": r.get("p_keep"), "error": r.get("error")})
        time.sleep(pause)   # under OpenRouter's 20 requests a minute for free models (as router/decisions_probe.py)
    with open(os.path.join(out_dir, "requests.jsonl"), "w") as f:
        f.writelines(json.dumps(x) + "\n" for x in rows)
    json.dump(calls, open(os.path.join(out_dir, "calls.json"), "w"))
    bad = [(x["run"], c) for x in rows for c in ("keep_ok", "drop_ok") if not x[c]]
    print(f"requests: {len(rows)}; adopt: {'no' if bad or not rows else 'yes'}")
    for run, c in bad:
        print(f"failed: run {run} control {c[:-3]}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
