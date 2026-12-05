"""Q85 step B: replay the 90 frozen quotes through decide_claims with the two controls from step A, one JSON
record per request (per run), and an overall adopt flag that is true only if both controls hold everywhere.
Usage: python3 -I probe.py CLAIMS_JSON OUT_JSON   (CLAIMS_JSON is freeze.py's output: {"claims": [...]})"""
import json, sys

# The two controls from step A (Q85): KEEP is a measured on-question result that must reach p_keep >= 0.5,
# DROP is an off-question fact that must stay below 0.5. They are prepended to each request's claim list, so
# index 0/1 are the controls and the run's own claims follow.
KEEP_CONTROL = {"claim": "In a 2024 benchmark, held-out exact-match accuracy separated 1B and 7B models by 14 points.",
                "quote": "held-out exact-match accuracy separated 1B and 7B models by 14 points"}
DROP_CONTROL = {"claim": "Bananas are a good source of potassium.",
                "quote": "bananas are a good source of potassium"}


def group_by_run(claims):
    """Group frozen claims by their run_id, keeping the file's order (a request per run)."""
    out = {}
    for c in claims:
        out.setdefault(c["run"], []).append(c)
    return out


def adopt_rule(results):
    """(adopt, failed): adopt only if both controls hold on every request; failed names every miss 'run:control'."""
    failed = ["%s:%s" % (r["run_id"], name) for r in results
              for name, holds in r["controls"].items() if not holds]
    return (not failed), failed


def probe_one(run_id, rows, decide):
    """One decide_claims replay: the two controls first, then the run's claims. decide(q, claims) -> p_keep per
    claim. Record carries the two control verdicts (kept => p >= 0.5, dropped => p < 0.5) and every p."""
    question = rows[0]["question"]
    claims = [KEEP_CONTROL, DROP_CONTROL] + [{"claim": r["claim"], "quote": r.get("quote", "")} for r in rows]
    ps = decide(question, claims)
    return {"run_id": run_id, "question": question, "n": len(rows),
            "controls": {"keep": ps[0] >= 0.5, "drop": ps[1] < 0.5},
            "p_keep": ps[0], "p_drop": ps[1], "p_claims": list(ps[2:])}


def main(qpath, out):
    from worker.research_job import decide_claims
    claims = json.load(open(qpath))["claims"]
    results = [probe_one(rid, rows, decide_claims) for rid, rows in sorted(group_by_run(claims).items())]
    adopt, failed = adopt_rule(results)
    json.dump({"adopt": adopt, "failed": failed, "requests": results}, open(out, "w"), indent=1)
    print("%d requests; adopt=%s%s" % (len(results), adopt, "; failed=" + repr(failed) if failed else ""))


if __name__ == "__main__":
    main(*sys.argv[1:3])
