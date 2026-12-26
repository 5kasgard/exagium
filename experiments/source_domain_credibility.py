"""Stub: does a domain's kept/offered record (worker/source_ledger.py) predict kept claims better than source kind alone?"""
PLAN = ("From worker research runs, each source domain is scored by kept/offered claims (worker/source_ledger.py's rule, "
        "smoothed (kept+1)/(offered+2)) on runs before a cut date. Its predictions of kept claims after the cut must beat "
        "source kind alone (paper/forum/Q&A) by 0.05 AUC, else the verdict is not carried.")


def run():
    # The run job cannot read worker research artifacts (worker_runs are not visible to experiment jobs).
    return {"claims": 0, "source": "none readable from experiment.yml"}


def rule(r):
    if r["claims"] == 0:
        return {"verdict": "invalid",
                "why": "no research claims readable by the experiment job; the run job cannot see worker artifacts"}
    return {"verdict": "fails", "why": f"AUC lift over source kind below 0.05 on {r['claims']} claims"}
