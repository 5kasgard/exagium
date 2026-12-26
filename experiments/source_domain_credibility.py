"""Stub: does a domain's kept/offered record (worker/source_ledger.py) predict kept claims better than source kind alone?"""
PLAN = ("From worker research runs, each source domain is scored by kept/offered claims (worker/source_ledger.py's rule, "
        "smoothed (kept+1)/(offered+2)) on runs before a cut date. Its predictions of kept claims after the cut must beat "
        "source kind alone (paper/forum/Q&A) by 0.05 AUC, else the verdict is not carried.")


import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from worker import source_ledger as sl  # noqa: E402

CUT = "2026-12-01"   # runs on or after this date are predicted, earlier ones fit the ledgers


def _auc(scores, kept):
    """AUC of scores over kept vs not-kept claims, by pairwise comparison; None if either side is empty."""
    pos = [s for s, k in zip(scores, kept) if k]
    neg = [s for s, k in zip(scores, kept) if not k]
    if not pos or not neg:
        return None
    return sum((a > b) + 0.5 * (a == b) for a in pos for b in neg) / (len(pos) * len(neg))


def measure(records, cut=CUT):
    """Fit smoothed kept/offered ledgers by domain and kind before the cut (worker/source_ledger.py's rule);
    score records from the cut on: a claim's domain ratio vs its kind's rate."""
    dom, kin, pred = {}, {}, []
    for r in records:
        if r["date"] < cut:
            sl.record(dom, "https://" + r["domain"] + "/", r["kept"], r["offered"])
            sl.record(kin, "https://" + r["kind"] + "/", r["kept"], r["offered"])
        else:
            pred.append(r)
    kept = [bool(r["kept"]) for r in pred]
    return {"domain_auc": _auc([sl.score(dom, r["domain"]) for r in pred], kept),
            "kind_auc": _auc([sl.score(kin, r["kind"]) for r in pred], kept), "claims": len(pred)}


def run():
    # The run job cannot read worker research artifacts (worker_runs are not visible to experiment jobs).
    return {"claims": 0, "source": "none readable from experiment.yml"}


def rule(r):
    records = r.get("records") if isinstance(r, dict) else None
    if not records:
        return {"verdict": "invalid",
                "why": "no research claims readable by the experiment job; the run job cannot see worker artifacts"}
    m = measure(records)
    if m["domain_auc"] is None or m["kind_auc"] is None:
        return {"verdict": "invalid",
                "why": f"after the cut, kept or not-kept claims are missing among {m['claims']}"}
    lift = m["domain_auc"] - m["kind_auc"]
    return {"verdict": "holds" if lift >= 0.05 else "fails",
            "why": f"domain AUC {m['domain_auc']:.3f} minus kind AUC {m['kind_auc']:.3f} = {lift:.3f} "
                   f"on {m['claims']} claims after the cut"}
