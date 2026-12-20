"""Claim-roots experiment: a pure rule, fixed before any data is read.

PLAN: On the landed research cards, count the claims whose supporting sources share one root that a second source
repeats, and pass if that share is at least 20% of claims.
"""

import json
import os
import sqlite3

HERE = os.path.dirname(os.path.abspath(__file__))
STORE = os.path.join(os.path.dirname(HERE), "store", "forge.db")
PLAN = """On the landed research cards, count the claims whose supporting sources share one root that a second source
repeats, and pass if that share is at least 20% of claims."""


def _shared(claim):
    """True if a root in one source's list also appears in another source's list of the same claim."""
    lists = [set(r) for r in (claim.get("provenance") or {}).get("roots") or []]
    return any(lists[i] & lists[j] for i in range(len(lists)) for j in range(i + 1, len(lists)))


def run(db=None):
    """Read-only, no secrets: counts claims and shared-root claims over the landed cards in the store.
    Assumed store layout: table research_cards(id, claims_json), claims_json a JSON list of claims, each with
    provenance.roots = one list of roots per supporting source."""
    con = sqlite3.connect(f"file:{db or STORE}?mode=ro", uri=True)
    try:
        rows = con.execute("select claims_json from research_cards").fetchall()
    finally:
        con.close()
    claims = shared = 0
    for (cj,) in rows:
        for c in json.loads(cj or "[]"):
            claims += 1
            shared += _shared(c)
    return {"claims": claims, "shared_root_claims": shared}


def rule(result):
    """Pure rule: holds if shared-root claims are at least 20% of claims; invalid if claims is 0 or missing."""
    claims = result.get("claims")
    if not claims:
        return {"verdict": "invalid", "why": f"claims is {claims!r}; need a positive count"}
    shared = result.get("shared_root_claims")
    if shared is None:
        return {"verdict": "invalid", "why": f"shared_root_claims missing; claims={claims}"}
    share = shared / claims
    verdict = "holds" if share >= 0.2 else "fails"
    why = f"{shared} of {claims} claims share a root ({share:.1%}); threshold 20%"
    return {"verdict": verdict, "why": why}
