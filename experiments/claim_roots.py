"""Claim-roots experiment: a pure rule, fixed before any data is read.

PLAN: On the landed research cards, count the claims whose supporting sources share one root that a second source
repeats, and pass if that share is at least 20% of claims.
"""

PLAN = """On the landed research cards, count the claims whose supporting sources share one root that a second source
repeats, and pass if that share is at least 20% of claims."""


import json, os, sqlite3

STORE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "store", "forge.db")


def load_cards(path=STORE):
    """The landed research cards, read-only: each card as the JSON stored in research_cards.card."""
    db = sqlite3.connect("file:%s?mode=ro" % path, uri=True)
    try:
        return [json.loads(r[0]) for r in db.execute("select card from research_cards") if r[0]]
    finally:
        db.close()


def count(cards):
    """Claims, and claims whose provenance.roots repeats a root (two sources of one claim share a root)."""
    claims = shared = 0
    for card in cards:
        for c in card.get("claims", []):
            claims += 1
            roots = (c.get("provenance") or {}).get("roots") or []
            if any(roots.count(r) >= 2 for r in set(roots)):
                shared += 1
    return {"claims": claims, "shared_root_claims": shared}


def run(path=STORE):
    """Counts over the landed research cards in the store (read-only)."""
    return count(load_cards(path))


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
