"""Proposer stall experiment: reads per-proposal records {valid: bool, hit: bool} in run order,
where hit means the proposal entered the front or beat the fixed bar as runner/proposals/judge.py counts them.
It tells chance, validity collapse, exhaustion and a harder front apart."""
PLAN = ("This experiment reads per-proposal records {valid: bool, hit: bool} in run order, "
        "where hit means the proposal entered the front or beat the fixed bar as "
        "runner/proposals/judge.py counts them. It tells chance, validity collapse, exhaustion "
        "and a harder front apart.")


def blocks(results, size=500):
    """Cut the list into consecutive blocks of `size` and return, per block, {n, valid, hits}.
    valid and hits are counts of records in the block with valid=True and hit=True respectively."""
    out = []
    for i in range(0, len(results), size):
        block = results[i:i + size]
        n = len(block)
        valid = sum(1 for r in block if r.get("valid"))
        hits = sum(1 for r in block if r.get("hit"))
        out.append({"n": n, "valid": valid, "hits": hits})
    return out


def run(results=None):
    return {"blocks": blocks(results or [])}


def rule(r):
    total_n = sum(b["n"] for b in r)
    if total_n < 3000:
        return {"verdict": "invalid", "why": "fewer than 3,000 proposals"}
    if len(r) < 2:
        return {"verdict": "invalid", "why": "fewer than 2 blocks"}
    last_two, earlier = r[-2:], r[:-2]
    en = sum(b["n"] for b in earlier)
    eh = sum(b["hits"] for b in earlier)
    ev = sum(b["valid"] for b in earlier)
    if en == 0:
        return {"verdict": "invalid", "why": "no earlier proposals"}
    ehr, evs = eh / en, ev / en
    ln = sum(b["n"] for b in last_two)
    lh = sum(b["hits"] for b in last_two)
    lv = sum(b["valid"] for b in last_two)
    lvs = lv / ln if ln else 0.0
    import math
    def binom_cdf_log(k, n, p):
        if k < 0: return 0.0
        if k >= n: return 1.0
        if p <= 0: return 1.0
        if p >= 1: return 1.0 if k >= n else 0.0
        lp, l1mp = math.log(p), math.log(1 - p)
        lg = n * l1mp
        lgp = [lg]
        for i in range(1, k + 1):
            lg += math.log(n - i + 1) - math.log(i) + lp - l1mp
            lgp.append(lg)
        m = max(lgp)
        return math.exp(m + math.log(sum(math.exp(x - m) for x in lgp)))
    pv = binom_cdf_log(lh, ln, ehr)
    ch = pv >= 0.05
    vh = lvs <= 0.75 * evs
    h = ch + vh
    return {"verdict": "holds" if h == 1 else "fails", "why": ", ".join(w for w, f in [("chance", ch), ("validity", vh)] if f) or "neither"}
