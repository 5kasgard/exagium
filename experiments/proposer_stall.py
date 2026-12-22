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


def _log_binom_cdf(k, n, p):
    """Log of P(X <= k) for X ~ Binomial(n, p), computed in log space."""
    import math
    if k < 0:
        return -float("inf")
    if k >= n:
        return 0.0
    if p <= 0.0:
        return 0.0 if k >= 0 else -float("inf")
    if p >= 1.0:
        return 0.0 if k >= n else -float("inf")
    log_p = math.log(p)
    log_1mp = math.log(1.0 - p)
    log_fact_n = math.lgamma(n + 1)
    max_log_pmf = -float("inf")
    log_pmfs = []
    for i in range(k + 1):
        log_comb = log_fact_n - math.lgamma(i + 1) - math.lgamma(n - i + 1)
        log_pmf = log_comb + i * log_p + (n - i) * log_1mp
        log_pmfs.append(log_pmf)
        if log_pmf > max_log_pmf:
            max_log_pmf = log_pmf
    # log-sum-exp
    s = 0.0
    for lp in log_pmfs:
        s += math.exp(lp - max_log_pmf)
    return max_log_pmf + math.log(s)


def rule(r):
    total_n = sum(b["n"] for b in r)
    if total_n < 3000:
        return {"verdict": "invalid", "why": "fewer than 3,000 proposals"}
    if len(r) < 3:
        return {"verdict": "invalid", "why": "fewer than 3 blocks"}
    earlier = r[:-2]
    last = r[-2:]
    earlier_n = sum(b["n"] for b in earlier)
    earlier_hits = sum(b["hits"] for b in earlier)
    earlier_valid = sum(b["valid"] for b in earlier)
    last_n = sum(b["n"] for b in last)
    last_hits = sum(b["hits"] for b in last)
    last_valid = sum(b["valid"] for b in last)
    if earlier_n == 0 or last_n == 0:
        return {"verdict": "invalid", "why": "empty period"}
    earlier_hit_rate = earlier_hits / earlier_n
    earlier_valid_rate = earlier_valid / earlier_n
    last_valid_rate = last_valid / last_n
    # chance: one-sided binomial P(X <= last_hits) >= 0.05
    log_cdf = _log_binom_cdf(last_hits, last_n, earlier_hit_rate)
    chance_holds = log_cdf >= math.log(0.05)
    # validity: last valid share <= 0.75 * earlier valid share
    validity_holds = last_valid_rate <= 0.75 * earlier_valid_rate
    if chance_holds and not validity_holds:
        return {"verdict": "holds", "why": "chance"}
    if validity_holds and not chance_holds:
        return {"verdict": "holds", "why": "validity"}
    return {"verdict": "fails", "why": "both" if (chance_holds and validity_holds) else "neither"}
