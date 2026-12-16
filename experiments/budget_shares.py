"""Budget reallocation (K269): propose department shares from verified value per unit used (offline)."""
PLAN = "Water-fill shares on verified outcomes per unit used, with floor for users and sum<=0.8; replay 14-day rule."
TOTAL = 0.8


def _water(rates, floor, total):
    if not rates or max(rates.values()) <= 0:
        return {d: floor for d in rates}
    lo, hi = 0.0, 1.0
    while sum(max(floor, hi * r) for r in rates.values()) < total:
        hi *= 2
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if sum(max(floor, mid * r) for r in rates.values()) < total else (lo, mid)
    return {d: max(floor, lo * r) for d, r in rates.items()}


def propose(value, use, floor=0.05, keep=None):
    out = {}
    for pool in {p for d in use for p in use[d]}:
        users = [d for d in use if use[d].get(pool, 0) > 0]
        gates = [d for d in users if pool not in value.get(d, {})]
        kept = {d: (keep or {}).get(pool, {}).get(d, floor) for d in gates}
        rates = {d: value[d][pool] / use[d][pool] for d in users if d not in gates}
        out[pool] = {**kept, **_water(rates, floor, TOTAL - sum(kept.values()))}
    return out


def run():
    return {"error": "replay inputs not wired: value/use from provenance.selector_outcomes"}


def rule(r):
    if r.get("error") or r.get("ledger_days", 0) < 14:
        return {"verdict": "invalid", "why": "under 14 ledger days or no data"}
    prop = propose(r["value"], r["use"], keep=r["keep"])
    g = r["guarantee"]
    keep = r["keep"]
    share = lambda p, d: prop.get(p, {}).get(d, 0.0)
    covered = all(share(p, d) * g[p] >= u for p, u_d in r["realised"].items() for d, u in u_d.items()
                  if r["value"].get(d, {}).get(p, 0) > 0)

    def moved(p):
        depts = list(prop.get(p, {}))
        zero = [d for d in depts if r["value"].get(d, {}).get(p, 0) == 0]
        gain = any(r["value"].get(d, {}).get(p, 0) > 0 and share(p, d) > keep.get(p, {}).get(d, 0) for d in depts)
        shift = sum(max(0.0, keep.get(p, {}).get(d, 0) - share(p, d)) for d in zero) * g[p]
        return gain and shift >= 0.1 * g[p]

    ok = covered and any(moved(p) for p in g)
    return {"verdict": "holds" if ok else "fails", "covered": covered, "proposal": prop}
