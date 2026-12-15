"""Slot selector: decayed Thompson Beta / multi-factor cost (S1-10)."""
import os, sys
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
from worker.ledger import CAPS, EST_NEURONS  # noqa: E402  # worker/ledger.py:25-37

EST_USD, LATENCY_REF_S, TOKEN_REF, IR_REF = 0.005, 60.0, 16000.0, 100000.0  # ledger:29; engines:19; slots:47; store/
DEFAULT_WEIGHTS = {"quota": 1.0, "usd": 1.0, "latency": 0.005, "tokens": 0.001, "compute": 0.0}
def _pos_num(v): return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) and v > 0 else None
def _cand_key(cand): return (cand["pool"], cand["model"]) if isinstance(cand, dict) else (cand[0], cand[1])

def _lookup(slot, pool, model, outcomes):
    if not isinstance(outcomes, dict): return {}
    smap = outcomes.get(slot) if isinstance(outcomes.get(slot), dict) else {}
    pm = f"{pool}:{model}"
    for hit in (outcomes.get((slot, pool, model)), smap.get((pool, model)), smap.get(pm), outcomes.get((pool, model)), outcomes.get(pm)):
        if isinstance(hit, dict): return hit
    return {}

def cost_factors(cand, outcomes=None, slot=None):
    """Separate quota scarcity, USD, latency, tokens, and compute factors."""
    pool, model = _cand_key(cand)
    rec, cd = _lookup(slot, pool, model, outcomes or {}), (cand if isinstance(cand, dict) else {})
    g = lambda k: _pos_num(rec.get(k)) or _pos_num(cd.get(k))
    cap = CAPS.get(pool, {})
    quota = 1.0 / float(cap["calls"]) if cap.get("calls") else 0.0
    if "neurons" in cap: quota = max(quota, (g("neurons_per_call") or EST_NEURONS) / float(cap["neurons"]))
    u = g("usd_per_call")
    usd = ((u or EST_USD) / float(cap["usd"])) if "usd" in cap else ((u / 0.25) if u else 0.0)
    return {"quota": quota, "usd": usd, "latency": (g("latency_s") or 0.0) / LATENCY_REF_S,
            "tokens": (g("tokens_per_call") or 0.0) / TOKEN_REF, "compute": (g("ir_per_item") or 0.0) / IR_REF}

def candidate_cost(cand, outcomes=None, slot=None, weights=None):
    """Weighted multi-factor cost when weights is set, else scalar/max(quota, usd)."""
    if weights is None:
        if isinstance(cand, dict) and (c := _pos_num(cand.get("cost"))) is not None: return c
        if (r := _pos_num(_lookup(slot, *_cand_key(cand), outcomes or {}).get("cost"))) is not None: return r
        f = cost_factors(cand, outcomes, slot)
        return max(f["quota"], f["usd"], 1e-9)
    f = cost_factors(cand, outcomes, slot)
    return max(sum(float(weights.get(k, 0.0)) * v for k, v in f.items()), 1e-9)

def effective_counts(rec, decay=None, window=None):
    """Return (passes, fails) from history (with window/decay) or scalar totals."""
    hist = rec.get("history") if isinstance(rec, dict) else None
    if isinstance(hist, (list, tuple)):
        if window is not None and window > 0: hist = hist[-int(window):]
        g, p, f, w = float(decay) if decay is not None else 1.0, 0.0, 0.0, 1.0
        for x in reversed(hist): p, f, w = (p + w, f, w * g) if x else (p, f + w, w * g)
        return p, f
    return max(0.0, float(rec.get("passes", 0))), max(0.0, float(rec.get("fails", 0)))

def update_outcome(outcomes, slot, pool, model, ok, *, decay=0.90, latency_s=None, usd=None, neurons=None, tokens=None):
    """Apply discounted Bayesian update and telemetry EMA to outcomes in-place."""
    rec = _lookup(slot, pool, model, outcomes)
    if not rec and (slot, pool, model) not in outcomes: outcomes[(slot, pool, model)] = rec
    g = float(decay)
    rec["passes"] = max(0.0, float(rec.get("passes", 0))) * g + (1.0 if ok else 0.0)
    rec["fails"] = max(0.0, float(rec.get("fails", 0))) * g + (0.0 if ok else 1.0)
    if isinstance(rec.get("history"), list): rec["history"].append(bool(ok))
    a = 1.0 - g
    for key, val in (("latency_s", latency_s), ("usd_per_call", usd), ("neurons_per_call", neurons), ("tokens_per_call", tokens)):
        if (v := _pos_num(val)) is not None:
            old = _pos_num(rec.get(key))
            rec[key] = v if old is None else (1.0 - a) * old + a * v
    return rec

def order(slot, candidates, outcomes, rng, *, weights=None, decay=None, window=None):
    """Rank candidates via decayed Beta(1+passes, 1+fails) / candidate_cost."""
    outcomes = outcomes or {}
    scored = []
    for idx, cand in enumerate(candidates):
        pool, model = _cand_key(cand)
        p_cnt, f_cnt = effective_counts(_lookup(slot, pool, model, outcomes), decay=decay, window=window)
        scored.append((rng.betavariate(1.0 + p_cnt, 1.0 + f_cnt) / candidate_cost(cand, outcomes, slot, weights), idx, cand))
    scored.sort(key=lambda x: (-x[0], x[1]))
    return [cand for _, _, cand in scored]
