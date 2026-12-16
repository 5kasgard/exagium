"""Slot selector: decayed Thompson Beta / multi-factor cost (S1-10)."""
import os, sys
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path: sys.path.insert(0, _ROOT)
from worker.ledger import CAPS, EST_NEURONS  # noqa: E402  # worker/ledger.py:25-37
EST_USD, LATENCY_REF_S, TOKEN_REF, IR_REF = 0.005, 60.0, 16000.0, 100000.0  # ledger:29; engines:19; slots:47; store/
DEFAULT_WEIGHTS = {"quota": 1.0, "usd": 1.0, "latency": 0.005, "tokens": 0.001, "compute": 0.0}
def _pos_num(v): return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) and v > 0 else None
def _cand_key(cand): return (cand["pool"], cand["model"]) if isinstance(cand, dict) else (cand[0], cand[1])
def _lookup(slot, pool, model, outcomes):
    if not isinstance(outcomes, dict): return {}
    smap, pm = outcomes.get(slot) if isinstance(outcomes.get(slot), dict) else {}, f"{pool}:{model}"
    for hit in (outcomes.get((slot, pool, model)), smap.get((pool, model)), smap.get(pm), outcomes.get((pool, model)), outcomes.get(pm)):
        if isinstance(hit, dict): return hit
    return {}
def cost_factors(cand, outcomes=None, slot=None):
    """Separate quota scarcity, USD, latency, tokens, and compute factors."""
    pool, model = _cand_key(cand)
    rec, cd = _lookup(slot, pool, model, outcomes or {}), (cand if isinstance(cand, dict) else {})
    g, cap = (lambda k: _pos_num(rec.get(k)) or _pos_num(cd.get(k))), CAPS.get(pool, {})
    quota = max((1.0 / float(cap["calls"]) if cap.get("calls") else 0.0), ((g("neurons_per_call") or EST_NEURONS) / float(cap["neurons"])) if "neurons" in cap else 0.0)
    u = g("usd_per_call")
    usd = ((u or EST_USD) / float(cap["usd"])) if "usd" in cap else ((u / 0.25) if u else 0.0)
    return {"quota": quota, "usd": usd, "latency": (g("latency_s") or 0.0) / LATENCY_REF_S, "tokens": (g("tokens_per_call") or 0.0) / TOKEN_REF, "compute": (g("ir_per_item") or 0.0) / IR_REF}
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
def _slot_others(outcomes, slot, pool, model, rec):
    smap = outcomes.get(slot) if isinstance(outcomes.get(slot), dict) else {}
    vals = [v for k, v in smap.items() if isinstance(v, dict) and k not in ((pool, model), f"{pool}:{model}")]
    vals += [v for k, v in outcomes.items() if isinstance(k, tuple) and len(k) == 3 and k[0] == slot and k[1:] != (pool, model) and isinstance(v, dict)]
    seen = {id(rec)}
    return [v for v in vals if id(v) not in seen and not seen.add(id(v))]
def update_outcome(outcomes, slot, pool, model, ok=None, *, decay=0.90, api_ok=None, latency_s=None, usd=None, neurons=None, tokens=None):
    """Apply discounted Bayesian update (optional availability x task quality), passive decay, and EMA."""
    rec = _lookup(slot, pool, model, outcomes)
    if not rec and (slot, pool, model) not in outcomes: outcomes[(slot, pool, model)] = rec
    g, pg, a = float(decay), 0.75 + 0.25 * float(decay), 1.0 - float(decay)
    for orec in _slot_others(outcomes, slot, pool, model, rec):
        for k in ("passes", "fails", "api_passes", "api_fails"):
            if k in orec: orec[k] = max(0.0, float(orec.get(k, 0))) * pg
        if (lat := _pos_num(orec.get("latency_s"))) is not None and lat > LATENCY_REF_S: orec["latency_s"] = LATENCY_REF_S + (lat - LATENCY_REF_S) * g
    if api_ok is not None:
        rec["api_passes"], rec["api_fails"] = max(0.0, float(rec.get("api_passes", 0))) * g + (1.0 if api_ok else 0.0), max(0.0, float(rec.get("api_fails", 0))) * g + (0.0 if api_ok else 1.0)
    if ok is not None and (api_ok is None or api_ok):
        rec["passes"], rec["fails"] = max(0.0, float(rec.get("passes", 0))) * g + (1.0 if ok else 0.0), max(0.0, float(rec.get("fails", 0))) * g + (0.0 if ok else 1.0)
        if isinstance(rec.get("history"), list): rec["history"].append(bool(ok))
    live = bool(ok if api_ok is None else api_ok)
    for key, val in (("latency_s", latency_s), ("usd_per_call", usd), ("neurons_per_call", neurons), ("tokens_per_call", tokens)):
        if (v := _pos_num(val)) is not None and not (key == "latency_s" and not live and (prev := _pos_num(rec.get(key))) is not None and v < prev):
            rec[key] = v if (old := _pos_num(rec.get(key))) is None else (1.0 - a) * old + a * v
    return rec
def order(slot, candidates, outcomes, rng, *, weights=None, decay=None, window=None):
    """Rank candidates via decayed Beta(1+passes, 1+fails) [* Beta(1+api_passes, 1+api_fails)] / cost."""
    outcomes, scored = outcomes or {}, []
    for idx, cand in enumerate(candidates):
        rec = _lookup(slot, *_cand_key(cand), outcomes)
        p_cnt, f_cnt = effective_counts(rec, decay=decay, window=window)
        theta = rng.betavariate(1.0 + p_cnt, 1.0 + f_cnt) * (rng.betavariate(1.0 + max(0.0, float(rec.get("api_passes", 0))), 1.0 + max(0.0, float(rec.get("api_fails", 0)))) if ("api_passes" in rec or "api_fails" in rec) else 1.0)
        scored.append((theta / candidate_cost(cand, outcomes, slot, weights), idx, cand))
    scored.sort(key=lambda x: (-x[0], x[1]))
    return [cand for _, _, cand in scored]
