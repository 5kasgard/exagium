"""Slot candidate selector: Thompson Beta(1+passes, 1+fails) / cap-share cost (queue S1-10)."""
import os, sys

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)
from worker.ledger import CAPS, EST_NEURONS  # noqa: E402  # daily pool caps (worker/ledger.py:25-37)


def _pos_num(v):
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) and v > 0 else None


def _cand_key(cand):
    if isinstance(cand, dict):
        return (cand["pool"], cand["model"])
    return (cand[0], cand[1])


def _lookup(slot, pool, model, outcomes):
    if not isinstance(outcomes, dict):
        return {}
    slot_map = outcomes.get(slot) if isinstance(outcomes.get(slot), dict) else {}
    pm = f"{pool}:{model}"
    for hit in (outcomes.get((slot, pool, model)), slot_map.get((pool, model)),
                slot_map.get(pm), outcomes.get((pool, model)), outcomes.get(pm)):
        if isinstance(hit, dict):
            return hit
    return {}


def candidate_cost(cand, outcomes=None, slot=None):
    """Per-call cost as fraction of daily pool cap (never zero for free pools; worker/ledger.py:25-37)."""
    if isinstance(cand, dict) and (cval := _pos_num(cand.get("cost"))) is not None:
        return cval
    pool, model = _cand_key(cand)
    rec = _lookup(slot, pool, model, outcomes or {})
    if (rval := _pos_num(rec.get("cost"))) is not None:
        return rval
    cap = CAPS.get(pool, {})
    call_share = 1.0 / float(cap["calls"]) if cap.get("calls") else 0.01
    c_dict = cand if isinstance(cand, dict) else {}
    if "neurons" in cap:
        neu = _pos_num(rec.get("neurons_per_call")) or _pos_num(c_dict.get("neurons_per_call")) or EST_NEURONS
        share = max(call_share, neu / float(cap["neurons"]))
    elif "usd" in cap:
        usd = _pos_num(rec.get("usd_per_call")) or _pos_num(c_dict.get("usd_per_call")) or 0.0
        share = max(call_share, usd / float(cap["usd"]))
    else:
        share = call_share
    return max(share, 1e-9)


def order(slot, candidates, outcomes, rng):
    """Rank slot candidates for a cascade via Beta(1+passes, 1+fails) / candidate_cost."""
    outcomes = outcomes or {}
    scored = []
    for idx, cand in enumerate(candidates):
        pool, model = _cand_key(cand)
        rec = _lookup(slot, pool, model, outcomes)
        passes = max(0.0, float(rec.get("passes", 0)))
        fails = max(0.0, float(rec.get("fails", 0)))
        p = rng.betavariate(1.0 + passes, 1.0 + fails)
        scored.append((p / candidate_cost(cand, outcomes, slot), idx, cand))
    scored.sort(key=lambda x: (-x[0], x[1]))
    return [cand for _, _, cand in scored]
