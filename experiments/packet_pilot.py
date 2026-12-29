import glob, json, os

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(os.path.dirname(HERE), "runner", "results", "packet-pilot")
PLAN = """About 50 proposals per arm: one-call baseline versus packet plus repair.
Measure valid rate and accuracy per call. Keep the repair loop only if its per-call
success exceeds one-third and its valid rate is not below the baseline's."""
# Records: {"arm", "valid": bool, "calls": int, "correct": int}, one per proposal. A baseline row records calls=1 (its one
# call): an arm with no calls is not a measurement, so rule() gives "invalid".
ARMS = ("baseline", "repair")


def _count(x):
    """A non-negative integer count (bool is not a count)."""
    return isinstance(x, int) and not isinstance(x, bool) and x >= 0


def _empty():
    return {a: {"proposals": 0, "valid": 0, "calls": 0, "correct": 0} for a in ARMS}


def run(results_dir=None):
    out = _empty()
    seen = False
    for path in sorted(glob.glob(os.path.join(results_dir or RESULTS_DIR, "*.json"))):
        try:
            data = json.load(open(path))
        except (OSError, ValueError):
            continue
        if not isinstance(data, list):
            continue
        for r in data:
            if not isinstance(r, dict) or r.get("arm") not in ARMS:
                continue
            valid, calls, correct = r.get("valid"), r.get("calls"), r.get("correct")
            if (not isinstance(valid, bool) or not _count(calls) or not _count(correct) or correct > calls):
                continue   # negative counts too (GPT's review of #984): they were summed into the arm
            a = r["arm"]
            out[a]["proposals"] += 1
            out[a]["valid"] += int(valid)
            out[a]["calls"] += calls
            out[a]["correct"] += correct
            seen = True
    return out if seen else {"status": "no_pilot"}


def rule(result):
    if not isinstance(result, dict) or result.get("status") == "no_pilot":
        return {"verdict": "invalid", "why": "no pilot result"}
    if result.get("error"):
        return {"verdict": "invalid", "why": f"the pilot did not run: {str(result['error'])[:200]}"}
    # A run that measured nothing tells nothing about the repair: "invalid", not "fails". Before 2026-12-30 a crashed run
    # with no per-arm counts, or with no proposals or calls, closed the item as a result (backtest of 2026-12-29,
    # blind tests g044 and g069; still so on 9cab27b).
    # GPT's review of #984: both arms must have measured something, in counts that can be true. A zero-call baseline is
    # not the plan's one-call baseline, so it is no comparison; negative, non-integer or impossible counts (more valid
    # than proposals, more correct than calls) are not a measurement. A measured zero (calls made, none correct) is "fails".
    b, r = result.get("baseline"), result.get("repair")
    if not (isinstance(b, dict) and isinstance(r, dict)):
        return {"verdict": "invalid", "why": "missing per-arm counts"}
    for arm, x in (("baseline", b), ("repair", r)):
        if not all(_count(x.get(k)) for k in ("proposals", "valid", "calls", "correct")):
            return {"verdict": "invalid", "why": f"{arm}: missing or impossible counts"}
        if not (x["proposals"] > 0 and x["calls"] > 0):
            return {"verdict": "invalid", "why": f"{arm} made no proposals or no calls"}
        if x["valid"] > x["proposals"] or x["correct"] > x["calls"]:
            return {"verdict": "invalid", "why": f"{arm}: more valid than proposals or more correct than calls"}
    br = b["valid"] / b["proposals"]
    rr = r["valid"] / r["proposals"]
    pc = r["correct"] / r["calls"]
    if pc > 1 / 3 and rr >= br:
        return {"verdict": "holds",
                "why": f"repair per-call success {pc:.3f} > 1/3 and valid rate {rr:.3f} >= baseline {br:.3f}"}
    if pc <= 1 / 3:
        return {"verdict": "fails", "why": f"repair per-call success {pc:.3f} does not exceed 1/3"}
    return {"verdict": "fails", "why": f"repair valid rate {rr:.3f} is below baseline {br:.3f}"}
