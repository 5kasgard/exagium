"""P20e: pre-registered lanes-and-routing test rule (experiment, returns invalid until data exists).
PLAN: over two consecutive days, count finished items and valid proposals per day for baseline days (no lanes, no routing)
and treatment days (lanes and routing); compare worker acceptance and P5 valid rate with Wilson intervals.
Pass rule, fixed now: treatment per-day finished-plus-valid-proposals is at least 2x baseline AND worker acceptance
and P5 valid rate are not lower (Wilson intervals overlap or better). run() reads ledger/arms.json (day -> arm) and
the per-day ledger/<day>.json files; it reports an error if an arm has no days or P5 has fewer than 20 valid results."""
import json, math, os

PLAN = __doc__
LEDGER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "ledger")
FIELDS = ("finished", "valid", "accepted", "reviewed", "p5_valid", "p5_total")


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 1.0)
    p, c = k / n, z * z / n
    centre = (p + c / 2) / (1 + c)
    half = z * math.sqrt(p * (1 - p) / n + c / (4 * n)) / (1 + c)
    return (centre - half, centre + half)


def not_lower(tk, tn, bk, bn):
    """Treatment's Wilson interval reaches the baseline's lower end: overlapping, or better."""
    return wilson(tk, tn)[1] >= wilson(bk, bn)[0]


def run():
    path = os.path.join(LEDGER, "arms.json")
    if not os.path.exists(path):
        return {"error": "ledger/arms.json (day -> arm) not found"}
    out = {"baseline": {}, "treatment": {}}
    for day, arm in sorted(json.load(open(path)).items()):
        if arm not in out:
            return {"error": f"day {day} is unlabelled: {arm!r}"}
        day_file = os.path.join(LEDGER, f"{day}.json")
        if not os.path.exists(day_file):
            return {"error": f"ledger/{day}.json not found"}
        d = json.load(open(day_file))
        out[arm][day] = {k: int(d.get(k, 0)) for k in FIELDS}
    if not out["baseline"] or not out["treatment"]:
        return {"error": "an arm has no days"}
    if sum(v["p5_valid"] for a in out.values() for v in a.values()) < 20:
        return {"error": "P5 has fewer than 20 valid results"}
    return out


def rule(result):
    if "error" in result or not result.get("baseline") or not result.get("treatment"):
        return {"verdict": "invalid", "why": result.get("error", "no arm data")}
    tot, n = {}, {}
    for arm in ("baseline", "treatment"):
        days = list(result[arm].values())
        n[arm] = len(days)
        tot[arm] = {k: sum(d[k] for d in days) for k in FIELDS}
    b, t = tot["baseline"], tot["treatment"]
    per = {a: (tot[a]["finished"] + tot[a]["valid"]) / n[a] for a in tot}
    throughput = per["treatment"] >= 2 * per["baseline"]
    acc = not_lower(t["accepted"], t["reviewed"], b["accepted"], b["reviewed"])
    p5 = not_lower(t["p5_valid"], t["p5_total"], b["p5_valid"], b["p5_total"])
    why = (f"finished+valid per day: baseline {per['baseline']:.1f}, treatment {per['treatment']:.1f}; "
           f"accepted {t['accepted']}/{t['reviewed']} vs {b['accepted']}/{b['reviewed']}; "
           f"P5 valid {t['p5_valid']}/{t['p5_total']} vs {b['p5_valid']}/{b['p5_total']}")
    return {"verdict": "holds" if throughput and acc and p5 else "fails", "why": why}
