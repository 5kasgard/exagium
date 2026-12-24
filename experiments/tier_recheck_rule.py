import os, json

PLAN = "K408 test in words: 40 tier decisions made after 2026-12-23, each labelled as should land or should not by a reader other than the item's author; compare today's text asked once against today's text asked two of three times, and the facts text asked once; adopt a variant only if it agrees with the reading in at least 4 more of the 40 than today's text once, and approves at most 1 more decision that should not land."

LABELS_PATH = os.path.join(os.path.dirname(__file__), "tier_recheck_labels.json")


def run():
    if not os.path.exists(LABELS_PATH):
        return {"labelled": 0, "rows": []}
    with open(LABELS_PATH) as f:
        rows = json.load(f)
    return {"labelled": len(rows), "rows": rows}


def rule(result):
    rows = result.get("rows", [])
    labelled = result.get("labelled", 0)
    if labelled < 40 or len(rows) != labelled:
        return {"verdict": "invalid", "why": f"pending: need 40 labelled rows, have {labelled}"}   # worker/drain.py starts it again weekly
    required = {"id", "should_land", "today_once", "two_of_three", "facts_once"}
    for i, row in enumerate(rows):
        if not isinstance(row, dict) or set(row.keys()) != required:
            return {"verdict": "invalid", "why": f"row {i} malformed"}
        for k in required:
            if k != "id" and not isinstance(row[k], bool):
                return {"verdict": "invalid", "why": f"row {i} key {k} not bool"}
    arms = {k: {"agree": 0, "false": 0} for k in ("today_once", "two_of_three", "facts_once")}
    for row in rows:
        s = row["should_land"]
        for arm in arms:
            a = row[arm]
            if a == s:
                arms[arm]["agree"] += 1
            if a and not s:
                arms[arm]["false"] += 1
    base_a, base_f = arms["today_once"]["agree"], arms["today_once"]["false"]
    best = None
    for arm in ("two_of_three", "facts_once"):
        da, df = arms[arm]["agree"] - base_a, arms[arm]["false"] - base_f
        if da >= 4 and df <= 1:
            if best is None or da > best[1] or (da == best[1] and df < best[2]):
                best = (arm, da, df, arms[arm]["agree"], arms[arm]["false"])
    if best:
        arm, da, df, a, f = best
        return {"verdict": "holds", "why": f"{arm} meets adoption rule: agree={a} (diff +{da}), false={f} (diff {df:+d})"}
    return {"verdict": "fails", "why": f"today_once agree={base_a} false={base_f}; two_of_three agree={arms['two_of_three']['agree']} false={arms['two_of_three']['false']}; facts_once agree={arms['facts_once']['agree']} false={arms['facts_once']['false']}"}
