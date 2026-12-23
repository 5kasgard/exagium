"""P42 step 3a: experiment skeleton for the fixed grow/prune rule (no verdict yet)."""

PLAN = ("Rank the scored kinds by grow_order from worker/aim_rule.py, and check that the top-ranked kind is the one "
        "with the highest expected results per free-compute hour, using only data that exist in aim_scores. "
        "The rule is not yet completed, so rule() returns invalid.")


def run():
    import os, sys
    here = os.path.dirname(os.path.abspath(__file__))
    sys.path.insert(0, here)
    sys.path.insert(0, os.path.join(os.path.dirname(here), "worker"))
    import aim_rule  # noqa: E402
    import aim_scores  # noqa: E402
    scores = aim_scores.run()
    kinds = []
    for name, v in scores.items():
        cost = v.get("card_cost")
        numeric = isinstance(cost, (int, float)) and not isinstance(cost, bool)
        rate = v["record"] / cost if numeric and cost > 0 else 0
        kinds.append({"name": name, "measured_per_hour": rate})
    return {"ranked": [k["name"] for k in aim_rule.grow_order(kinds)]}


def rule(result):
    return {"verdict": "invalid", "why": "rule not yet completed"}
