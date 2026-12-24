"""P42 step 3a: experiment skeleton for the fixed grow/prune rule. No verdict yet."""
import os, sys

PLAN = ("Rank the scored kinds by grow_order from worker/aim_rule.py and check that the top-ranked kind is the one "
        "with the highest expected results per free-compute hour, using only data that exist in aim_scores. "
        "rule() is a stub until that check is written.")


def run():
    """Kind names in the order grow_order gives them (JSON-able)."""
    here = os.path.dirname(os.path.abspath(__file__))
    sys.path.insert(0, here)
    sys.path.insert(0, os.path.join(os.path.dirname(here), "worker"))
    import aim_rule  # noqa: E402
    import aim_kinds  # noqa: E402
    ranked = aim_rule.grow_order(aim_kinds.run())
    return {"ranked": [k["name"] for k in ranked]}


def rule(result):
    return {"verdict": "invalid", "why": "rule not yet completed"}
