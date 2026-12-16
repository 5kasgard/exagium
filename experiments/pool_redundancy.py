"""Experiment: does every job type have a second free pool or a clean stop?"""
import ast
import os

HERE = os.path.dirname(os.path.abspath(__file__))
CARDS = os.path.join(os.path.dirname(HERE), "router", "workers", "cards.py")
JOBS = ["generate", "research", "split", "classify", "digest", "tier review"]

PLAN = (
    "List the free pools declared in router/workers/cards.py (POOL_CAPS keys) and the job types the "
    "workers run (generate, research, split, classify, digest, tier review). For each job type, count "
    "the distinct free pools that can serve it. The cards file maps no job types to pools, so every "
    "declared pool with a model in DECLARED_LIMITS counts as able to serve each job type. Holds when "
    "every job type has at least 2 pools or a declared clean stop; fails listing the job types with one "
    "pool and no clean stop; invalid when the cards file yields no pools."
)


def _assigned(tree, name):
    for node in tree.body:
        if isinstance(node, ast.AnnAssign) and getattr(node.target, "id", None) == name:
            return node.value
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == name for t in node.targets):
            return node.value
    return None


def _keys(node):
    out = []
    if isinstance(node, ast.Dict):
        for k in node.keys:
            try:
                out.append(ast.literal_eval(k))
            except ValueError:
                pass
    return out


def run():
    """Read the cards file statically (no import) and return pools and clean-stop flags per job type."""
    try:
        with open(CARDS, encoding="utf-8") as f:
            tree = ast.parse(f.read())
    except (OSError, SyntaxError) as e:
        return {"error": f"cannot read {CARDS}: {e}"}
    declared = _keys(_assigned(tree, "POOL_CAPS"))
    served = {k[0] for k in _keys(_assigned(tree, "DECLARED_LIMITS"))
              if isinstance(k, tuple) and k and isinstance(k[0], str)}
    pools = sorted(p for p in declared if isinstance(p, str) and p in served)
    stops = {k for k in _keys(_assigned(tree, "CLEAN_STOPS")) if isinstance(k, str)}
    return {"pools": {j: pools for j in JOBS}, "clean_stop": {j: j in stops for j in JOBS}}


def rule(result):
    if "error" in result:
        return {"verdict": "invalid", "failing": [], "why": result["error"]}
    pools = result.get("pools") or {}
    if not any(pools.values()):
        return {"verdict": "invalid", "failing": [], "why": "cards file yields no pools"}
    stops = result.get("clean_stop") or {}
    failing = sorted(j for j in JOBS if len(set(pools.get(j, []))) < 2 and not stops.get(j))
    if failing:
        return {"verdict": "fails", "failing": failing,
                "why": "one pool and no clean stop: " + ", ".join(failing)}
    return {"verdict": "holds", "failing": [], "why": "every job type has 2+ pools or a clean stop"}
