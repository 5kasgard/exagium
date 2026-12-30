"""Experiment: list which of the P9 process metrics the digest does not yet compute"""
import ast, os
HERE = os.path.dirname(os.path.abspath(__file__))
DIGEST = os.path.join(os.path.dirname(HERE), "worker", "digest.py")

PLAN = "Static check: parse worker/digest.py with ast and list which of the named P9 measures have a defined function. The measures are: valid rate, spot-check acceptance, claim conflicts, budget used vs wasted, time per item, reverts, cost per accepted item per pool, Claude tokens per landed item, no-human trend, owner-minutes per finding. Returns dict with 'present' and 'missing' lists."

P9 = ["valid rate","spot-check acceptance","claim conflicts","budget used vs wasted","time per item","reverts","cost per accepted item per pool","Claude tokens per landed item","no-human trend","owner-minutes per finding"]
MAP = {"valid rate":[],"spot-check acceptance":[],"claim conflicts":["metrics"],"budget used vs wasted":["loop_metrics"],"time per item":[],"reverts":[],"cost per accepted item per pool":["cost_per_accepted"],"Claude tokens per landed item":["claude_tokens_per_landed"],"no-human trend":["no_human_trend"],"owner-minutes per finding":[]}

def run():
    try:
        with open(DIGEST) as f: tree = ast.parse(f.read())
    except (OSError, SyntaxError) as e: return {"error": f"cannot parse {DIGEST}: {e}"}
    fns = {n.name for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}
    pres, miss = [], []
    for m in P9:
        (pres if any(fn in fns for fn in MAP.get(m, [])) else miss).append(m)
    return {"present": pres, "missing": miss}

def rule(r):
    if "error" in r: return {"verdict": "invalid", "why": r["error"]}
    miss = r.get("missing", [])
    return {"verdict": "holds" if not miss else "fails", "why": "all P9 metrics have defined functions" if not miss else ", ".join(miss)}
