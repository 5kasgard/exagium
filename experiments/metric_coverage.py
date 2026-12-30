"""Experiment (K638): which of the queue P9 process measures does worker/digest.py compute as a named function?

Static check only: worker/digest.py is parsed with ast, never imported and no file beyond it is read. Each
measure is mapped to the function that would define it; a measure counts as present only when that exact
function is defined at the top level of digest.py today, so a measure computed as text inside another
function (spot-check acceptance lives in a string of metrics()) counts as missing, as the item asks.
"""
import ast
import os

HERE = os.path.dirname(os.path.abspath(__file__))
DIGEST = os.path.join(os.path.dirname(HERE), "worker", "digest.py")

# measure (as named in the item) -> the function that defines it in worker/digest.py, verified against
# the file's parsed top-level functions at run() time, not assumed
MEASURES = {
    "valid rate": "valid_rate",
    "spot-check acceptance": "spot_check_acceptance",
    "claim conflicts": "claim_conflicts",
    "budget used vs wasted": "budget_used_vs_wasted",
    "time per item": "time_per_item",
    "reverts": "reverts",
    "cost per accepted item per pool": "cost_per_accepted",
    "Claude tokens per landed item": "claude_tokens_per_landed",
    "no-human trend": "no_human_trend",
    "owner-minutes per finding": "owner_minutes_per_finding",
}

PLAN = (
    "Parse worker/digest.py with ast (no import, no network) and collect its top-level function names. "
    "Each P9 measure named in the item maps to the function that would define it; a measure is present "
    "only if that function is defined in digest.py today. Holds when no measure is missing; fails listing "
    "the missing measure names; invalid when digest.py cannot be read or parsed."
)


def run():
    try:
        with open(DIGEST, encoding="utf-8") as f:
            tree = ast.parse(f.read())
    except (OSError, SyntaxError) as e:
        return {"error": f"cannot parse {DIGEST}: {e}"}
    names = {n.name for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}
    return {"functions": sorted(names),
            "present": sorted(m for m, f in MEASURES.items() if f in names),
            "missing": sorted(m for m, f in MEASURES.items() if f not in names)}


def rule(result):
    if "error" in result:
        return {"verdict": "invalid", "why": result["error"]}
    missing = result.get("missing") or []
    if missing:
        return {"verdict": "fails", "why": "no defined function in worker/digest.py for: " + ", ".join(missing)}
    return {"verdict": "holds", "why": "every named P9 measure has a defined function in worker/digest.py"}
