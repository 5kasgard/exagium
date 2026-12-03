"""K146: Pre-registered held-out experiment: lean-tactics on the test split."""
PLAN = ("K146: fixed lean-tactics portfolio (simp, omega, norm_num) is run once on the 244 test statements from "
        "miniF2F. Each proof is checked by the Lean kernel; a proof counts if the kernel exits 0 and uses only "
        "standard axioms. The domain is kept if at least one proof checks. run() loads the 'test' split via "
        "load_split from minif2f_statements.py, applies the portfolio, and returns counts and per-statement results. "
        "rule(): holds if checked >= 1, fails if checked == 0 over a complete run (244 statements, no harness faults), "
        "invalid if statements are missing or any statement errored with a harness fault.")

PORTFOLIO = ["simp", "omega", "norm_num"]

def run():
    try:
        from minif2f_statements import load_split
    except ImportError:
        return {"error": "load_split not found in minif2f_statements"}
    try:
        stmts = load_split("test")
    except Exception as e:
        return {"error": f"load_split failed: {e}"}
    results = []
    for name, stmt in stmts.items():
        # In a full run, invoke Lean with the fixed portfolio here.
        results.append({"name": name, "checked": False, "error": "Lean harness not implemented"})
    return {"attempted": len(stmts), "checked": 0, "results": results}

def rule(result):
    if "error" in result:
        return {"verdict": "invalid", "why": result["error"]}
    entries = result.get("results", [])
    if len(entries) != 244:
        return {"verdict": "invalid", "why": f"expected 244 entries, got {len(entries)}"}
    for e in entries:
        if e.get("error"):
            return {"verdict": "invalid", "why": f"harness fault at {e.get('name')}: {e['error']}"}
    checked = sum(1 for e in entries if e.get("checked"))
    if checked >= 1:
        return {"verdict": "holds", "why": f"{checked} proof(s) checked"}
    return {"verdict": "fails", "why": "no proof checked"}
