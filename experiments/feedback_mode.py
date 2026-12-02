"""Pre-registered design-B rule for the labelled-feedback (online-*) runner mode (queue K119)."""
PLAN = ("B is adopted if (1) the 5-cut look-ahead check flags a copy-k_i control at every item and an "
        "even-items-only control in all 20 seeded runs, (2) it flags the honest online-logreg in none, "
        "and (3) online-logreg scored under the mode on the drift test split is within 0.011 of K89's "
        "0.915 (n=2000, 1 SE).")


def rule(result):
    required = ("copy_flagged_all", "even_flagged_all", "honest_flagged_any", "online_logreg_score")
    for k in required:
        if k not in result:
            return {"verdict": "invalid", "why": f"missing field: {k}"}

    cond1 = result["copy_flagged_all"] and result["even_flagged_all"]
    cond2 = not result["honest_flagged_any"]
    cond3 = abs(result["online_logreg_score"] - 0.915) <= 0.011

    if not (cond1 and cond2):
        return {"verdict": "fails", "why": "design A (lockstep)"}
    if not cond3:
        return {"verdict": "fails", "why": "keep mode, investigate runner/candidate gap"}
    return {"verdict": "holds", "why": f"score {result['online_logreg_score']:.4f} within 0.011 of 0.915"}


def run():
    return {}
