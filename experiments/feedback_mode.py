"""K119/K101/K91: pure design-B feedback-mode rule."""
PLAN = ("Pre-registered design-B rule (K91/K101): adopt B only if (1) the 5-cut look-ahead check flags a copy-k_i "
        "control at every item and an even-items-only control in all 20 seeded runs, (2) it flags the honest "
        "online-logreg in none, and (3) online-logreg scored under the mode on the drift test split is within "
        "0.011 of K89's 0.915 (n=2000, 1 SE). Missing required fields are invalid.")

K89 = 0.915
SE = 0.011


def _first(r, *names):
    for n in names:
        if n in r:
            return r[n]
    return None


def _flagged(v):
    if isinstance(v, bool):
        return v
    if isinstance(v, (int, float)):
        return v > 0
    return bool(v)


def _all(v, total):
    if isinstance(v, bool):
        return v
    if isinstance(v, (int, float)):
        return v >= total if total is not None else v > 0
    return bool(v)


def rule(result):
    if not isinstance(result, dict):
        return {"verdict": "invalid", "why": "missing required field(s): result is not a dict"}
    copy = _first(result, "copy_ki_flagged", "copy_ki_all_flagged", "copy_ki_at_every_item",
                  "copy_ki_flagged_items", "copy_ki_every_item", "copy_ki_every_item_flagged",
                  "copy_ki_all", "copy_ki")
    even = _first(result, "even_items_flagged", "even_items_all_runs", "even_items_only_flagged",
                  "even_items_flagged_runs", "even_items_all_20_runs", "even_items_20",
                  "even_items_all", "even_items")
    honest = _first(result, "honest_flagged", "honest_online_logreg_flagged", "honest_flagged_items",
                    "honest_flagged_runs", "honest_flagged_runs_count", "honest_online_logreg",
                    "honest")
    score = _first(result, "score", "online_logreg_score", "mode_score", "online", "online_logreg")
    if copy is None or even is None or honest is None or score is None:
        return {"verdict": "invalid", "why": "missing required field(s): copy_ki_flagged, even_items_flagged, honest_flagged, score"}
    items = result.get("items", result.get("n_items", result.get("test_items", result.get("n"))))
    runs = result.get("runs", result.get("seeded_runs", result.get("n_runs", 20)))
    if not (_all(copy, items) and _all(even, runs)):
        return {"verdict": "fails", "why": "design A (lockstep): look-ahead did not flag the copy-k_i and even-items-only controls"}
    if _flagged(honest):
        return {"verdict": "fails", "why": "design A (lockstep): look-ahead flagged the honest online-logreg"}
    try:
        score = float(score)
    except (TypeError, ValueError):
        return {"verdict": "invalid", "why": "score is not a number"}
    if abs(score - K89) <= SE:
        return {"verdict": "holds", "why": f"controls flagged, honest not flagged, score {score} within {SE} of {K89}"}
    return {"verdict": "fails", "why": "keep mode, investigate runner/candidate gap"}


def run():
    return {}
