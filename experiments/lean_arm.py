"""K131: is a Lean arm worth adding? Fixed pass rule; no measurement yet."""
SPLITS = ("valid", "test")
TOTAL = 244

PLAN = ("Question: K131 tests whether a Lean arm is worth adding. Method: on CI install elan; install a pinned "
        "Lean miniF2F variant together with its Mathlib; time the setup cold and again with actions/cache; record "
        "cache bytes. Then check each split's 244 statements with 'sorry' and record seconds per statement. Rule, "
        "fixed before measurement: invalid until measured and no value is None; fails if cached setup takes more "
        "than 10 minutes or either split compiles fewer than 200 statements; otherwise holds: the Lean arm is worth "
        "adding.")


def run():
    return {
        "measured": False,
        "setup_cold_min": None,
        "setup_cached_min": None,
        "cache_bytes": None,
        "valid": {"compiled": None, "total": TOTAL, "sec_per_statement": None},
        "test": {"compiled": None, "total": TOTAL, "sec_per_statement": None},
    }


def rule(result):
    if not result.get("measured"):
        return {"verdict": "invalid", "why": "not measured yet"}
    missing = [k for k in ("setup_cold_min", "setup_cached_min", "cache_bytes") if result.get(k) is None]
    for split in SPLITS:
        d = result.get(split) or {}
        for k in ("compiled", "sec_per_statement"):
            if d.get(k) is None:
                missing.append(f"{split}.{k}")
    if missing:
        return {"verdict": "invalid", "why": "measurement incomplete: " + ", ".join(missing)}
    bad = []
    if result["setup_cached_min"] > 10:
        bad.append(f"cached setup {result['setup_cached_min']} min > 10")
    for split in SPLITS:
        n = result[split]["compiled"]
        if n < 200:
            bad.append(f"{split} compiled {n} < 200")
    if bad:
        return {"verdict": "fails", "why": "; ".join(bad)}
    return {"verdict": "holds",
            "why": "cached setup <= 10 min and both splits compiled >= 200: the Lean arm is worth adding"}
