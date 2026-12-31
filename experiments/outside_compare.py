"""Agreement between a run's own telemetry (run_one.Telemetry) and the outside measurement of the same run (run_outside.measure).
agree() is a pure function; no experiment is run from here (K559)."""
from statistics import median
import json
import os
import run_outside

HERE = os.path.dirname(os.path.abspath(__file__))

PLAN = ("Per run: the self-report's run()-only CPU must be at most the outside process tree's user+sys CPU plus calibrated overhead, "
        "and its wall time at most the outside wall time. Null with a reason where either side is unreadable. "
        "Adoption rule (K570): invalid below 20 pairs; fails if any missing reading has no reason or the calibrated "
        "wrapper overhead is not below 1% of 180 s (1.8 s); holds otherwise.")
SELF_KEYS = ("wall_s", "self_cpu_user_s", "self_cpu_system_s")   # run_one.Telemetry.FIELDS, checked in test_experiments.py
OUT_KEYS = ("wall_s", "user_s", "sys_s")                        # run_outside.measure()


def _num(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and x == x and x >= 0


def agree(self_rec, outside_rec, overhead_s):
    """(True | False | None, reason). None, never 0, when a reading is missing."""
    for name, rec, keys in (("self-report", self_rec, SELF_KEYS), ("outside", outside_rec, OUT_KEYS)):
        for k in keys:
            if not _num(rec.get(k)):
                return None, f"{name} {k} unreadable: {rec.get(k)!r}"
    if not _num(overhead_s):
        return None, f"overhead unknown: {overhead_s!r}"
    self_cpu = self_rec["self_cpu_user_s"] + self_rec["self_cpu_system_s"]
    out_cpu = outside_rec["user_s"] + outside_rec["sys_s"]
    if self_cpu > out_cpu + overhead_s:
        return False, f"self-report CPU {self_cpu} s is above outside CPU {out_cpu} s plus overhead {overhead_s} s"
    if self_rec["wall_s"] > outside_rec["wall_s"]:
        return False, f"self-report wall {self_rec['wall_s']} s is above outside wall {outside_rec['wall_s']} s"
    return True, "self-report agrees with the outside measurement"


def self_report(out_dir):
    """Read verdict.json from out_dir and return the run()-only telemetry fields (SELF_KEYS).
    Returns a dict with each field's value (float) or None, plus an "unavailable" dict mapping
    each unreadable field to its reason. Never returns 0 for a missing reading."""
    verdict_path = os.path.join(out_dir, "verdict.json")
    result = {}
    unavailable = {}
    if not os.path.exists(verdict_path):
        for k in SELF_KEYS:
            result[k] = None
            unavailable[k] = "verdict.json not found"
        return {**result, "unavailable": unavailable}
    try:
        with open(verdict_path) as f:
            verdict = json.load(f)
    except (json.JSONDecodeError, OSError) as e:
        for k in SELF_KEYS:
            result[k] = None
            unavailable[k] = f"cannot read verdict.json: {type(e).__name__}"
        return {**result, "unavailable": unavailable}
    telemetry = verdict.get("telemetry")
    if not isinstance(telemetry, dict):
        for k in SELF_KEYS:
            result[k] = None
            unavailable[k] = "telemetry not a dict"
        return {**result, "unavailable": unavailable}
    for k in SELF_KEYS:
        if k in telemetry and _num(telemetry[k]):
            result[k] = telemetry[k]
        else:
            result[k] = None
            reason = (telemetry.get("unavailable") or {}).get(k)
            if reason:
                unavailable[k] = reason
            else:
                unavailable[k] = f"missing or non-numeric: {telemetry.get(k)!r}"
    return {**result, "unavailable": unavailable}


def _missing(rec, keys):
    """Count of unreadable readings by the reason each carries; a null without a reason is its own bucket, never 0."""
    counts = {}
    reasons = rec.get("reasons") or {}
    for k in keys:
        if not _num(rec.get(k)):
            why = reasons.get(k) or "<no reason>"
            counts[why] = counts.get(why, 0) + 1
    return counts


def pair_runs(outside_recs, self_recs):
    """Pure: pair records by run index, judge each with agree(), and return the per-pair results, the
    agreement share (None with no pairs) and missingness counts by reason for each side. A missing
    reading stays null, never 0."""
    pairs, agreed = [], 0
    for o, s in zip(outside_recs, self_recs):
        ok, why = agree(s or {}, o or {}, 0.0)
        pairs.append({"agree": ok, "why": why})
        if ok is True:
            agreed += 1
    missing = {"self": {}, "outside": {}}
    for name, recs, keys in (("self", self_recs, SELF_KEYS), ("outside", outside_recs, OUT_KEYS)):
        for rec in recs:
            for why, n in _missing(rec or {}, keys).items():
                missing[name][why] = missing[name].get(why, 0) + n
    return {"pairs": pairs, "agree_share": (agreed / len(pairs)) if pairs else None, "missing": missing}

MIN_PAIRS = 20
OVERHEAD_LIMIT_S = 0.01 * 180   # 1% of the 180 s run: 1.8 s
NOT_BUILT = "telemetry-off runner not built"


BARE_ARGV = ["python3", "-I", "-c", "pass"]
WRAPPED = ("import subprocess, sys\nsys.path.insert(0, %r)\nimport run_one\n"
           "t = run_one.Telemetry()\nt.start()\nsubprocess.run(%r)\nt.stop('returned')\n")


def _arm(argv, n):
    """(walls, median of the n outside wall_s readings); the median is None unless every reading is numeric."""
    walls = [run_outside.measure(argv, 30)["wall_s"] for _ in range(n)]
    ok = [w for w in walls if _num(w)]
    return walls, (median(ok) if len(ok) == n else None)


def run(n=20, bare_argv=BARE_ARGV):
    bare_argv = list(bare_argv)
    off, off_med = _arm(bare_argv, n)
    on, on_med = _arm(["python3", "-I", "-c", WRAPPED % (HERE, bare_argv)], n)
    if off_med is None or on_med is None:
        effect, cost, reason = None, None, "an outside wall_s reading was unreadable in one arm"
    else:
        effect = round(on_med - off_med, 6)
        cost = round(sum(b - a for a, b in zip(off, on)) / n, 6)
        reason = None
    return {"experiment": "outside_compare", "pairs": [],
            "calibration": None, "calibration_reason": "no calibration record attached to this result",
            "telemetry_off_median_s": off_med, "telemetry_on_median_s": on_med,
            "observer_effect": effect, "observer_effect_reason": reason,
            "cost_per_run": cost, "cost_per_run_reason": reason}


def rule(r):
    """Decide on the pairs given: nulls are never read as 0, and a missing reading with no reason fails."""
    pairs = r.get("pairs") or []
    if len(pairs) < MIN_PAIRS:
        return {"verdict": "invalid", "why": f"{len(pairs)} pairs; {MIN_PAIRS} needed"}
    judged = pair_runs([p.get("outside") or {} for p in pairs], [p.get("self") or {} for p in pairs])
    share = judged["agree_share"]
    for i, pair in enumerate(pairs):
        for name, keys in (("self", SELF_KEYS), ("outside", OUT_KEYS)):
            rec = pair.get(name) or {}
            for k in keys:
                why = (rec.get("reasons") or {}).get(k) or (pair.get("reasons") or {}).get(k)
                if not _num(rec.get(k)) and not why:
                    return {"verdict": "fails", "why": f"pair {i}: {name} {k} is missing with no reason"}
    overhead = (r.get("calibration") or {}).get("overhead_wall_s_p50")
    if not _num(overhead):
        return {"verdict": "fails", "why": f"overhead unknown: {r.get('calibration_reason') or 'no calibration record'}"}
    if overhead >= OVERHEAD_LIMIT_S:
        return {"verdict": "fails", "why": f"overhead {overhead} s is not below {OVERHEAD_LIMIT_S} s (1% of 180 s)"}
    extra = ""
    if "observer_effect" in r:
        obs, off = r["observer_effect"], r.get("telemetry_off_median_s")
        if not _num(obs) or not _num(off) or not off:
            return {"verdict": "fails", "why": f"observer effect unknown: {r.get('observer_effect_reason')!r}"}
        if obs >= 0.01 * off:
            return {"verdict": "fails", "why": f"observer effect {obs} s is at or above 1% of the telemetry-off median {off} s"}
        extra = (f"; observer effect {obs} s ({100 * obs / off:.2f}% of telemetry-off median {off} s); "
                 f"added cost per run {r.get('cost_per_run')} s")
    return {"verdict": "holds", "why": f"{len(pairs)} pairs; agreement share {share}; every missing reading explained; "
                                        f"overhead {overhead} s is below {OVERHEAD_LIMIT_S} s" + extra}
