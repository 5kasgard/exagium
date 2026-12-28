"""Agreement between a run's own telemetry (run_one.Telemetry) and the outside measurement of the same run (run_outside.measure).
agree() is a pure function; no experiment is run from here (K559)."""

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


import json, os, tempfile
import run_outside
from outside_calibrate import SCRIPTS

CHILD = ["python3", "-I", "-c", SCRIPTS["noop"]]   # the same no-op child outside_calibrate.py measures
MIN_PAIRS = 20
OVERHEAD_LIMIT_S = 0.01 * 180   # 1% of the 180 s run: 1.8 s
NOT_BUILT = "telemetry-off runner not built"


def self_report(out_dir):
    """The child's self-report (telemetry.json in its out dir), or every field null with the reason."""
    path = os.path.join(out_dir, "telemetry.json")
    try:
        with open(path) as f:
            rec = json.load(f)
        if isinstance(rec, dict):
            return rec
        why = "self-report is not an object"
    except (OSError, ValueError) as e:
        why = f"no self-report at {path}: {type(e).__name__}"
    return {**{k: None for k in SELF_KEYS}, "reasons": {k: why for k in SELF_KEYS}}


def pair_runs(outside, self_rec):
    return {"self": self_rec, "outside": outside}


def run(n=MIN_PAIRS):
    pairs = []
    for _ in range(n):
        with tempfile.TemporaryDirectory() as out:
            outside = run_outside.measure(CHILD, 30)
            pairs.append(pair_runs(outside, self_report(out)))
    return {"experiment": "outside_compare", "pairs": pairs, "n": n,
            "calibration": None, "calibration_reason": "no calibration record attached to this result",
            "observer_effect": None, "observer_effect_reason": NOT_BUILT,
            "cost_per_run": None, "cost_per_run_reason": NOT_BUILT}


def rule(r):
    pairs = r.get("pairs") or []
    if len(pairs) < MIN_PAIRS:
        return {"verdict": "invalid", "why": f"{len(pairs)} pairs; {MIN_PAIRS} needed"}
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
    return {"verdict": "holds", "why": f"{len(pairs)} pairs; every missing reading explained; "
                                        f"overhead {overhead} s is below {OVERHEAD_LIMIT_S} s"}
