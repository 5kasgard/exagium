"""Agreement between a run's own telemetry (run_one.Telemetry) and the outside measurement of the same run (run_outside.measure).
agree() is a pure function; no experiment is run from here (K559)."""
from collections import Counter
from statistics import median
import outside_calibrate, run_outside   # the no-op child and its argv come from outside_calibrate.py

PLAN = ("Per run: the self-report's run()-only CPU must be at most the outside process tree's user+sys CPU plus calibrated overhead, "
        "and its wall time at most the outside wall time. Null with a reason where either side is unreadable.")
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


NOOP_ARGV = ["python3", "-I", "-c", outside_calibrate.SCRIPTS["noop"]]   # copied from outside_calibrate.run(), not guessed


def _num_pair(a, b):
    return _num(a) and _num(b)


def run():
    rs = [run_outside.measure(list(NOOP_ARGV), 30) for _ in range(20)]
    cpus = [r["user_s"] + r["sys_s"] for r in rs if _num_pair(r.get("user_s"), r.get("sys_s"))]
    overhead = round(median(cpus), 4) if cpus else None   # the no-op child's own CPU: the wrapper's overhead
    pairs, agreed, both, missing = [], 0, 0, Counter()
    for r in rs:
        self_rec = r.get("telemetry") or {}   # the child writes no Telemetry itself; None if it is absent
        ok, why = agree(self_rec, r, overhead)
        pairs.append({"self": self_rec, "outside": r, "agree": ok, "why": why})
        if ok is None:
            missing[why] += 1
        else:
            both += 1
            agreed += (ok is True)
    return {"runs": len(rs), "pairs": pairs, "both_readings": both, "agree": agreed,
            "agreement_share": agreed / both if both else None, "missing_by_reason": dict(missing)}


def rule(r):
    return {"verdict": "invalid", "why": "not yet measured"}
