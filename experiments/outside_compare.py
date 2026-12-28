"""Agreement between a run's own telemetry (run_one.Telemetry) and the outside measurement of the same run (run_outside.measure).
agree() is a pure function; no experiment is run from here (K559)."""

import json, os, shutil, tempfile
import outside_calibrate, run_outside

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


def self_report(outdir):
    """The child's own Telemetry from outdir/telemetry.json; nulls with a reason when it is not readable."""
    try:
        with open(os.path.join(outdir, "telemetry.json")) as f:
            t = json.load(f)
    except (OSError, ValueError) as e:
        why = f"no readable telemetry.json: {type(e).__name__}"
        return dict({k: None for k in SELF_KEYS}, reasons={k: why for k in SELF_KEYS})
    return dict({k: t.get(k) for k in SELF_KEYS}, reasons={})


def run(n=MIN_PAIRS):
    """n pairs: the no-op child of outside_calibrate measured from outside, and its own self-report.
    The out dir is passed as an extra argv item; the no-op child ignores it."""
    argv = ["python3", "-I", "-c", outside_calibrate.SCRIPTS["noop"]]
    outs, selfs = [], []
    for _ in range(n):
        d = tempfile.mkdtemp()
        try:
            outs.append(run_outside.measure(argv + [d], 30))
            selfs.append(self_report(d))
        finally:
            shutil.rmtree(d, ignore_errors=True)
    judged = pair_runs(outs, selfs)
    pairs = [dict(p, outside=o, self=s) for p, o, s in zip(judged["pairs"], outs, selfs)]
    return {"experiment": "outside_compare", "pairs": pairs, "n": n,
            "calibration": None, "calibration_reason": "no calibration record attached to this result",
            "observer_effect": None, "observer_effect_reason": NOT_BUILT,
            "cost_per_run": None, "cost_per_run_reason": NOT_BUILT}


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
    return {"verdict": "holds", "why": f"{len(pairs)} pairs; agreement share {share}; every missing reading explained; "
                                        f"overhead {overhead} s is below {OVERHEAD_LIMIT_S} s"}
