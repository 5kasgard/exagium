"""Agreement between a run's own telemetry (run_one.Telemetry) and the outside measurement of the same run (run_outside.measure).
agree() is a pure function; run() only pairs readings (K569), it adopts no verdict."""
import outside_calibrate
import run_one
import run_outside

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


_CAPTURE = {"wall_s": 0.01, "user_s": None, "sys_s": None,
            "reasons": {"user_s": "argv capture only, not measured", "sys_s": "argv capture only, not measured"}}


def _noop_argv():
    """The exact argv and timeout outside_calibrate.run() passes to run_outside.measure for its no-op child, captured
    from a run of outside_calibrate itself (never rebuilt from SCRIPTS here), plus its no-op overhead p50."""
    seen = []
    real = run_outside.measure

    def spy(argv, timeout):
        seen.append((argv, timeout))
        return dict(_CAPTURE)

    run_outside.measure = spy
    try:
        calib = outside_calibrate.run()
    finally:
        run_outside.measure = real
    return seen[0], calib["overhead_wall_s_p50"]


def run():
    """20 no-op children measured from outside with outside_calibrate's argv, each paired with the run_one.Telemetry
    readings for the same stretch (taken here around the same measure call, the fields run_one.py writes)."""
    (argv, timeout), overhead = _noop_argv()
    pairs, missing = [], {}
    for _ in range(20):
        clock = run_one.Telemetry()
        clock.start()
        outside = run_outside.measure(argv, timeout)
        spent = clock.stop("returned")
        self_rec = {f: spent[f] for f in SELF_KEYS}
        ok, why = agree(self_rec, outside, overhead)
        for side, rec, keys, whys in (("self-report", spent, SELF_KEYS, spent.get("unavailable") or {}),
                                      ("outside", outside, OUT_KEYS, outside.get("reasons") or {})):
            for k in keys:
                if rec.get(k) is None:
                    r = whys.get(k) or "no reason given"
                    missing.setdefault(side, {}).setdefault(r, 0)
                    missing[side][r] += 1
        pairs.append({"agree": ok, "why": why, "self": self_rec, "outside": {k: outside.get(k) for k in OUT_KEYS}})
    # the share is over pairs with both readings only: agree() gives None (never 0) when a reading is missing
    both = [p["agree"] for p in pairs if p["agree"] is not None]
    return {"plan": PLAN, "argv": argv, "timeout_s": timeout, "overhead_s": overhead, "runs": pairs,
            "n_both": len(both), "agree_share": round(sum(both) / len(both), 4) if both else None,
            "missing_by_reason": missing}


def rule(r):
    return {"verdict": "invalid", "why": "comparison not yet adopted"}
