"""Splitter hold follow-up: does the 1-day hold (worker/split.py RETRY_DAYS, 2026-12-30) still yield gated sub-items?

The revert rule fixed in worker/split.py's comment before the change ran. Read-only; reuses splitter_hold_replay's replay.
"""
import os, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import splitter_hold_replay as R  # noqa: E402

FIRST_DAYS = 7      # re-asks made in the first 7 days after the change are counted
READ_AT_DAYS = 10   # and read on day 10, so their sub-items have had 3 days to reach the gate
MIN_N = 15
REVERT_BELOW = 0.20
BASELINE = "55 of 190 re-asks before the change (0.29), K646 run 52676343777"
MARK = "RETRY_DAYS = 1"

PLAN = ("worker/split.py's hold after 'nothing worker-sized' went from 7 days to 1 on the commit that first set '"
        + MARK + "'. Over the splitter re-asks made in the first 7 days after that commit (experiments/splitter_hold_replay.py's "
        "pairs, any gap), read on day 10: the share whose sub-items passed the gate (a run 'accept'). Rule: invalid with why "
        "'pending: ...' before day 10 or if the change is not on main; invalid if fewer than 15 such re-asks; fails (revert to "
        "7 days) if the share is below 0.20; holds otherwise. Baseline: " + BASELINE + ".")


def changed_at(rev="HEAD"):
    """Unix time of the first commit on main whose worker/split.py sets the 1-day hold, or None."""
    out = subprocess.run(["git", "-C", R.ROOT, "log", "--reverse", "--format=%ct", "-S", MARK, rev, "--", R.SPLITTER],
                         capture_output=True, text=True).stdout.split()
    return int(out[0]) if out else None


def run(result=None, t0=None, now=None):
    t0 = changed_at() if t0 is None else t0
    now = time.time() if now is None else now
    if t0 is None:
        return {"changed_at": None}
    r = R.run() if result is None else result
    rows = [p for p in r["pairs"] if t0 <= p["at"] < t0 + FIRST_DAYS * 86400]
    n, g = len(rows), sum(p["passed_gate"] for p in rows)
    return {"changed_at": t0, "days_since": round((now - t0) / 86400, 2), "n": n, "passed_gate": g,
            "share": round(g / n, 3) if n else None, "yielded": sum(p["yielded"] for p in rows)}


def rule(r):
    if r.get("changed_at") is None:
        return {"verdict": "invalid", "why": "pending: the 1-day hold is not on main"}
    if r["days_since"] < READ_AT_DAYS:
        return {"verdict": "invalid", "why": f"pending: day {r['days_since']} of {READ_AT_DAYS}"}
    if r["n"] < MIN_N:
        return {"verdict": "invalid", "why": f"only {r['n']} re-asks in the first {FIRST_DAYS} days (need {MIN_N})"}
    say = f"{r['passed_gate']} of {r['n']} re-asks passed the gate ({r['share']}); baseline {BASELINE}"
    if r["share"] < REVERT_BELOW:
        return {"verdict": "fails", "why": f"revert to 7 days: {say}"}
    return {"verdict": "holds", "why": f"keep 1 day: {say}"}
