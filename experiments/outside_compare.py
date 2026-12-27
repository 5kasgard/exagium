"""K547: draft comparison of outside measurements with the no-op child's own self-report. Rule stubbed; not a result."""
import json, os, sys, tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import run_outside  # noqa: E402

PLAN = ("On N=5 no-op runs of experiments/outside_calibrate.py's no-op child, measure each from outside with run_outside.measure "
        "and read the self-report written beside verdict.json; report the share of runs where run_outside.agree is True, "
        "the count of None readings by reason, and the outside wall and CPU per run.")
N = 5
CHILD = [sys.executable, "-I", os.path.join(HERE, "outside_calibrate.py")]   # ASSUMED invocation of the no-op child
TIMEOUT_S = 30


def _self_report(d):
    """(parsed self-report beside verdict.json, None) or (None, reason it could not be read)."""
    try:
        with open(os.path.join(d, "verdict.json")) as f:
            return json.load(f), None
    except FileNotFoundError:
        return None, "no self-report beside verdict.json"
    except (OSError, ValueError) as e:
        return None, f"self-report unreadable: {type(e).__name__}"


def run():
    agree = getattr(run_outside, "agree", None)
    runs, missing = [], {}
    for _ in range(N):
        with tempfile.TemporaryDirectory() as d:
            m = run_outside.measure(CHILD + [d], TIMEOUT_S)
            rep, why = _self_report(d)
        reasons = dict(m.get("reasons") or {})
        if m.get("wall_s") is None:
            reasons.setdefault("wall_s", "no reading")
        cpu = None
        if m.get("user_s") is not None and m.get("sys_s") is not None:
            cpu = round(m["user_s"] + m["sys_s"], 6)
        if agree is None:
            ok, why = None, "run_outside.agree not defined"
        elif rep is None:
            ok = None
        else:
            ok = bool(agree(m, rep))
        for field, reason in (("agree", why if ok is None else None), ("cpu_s", None if cpu is not None else reasons.get("user_s", "no reading"))):
            if reason is not None:
                missing[f"{field}: {reason}"] = missing.get(f"{field}: {reason}", 0) + 1
        for field, reason in reasons.items():
            if m.get(field) is None:
                missing[f"{field}: {reason}"] = missing.get(f"{field}: {reason}", 0) + 1
        runs.append({"wall_s": m.get("wall_s"), "cpu_s": cpu, "agree": ok})
    agreed = [r["agree"] for r in runs if r["agree"] is not None]
    return {"n": N, "runs": runs, "agree_true_share": (sum(agreed) / len(agreed)) if agreed else None,
            "missing": missing}


def rule(r):
    return {"verdict": "invalid", "why": "rule not yet fixed"}
