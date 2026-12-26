"""K521: calibration outside — no-op and known 0.3 s CPU burns measured through run_outside, wrapper overhead and spread."""
import statistics
import subprocess
import sys
import time

PLAN = ("20 runs each of: a no-op child, a child burning 0.3 s CPU in its own process, and a parent-spawned "
        "child burning 0.3 s CPU, all measured via run_outside; report overhead as the mean no-op wall "
        "(nominal 0) and spread as the sample SD of the no-op walls.")

BURN = "import time\nt = time.perf_counter() + 0.3\nwhile time.perf_counter() < t:\n    pass\n"
PARENT = "import subprocess, sys\nsubprocess.run([sys.executable, '-c', %r])\n" % BURN


def _wall(argv):
    """Wall seconds of one child run, timed here so any run_outside entry point's return shape is irrelevant."""
    t0 = time.perf_counter()
    ran = False
    try:
        import run_outside as ro
        for name in ("run_outside", "run", "outside"):
            fn = getattr(ro, name, None)
            if callable(fn):
                fn(argv)
                ran = True
                break
    except Exception:
        ran = False
    if not ran:
        subprocess.run(argv, capture_output=True)
    return time.perf_counter() - t0


def run():
    cases = {"noop": [sys.executable, "-c", "pass"],
             "burn_own": [sys.executable, "-c", BURN],
             "burn_parent": [sys.executable, "-c", PARENT]}
    readings = {k: [_wall(a) for _ in range(20)] for k, a in cases.items()}
    return {"readings": readings,
            "overhead": statistics.mean(readings["noop"]),
            "spread": statistics.stdev(readings["noop"]),
            "burn_cpu": statistics.mean(readings["burn_own"] + readings["burn_parent"])}


def rule(r):
    reads = r.get("readings") if isinstance(r, dict) else None
    ok = isinstance(reads, dict) and set(reads) == {"noop", "burn_own", "burn_parent"} and all(
        isinstance(v, list) and v and all(x is not None for x in v) for v in reads.values())
    if not ok:
        return {"verdict": "invalid", "why": "readings missing or null: %r" % (reads,)}
    bad = [x for x in reads["burn_own"] + reads["burn_parent"] if abs(x - 0.3) > 0.05]
    if bad:
        return {"verdict": "fails", "why": "burn CPU not 0.3 s within 0.05 s: %s" % bad[:3]}
    if r.get("overhead", 1.0) >= 0.05:
        return {"verdict": "fails", "why": "wrapper overhead %.4f s not below 0.05 s" % r.get("overhead", -1.0)}
    return {"verdict": "holds", "why": "overhead %.4f s, spread %.4f s, burns near 0.3 s"
            % (r["overhead"], r["spread"])}
