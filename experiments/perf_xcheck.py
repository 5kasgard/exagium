"""Cross-check perf's instruction count against cachegrind's Ir on one fixed workload.

perf writes its CSV counter lines to stderr, so parse_perf_stderr reads stderr.
"""
import importlib.util
import os
import shutil
import subprocess

PLAN = (
    "Read the instructions:u count from `perf stat -x, -e instructions:u` on a fixed workload "
    "and cross-check it against cachegrind's Ir on the same workload, within a stated band. "
    "Holds only if a readable PMU counts and the two agree; invalid if no PMU is readable."
)


def parse_perf_stderr(text):
    """Return the integer instructions:u count from perf's CSV line, or None if not counted/supported."""
    for line in text.splitlines():
        f = line.strip().split(",")
        if len(f) < 3 or "instructions:u" not in f[2]:
            continue
        if f[0].strip() in ("<not supported>", "<not counted>"):
            return None
        try:
            return int(f[0])
        except ValueError:
            return None
    return None


FIXED = ["python3", "-c", "s = 0\nfor i in range(1000000):\n    s += i"]


def _perf():
    if shutil.which("perf") is None:
        return None, "perf is not on PATH"
    try:
        p = subprocess.run(["perf", "stat", "-x,", "-e", "instructions:u", "--"] + FIXED,
                           capture_output=True, text=True, timeout=300)
    except (OSError, subprocess.SubprocessError) as e:
        return None, f"perf did not run: {e}"
    n = parse_perf_stderr(p.stderr)
    if n is None:
        return None, "instructions:u not readable from perf stderr (no readable PMU or not counted)"
    return n, ""


def _cachegrind():
    path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "counter", "count.py")
    try:
        spec = importlib.util.spec_from_file_location("exagium_count", path)
        K = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(K)
    except Exception as e:
        return None, f"counter/count.py did not load: {e}"
    try:
        r = K.count(FIXED, reps=1)
    except Exception as e:
        return None, f"count() failed: {e}"
    ir = r.get("Ir") if isinstance(r, dict) else None
    if isinstance(ir, bool) or not isinstance(ir, int):
        return None, "count() gave no integer total Ir"
    return ir, None


def run():
    perf_ir, perf_why = _perf()
    cg_ir, cg_why = _cachegrind()
    return {"perf_ir": perf_ir, "perf_why": perf_why, "cachegrind_ir": cg_ir, "cachegrind_why": cg_why}


def rule(result):
    return {"verdict": "invalid", "why": "probe not yet run"}
