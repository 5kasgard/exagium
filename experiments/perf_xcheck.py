"""Cross-check perf's instruction count against cachegrind's Ir on one fixed workload.

perf writes its CSV counter lines to stderr, so parse_perf_stderr reads stderr.
"""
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


def run():
    return {"perf": None, "note": "not yet probed"}


def rule(result):
    return {"verdict": "invalid", "why": "probe not yet run"}
