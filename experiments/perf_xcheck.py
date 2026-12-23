"""Cross-check perf's instruction count against cachegrind's Ir on one fixed workload.

perf writes its CSV counter lines to stderr, so parse_perf_stderr reads stderr.
"""
PLAN = (
    "Read the instructions:u count from `perf stat -x, -e instructions:u` on a fixed workload "
    "and cross-check it against cachegrind's Ir on the same workload, within a stated band: "
    "the two counts must agree within 5 percent. "
    "Holds only if a readable PMU counts and the two agree within 5 percent; fails if the PMU "
    "counts but the two disagree or no PMU is readable; invalid if the cachegrind count is missing."
)
META = {"experiment": "perf_xcheck"}
BAND = 0.05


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
    perf = result.get("perf_ir")
    ref = result.get("cachegrind_ir")
    if perf is None:
        return {"verdict": "fails", "why": "no readable instructions:u counter on this host (perf_why: %s)" % result.get("perf_why", "none given")}
    if ref is None:
        return {"verdict": "invalid", "why": "cachegrind Ir count is missing, so the reference itself is not measured"}
    if abs(perf - ref) <= BAND * ref:
        return {"verdict": "holds", "why": "perf_ir %d and cachegrind_ir %d agree within 5 percent" % (perf, ref)}
    return {"verdict": "fails", "why": "perf_ir %d and cachegrind_ir %d differ by more than 5 percent" % (perf, ref)}
