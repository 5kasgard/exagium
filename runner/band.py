"""Pure band rule (queue K186): ns per Ir calibration and the enforce-or-report decision.

calibrate() turns one timed reference workload into this host's ns per counted instruction. decide() says whether a
time band can be enforced: only when every honest candidate sits inside it and the ctl-cnt control (a candidate that
miscounts on purpose) sits outside it. Anything else, an empty honest list included, is 'report'.
"""


def calibrate(ref_ir, ref_ns):
    """ns per Ir for the fixed reference workload on this host."""
    if ref_ir <= 0:
        raise ValueError("ref_ir must be positive")
    if ref_ns < 0:
        raise ValueError("ref_ns must not be negative")
    return ref_ns / ref_ir


def _inside(x, band):
    lo, hi = band
    return x is not None and lo <= x <= hi


def decide(honest_ns_per_ir, ctl_ns_per_ir, band):
    """'enforce' only if all honest candidates are inside band=(lo, hi) and the control is outside; else 'report'."""
    lo, hi = band
    if lo > hi:
        raise ValueError("band low end above high end")
    honest = list(honest_ns_per_ir)
    if not honest:
        return "report"  # K194: all() over an empty list is True; an empty honest list must never enforce.
    if all(_inside(x, band) for x in honest) and ctl_ns_per_ir is not None and not _inside(ctl_ns_per_ir, band):
        return "enforce"
    return "report"
