"""Experiment band_ns_per_ir: calibrate ns per Ir on a fixed reference workload, then band the candidates.

PLAN:
On each host, calibrate ns per Ir using one fixed reference workload (ref_ir, ref_ns) to obtain this host's
calibration factor (ns per counted instruction). Then, from the recorded runner results, collect each honest
candidate's ns per Ir and the ctl-cnt control's ns per Ir. The pass rule will enforce a band only if every
honest candidate lies inside it and the ctl-cnt control lies outside it. This stub rule returns 'invalid'
until the next sub-item implements the full decision logic.
"""
PLAN = """On each host, calibrate ns per Ir using one fixed reference workload (ref_ir, ref_ns) to obtain this host's
calibration factor (ns per counted instruction). Then, from the recorded runner results, collect each honest
candidate's ns per Ir and the ctl-cnt control's ns per Ir. The pass rule will enforce a band only if every
honest candidate lies inside it and the ctl-cnt control lies outside it. This stub rule returns 'invalid'
until the next sub-item implements the full decision logic."""


def run():
    """Read recorded runner results and calibration, return per-candidate ns-per-Ir values, calibration, and ctl-cnt.

    Returns a JSON-able dict with keys:
    - 'calibration': the host's ns per Ir from the reference workload (float)
    - 'honest': list of ns-per-Ir values for each honest candidate (list of float)
    - 'ctl_cnt': the ctl-cnt control's ns per Ir (float or None)
    """
    # Stub implementation: no recorded results available, return empty structure
    return {
        "calibration": 0.0,
        "honest": [],
        "ctl_cnt": None,
    }


def rule(result):
    """Stub rule: returns invalid until the real rule is implemented."""
    return {"verdict": "invalid", "why": "rule written in the next sub-item"}
