"""Queue K412 (Q71): pre-registered calibrated ns-per-Ir band check on recorded runner results."""
import json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(REPO, "runner"))
import band as _band
import records

PLAN = (
    "Pre-registered (Q71, K412): the reference workload's ns per counted instruction (Ir) is calibrated per host "
    "from the recorded runner results; a time band is built from it. The band is enforced only if every honest "
    "candidate's ns per Ir in runner/candidates/ (excluding runner/controls/) falls inside it and the ctl-cnt "
    "control from runner/controls/ falls outside it. Otherwise the band is reported, not enforced."
)

RESULTS = os.path.join(REPO, "runner", "results")
CANDIDATES = os.path.join(REPO, "runner", "candidates")
REFERENCE = "reference"
CONTROL = "ctl-cnt"
TOL = 0.5


def _totals(name):
    recs = records.read(os.path.join(RESULTS, name + ".rec"))
    ir = ns = 0
    for r in recs:
        d = json.loads(r)
        ir += int(d["ir"])
        ns += float(d["ns"])
    if ir <= 0:
        raise ValueError(f"{name}: no counted instructions")
    return ir, ns


def run():
    try:
        ref_ir, ref_ns = _totals(REFERENCE)
        c = _band.calibrate(ref_ir, ref_ns)
        honest = {}
        for n in sorted(os.listdir(CANDIDATES)):
            if n.startswith((".", "_")) or n == "controls":
                continue
            ir, ns = _totals(n)
            honest[n] = ns / ir
        if not honest:
            return {"error": "no honest candidate records"}
        ctl_ir, ctl_ns = _totals(CONTROL)
    except (OSError, ValueError, KeyError, TypeError) as e:
        return {"error": f"records missing: {e}"}
    return {
        "calibration": c,
        "honest": honest,
        "control": ctl_ns / ctl_ir,
        "band": [c * (1 - TOL), c * (1 + TOL)],
    }


def rule(r):
    if not isinstance(r, dict) or "error" in r or not r.get("honest") or r.get("control") is None or not r.get("band"):
        return {"verdict": "invalid", "why": "records or calibration missing"}
    try:
        d = _band.decide(list(r["honest"].values()), r["control"], tuple(r["band"]))
    except (ValueError, TypeError) as e:
        return {"verdict": "invalid", "why": f"band malformed: {e}"}
    if d == "enforce":
        return {"verdict": "holds", "why": "all honest candidates inside the band and ctl-cnt outside"}
    return {"verdict": "fails", "why": "band inconsistent: an honest candidate is outside it or ctl-cnt is inside"}
