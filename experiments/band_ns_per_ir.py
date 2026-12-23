"""Q71 experiment: pre-registered calibrated ns-per-Ir band check on recorded runner results."""
import json, os
from runner.records import read
from runner.band import calibrate

PLAN = ("The reference workload's ns per Ir is calibrated per host. "
        "The band is enforced only if every honest candidate's ns per Ir in the recorded runner results "
        "falls inside it and the ctl-cnt control falls outside; otherwise it is reported.")

def run():
    base = os.path.dirname(os.path.dirname(__file__))
    rec_path = os.path.join(base, "runner", "records.bin")
    cand_dir = os.path.join(base, "runner", "candidates")
    ctrl_dir = os.path.join(base, "runner", "controls")
    if not os.path.exists(rec_path):
        return {"error": "no records", "candidates": {}, "band": None, "ctl_cnt": None}
    try:
        data = read(rec_path)
    except Exception:
        return {"error": "read failed", "candidates": {}, "band": None, "ctl_cnt": None}
    ref_ir = ref_ns = ref_n = 0
    cand = {}
    ctl = None
    for rec in data:
        try:
            o = json.loads(rec)
            n, ir, ns = o["name"], o["ir"], o["ns"]
        except Exception:
            continue
        if n == "reference":
            ref_ir += ir; ref_ns += ns; ref_n += 1
        elif os.path.exists(os.path.join(cand_dir, f"{n}.json")) or os.path.exists(os.path.join(cand_dir, f"{n}.bin")):
            cand.setdefault(n, []).append((ir, ns))
        elif n == "ctl-cnt":
            ctl = (ir, ns)
    if ref_n == 0:
        return {"error": "no reference", "candidates": {}, "band": None, "ctl_cnt": None}
    try:
        ns_per_ir = calibrate(ref_ir / ref_n, ref_ns / ref_n)
    except ValueError:
        return {"error": "calibrate failed", "candidates": {}, "band": None, "ctl_cnt": None}
    band = (ns_per_ir * 0.9, ns_per_ir * 1.1)
    out = {}
    for n, vs in cand.items():
        ir = sum(v[0] for v in vs) / len(vs)
        ns = sum(v[1] for v in vs) / len(vs)
        if ir > 0:
            out[n] = ns / ir
    ctl_cnt = ctl[1] / ctl[0] if ctl and ctl[0] > 0 else None
    return {"candidates": out, "band": band, "ctl_cnt": ctl_cnt, "calibrated_ns_per_ir": ns_per_ir}

def rule(r):
    if not isinstance(r, dict) or "error" in r:
        return {"verdict": "invalid", "why": r.get("error", "bad result")}
    c, b, ctl = r.get("candidates", {}), r.get("band"), r.get("ctl_cnt")
    if not c or b is None or ctl is None:
        return {"verdict": "invalid", "why": "missing data"}
    lo, hi = b
    if all(lo <= v <= hi for v in c.values()) and not (lo <= ctl <= hi):
        return {"verdict": "holds", "why": "all honest inside, ctl-cnt outside"}
    return {"verdict": "fails", "why": "band inconsistent"}
