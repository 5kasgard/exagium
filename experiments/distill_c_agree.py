"""K623: per-item agreement of the emitted straight-line C student with the optdigits teacher on dev."""
import json
import os
import struct

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEV = os.path.join(ROOT, "tasks", "optdigits")
PRED = os.path.join(ROOT, "distill", "optdigits_preds.json")

PLAN = ("K623: per-item agreement of the emitted straight-line C student with the optdigits teacher "
        "on the dev split, using agree() from distill_c_emit.py; pass rule: agreement of 1.0000 over "
        "all dev items; verdict invalid if the dev data or teacher predictions are missing.")


def _labels(path):
    """Dev labels from the pinned key file (stdlib only, same record layout as distill_optdigits)."""
    with open(path, "rb") as fh:
        data = fh.read()
    out, i = [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4])
        i += 4 + k
    return out


def run():
    have = all(os.path.exists(os.path.join(DEV, f)) for f in ("dev.key", "dev.in"))
    r = {"experiment": "distill_c_agree", "dev_data_present": have, "teacher_preds_present": False, "n_items": 0}
    if not have:
        return r
    r["n_items"] = len(_labels(os.path.join(DEV, "dev.key")))
    if os.path.exists(PRED):
        with open(PRED, encoding="utf-8") as fh:
            d = json.load(fh)
        if d.get("teacher_preds") and d.get("student_preds"):
            from distill_c_emit import agree
            r.update(teacher_preds_present=True, **agree(d["teacher_preds"], d["student_preds"]))
    return r


def rule(r):
    if not r.get("dev_data_present"):
        return {"verdict": "invalid", "why": "optdigits dev data missing"}
    if not r.get("teacher_preds_present"):
        return {"verdict": "invalid", "why": "teacher predictions cannot be read from existing data"}
    if r["n"] != r["n_items"]:
        return {"verdict": "invalid", "why": "prediction count %d != dev items %d" % (r["n"], r["n_items"])}
    if r["rate"] == 1.0:
        return {"verdict": "holds", "why": "emitted C student agrees with the teacher on all %d dev items" % r["n"]}
    return {"verdict": "fails", "why": "agreement %.4f over %d dev items (need 1.0000)" % (r["rate"], r["n"])}
