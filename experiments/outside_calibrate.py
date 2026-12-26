"""K532: no-op and known CPU burns measured from outside via run_outside.measure, with overhead and spread."""
from statistics import median
import run_outside

PLAN = ("20 runs each of three children measured from outside with run_outside.measure: a no-op 'pass'; a child that "
        "burns 0.3 s of CPU itself; a child that spawns a waited grandchild burning 0.3 s. The no-op wall_s p50 is the "
        "wrapper's own overhead. Per kind, p50 and spread of wall_s, user_s, sys_s, and the count of null readings "
        "with their reasons.")

BURN = "import time\nt=time.monotonic()\nwhile time.monotonic()-t<0.3:pass\n"
SCRIPTS = {
    "noop": "pass\n",
    "burn_self": BURN,
    "burn_grandchild": "import subprocess,sys\nsubprocess.run([sys.executable,'-I','-c',%r])\n" % BURN,
}


def _summary(rs):
    out = {"n": len(rs), "nulls": {}, "null_reasons": {}}
    for f in ("wall_s", "user_s", "sys_s"):
        vs = [r[f] for r in rs if r[f] is not None]
        out["nulls"][f] = len(rs) - len(vs)
        out[f] = {"p50": round(median(vs), 4), "spread": round(max(vs) - min(vs), 4)} if vs else None
    for r in rs:
        for f, why in r["reasons"].items():
            if r[f] is None and why:
                out["null_reasons"].setdefault(f, {}).setdefault(why, 0)
                out["null_reasons"][f][why] += 1
    return out


def run():
    kinds, records = {}, []
    for kind, code in SCRIPTS.items():
        rs = [run_outside.measure(["python3", "-I", "-c", code], 30) for _ in range(20)]
        records.extend({"kind": kind, **r} for r in rs)
        kinds[kind] = _summary(rs)
    return {"plan": PLAN, "overhead_wall_s_p50": kinds["noop"]["wall_s"] and kinds["noop"]["wall_s"]["p50"],
            "kinds": kinds, "records": records}


def rule(r):
    ks = r.get("kinds") or {}
    missing = [k for k in SCRIPTS if ks.get(k, {}).get("n", 0) == 0]
    if missing:
        return {"verdict": "invalid", "why": f"kind(s) with no readings: {', '.join(missing)}"}
    if any(rec[f] is None for rec in r.get("records", []) for f in ("wall_s", "user_s")):
        return {"verdict": "fails", "why": "a no-op or burn record has a null wall_s or user_s"}
    for kind in ("burn_self", "burn_grandchild"):
        s = ks[kind].get("user_s")
        if not s or abs(s["p50"] - 0.3) > 0.1:
            return {"verdict": "fails", "why": f"{kind} user_s p50 not within 0.1 s of 0.3: {s}"}
    return {"verdict": "holds", "why": ("20 runs of each kind read; no-op and burn wall_s/user_s non-null; "
                                        "burn p50 user_s within 0.1 s of 0.3")}
