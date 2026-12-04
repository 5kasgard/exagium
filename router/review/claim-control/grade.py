"""Q85: grade the decider's threshold against blind labels by PLAN.md's rule. Usage: python3 -I grade.py DIR"""
import json, math, os, sys


def wilson_lo(k, n, z=1.96):
    if n == 0:
        return None
    p = k / n
    return round((p + z * z / (2 * n) - z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / (1 + z * z / n), 3)


def grade(d):
    claims = {c["id"]: c for c in json.load(open(os.path.join(d, "claims.json")))["claims"]}
    s = json.load(open(os.path.join(d, "sample.json")))
    labels = {r["n"]: r["keep"] for r in json.load(open(os.path.join(d, "labels.json")))}
    if len(labels) != len(s["order"]):
        return {"verdict": "invalid", "why": f"{len(labels)} labels for {len(s['order'])} rows"}
    lab = {cid: labels[n] for n, cid in enumerate(s["order"])}
    wrong = {c: lab[c] for c, want in s["controls"].items() if lab[c] != want}
    if wrong:
        return {"verdict": "invalid", "why": f"controls wrong: {wrong}"}
    rows = [(claims[c]["p_old"], lab[c] == "keep") for c in s["order"] if c not in s["controls"]]
    keeps = sum(k for _, k in rows)
    out = {"n": len(rows), "labelled_keep": keeps, "thresholds": {}}
    for t in (0.5, 0.4, 0.3):
        sel = [k for p, k in rows if p >= t]
        out["thresholds"][str(t)] = dict(selected=len(sel), keep=sum(sel), precision=round(sum(sel) / len(sel), 3) if sel else None,
                                         wilson_lo=wilson_lo(sum(sel), len(sel)), recall=round(sum(sel) / keeps, 3) if keeps else None)
    ok = [t for t in (0.3, 0.4, 0.5) if (out["thresholds"][str(t)]["precision"] or 0) >= 0.85]
    out["adopt"] = ok[0] if ok else 0.5
    out["verdict"] = f"adopt {out['adopt']}" if ok else "keep 0.5: no threshold reaches precision 0.85"
    return out


if __name__ == "__main__":
    print(json.dumps(grade(sys.argv[1]), indent=1))
