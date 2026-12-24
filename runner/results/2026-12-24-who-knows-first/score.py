
"""Chooses one program a run by RULE.md (training side only), then scores all of them once on the same new windows: python3 score.py choose | score"""
import glob, json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import emit as E, recipes as R
W = os.environ.get("WORK", "/tmp/who"); LIMIT = 2310; os.makedirs(W, exist_ok=True)
def choose():
    X, y = R.load(); E.write(X[:1000], W+"/count.rec"); out = {}
    for arm in ("written", "card", "picked", "random"):
        for k in (1, 2, 3):
            r = json.load(open(f"{HERE}/run_{arm}{k}.json")); rs = json.load(open(f"{HERE}/{r['recipes']}")); lib, tried = R.blocks(X[:2], rs)[0], 0
            for cell, fit, g, T, acc, ll, est in sorted(r["archive"], key=lambda a: -a[1]):   # best search score first; the first whose counted cost is within the limit
                d = E.build(rs, g, T, f"{W}/{arm}{k}"); c = E.count(d, W+"/count.rec"); tried += 1
                if c <= LIMIT: break
            else: raise SystemExit(f"{arm}{k}: nothing within {LIMIT}")
            out[f"{arm}{k}"] = {"cv": acc, "score": round(fit, 5), "instructions": round(c, 1), "features": len(g["f"]), "trees": T, "depth": g["D"], "cell": cell, "estimate": est, "counted": tried,
                                "recipes_used": len({lib[j][0] for j in g["f"]})}
            print(f"{arm}{k}", out[f"{arm}{k}"], flush=True)
    json.dump(out, open(HERE+"/chosen.json", "w"), indent=1)
def score():   # every program once on the same new windows; the arms against `written`, by RULE.md
    sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "tasks")); import anomaly
    X, y = anomaly.generate(777101, 40000); E.write(X, W+"/new.rec"); se = lambda v: float(v.std(ddof=1)/np.sqrt(len(v)))
    ok = {k: (E.predict(f"{W}/{k}", W+"/new.rec", len(y)) == y).astype(float) for k in json.load(open(HERE+"/chosen.json"))}
    mean = lambda arm: np.mean([ok[f"{arm}{i}"] for i in (1, 2, 3)], 0); ref = mean("written")
    for k, v in ok.items(): print(f"{k:9s} {v.mean():.5f} +- {se(v):.5f}")
    for arm in ("written", "card", "picked", "random"): d = mean(arm)-ref; print(f"{arm:9s} {mean(arm).mean():.5f}  minus written {d.mean():+.5f} +- {se(d):.5f}  runs", [round(float(ok[f"{arm}{i}"].mean()-ref.mean()), 5) for i in (1, 2, 3)])
if __name__ == "__main__": {"choose": choose, "score": score}[sys.argv[1]]()
