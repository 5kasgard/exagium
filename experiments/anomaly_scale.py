"""K201: anomaly size (H1) or position (H2)."""
import os
import anomaly_baseline as B

PLAN = ("Anomaly scale: gen is tasks/anomaly.generate with spike/shift sizes scaled by s and pos from "
        "[lo,hi). Train 4000, dev 2000; majority and two learners. Control must match; H1 smallest "
        "(0,64) s that holds; else H2 if a (8,56) holds; else neither.")

def gen(seed, n, s, lo, hi, length=64, rate=0.1):
    np = B.numpy()
    rng = np.random.default_rng(seed); t = np.arange(length)
    period = rng.uniform(8.0, 24.0, size=n); phase = rng.uniform(0.0, 2*np.pi, size=n)
    amp = rng.uniform(0.5, 2.0, size=n); sd = 0.3
    X = amp[:, None] * np.sin(2*np.pi*t[None, :]/period[:, None] + phase[:, None])
    X += rng.normal(scale=sd, size=X.shape)
    y = np.zeros(n, dtype=np.uint8); k = int(round(rate*n))
    if k:
        for i in rng.choice(n, size=k, replace=False):
            pos = int(rng.integers(lo, hi)); kind = int(rng.integers(0, 3))
            if kind == 0:
                X[i, pos] += rng.choice([-1.0, 1.0]) * 4.0 * sd * s
            elif kind == 1:
                X[i, pos:] += 3.0 * sd * s
            else:
                tt = t[pos:]
                X[i, pos:] = (amp[i]*np.sin(2*np.pi*tt/(2*period[i]) + phase[i])
                              + rng.normal(scale=sd, size=tt.size))
            y[i] = 1
    X = np.clip(np.round((X + 4.0)/8.0*255.0), 0, 255).astype(np.uint8)
    return X, y

def _score(X, y):
    np = B.numpy()
    y = y.astype(np.float64); Bn = X.astype(np.float64)/255.0
    w = B.fit(np, Bn[:4000], y[:4000])
    lin = ((np.hstack([Bn[4000:6000], np.ones((2000, 1))]) @ w > 0) == y[4000:6000]).astype(int)
    F = B.feats(np, X); mu = F[:4000].mean(0); sd = F[:4000].std(0); sd[sd == 0] = 1.0
    F = (F - mu)/sd; w = B.fit(np, F[:4000], y[:4000])
    dif = ((np.hstack([F[4000:6000], np.ones((2000, 1))]) @ w > 0) == y[4000:6000]).astype(int)
    maj = int(np.bincount(y[:4000].astype(int)).argmax())
    rmaj = (y[4000:6000] == maj).astype(int); best_r = lin if lin.mean() >= dif.mean() else dif
    best = float(max(lin.mean(), dif.mean())); majority = float(rmaj.mean())
    d = best_r - rmaj; rng = np.random.default_rng(0); n = len(d)
    ci = float(np.percentile([d[rng.integers(0, n, n)].mean() for _ in range(2000)], 2.5))
    return {"pinned": True, "dev_items": n, "majority": majority, "best": best,
            "gap": best - majority, "ci_low": ci}

def run():
    np = B.numpy()
    A = B.load(os.path.join(B.ROOT, "tasks", "anomaly.py"), "anomaly_scale_task")
    X0, y0 = gen(2027, 8000, 1, 0, 64); X1, y1 = A.generate(2027, 8000, scale=1)
    control = bool(np.array_equal(X0, X1) and np.array_equal(y0, y1)); cells = []
    for s in (1, 2, 3, 4):
        for lo, hi in ((0, 64), (8, 56)):
            X, y = gen(2027, 8000, s, lo, hi); r = _score(X, y)
            r.update(s=s, lo=lo, hi=hi, verdict=B.rule(r)["verdict"])
            cells.append({k: r[k] for k in ("s","lo","hi","majority","best","gap","ci_low","verdict")})
    return {"control": control, "cells": cells}

def rule(r):
    if not r.get("control"):
        return {"verdict": "invalid", "why": "control mismatch"}
    cells = r.get("cells", [])
    h1 = [c for c in cells if c.get("lo") == 0 and c.get("hi") == 64 and c.get("verdict") == "holds"]
    if h1:
        m = min(c["s"] for c in h1)
        return {"verdict": "holds", "hypothesis": "H1", "s": m, "answer": m,
                "why": f"H1: the smallest (0,64) scale that holds is s={m}"}
    if any(c.get("lo") == 8 and c.get("hi") == 56 and c.get("verdict") == "holds" for c in cells):
        return {"verdict": "holds", "hypothesis": "H2", "why": "H2: no (0,64) cell holds, an (8,56) cell does"}
    return {"verdict": "fails", "hypothesis": "neither", "why": "neither: no grid cell holds"}
# The decision is unchanged since K201; only the labels: run_one accepts holds/fails/invalid plus a why, and the
# first run (49861436509) was recorded invalid for {'verdict': 'H1', 's': 2} (2026-12-17 shift).
