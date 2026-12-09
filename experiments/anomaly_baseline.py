"""Anomaly task baseline: can a simple learner clear majority on dev by 0.03? (queue K199, P3 after K192)"""
import importlib.util, json, os, subprocess, sys, tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NUMPY = "numpy==2.5.3"   # the version runner.yml pins; the card's digests were made with it (PR #244)

PLAN = ("Anomaly baseline on tasks/anomaly (seed 2027, 8000 windows): train 4000, dev 2000. Candidates trained on train "
        "only: majority; logistic regression on bytes/255 (full-batch GD, 300 steps, step 0.5, no penalty, bias); the same "
        "on three summary features (max |first difference|, max |second difference|, |last16-first16|), standardised by "
        "train mean/sd. Score dev accuracy. best = max(linear, diffs). Rule fixed 2026-12-09: invalid unless built data "
        "matches the card and dev has 2000 rows; fails 'too easy' if best >= 0.995; holds if best-majority >= 0.03 and "
        "the 2.5th percentile of 2000 paired bootstrap resamples (seed 0) is above 0; otherwise fails 'too hard'.")


def numpy():
    try:
        import numpy as np
        return np
    except ImportError:   # the experiment job's runner has no numpy (experiment.yml installs nothing); a pinned private copy
        d = tempfile.mkdtemp()
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--target", d, "--break-system-packages", NUMPY], check=True)
        sys.path.insert(0, d)
        import numpy as np
        return np


def data():
    np = numpy()
    spec = importlib.util.spec_from_file_location("anomaly_build", os.path.join(ROOT, "tasks", "build.py"))
    B = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(B)
    card = json.load(open(os.path.join(ROOT, "tasks", "anomaly", "card.json")))
    with tempfile.TemporaryDirectory() as out:
        B.build_anomaly(out)
        man = json.load(open(os.path.join(out, "anomaly", "manifest.json")))
    spec = importlib.util.spec_from_file_location("anomaly_gen", os.path.join(ROOT, "tasks", "anomaly.py"))
    A = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(A)
    X, y = A.generate(2027, 8000)
    return np, X[:4000], y[:4000], X[4000:6000], y[4000:6000], man["files"] == card.get("data")


def feats(X, np):
    Z = X.astype(np.float64) / 255.0
    d1 = np.abs(np.diff(Z, axis=1)).max(1)
    d2 = np.abs(np.diff(Z, n=2, axis=1)).max(1)
    d3 = np.abs(Z[:, -16:].mean(1) - Z[:, :16].mean(1))
    return np.column_stack([d1, d2, d3])


def logit(X, y, np):
    w = np.zeros(X.shape[1])
    for _ in range(300):
        w -= 0.5 * X.T @ (1.0 / (1.0 + np.exp(-(X @ w))) - y) / len(X)
    return w


def run():
    np, Xtr, ytr, Xdv, ydv, pinned = data()
    Xl = np.hstack([Xtr.astype(np.float64) / 255.0, np.ones((len(Xtr), 1))])
    Xd = np.hstack([Xdv.astype(np.float64) / 255.0, np.ones((len(Xdv), 1))])
    lin = ((Xd @ logit(Xl, ytr, np)) > 0) == ydv
    Ftr = feats(Xtr, np)
    mu, sd = Ftr.mean(0), Ftr.std(0)
    Ftr = np.hstack([(Ftr - mu) / sd, np.ones((len(Xtr), 1))])
    Fdv = np.hstack([(feats(Xdv, np) - mu) / sd, np.ones((len(Xdv), 1))])
    dif = ((Fdv @ logit(Ftr, ytr, np)) > 0) == ydv
    maj = int(np.bincount(ytr).argmax())
    mcor = ydv == maj
    lin_acc, dif_acc = float(lin.mean()), float(dif.mean())
    if lin_acc >= dif_acc:
        best, bcor = lin_acc, lin
    else:
        best, bcor = dif_acc, dif
    d = bcor.astype(int) - mcor.astype(int)
    rng, n = np.random.default_rng(0), len(d)
    boot = d[rng.integers(0, n, size=(2000, n))].mean(1)
    return {"pinned": bool(pinned), "dev_items": int(len(ydv)), "majority": float(mcor.mean()),
            "linear": round(lin_acc, 4), "diffs": round(dif_acc, 4), "best": round(best, 4),
            "gap": round(best - float(mcor.mean()), 4), "ci_low": round(float(np.percentile(boot, 2.5)), 4)}


def rule(r):
    if not r.get("pinned") or r.get("dev_items") != 2000:
        return {"verdict": "invalid", "why": f"data not pinned or dev_items {r.get('dev_items')}"}
    if r["best"] >= 0.995:
        return {"verdict": "fails", "why": f"too easy: best {r['best']}"}
    if r["gap"] >= 0.03 and r["ci_low"] > 0:
        return {"verdict": "holds", "why": f"best {r['best']}, majority {r['majority']}, gap {r['gap']}, ci_low {r['ci_low']}"}
    return {"verdict": "fails", "why": f"too hard: gap {r['gap']}, ci_low {r['ci_low']}"}
