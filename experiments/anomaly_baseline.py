"""Baseline for anomaly task (K199): does a simple learner clear majority by 0.03 on dev?"""
import importlib.util, json, os, subprocess, sys, tempfile
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); NUMPY = "numpy==2.5.3"
PLAN = ("Anomaly baseline: build_anomaly against tasks/anomaly/card.json; train 4000, dev 2000 rows from "
        "tasks/anomaly.generate(2027, 8000). Candidates trained on train only: majority, logistic on bytes/255, "
        "and logistic on three standardised window-shape features. Rule fixed before run: invalid if not pinned "
        "or dev != 2000; too easy if best >= 0.995; holds if gap >= 0.03 and bootstrap ci_low > 0; else too hard.")
def numpy():
    try:
        import numpy as np
        return np
    except ImportError:
        d = tempfile.mkdtemp()
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--target", d, "--break-system-packages", NUMPY], check=True)
        sys.path.insert(0, d)
        import numpy as np
        return np
def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m
def data():
    np = numpy()
    B = load(os.path.join(ROOT, "tasks", "build.py"), "anomaly_build")
    card = json.load(open(os.path.join(ROOT, "tasks", "anomaly", "card.json")))
    with tempfile.TemporaryDirectory() as out:
        B.build_anomaly(out)
        man = json.load(open(os.path.join(out, "anomaly", "manifest.json")))
    A = load(os.path.join(ROOT, "tasks", "anomaly.py"), "anomaly_task")
    X, y = A.generate(2027, 8000)
    return np, X, y, man["files"] == card.get("data")
def fit(np, X, y):
    X = np.hstack([X, np.ones((len(X), 1))])
    w = np.zeros(X.shape[1]); sig = lambda z: 1.0 / (1.0 + np.exp(-z))
    for _ in range(300):
        w -= 0.5 * X.T @ (sig(X @ w) - y) / len(X)
    return w
def feats(np, X):
    X = X.astype(np.float64) / 255.0
    return np.column_stack([np.abs(np.diff(X, axis=1)).max(1),
                            np.abs(np.diff(X, 2, axis=1)).max(1),
                            np.abs(X[:, -16:].mean(1) - X[:, :16].mean(1))])
def run():
    np, X, y, pinned = data()
    y = y.astype(np.float64); B = X.astype(np.float64) / 255.0
    w = fit(np, B[:4000], y[:4000])
    right_lin = ((np.hstack([B[4000:6000], np.ones((2000, 1))]) @ w > 0) == y[4000:6000]).astype(int)
    F = feats(np, X); mu = F[:4000].mean(0); sd = F[:4000].std(0); sd[sd == 0] = 1.0
    F = (F - mu) / sd; w = fit(np, F[:4000], y[:4000])
    right_diff = ((np.hstack([F[4000:6000], np.ones((2000, 1))]) @ w > 0) == y[4000:6000]).astype(int)
    maj = int(np.bincount(y[:4000].astype(int)).argmax())
    right_maj = (y[4000:6000] == maj).astype(int)
    majority = float(right_maj.mean()); linear = float(right_lin.mean()); diffs = float(right_diff.mean())
    best = max(linear, diffs); best_r = right_lin if linear >= diffs else right_diff
    d = best_r - right_maj; rng = np.random.default_rng(0); n = len(d)
    ci_low = float(np.percentile([d[rng.integers(0, n, n)].mean() for _ in range(2000)], 2.5))
    return {"pinned": bool(pinned), "dev_items": n, "majority": majority, "linear": linear, "diffs": diffs,
            "best": best, "gap": best - majority, "ci_low": ci_low}
def rule(r):
    if not r.get("pinned") or r.get("dev_items") != 2000:
        return {"verdict": "invalid", "why": "built data does not match the card or dev size"}
    if r["best"] >= 0.995:
        return {"verdict": "fails", "why": "too easy: best >= 0.995"}
    if r["gap"] >= 0.03 and r["ci_low"] > 0:
        return {"verdict": "holds", "why": "best clears majority by 0.03 with ci_low > 0"}
    return {"verdict": "fails", "why": "too hard: gap or ci_low below the rule"}
