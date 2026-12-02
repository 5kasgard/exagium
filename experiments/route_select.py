"""Can the right part be picked from the input? Dynamic selection by local accuracy (queue K122, step 1)"""
import importlib.util, json, os, random, tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SETS = {"adult-dev": ("adult", "runner/results/2026-11-20-p5a/dev-adult.json"),
        "text-dev": ("text", "runner/results/2026-11-20-p5a/dev-text.json"),
        "digits-dev": ("optdigits", "runner/results/2026-11-20-p5a/dev-optdigits.json")}
FOLDS, SEED, K = 5, 0, 10   # K: one value, chosen before the run and not tuned (tuning it on these items would select)

PLAN = ("Question: the store (P11) found parts fail on different items, and K121 found that a vote of the parts does "
        "not capture it (null). Can the right part be picked from the input instead? Method: DCS-LA, overall local "
        "accuracy (Woods, Kegelmeyer and Bowyer 1997): for each item, the part most accurate on its K=10 nearest items, "
        "ties to the overall best part. Data: the committed per-item outputs and scores of runner run 44626963486 (p5a: "
        "adult, text, optdigits dev, 7 parts each) and the items' inputs from tasks/build.py (pinned digests). Distance: "
        "text (16 bytes of context) Hamming over bytes; adult and optdigits Euclidean over bytes z-scored on the "
        "neighbour pool. 5-fold cross-fitting over items (seed 0): neighbours and accuracies come only from the other "
        "4 folds, and the baseline is the cross-fitted best single part on the same items. Rule, fixed before the run: "
        "holds if selection minus the best part is at least max(0.01, 2 paired SE) on at least 2 of the 3 sets. Fails "
        "otherwise. Invalid if the data cannot be built, or for any item some part scored right with an output other "
        "than the built key (the files and the data would not line up). Forecast, recorded before the run: fails. Prior "
        "work found local accuracy alone falls well short of the oracle (Cruz, Sabourin and Cavalcanti, arXiv "
        "1810.01270) and dynamic selection no better than static on handwriting (Ko, Sabourin and Britto 2007). If it "
        "holds, a router candidate (K122 step 2) is worth its C cost; if it fails, the per-item differences stay a "
        "signal for compartments (README Next 5), and K122 closes as a recorded null.")


NUMPY = "numpy==2.5.3"   # the version runner.yml pins (as experiments/drift_online.py)


def numpy():
    try:
        import numpy as np
        return np
    except ImportError:   # the experiment job installs nothing: a pinned private copy (as drift_online.py)
        import subprocess, sys
        d = tempfile.mkdtemp()
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--target", d, "--break-system-packages", NUMPY],
                       check=True)
        sys.path.insert(0, d)
        import numpy as np
        return np


def records(b):
    i, out = 0, []
    while i < len(b):
        n = int.from_bytes(b[i:i + 4], "little")
        out.append(b[i + 4:i + 4 + n]); i += 4 + n
    return out


def built(tasks):
    spec = importlib.util.spec_from_file_location("tasks_build", os.path.join(ROOT, "tasks", "build.py"))
    B = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(B)
    out = {}
    with tempfile.TemporaryDirectory() as d, tempfile.TemporaryDirectory() as cache:
        B.build_label(d, cache, list(tasks))
        for t in tasks:
            card = json.load(open(os.path.join(ROOT, "tasks", t, "card.json")))
            man = json.load(open(os.path.join(d, t, "manifest.json")))
            if man.get("files") != card.get("data"):
                raise RuntimeError(f"built {t} does not match its card's digests")
            rd = lambda f: records(open(os.path.join(d, t, f), "rb").read())
            out[t] = (rd("dev.in"), rd("dev.key"))
    return out


def select(np, X, right, parts, hamming, train, test):
    acc = {p: right[p][train].mean() for p in parts}
    best = max(parts, key=lambda p: (acc[p], p))
    R = np.stack([right[p] for p in parts], axis=1)   # items x parts
    tr = np.array(train)
    if hamming:
        A = X[tr]
    else:
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-9
        A = (X[tr] - mu) / sd
    picks = []
    for i in test:
        q = X[i] if hamming else (X[i] - mu) / sd
        dist = (A != q).sum(1) if hamming else ((A - q) ** 2).sum(1)
        nn = tr[np.argsort(dist, kind="stable")[:K]]
        local = R[nn].mean(0)
        top = local.max()
        cand = [parts[j] for j in range(len(parts)) if local[j] == top]
        picks.append(best if best in cand else sorted(cand)[0])
    return best, picks


def evaluate(np, task, path, data):
    with open(os.path.join(ROOT, path)) as f:
        c = json.load(f)["candidates"]
    parts = sorted(c)
    ins, keys = data[task]
    n = len(ins)
    if any(len(c[p]["items"]) != n for p in parts):
        return {"error": f"{task}: item counts differ from the built data"}
    outs = {p: records(__import__("base64").b64decode(c[p]["output_b64"])) for p in parts}
    right = {p: np.array([it["score"] for it in c[p]["items"]], dtype=float) for p in parts}
    for p in parts:
        if any(right[p][i] == 1 and outs[p][i] != keys[i] for i in range(n)):
            return {"error": f"{task}: {p} scored right with an output other than the key: files and data misaligned"}
    X = np.array([list(b) for b in ins], dtype=float)
    order = list(range(n)); random.Random(SEED).shuffle(order)
    folds = [order[k::FOLDS] for k in range(FOLDS)]
    diff, single, sel = [], 0.0, 0.0
    for k in range(FOLDS):
        test = folds[k]; train = [i for j, f in enumerate(folds) if j != k for i in f]
        best, picks = select(np, X, right, parts, task == "text", train, test)
        for i, p in zip(test, picks):
            a, b = right[best][i], right[p][i]
            single += a; sel += b; diff.append(b - a)
    d = np.array(diff)
    return {"n": n, "parts": parts, "best_single_crossfit": single / n, "selected": sel / n,
            "gain": float(d.mean()), "se": float(d.std(ddof=1) / n ** .5),
            "ceiling_any_right": float(np.max(np.stack(list(right.values())), 0).mean())}


def run():
    np = numpy()
    try:
        data = built({t for t, _ in SETS.values()})
    except Exception as e:
        return {"error": f"data not built: {e}"}
    return {name: evaluate(np, t, p, data) for name, (t, p) in SETS.items()}


def rule(result):
    if "error" in result:
        return {"verdict": "invalid", "why": result["error"]}
    bad = {k: v["error"] for k, v in result.items() if "error" in v}
    if bad:
        return {"verdict": "invalid", "why": json.dumps(bad)}
    passed = [k for k in SETS if result[k]["gain"] >= max(0.01, 2 * result[k]["se"])]
    why = "; ".join(f"{k}: {result[k]['gain']:+.4f} (SE {result[k]['se']:.4f})" for k in SETS)
    return {"verdict": "holds" if len(passed) >= 2 else "fails", "why": f"{len(passed)} of 3 sets clear the bar. {why}"}
