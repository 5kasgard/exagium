"""Can a framework candidate (scikit-learn) run inside the runner's jail unchanged? (queue K124)"""
import json, os, subprocess, sys, tempfile, time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SKLEARN = "scikit-learn==1.9.1"   # newest on PyPI, 2026-12-02; numpy and scipy come as its dependencies
ROWS = 1000                        # the review's "cheaper test": one small fit, not a full benchmark
GBDT_DEV = ("runner/results/2026-11-20-p5a/dev-adult.json", "label-gbdt")   # reported beside, not judged

PLAN = ("Question (library plan, 'measurement lanes'): the pure lane (numpy train, C infer, counted instructions) stays "
        "as it is; can a framework lane run CPU frameworks inside the same jail, or what must it relax? Blind review "
        "(review.yml run 46817299359) asked for the cheapest form, so: install " + SKLEARN + " into a folder outside "
        "the jail (the lane's install step, done by the trusted side), bind it read-only, and inside runner/jail.py's "
        "jail() unchanged (rlimits, seccomp filter, no network, CPU 120 s) run one script in stages: import sklearn; "
        "fit HistGradientBoostingClassifier(random_state=0) on the first 1,000 rows of adult's train split; predict "
        "adult's dev split. Rule, fixed before the run: holds if all three stages finish inside the jail with exit 0. "
        "Fails otherwise; the result lists the first stage that did not finish and the jail's stderr, which is what a "
        "framework lane must relax (each a guard-path change for the owner). Invalid if the trusted side cannot build "
        "adult (tasks/build.py, pinned digests) or install the package, or the jail check fails. Reported, not judged: "
        "dev accuracy against label-gbdt's 0.8664 (run 44626963486, trained on all of train), wall seconds, peak "
        "memory, and the jail mode (bwrap or confine).")

PROBE = r'''
import json, os, resource, sys, time
W, SK = sys.argv[1], sys.argv[2]   # /w and /sk; the jail maps them to real folders in confine mode
sys.path.insert(0, SK)
out = {"stages": []}
def done(name):
    out["stages"].append(name)
    with open(os.path.join(W, "probe.json"), "w") as f:
        json.dump(out, f)
t = time.time()
import numpy as np
import sklearn
out["sklearn_from"] = sklearn.__file__
from sklearn.ensemble import HistGradientBoostingClassifier
out["sklearn"] = sklearn.__version__
done("import")
X, y = np.load(os.path.join(W, "X.npy")), np.load(os.path.join(W, "y.npy"))
m = HistGradientBoostingClassifier(random_state=0).fit(X, y)
done("fit")
DX, dy = np.load(os.path.join(W, "DX.npy")), np.load(os.path.join(W, "dy.npy"))
out["dev_accuracy"] = float((m.predict(DX) == dy).mean())
out["wall_s"] = time.time() - t
out["maxrss_kb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
done("predict")
'''


def adult(np):
    import importlib.util
    spec = importlib.util.spec_from_file_location("tasks_build", os.path.join(ROOT, "tasks", "build.py"))
    B = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(B)
    with tempfile.TemporaryDirectory() as out, tempfile.TemporaryDirectory() as cache:
        B.build_label(out, cache, ["adult"])
        d = os.path.join(out, "adult")
        card = json.load(open(os.path.join(ROOT, "tasks", "adult", "card.json")))
        man = json.load(open(os.path.join(d, "manifest.json")))
        if man.get("files") != card.get("data"):
            raise RuntimeError("built adult does not match tasks/adult/card.json's digests")
        rec = lambda f: records(open(os.path.join(d, f), "rb").read())
        X = np.array([list(r) for r in rec("train.in")], dtype=np.float64)
        y = np.array([r[0] for r in rec("train.key")])
        DX = np.array([list(r) for r in rec("dev.in")], dtype=np.float64)
        dy = np.array([r[0] for r in rec("dev.key")])
    return X[:ROWS], y[:ROWS], DX, dy


def records(b):
    i, out = 0, []
    while i < len(b):
        n = int.from_bytes(b[i:i + 4], "little")
        out.append(b[i + 4:i + 4 + n]); i += 4 + n
    return out


def run():
    sk = tempfile.mkdtemp(prefix="lane-sk-")
    r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--target", sk, "--break-system-packages", SKLEARN],
                       capture_output=True, text=True)
    if r.returncode:
        return {"error": "install failed: " + r.stderr[-400:]}
    sys.path.insert(0, sk)
    import numpy as np
    try:
        X, y, DX, dy = adult(np)
    except Exception as e:   # the trusted side could not build the data: invalid, not a jail result
        return {"error": f"adult not built: {e}"}
    sys.path.insert(0, os.path.join(ROOT, "runner"))
    import jail as J
    try:
        check = J.check()
    except Exception as e:
        return {"error": f"jail check failed: {e}"}
    import loop as L
    work = tempfile.mkdtemp(prefix="lane-w-")
    os.chmod(work, 0o777)
    for name, a in (("X", X), ("y", y), ("DX", DX), ("dy", dy)):
        np.save(os.path.join(work, name + ".npy"), a)
    with open(os.path.join(work, "probe.py"), "w") as f:
        f.write(PROBE)
    t = time.time()
    p = J.jail([sys.executable, "-s", "-P", "/w/probe.py", "/w", "/sk"], [(work, "/w", True), (sk, "/sk", False)], timeout=120)
    probe = {}
    if os.path.exists(os.path.join(work, "probe.json")):
        probe = json.load(open(os.path.join(work, "probe.json")))
    with open(os.path.join(ROOT, GBDT_DEV[0])) as f:
        gbdt = json.load(f)["candidates"][GBDT_DEV[1]]["mean"]
    return {"jail_mode": L.JAIL["mode"], "exit": p.returncode, "outer_wall_s": time.time() - t,
            "stderr_tail": p.stderr.decode(errors="replace")[-1500:], "probe": probe, "rows": int(len(X)),
            "dev_items": int(len(DX)), "label_gbdt_dev": gbdt, "jail_check": str(check)[:500]}


def rule(result):
    if "error" in result:
        return {"verdict": "invalid", "why": result["error"]}
    stages = result.get("probe", {}).get("stages", [])
    if result.get("exit") == 0 and stages == ["import", "fit", "predict"]:
        return {"verdict": "holds", "why": f"import, fit and predict finished in the jail ({result.get('jail_mode')}); "
                                           f"dev accuracy {result['probe'].get('dev_accuracy')}"}
    nxt = next((s for s in ("import", "fit", "predict") if s not in stages), "exit")
    return {"verdict": "fails", "why": f"stopped at {nxt} (exit {result.get('exit')}, jail {result.get('jail_mode')}): "
                                       + result.get("stderr_tail", "")[-300:]}
