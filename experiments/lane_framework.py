"""Can a framework candidate (scikit-learn) run inside the runner's jail and runner/run.py unchanged? (queue K124, K126)"""
import hashlib, json, os, shutil, subprocess, sys, tempfile, time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NUMPY = "numpy==2.5.3"             # the version runner.yml pins; label-linear/train.py imports numpy
SKLEARN = "scikit-learn==1.9.1"   # newest on PyPI, 2026-12-02; numpy and scipy come as its dependencies
ROWS = 1000                        # the review's "cheaper test": one small fit, not a full benchmark
GBDT_DEV = ("runner/results/2026-11-20-p5a/dev-adult.json", "label-gbdt")   # reported beside, not judged

PLAN = ("Question (library plan, 'measurement lanes'): the pure lane (numpy train, C infer, counted instructions) stays "
        "as it is; can a framework lane run CPU frameworks inside the same bwrap jail and runner/run.py contract? "
        "Install " + SKLEARN + " into a folder outside the jail (the trusted install step), bind it read-only, and "
        "inside runner/jail.py's jail() in bwrap mode (rlimits, seccomp filter, no network, CPU 120 s) verify both: "
        "(a) one script in stages: import sklearn; fit HistGradientBoostingClassifier(random_state=0) on the first "
        "1,000 rows of adult's train split; predict adult's dev split; and (b) a minimal framework candidate "
        "(train.py + predict.py) running end-to-end through runner/run.py evaluate --framework-dir on adult without "
        "modifying any task card or checker. Rule, fixed before the run: holds if jail_mode is bwrap, all three probe "
        "stages finish with exit 0, and the runner end-to-end check passes with lane=framework, wall_s >= 0, "
        "maxrss_kb > 0, and instructions=null. Fails otherwise; invalid if adult cannot build, install/setup fails, "
        "jail check fails, or jail_mode is not bwrap (host precondition missing). Reported, not judged: dev accuracy "
        "against label-gbdt's 0.8664, wall seconds, peak memory.")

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

FW_TRAIN_PY = r'''
import json, pickle, struct, sys
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

def read_records(path):
    data = open(path, "rb").read()
    i, out = 0, []
    while i < len(data):
        n = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + n])
        i += 4 + n
    return out

card = json.load(open(sys.argv[1]))
d = card["input"]["bytes"]
X = np.frombuffer(b"".join(read_records(sys.argv[2])), dtype=np.uint8).reshape(-1, d).astype(np.float64)
y = np.array([r[0] for r in read_records(sys.argv[3])], dtype=np.int64)
m = HistGradientBoostingClassifier(random_state=0, max_iter=20).fit(X[:1000], y[:1000])
with open(sys.argv[4], "wb") as f:
    pickle.dump((d, m), f, protocol=4)
'''

FW_PREDICT_PY = r'''
import pickle, struct, sys
import numpy as np
import sklearn  # noqa: F401  (verifies read-only framework mount visibility during predict)

def read_records(path):
    data = open(path, "rb").read()
    i, out = 0, []
    while i < len(data):
        n = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + n])
        i += 4 + n
    return out

n = int(sys.argv[3])
if n == 0:
    sys.exit(0)
with open(sys.argv[1], "rb") as f:
    d, m = pickle.load(f)
recs = read_records(sys.argv[2])
X = np.frombuffer(b"".join(recs), dtype=np.uint8).reshape(len(recs), d).astype(np.float64)
preds = m.predict(X)
buf = bytearray()
for p in preds:
    buf += struct.pack("<I", 1) + bytes([int(p)])
sys.stdout.buffer.write(buf)
'''


def _sha_file(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def build_adult(np, out_dir):
    import importlib.util
    spec = importlib.util.spec_from_file_location("tasks_build", os.path.join(ROOT, "tasks", "build.py"))
    B = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(B)
    with tempfile.TemporaryDirectory() as cache:
        B.build_label(out_dir, cache, ["adult"])
    d = os.path.join(out_dir, "adult")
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


def adult(np):
    with tempfile.TemporaryDirectory() as out:
        return build_adult(np, out)


def records(b):
    i, out = 0, []
    while i < len(b):
        n = int.from_bytes(b[i:i + 4], "little")
        out.append(b[i + 4:i + 4 + n]); i += 4 + n
    return out


def setup():
    """experiment.yml host set-up: bubblewrap, valgrind, unprivileged userns, and a numpy venv."""
    for cmd in (["sudo", "apt-get", "-o", "Acquire::Retries=5", "install", "-y", "-qq", "bubblewrap", "valgrind"],
                ["sudo", "sysctl", "-q", "-w", "kernel.apparmor_restrict_unprivileged_userns=0"]):
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode and "apt-get" in cmd:
            subprocess.run(["sudo", "apt-get", "update", "-qq"], capture_output=True)
            r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode:
            return None, None, f"{cmd[1]} failed: {r.stderr[-300:]}"
    venv = tempfile.mkdtemp(prefix="lf-venv-")
    py = os.path.join(venv, "bin", "python3")
    for cmd in ([sys.executable, "-m", "venv", venv], [py, "-m", "pip", "install", "-q", NUMPY]):
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode:
            return None, venv, f"{' '.join(cmd[:3])} failed: {r.stderr[-300:]}"
    return py, venv, None


def verify_runner_e2e(sk, built_dir, py=None):
    card_path = os.path.join(ROOT, "tasks", "adult", "card.json")
    checker_path = os.path.join(ROOT, "runner", "checkers", "label.py")
    before = (_sha_file(card_path), _sha_file(checker_path))
    with tempfile.TemporaryDirectory(prefix="lane-e2e-") as tmp:
        cand_dir = os.path.join(tmp, "fw-sklearn-probe")
        os.makedirs(cand_dir)
        with open(os.path.join(cand_dir, "train.py"), "w") as f:
            f.write(FW_TRAIN_PY)
        with open(os.path.join(cand_dir, "predict.py"), "w") as f:
            f.write(FW_PREDICT_PY)
        out_json = os.path.join(tmp, "out.json")
        cmd = [py or sys.executable, os.path.join(ROOT, "runner", "run.py"), "evaluate",
               "--data", built_dir, "--task", "adult",
               "--cand", "majority", "label-linear", cand_dir,
               "--framework-dir", sk, "--rounds", "2", "--out", out_json]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
        after = (_sha_file(card_path), _sha_file(checker_path))
        unchanged = before == after
        if proc.returncode != 0 or not os.path.isfile(out_json):
            return {"ok": False, "exit": proc.returncode, "contract_unchanged": unchanged,
                    "stderr_tail": proc.stderr[-800:]}
        res = json.load(open(out_json))
        c = res.get("candidates", {}).get("fw-sklearn-probe", {})
        ok = (unchanged
              and c.get("lane") == "framework"
              and c.get("instructions") is None
              and isinstance(c.get("wall_s"), (int, float)) and c["wall_s"] >= 0
              and isinstance(c.get("maxrss_kb"), int) and c["maxrss_kb"] > 0
              and len(c.get("items", [])) == res.get("n"))
        return {"ok": ok, "exit": proc.returncode, "lane": c.get("lane"),
                "instructions": c.get("instructions"), "wall_s": c.get("wall_s"),
                "maxrss_kb": c.get("maxrss_kb"), "mean": c.get("mean"),
                "lanes": res.get("lanes"), "contract_unchanged": unchanged}


def measure():
    """Runs under the venv python (jailed train.py and probe need numpy from sys.executable). Prints one JSON line."""
    sk = tempfile.mkdtemp(prefix="lane-sk-")
    built_dir = tempfile.mkdtemp(prefix="lane-built-")
    work = tempfile.mkdtemp(prefix="lane-w-")
    try:
        r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--target", sk, SKLEARN],
                           capture_output=True, text=True)
        if r.returncode:
            print(json.dumps({"error": "install failed: " + r.stderr[-400:]}))
            return
        sys.path.insert(0, sk)
        import numpy as np
        try:
            X, y, DX, dy = build_adult(np, built_dir)
        except Exception as e:   # the trusted side could not build the data: invalid, not a jail result
            print(json.dumps({"error": f"adult not built: {e}"}))
            return
        sys.path.insert(0, os.path.join(ROOT, "runner"))
        import jail as J
        try:
            check = J.check()
        except Exception as e:
            print(json.dumps({"error": f"jail check failed: {e}"}))
            return
        import loop as L
        os.chmod(work, 0o777)
        for name, a in (("X", X), ("y", y), ("DX", DX), ("dy", dy)):
            np.save(os.path.join(work, name + ".npy"), a)
        with open(os.path.join(work, "probe.py"), "w") as f:
            f.write(PROBE)
        t = time.time()
        p = J.jail([sys.executable, "-s", "-P", "/w/probe.py", "/w", "/sk"],
                   [(work, "/w", True), (sk, "/sk", False)], timeout=120)
        probe = {}
        if os.path.exists(os.path.join(work, "probe.json")):
            probe = json.load(open(os.path.join(work, "probe.json")))
        runner_e2e = verify_runner_e2e(sk, built_dir, py=sys.executable) if (L.JAIL["mode"] == "bwrap" and p.returncode == 0) else None
        with open(os.path.join(ROOT, GBDT_DEV[0])) as f:
            gbdt = json.load(f)["candidates"][GBDT_DEV[1]]["mean"]
        print(json.dumps({
            "jail_mode": L.JAIL["mode"], "exit": p.returncode, "outer_wall_s": time.time() - t,
            "stderr_tail": p.stderr.decode(errors="replace")[-1500:], "probe": probe, "rows": int(len(X)),
            "dev_items": int(len(DX)), "label_gbdt_dev": gbdt, "jail_check": str(check)[:500],
            "runner_e2e": runner_e2e,
        }))
    finally:
        shutil.rmtree(sk, ignore_errors=True)
        shutil.rmtree(built_dir, ignore_errors=True)
        shutil.rmtree(work, ignore_errors=True)


def run():
    py, venv_dir, err = setup()
    try:
        if err:
            return {"error": "setup: " + err}
        r = subprocess.run([py, "-I", os.path.abspath(__file__), "measure"],
                           capture_output=True, text=True, cwd=ROOT)
        try:
            return json.loads(r.stdout.strip().splitlines()[-1])
        except (ValueError, IndexError):
            return {"error": f"measure exited {r.returncode}: {r.stderr[-400:]}"}
    finally:
        if venv_dir:
            shutil.rmtree(venv_dir, ignore_errors=True)


def rule(result):
    if not isinstance(result, dict) or "error" in result or "exit" not in result:
        why = result.get("error", "missing required result fields") if isinstance(result, dict) else "invalid result"
        return {"verdict": "invalid", "why": why}
    stages = result.get("probe", {}).get("stages", [])
    if result.get("exit") != 0 or stages != ["import", "fit", "predict"]:
        nxt = next((s for s in ("import", "fit", "predict") if s not in stages), "exit")
        return {"verdict": "fails", "why": f"stopped at {nxt} (exit {result.get('exit')}, jail {result.get('jail_mode')}): "
                                           + result.get("stderr_tail", "")[-300:]}
    if result.get("jail_mode") != "bwrap":
        return {"verdict": "invalid", "why": f"jail mode {result.get('jail_mode')!r}, not bubblewrap (host precondition missing)"}
    if "runner_e2e" in result:
        e2e = result["runner_e2e"]
        if not isinstance(e2e, dict) or not e2e.get("ok"):
            return {"verdict": "fails", "why": f"runner framework lane e2e failed: {e2e}"}
    return {"verdict": "holds", "why": f"import, fit and predict finished in the jail ({result.get('jail_mode')}); "
                                       f"dev accuracy {result['probe'].get('dev_accuracy')}"}


if __name__ == "__main__" and sys.argv[1:] == ["measure"]:
    measure()
