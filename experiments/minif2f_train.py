"""Are minif2f's train items (set.mm's own theorems, K128) real, checkable proofs, and does the runner still run?"""
import json, os, random, subprocess, sys, tempfile, time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NUMPY = "numpy==2.5.3"
SAMPLE, SEED, NEED = 200, 0, 196   # 98%: lets a few theorems with variables declared only inside their block fail

PLAN = ("Question: K128 turns set.mm 58e397f's 48,492 proved theorems into minif2f's train split, each re-wrapped "
        "after set.mm with its enclosing $d and $e and renamed (tasks/minif2f/train_split.py). Re-wrapping could break "
        "an item (a variable declared only inside its block, a renamed hypothesis a normal proof names), and then the "
        "train split would teach wrong pairs. Test: build the task (card digests must match), take 200 train items at "
        "random (seed 0), splice each key (the proof) into its input and verify with the task's own check.py "
        "functions (metamath-knife v0.3.9 against set.mm). Then runner/run.py, unedited, evaluates the floor on dev with "
        "the 48,492-item train split in place. Rule, fixed before the run: holds if at least 196 of 200 verify and "
        "run.py exits 0 with the floor at 0. Fails otherwise (the failing labels are listed). Invalid if the task or "
        "verifier cannot be built.")


def sh(*a, **k):
    return subprocess.run(list(a), capture_output=True, text=True, **k)


def run():
    npd = tempfile.mkdtemp(prefix="np-")
    sh(sys.executable, "-m", "pip", "install", "-q", "--target", npd, "--break-system-packages", NUMPY)
    sys.path[:0] = [npd, os.path.join(ROOT, "tasks"), os.path.join(ROOT, "tasks", "minif2f")]
    import build as B, check as C, source as S
    built, cache = tempfile.mkdtemp(prefix="built-"), tempfile.mkdtemp(prefix="dl-")
    try:
        B.build_minif2f(built, cache)
    except BaseException as e:
        return {"error": f"task not built: {e}"}
    card = json.load(open(os.path.join(ROOT, "tasks", "minif2f", "card.json")))
    if json.load(open(os.path.join(built, "minif2f", "manifest.json")))["files"] != card["data"]:
        return {"error": "built data does not match the card's digests"}
    d = os.path.join(built, "minif2f")
    ins, keys = C.records(os.path.join(d, "train.in")), C.records(os.path.join(d, "train.key"))
    pick = sorted(random.Random(SEED).sample(range(len(ins)), SAMPLE))
    exe, setmm = os.path.join(S.CACHE, "bin", "metamath-knife"), os.path.join(S.CACHE, "set.mm")
    t = time.time()
    with tempfile.TemporaryDirectory() as work:
        base = C.run_knife(exe, setmm, "", work)
        bad = [ins[i].decode().split()[ins[i].decode().split().index("$p") - 1] for i in pick
               if C.run_knife(exe, setmm, C.splice(ins[i].decode(), keys[i]), work) != base]
    out = {"train_items": len(ins), "sample": SAMPLE, "verify": SAMPLE - len(bad), "not_verifying": bad,
           "seconds_per_item": round((time.time() - t) / SAMPLE, 3)}
    if not os.path.exists("/usr/bin/valgrind") or not os.path.exists("/usr/bin/bwrap"):
        sh("sudo", "apt-get", "-o", "Acquire::Retries=5", "update", "-qq")
        sh("sudo", "apt-get", "-o", "Acquire::Retries=5", "install", "-y", "-qq", "valgrind", "bubblewrap")
    res = os.path.join(tempfile.mkdtemp(), "dev.json")
    t = time.time()
    r = sh(sys.executable, os.path.join(ROOT, "runner", "run.py"), "evaluate", "--data", built, "--task", "minif2f",
           "--cand", "proof-unknown", "--split", "dev", "--rounds", "1", "--out", res,
           env=dict(os.environ, PYTHONPATH=npd), timeout=3000)
    out.update(run_py_exit=r.returncode, run_py_seconds=round(time.time() - t, 1), run_py_tail=(r.stdout + r.stderr)[-600:])
    if r.returncode == 0:
        out["floor_mean"] = json.load(open(res))["candidates"]["proof-unknown"]["mean"]
    return out


def rule(result):
    if "error" in result:
        return {"verdict": "invalid", "why": result["error"]}
    if result["verify"] < NEED:
        return {"verdict": "fails", "why": f"{result['verify']} of {result['sample']} train items verify: {result['not_verifying'][:10]}"}
    if result.get("run_py_exit") != 0 or result.get("floor_mean") != 0:
        return {"verdict": "fails", "why": f"run.py exit {result.get('run_py_exit')}: {result.get('run_py_tail', '')[-200:]}"}
    return {"verdict": "holds", "why": f"{result['verify']} of {result['sample']} train items verify; run.py ran ({result['run_py_seconds']} s)"}
