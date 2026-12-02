"""Does the first proof task (tasks/minif2f) work under the task contract, with runner/run.py unchanged? (K123 step 2)"""
import hashlib, json, os, shutil, subprocess, sys, tempfile, time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NUMPY = "numpy==2.5.3"   # the version runner.yml pins; tasks/build.py imports numpy

PLAN = ("Question: runner/CONTRACT.md claims one contract holds every kind of task with no task code in the runner, "
        "and names proofs and slow verifiers as untested. tasks/minif2f (243 dev, 243 test statements, openai/miniF2F "
        "4e433ff; proofs checked by metamath-knife v0.3.9 against set.mm 58e397f in check.py) is the first proof task. "
        "Method: build the task with tasks/build.py (data digests must match the card); then checker controls, calling "
        "check.py directly on the dev inputs: (a) '?' for every item, (b) a proof holding '$' (could add an axiom) for "
        "every item, (c) the 45 proofs miniF2F shipped for dev items, each with its last step removed, (d) those 45 "
        "proofs as shipped; then runner/run.py evaluate (this commit's file, not edited by this change) on dev with the "
        "floor candidate proof-unknown, after installing valgrind and bubblewrap on this throwaway runner. Rule, fixed "
        "before the run: holds if (a), (b) and (c) score 0 on every item, (d) scores 1 on at least one item, and run.py "
        "finishes with exit 0 and proof-unknown's dev mean is 0. Fails if a control scores wrongly or run.py cannot run "
        "the task (the contract fails for proofs: CONTRACT.md's own test). Invalid if the task, set.mm or the verifier "
        "cannot be built, or (d) scores 0 everywhere (then the checker passes nothing and cannot be judged). Reported: "
        "how many of the 45 shipped proofs still verify against today's set.mm (proofs from 2021 may break as set.mm "
        "changes), seconds per item in the checker, and run.py's wall time.")


def sh(*a, **k):
    return subprocess.run(list(a), capture_output=True, text=True, **k)


def numpy_dir():
    d = tempfile.mkdtemp(prefix="np-")
    sh(sys.executable, "-m", "pip", "install", "-q", "--target", d, "--break-system-packages", NUMPY)
    sys.path.insert(0, d)
    return d


def write_records(path, recs):
    with open(path, "wb") as f:
        for r in recs:
            f.write(len(r).to_bytes(4, "little") + r)


def check(built, outs):
    d = os.path.join(built, "minif2f")
    with tempfile.NamedTemporaryFile(delete=False) as f:
        pass
    write_records(f.name, outs)
    t = time.time()
    r = sh(sys.executable, "-I", os.path.join(ROOT, "tasks", "minif2f", "check.py"),
           os.path.join(d, "dev.in"), os.path.join(d, "dev.key"), f.name, timeout=3600)
    os.unlink(f.name)
    if r.returncode:
        return None, time.time() - t, r.stderr[-400:]
    return [json.loads(x)["score"] for x in r.stdout.splitlines()], time.time() - t, ""


def run():
    npd = numpy_dir()
    sys.path.insert(0, os.path.join(ROOT, "tasks"))
    sys.path.insert(0, os.path.join(ROOT, "tasks", "minif2f"))
    import build as B, source as S
    built, cache = tempfile.mkdtemp(prefix="built-"), tempfile.mkdtemp(prefix="dl-")
    try:
        B.build_minif2f(built, cache)
    except BaseException as e:   # SystemExit included: a pin or a build step failed
        return {"error": f"task not built: {e}"}
    card = json.load(open(os.path.join(ROOT, "tasks", "minif2f", "card.json")))
    man = json.load(open(os.path.join(built, "minif2f", "manifest.json")))
    if man["files"] != card["data"]:
        return {"error": "built data does not match the card's digests"}
    dev = S.statements(cache)["valid"]
    n = len(dev)
    shipped = {i: r[2] for i, r in enumerate(dev) if r[2]}
    out = {"items": n, "shipped_proofs": len(shipped)}
    a, ta, ea = check(built, [b"?"] * n)
    b, tb, eb = check(built, [b"a1i $. evil $a |- ph"] * n)
    cut = [((" ".join(shipped[i].split()[:-1])).encode() if i in shipped else b"?") for i in range(n)]
    c, tc, ec = check(built, cut)
    full = [(shipped[i].encode() if i in shipped else b"?") for i in range(n)]
    d, td, ed = check(built, full)
    if None in (a, b, c, d):
        return dict(out, error="checker failed: " + (ea or eb or ec or ed))
    out.update(question_ones=sum(a), dollar_ones=sum(b), cut_ones=sum(c), shipped_ones=sum(d),
               shipped_not_verifying=[dev[i][0] for i in shipped if d[i] == 0],
               seconds_per_item=round(td / n, 3), checker_seconds=[round(x, 1) for x in (ta, tb, tc, td)])
    if not (shutil.which("valgrind") and shutil.which("bwrap")):
        sh("sudo", "apt-get", "-o", "Acquire::Retries=5", "update", "-qq")
        sh("sudo", "apt-get", "-o", "Acquire::Retries=5", "install", "-y", "-qq", "valgrind", "bubblewrap")
    env = dict(os.environ, PYTHONPATH=npd)
    res = os.path.join(tempfile.mkdtemp(), "dev.json")
    t = time.time()
    r = sh(sys.executable, os.path.join(ROOT, "runner", "run.py"), "evaluate", "--data", built, "--task", "minif2f",
           "--cand", "proof-unknown", "--split", "dev", "--rounds", "1", "--out", res, env=env, timeout=3000)
    out.update(run_py_exit=r.returncode, run_py_seconds=round(time.time() - t, 1), run_py_tail=(r.stdout + r.stderr)[-800:],
               run_py_sha256=hashlib.sha256(open(os.path.join(ROOT, "runner", "run.py"), "rb").read()).hexdigest())
    if r.returncode == 0:
        c = json.load(open(res))["candidates"]["proof-unknown"]
        out.update(floor_mean=c["mean"], floor_ir_per_item=c.get("ir_per_item"))
    return out


def rule(result):
    if "error" in result:
        return {"verdict": "invalid", "why": result["error"]}
    if result.get("shipped_ones", 0) == 0:
        return {"verdict": "invalid", "why": "no shipped proof verified: the checker passes nothing and cannot be judged"}
    wrong = [k for k in ("question_ones", "dollar_ones", "cut_ones") if result.get(k) != 0]
    if wrong:
        return {"verdict": "fails", "why": f"controls that must score 0 did not: {wrong}"}
    if result.get("run_py_exit") != 0 or result.get("floor_mean") != 0:
        return {"verdict": "fails", "why": f"run.py exit {result.get('run_py_exit')}, floor mean {result.get('floor_mean')}: "
                                           + result.get("run_py_tail", "")[-300:]}
    return {"verdict": "holds", "why": f"controls right; {result['shipped_ones']} of {result['shipped_proofs']} shipped "
                                       f"proofs verify; run.py ran the task unchanged ({result['run_py_seconds']} s)"}
