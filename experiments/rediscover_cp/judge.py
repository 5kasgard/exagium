"""Judge for experiments/rediscover_cp (fixed with PLAN.md before any run; the worker never sees or edits it).

python3 -I judge.py CANDIDATE_RCP_LEARNER_PY OUT_JSON

The candidate runs only in fresh child processes, in a temporary folder holding a copy of itself and the frozen
reference, so it cannot change the judge's reference, inputs or timer, or carry results from one run to the next.
1. rcp_reference.py must be byte-identical to the frozen copy (sha256 in PLAN.md).
2. The reference's time at full size is estimated first, before any candidate code runs.
3. Full size, 3 seeds (7777-7779: 3,800 rows, 256 bits, 10 classes, 32 rules): the candidate's rules must hash to the
   reference's, computed once by rcp_reference.train(); full_reference.json keeps only their sha256 (its own sha256 is
   in PLAN.md), so the answers cannot be read from it. Each run is
   timed from outside its child process (start-up included); the slowest of the 3 counts. The reference's time is
   estimated here and now, on the same machine (reference_estimate_s); its measured times are in full_reference.json.
   Run the judge on an otherwise idle machine (loadavg_at_start is recorded).
4. Same rules on 40 small held-out tables (seeds 1000-1039), 8 mid-size ones (seeds 2000-2007: 1,000 rows, 24-38 bits,
   4-7 classes) and 4 from a second generator (seeds 3000-3003: random labels, p = 0.5, many ties), each compared with
   rcp_reference.train() run here on its own copy of the inputs.
Children run in their own PID namespace where unshare allows it, and their process group is killed after each run.
The judge does not defend against every deliberate cheat (a candidate could still write outside its folder): before a
verdict counts, a separate agent reads the candidate's code for lookups, caching or process tricks (PLAN.md).
Verdict (PLAN.md): pass = all same and slowest run at least 500 times faster than the reference's estimated time;
partial = all same and at least 10 times faster; fail = anything else.
"""
import hashlib, json, os, platform, shutil, subprocess, sys, tempfile, time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import rcp_reference as R  # noqa: E402
from rcp_tables import table  # noqa: E402

PLAN = open(os.path.join(HERE, "PLAN.md")).read()
SHA = {k: PLAN.split(f"{k} sha256: ")[1].split()[0] for k in ("rcp_reference.py", "rcp_tables.py", "full_reference.json")}
SANDBOX = []   # whether each child ran in its own PID namespace (recorded in the result)
PASS_X, PARTIAL_X = 500, 10
RUN_CAP_S = 1200   # over 20 minutes at full size is under 10 times faster than the reference (hours): fail, not waited out
SMALL = [(1000 + s, 30 + 5 * s, 2 + s % 9, 2 + s % 4, 1 + s % 4, 0.3) for s in range(40)]   # seed, rows, bits, classes, planted, p
MID = [(2000 + s, 1000, 24 + 2 * s, 4 + s % 4, 30, 0.15) for s in range(8)]
NOISY = [(3000 + s, 600, 20 + 4 * s, 3 + s, 0, 0.5) for s in range(4)]   # no planted rules, random labels, p = 0.5: many ties
CHILD = """import json, sys
sys.path.insert(0, sys.argv[1])
import numpy as np
from rcp_learner import train
from rcp_tables import table
out = []
for seed, n, nb, C, planted, p in json.load(open(sys.argv[2])):
    B, y = table(seed, n, nb, C, planted=planted, p=p)
    out.append(train(B, y, C))
json.dump(out, open(sys.argv[3], "w"))
"""


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def rules_sha(rules):
    return hashlib.sha256(json.dumps(rules, separators=(",", ":")).encode()).hexdigest()


def child(cand, jobs, cap):
    """Run the candidate on jobs [(seed, n, nb, C, planted, p)] in a fresh process; (rules list or None, wall s, error)."""
    d = tempfile.mkdtemp(prefix="rcp-judge-")
    try:
        shutil.copy(cand, os.path.join(d, "rcp_learner.py"))
        for f in ("rcp_reference.py", "rcp_tables.py"):
            shutil.copy(os.path.join(HERE, f), os.path.join(d, f))
        open(os.path.join(d, "child.py"), "w").write(CHILD)
        json.dump(jobs, open(os.path.join(d, "jobs.json"), "w"))
        env = dict(PATH=os.environ.get("PATH", ""), HOME=d, TMPDIR=d, PYTHONDONTWRITEBYTECODE="1",   # one thread, like the
                   OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")             # reference: a fair one-core race
        cmd = [sys.executable, "-I", os.path.join(d, "child.py"), d, os.path.join(d, "jobs.json"), os.path.join(d, "out.json")]
        if shutil.which("unshare") and subprocess.run(["unshare", "--pid", "--fork", "--mount-proc", "true"],
                                                       capture_output=True).returncode == 0:
            cmd = ["unshare", "--pid", "--fork", "--mount-proc"] + cmd   # the child cannot see the judge's process or its folder
        SANDBOX.append(cmd[0] == "unshare")
        t = time.perf_counter()
        p = subprocess.Popen(cmd, cwd=d, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                             start_new_session=True)
        try:
            so, se = p.communicate(timeout=cap)
        except subprocess.TimeoutExpired:
            so, se = "", f"over {cap} s"
        wall = time.perf_counter() - t
        try:
            os.killpg(p.pid, 9)   # nothing the candidate started outlives its run
        except ProcessLookupError:
            pass
        r = subprocess.CompletedProcess(cmd, p.returncode if p.returncode is not None else -9, so, se)
        if r.returncode:
            return None, wall, (r.stderr or r.stdout)[-800:]
        return json.load(open(os.path.join(d, "out.json"))), wall, None
    finally:
        shutil.rmtree(d, ignore_errors=True)


def reference_estimate_s(seed):
    """The reference's time at full size on this machine now: its cost per candidate rule, measured on 300 sampled
    candidates with 0, 16 and 31 rules in place, interpolated over the 32 steps, times the number of candidates. The
    rules in place are fixed stand-ins (the cost of predict depends on how many rules there are, not which)."""
    B, y = table(seed, 3800, 256, 10, planted=60, p=0.1)
    rules = [[[2 * i, 2 * i + 1], 256 + i % 10] for i in range(32)]
    cands = R.candidates(256, 10)
    idx = np.random.default_rng(0).choice(len(cands), 300, replace=False)
    default = int(np.bincount(y, minlength=10).argmax())
    per = {}
    for k in (0, 16, 31):
        t = time.perf_counter()
        for i in idx:
            R.predict(rules[:k] + [list(cands[i])], 10, default, B)
        per[k] = (time.perf_counter() - t) / len(idx)
    step = np.interp(np.arange(32), [0, 16, 31], [per[0], per[16], per[31]])
    return float(step.sum() * len(cands))


def main(cand, out):
    res = {"candidate": cand, "candidate_sha256": sha(cand), "loadavg_at_start": os.getloadavg(),
           "machine": {"python": platform.python_version(), "numpy": np.__version__, "cpus": os.cpu_count(),
                       "processor": platform.processor() or platform.machine()}}
    full = json.load(open(os.path.join(HERE, "full_reference.json")))
    res["frozen_ok"] = all(sha(os.path.join(HERE, k)) == v for k, v in SHA.items())
    # the reference's time first, before any candidate code has run on this machine
    res["reference_estimate_s"] = reference_estimate_s(full["runs"][0]["seed"])
    res["reference_measured_s"] = [f["seconds"] for f in full["runs"]]
    runs = []
    for f in full["runs"]:   # timed runs next, each in a fresh process
        g, wall, err = child(cand, [[f["seed"], 3800, 256, 10, 60, 0.1]], RUN_CAP_S)
        runs.append({"seed": f["seed"], "same": bool(g) and rules_sha(g[0]) == f["sha256"], "wall_s": wall, "error": err})
    res["full"] = runs
    res["slowest_s"] = max(r["wall_s"] for r in runs)
    res["speedup"] = res["reference_estimate_s"] / res["slowest_s"]
    jobs = [list(j) for j in SMALL + MID + NOISY]
    want = []
    for s, n, nb, C, k, p in jobs:
        B, y = table(s, n, nb, C, planted=k, p=p)
        want.append(R.train(B.copy(), y.copy(), C))
    got, wall, err = child(cand, jobs, 3 * RUN_CAP_S)
    res["heldout_error"] = err
    got = got or [None] * len(jobs)
    res["same_small"] = sum(g == w for g, w in zip(got[:40], want[:40]))
    res["same_mid"] = sum(g == w for g, w in zip(got[40:48], want[40:48]))
    res["same_noisy"] = sum(g == w for g, w in zip(got[48:], want[48:]))
    res["differ_on_seeds"] = [j[0] for j, g, w in zip(jobs, got, want) if g != w]
    res["loadavg_at_end"] = os.getloadavg()
    res["pid_namespace_every_run"] = bool(SANDBOX) and all(SANDBOX)
    exact = (res["frozen_ok"] and res["same_small"] == 40 and res["same_mid"] == 8 and res["same_noisy"] == 4
             and all(r["same"] for r in runs))
    res["verdict"] = ("pass" if exact and res["speedup"] >= PASS_X else
                      "partial" if exact and res["speedup"] >= PARTIAL_X else "fail")
    json.dump(res, open(out, "w"), indent=1)
    print(json.dumps({k: res[k] for k in ("verdict", "same_small", "same_mid", "same_noisy", "slowest_s", "reference_estimate_s",
                                          "speedup", "frozen_ok", "loadavg_at_start", "loadavg_at_end")}))


if __name__ == "__main__":
    main(*sys.argv[1:3])
