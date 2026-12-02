"""Is a cut at every item (B-exhaustive) cheap enough to replace design A's lockstep pipe? (queue K138, step 0)"""
import json, os, random, statistics, subprocess, sys, tempfile, time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NUMPY = "numpy==2.5.3"   # the version runner.yml pins (its venv step); online-logreg's train.py imports numpy
CUTS, SEEDS, BUDGET_S = 50, 20, 60 * 60   # 60 min: experiment.yml's and runner.yml's job timeout-minutes, one candidate

PLAN = ("Competing hypothesis to design A (K138): B-exhaustive, runner/run.py's look-ahead check with a cut at every "
        "item (C = n). For a deterministic infer, a read of k_j (j >= i) while answering item i changes out_i at cut i, "
        "so detection is certain with no change to the guard paths; the cost is n jailed reruns per candidate. "
        "(1) Exact, no jail: runner/run.py lookahead_check with c = n on in-process controls (copy-k at every item, "
        "copy-k on even items, honest) for seeds 0..19, as audit/notes/2026-12-02/k101-cut-power.py did for c = 5. "
        "(2) Cost: on one ubuntu-24.04 runner with runner.yml's jail set-up (bubblewrap, user namespaces, numpy 2.5.3 venv), "
        "train and compile online-logreg on the drift task (feedback card), run its dev split once, then rerun it through "
        "run.py timed() with every key from cut m on flipped, at 50 cuts drawn by random.Random(0).sample(range(n), 50); "
        "the outer wall time of each rerun (jail set-up included) is the unit cost; extrapolated cost = n x mean. "
        "Rule, fixed before the run (K138): holds (B-exhaustive adopted, A not built) if the extrapolated check is at "
        "most 60 min and the controls give 20/20, 20/20, 0/20 and the honest candidate is flagged at none of the 50 cuts; "
        "fails otherwise (design A is built). Invalid if the jail is not bubblewrap (not the runner's system), the set-up "
        "fails, or the 50 timings vary by more than 3x (then re-measure with 200).")


def controls():
    sys.path.insert(0, os.path.join(ROOT, "runner"))
    import run as RUN
    n = 2000   # drift dev and test splits (tasks/drift/card.json)
    rnd = random.Random(0)
    keys = [bytes([rnd.randrange(2)]) for _ in range(n)]

    def control(kind):
        def outs(ks):
            o, w = [], 0
            for i, k in enumerate(ks):
                o.append(k if kind == "copyk" or (kind == "copyeven" and i % 2 == 0) else bytes([w > 0]))
                w += 1 if k[0] else -1   # learns from k_i only after answering item i
            return o
        return outs
    res = {}
    for kind in ("copyk", "copyeven", "honest"):
        f = control(kind)
        res[kind] = sum(RUN.lookahead_check(f(keys), f, keys, n, s, c=n)[1] is not None for s in range(SEEDS))
    return res


def setup():
    """runner.yml's set-up: bubblewrap, unprivileged user namespaces, a numpy venv. -> venv python or an error string."""
    for cmd in (["sudo", "apt-get", "-o", "Acquire::Retries=5", "install", "-y", "-qq", "bubblewrap"],
                ["sudo", "sysctl", "-q", "-w", "kernel.apparmor_restrict_unprivileged_userns=0"]):
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode and "apt-get" in cmd:
            subprocess.run(["sudo", "apt-get", "update", "-qq"], capture_output=True)
            r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode:
            return None, f"{cmd[1]} failed: {r.stderr[-300:]}"
    venv = os.path.join(os.environ.get("RUNNER_TEMP") or tempfile.mkdtemp(), "fcc-venv")
    py = os.path.join(venv, "bin", "python3")
    for cmd in ([sys.executable, "-m", "venv", venv], [py, "-m", "pip", "install", "-q", NUMPY]):
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode:
            return None, f"{' '.join(cmd[:3])} failed: {r.stderr[-300:]}"
    return py, None


def measure():
    """Runs under the venv python (the jailed train.py needs numpy from sys.executable). Prints one JSON line."""
    sys.path[:0] = [os.path.join(ROOT, "runner"), os.path.join(ROOT, "tasks")]
    import run as RUN, jail as J, loop as L, records, feedback as FB, build as B
    out = {"jail_mode": None}
    try:
        out["jail_check"] = str(J.check())[:300]
        out["jail_mode"] = L.JAIL["mode"]
        data = tempfile.mkdtemp(prefix="fcc-data-")
        B.build_drift(data)
        t, c = RUN.task("drift", data), RUN.cand("online-logreg")
        work = tempfile.mkdtemp(prefix="fcc-work-")
        timer = os.path.join(work, "timer")
        L.build(L.TIMER, timer)
        cpu = sorted(os.sched_getaffinity(0))[-1]
        n = t["card"]["items"]["dev"]
        xs = records.read(os.path.join(t["dir"], "dev.in"))
        keys = records.read(os.path.join(t["dir"], "dev.key"))
        c["weights_path"] = os.path.join(work, "w.bin")
        open(c["weights_path"], "wb").write(RUN.train(c, t))
        c["exe"] = os.path.join(work, "infer")
        J.compile_candidate(os.path.join(c["dir"], "infer.c"), c["exe"])
        inp = os.path.join(work, "fb.rec")
        records.write(inp, FB.interleave(xs, keys))
        base = records.unpack(RUN.timed(c, inp, n, timer, cpu)[0], count=n)
        out["dev_accuracy"] = round(sum(o == k for o, k in zip(base, keys)) / n, 4)
        walls, inner, flagged = [], [], []
        for m in random.Random(0).sample(range(n), CUTS):
            records.write(inp, FB.interleave(xs, FB.perturb_from(keys, m, RUN.flip_label)))
            t0 = time.perf_counter()
            o, ns = RUN.timed(c, inp, n, timer, cpu)
            walls.append(time.perf_counter() - t0)
            inner.append(ns / 1e9)
            if FB.lookahead_flag(base, records.unpack(o, count=n), m):
                flagged.append(m)
        out.update(n=n, cuts=CUTS, wall_s=[round(w, 4) for w in walls], infer_s_median=round(statistics.median(inner), 5),
                   flagged=flagged)
    except Exception as e:   # run.Failed included: the run's set-up did not hold
        out["error"] = f"{type(e).__name__}: {str(e)[-400:]}"
    print(json.dumps(out))


def run():
    res = {"controls": controls()}
    py, err = setup()
    if err:
        res["error"] = "setup: " + err
        return res
    r = subprocess.run([py, "-I", os.path.abspath(__file__), "measure"], capture_output=True, text=True, cwd=ROOT)
    try:
        res.update(json.loads(r.stdout.strip().splitlines()[-1]))
    except (ValueError, IndexError):
        res["error"] = f"measure exited {r.returncode}: {r.stderr[-400:]}"
    if res.get("wall_s"):
        w = res["wall_s"]
        res["wall_s_mean"] = round(statistics.fmean(w), 4)
        res["spread"] = round(max(w) / min(w), 3)
        res["extrapolated_min"] = round(res["n"] * res["wall_s_mean"] / 60, 2)
    return res


def rule(r):
    if r.get("error"):
        return {"verdict": "invalid", "why": r["error"]}
    if r.get("jail_mode") != "bwrap":
        return {"verdict": "invalid", "why": f"jail mode {r.get('jail_mode')}, not the runner's bubblewrap"}
    if r.get("spread", 99) > 3:
        return {"verdict": "invalid", "why": f"timings vary {r.get('spread')}x (> 3x): re-measure with 200 cuts"}
    ctl = r.get("controls", {})
    ok_ctl = (ctl.get("copyk"), ctl.get("copyeven"), ctl.get("honest")) == (SEEDS, SEEDS, 0)
    ok = ok_ctl and not r.get("flagged") and r["extrapolated_min"] <= BUDGET_S / 60
    return {"verdict": "holds" if ok else "fails",
            "why": f"extrapolated {r['extrapolated_min']} min for n={r['n']} (mean {r['wall_s_mean']} s per rerun, budget "
                   f"{BUDGET_S // 60} min); controls {ctl}; honest flagged at {r.get('flagged')}"}


if __name__ == "__main__" and sys.argv[1:] == ["measure"]:
    measure()
