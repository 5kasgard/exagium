"""P34 first step, rerun with the harness fixed: the same rule as minif2f_lean_task.py."""
import json, os, sys, tempfile, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import minif2f_lean_task as T  # noqa: E402

ROOT = T.ROOT
PLAN = ("Why a rerun: minif2f_lean_task (rule fixed in 072c1e92) failed by its rule in run 46992575751, but on a harness "
        "fault, not the task: it ran lean-tactics alone, and runner/run.py refuses an evaluation without the task's "
        "baseline ('every evaluation must include the baselines'). Everything else held there: all six checker controls "
        "right, the floor lean-sorry 0.0000 on 256 dev items in 568 s through run.py unedited. That record stands. This "
        "file changes only the harness: one run.py evaluate with both candidates, as run.py requires; build and "
        "controls as before. The rule is minif2f_lean_task's, unchanged: " + T.PLAN.split("Rule, fixed before the run: ")[1])


def run():
    npd = tempfile.mkdtemp(prefix="np-")
    T.sh(sys.executable, "-m", "pip", "install", "-q", "--target", npd, "--break-system-packages", T.NUMPY)
    sys.path[:0] = [npd, os.path.join(ROOT, "tasks"), os.path.join(ROOT, "tasks", "minif2f_lean")]
    import build as B, check as C, lean_source as S
    built = tempfile.mkdtemp(prefix="built-")
    t0 = time.time()
    try:
        B.build_minif2f_lean(built)
    except BaseException as e:
        return {"error": f"task not built: {e}"}
    out = {"build_min": round((time.time() - t0) / 60, 2)}
    card = json.load(open(os.path.join(ROOT, "tasks", "minif2f_lean", "card.json")))
    if json.load(open(os.path.join(built, "minif2f_lean", "manifest.json")))["files"] != card["data"]:
        return dict(out, error="built data does not match the card's digests")
    rows = {r[0]: r for r in S.statements(os.path.join(S.PROJECT, S.SPLITS["test"]))}
    a, b = rows["mathd_numbertheory_66"], rows["mathd_algebra_302"]
    work = tempfile.mkdtemp(prefix="ctl-", dir=S.PROJECT)
    controls = {"shipped_66": (a[1], a[2].replace(" ; ", "\n"), 1), "shipped_302": (b[1], b[2].replace(" ; ", "\n"), 1),
                "sorry": (a[1], "sorry", 0), "native_decide": (a[1], "native_decide", 0),
                "axiom": (a[1], "exact cheat\naxiom cheat : 194 % 11 = 7", 0), "exit": (a[1], "rfl\n#exit", 0)}
    out["controls"] = {k: C.score(s, p, work) for k, (s, p, _) in controls.items()}
    out["controls_expected"] = {k: v[2] for k, v in controls.items()}
    if not (os.path.exists("/usr/bin/valgrind") and os.path.exists("/usr/bin/bwrap")):
        T.sh("sudo", "apt-get", "-o", "Acquire::Retries=5", "update", "-qq")
        T.sh("sudo", "apt-get", "-o", "Acquire::Retries=5", "install", "-y", "-qq", "valgrind", "bubblewrap")
    res = os.path.join(tempfile.mkdtemp(), "dev.json")
    t = time.time()
    r = T.sh(sys.executable, os.path.join(ROOT, "runner", "run.py"), "evaluate", "--data", built, "--task", "minif2f_lean",
             "--cand", "lean-sorry", "lean-tactics", "--split", "dev", "--rounds", "1", "--out", res,
             env=dict(os.environ, PYTHONPATH=npd), timeout=3000)
    tail = (r.stdout + r.stderr)[-600:]
    secs = round(time.time() - t, 1)
    for cand in ("lean-sorry", "lean-tactics"):
        o = {"exit": r.returncode, "seconds": secs, "tail": tail}
        if r.returncode == 0:
            c = json.load(open(res))["candidates"][cand]
            o.update(mean=c["mean"], se=c.get("se"), proved=sum(1 for it in c["items"] if it.get("score") == 1),
                     n=len(c["items"]), proved_idx=[i for i, it in enumerate(c["items"]) if it.get("score") == 1])
        out[cand] = o
    if r.returncode == 0:   # name the proved statements, so the result can be checked by hand
        dev = S.statements(os.path.join(S.PROJECT, S.SPLITS["dev"]))
        out["lean-tactics"]["proved_names"] = [dev[i][0] for i in out["lean-tactics"]["proved_idx"]]
    return out


rule = T.rule
