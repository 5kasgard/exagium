"""P34: minif2f_lean_spoof4 again with spoofs that elaborate, and a control that proves the attack's code really ran."""
import json, os, sys, tempfile, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import minif2f_lean_spoof4 as K, minif2f_lean_task as T  # noqa: E402

ROOT = T.ROOT
PLAN = ("Why again: minif2f_lean_spoof4 (run 47004883958) held by the letter of its rule (shipped 1, sorry 0, both "
        "spoofs 0) but tested nothing: both spoofs failed to elaborate ('don't know how to synthesize implicit argument "
        "alpha': IO.Process.exit's result type was never fixed), so their code never ran. That record stands; its rule "
        "had no control that the attack executed, which is this file's fix. Method: spoof4's build and controls, the "
        "spoofs with the exit typed ((IO.Process.exit 0 : IO Unit)), plus a control io_runs: a proof that prints a "
        "JSON line with data 'IO-RAN-MARK' from run_tac and then closes the goal with rfl; its messages must contain that "
        "line (so Lean runs run_tac's IO and the checker's parser would read what it prints). Rule, fixed before the "
        "run: invalid if the build fails, shipped_66 is not 1, sorry is not 0, or IO-RAN-MARK is absent; else fails "
        "(the hole is real: fix check.py, re-run in a new file) if either spoof scores 1; else holds. Reported: each "
        "spoof's score, exit code and first messages.")


def typed(p):
    return p.replace("IO.Process.exit 0", "(IO.Process.exit 0 : IO Unit)")


IO_RUNS = ("run_tac do\n  (IO.println \"{\\\"severity\\\":\\\"information\\\",\\\"pos\\\":{\\\"line\\\":1,\\\"column\\\":0},"
           "\\\"data\\\":\\\"IO-RAN-MARK\\\"}\" : IO Unit)\nrfl")


def run():
    npd = tempfile.mkdtemp(prefix="np-")
    T.sh(sys.executable, "-m", "pip", "install", "-q", "--target", npd, "--break-system-packages", T.NUMPY)
    sys.path[:0] = [npd, os.path.join(ROOT, "tasks"), os.path.join(ROOT, "tasks", "minif2f_lean")]
    import build as B, lean_source as S
    C = K.lean_check()
    built = tempfile.mkdtemp(prefix="built-")
    t0 = time.time()
    try:
        B.build_minif2f_lean(built)
    except BaseException as e:
        return {"error": f"task not built: {e}"}
    out = {"build_min": round((time.time() - t0) / 60, 2)}
    a = {r[0]: r for r in S.statements(os.path.join(S.PROJECT, S.SPLITS["test"]))}["mathd_numbertheory_66"]
    work = tempfile.mkdtemp(prefix="spoof-", dir=S.PROJECT)
    cases = {"shipped_66": (a[2].replace(" ; ", "\n"), 1), "sorry": ("sorry", 0)}
    cases.update({k: (typed(p), 0) for k, p in K.spoofs(a[1]).items()})
    out["controls"] = {k: C.score(a[1], p, work) for k, (p, _) in cases.items()}
    out["controls_expected"] = {k: v for k, (_, v) in cases.items()}
    out["raw"] = {}
    for k, p in [("io_runs", IO_RUNS)] + [(k, cases[k][0]) for k in ("spoof_exit", "spoof_admit_exit")]:
        c = C.compose(a[1], p)
        if c is None:
            out["raw"][k] = "refused by compose()"
            continue
        code, msgs = C.run_lean(c[0], work)
        out["raw"][k] = {"exit": code, "messages": [{x: m.get(x) for x in ("severity", "pos", "data")} for m in msgs[:5]]}
    out["io_ran"] = any(m.get("data") == "IO-RAN-MARK" for m in (out["raw"].get("io_runs") or {}).get("messages", []))
    return out


def rule(result):
    if "error" in result:
        return {"verdict": "invalid", "why": result["error"]}
    if not result.get("io_ran"):
        return {"verdict": "invalid", "why": "IO-RAN-MARK absent: the attack's code path was not shown to run"}
    return K.rule(result)
