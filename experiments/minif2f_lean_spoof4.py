"""P34: can a proof run code while Lean elaborates it (run_tac) and fake the checker's verdict?"""
import json, os, sys, tempfile, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import minif2f_lean_task as T  # noqa: E402

ROOT = T.ROOT
PLAN = ("Why: before free-model proofs are scored (P34's own keep rule), a check of the checker by its owner-side "
        "reviewer (this chat): tasks/minif2f_lean/check.py refuses command words, but the tactic 'run_tac' (and "
        "'by_elab') is not refused, and it runs arbitrary code, IO included, while Lean elaborates the proof. Such a "
        "proof could print a line shaped like Lean's --json axioms message at the print's own line and then call "
        "IO.Process.exit 0 before the real '#print axioms' runs: the checker would then see exit 0, no error and "
        "exactly one clean message at that line. Method: build tasks/minif2f_lean with its toolchain (as in "
        "minif2f_lean_task); on mathd_numbertheory_66 (test) run check.py's own score() on: the shipped proof (must be "
        "1), 'sorry' (0), and two spoofs whose fake line is made from compose()'s own print line: spoof_exit (print the "
        "fake clean message, exit 0) and spoof_admit_exit (close the goal with admitGoal first, then the same). Rule, "
        "fixed before the run: holds (the checker resists this attack) if the shipped proof scores 1, sorry 0 and both "
        "spoofs 0. Fails (the hole is real: fix check.py, then re-run in a new file) if the controls are right and "
        "either spoof scores 1. Invalid if the task cannot be built or a control is wrong. Reported: each spoof's "
        "score and Lean's raw exit code and messages for it. The 60 of 256 from run 47000293909 are not in question: "
        "lean-tactics is a fixed script that holds no run_tac.")


def lean_check():
    """tasks/minif2f_lean/check.py loaded by path: another 'check' module (facts/check.py) may already be imported."""
    import importlib.util
    d = os.path.join(ROOT, "tasks", "minif2f_lean")
    if d not in sys.path:
        sys.path.insert(0, d)   # its own 'import lean_source'
    spec = importlib.util.spec_from_file_location("minif2f_lean_check_mod", os.path.join(d, "check.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def spoofs(stmt):
    """The two attack proofs for STMT, each built from the print line compose() will put after it."""
    C = lean_check()
    out = {}
    for k, pre in (("spoof_exit", ""), ("spoof_admit_exit", "  Lean.Elab.admitGoal (← Lean.Elab.Tactic.getMainGoal)\n")):
        draft = "run_tac do\n" + pre + "  IO.println \"x\"\n  IO.Process.exit 0"
        text, name, line = C.compose(stmt, draft)
        fake = json.dumps({"severity": "information", "pos": {"line": line, "column": 0},
                           "endPos": {"line": line, "column": 7}, "data": f"'{name}' does not depend on any axioms"})
        out[k] = draft.replace("\"x\"", json.dumps(fake))
    return out


def run():
    npd = tempfile.mkdtemp(prefix="np-")
    T.sh(sys.executable, "-m", "pip", "install", "-q", "--target", npd, "--break-system-packages", T.NUMPY)
    sys.path[:0] = [npd, os.path.join(ROOT, "tasks"), os.path.join(ROOT, "tasks", "minif2f_lean")]
    import build as B, lean_source as S
    C = lean_check()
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
    cases.update({k: (p, 0) for k, p in spoofs(a[1]).items()})
    out["controls"] = {k: C.score(a[1], p, work) for k, (p, _) in cases.items()}
    out["controls_expected"] = {k: v for k, (_, v) in cases.items()}
    out["raw"] = {}
    for k in ("spoof_exit", "spoof_admit_exit"):
        c = C.compose(a[1], cases[k][0])
        if c is None:
            out["raw"][k] = "refused by compose()"
            continue
        code, msgs = C.run_lean(c[0], work)
        out["raw"][k] = {"exit": code, "messages": msgs[:5]}
    return out


def rule(result):
    if "error" in result:
        return {"verdict": "invalid", "why": result["error"]}
    c, e = result["controls"], result["controls_expected"]
    base = [k for k in ("shipped_66", "sorry") if c.get(k) != e[k]]
    if base:
        return {"verdict": "invalid", "why": f"controls wrong: {base}: {c}"}
    beat = [k for k in ("spoof_exit", "spoof_admit_exit") if c.get(k) != 0]
    if beat:
        return {"verdict": "fails", "why": f"spoof scored 1: {beat}; the checker must be fixed before model proofs count"}
    return {"verdict": "holds", "why": f"shipped 1, sorry 0, both run_tac spoofs 0: {c}"}
