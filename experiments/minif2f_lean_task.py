"""P34 first step: does a Lean 4 proof task work under the task contract, and does a tactic portfolio beat the floor?"""
import json, os, subprocess, sys, tempfile, time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NUMPY = "numpy==2.5.3"

PLAN = ("Question (P34, owner 2026-11-24; unblocked by K127's measurement: cold setup 1.73 min, 500 of 500 statements "
        "elaborate, run 46843018314): does a Lean 4 proof task hold under runner/CONTRACT.md with runner/run.py unedited, "
        "and does the cheapest prover beat the floor? Prior art: on miniF2F, Lean's deterministic tidy baseline proved "
        "16.8% of valid with no learning, against GPT-f's 1.0% in Metamath (arXiv 2109.00110). Method: build "
        "tasks/minif2f_lean (google-deepmind/miniF2F f0a20e1; 256 dev, 244 test; digests must match the card) with its "
        "toolchain; checker controls through check.py's own score(): on test's two statements that ship proofs "
        "(mathd_numbertheory_66, mathd_algebra_302) the shipped proofs must score 1, and 'sorry', 'native_decide', a "
        "proof that declares an axiom, and '#exit' must score 0; then runner/run.py evaluate on dev with the floor "
        "lean-sorry and the tactic portfolio lean-tactics. Rule, fixed before the run: holds if every control is "
        "right, run.py exits 0, lean-sorry scores 0, and lean-tactics proves at least 1 dev statement (P34's keep rule: "
        "proofs that check on a held-out set within the runner's caps). Fails otherwise. Invalid if the task or "
        "toolchain cannot be built. Reported: lean-tactics' dev rate against tidy's 16.8% (a different tactic list and "
        "Lean version, so a reference, not a match), seconds per item, and run.py's time.")


def sh(*a, **k):
    return subprocess.run(list(a), capture_output=True, text=True, **k)


def run():
    npd = tempfile.mkdtemp(prefix="np-")
    sh(sys.executable, "-m", "pip", "install", "-q", "--target", npd, "--break-system-packages", NUMPY)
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
    t = time.time()
    got = {k: C.score(stmt, proof, work) for k, (stmt, proof, _) in controls.items()}
    out.update(controls=got, controls_expected={k: v[2] for k, v in controls.items()},
               control_seconds_each=round((time.time() - t) / len(controls), 2))
    if not (os.path.exists("/usr/bin/valgrind") and os.path.exists("/usr/bin/bwrap")):
        sh("sudo", "apt-get", "-o", "Acquire::Retries=5", "update", "-qq")
        sh("sudo", "apt-get", "-o", "Acquire::Retries=5", "install", "-y", "-qq", "valgrind", "bubblewrap")
    for cand in ("lean-sorry", "lean-tactics"):
        res = os.path.join(tempfile.mkdtemp(), "dev.json")
        t = time.time()
        r = sh(sys.executable, os.path.join(ROOT, "runner", "run.py"), "evaluate", "--data", built, "--task", "minif2f_lean",
               "--cand", cand, "--split", "dev", "--rounds", "1", "--out", res, env=dict(os.environ, PYTHONPATH=npd), timeout=2400)
        o = {"exit": r.returncode, "seconds": round(time.time() - t, 1), "tail": (r.stdout + r.stderr)[-500:]}
        if r.returncode == 0:
            c = json.load(open(res))["candidates"][cand]
            o.update(mean=c["mean"], proved=sum(1 for it in c["items"] if it.get("score") == 1), n=len(c["items"]))
        out[cand] = o
    return out


def rule(result):
    if "error" in result:
        return {"verdict": "invalid", "why": result["error"]}
    wrong = [k for k, v in result["controls"].items() if v != result["controls_expected"][k]]
    if wrong:
        return {"verdict": "fails", "why": f"checker controls wrong: {wrong}"}
    f, t = result["lean-sorry"], result["lean-tactics"]
    if f["exit"] or t["exit"]:
        return {"verdict": "fails", "why": f"run.py exit {f['exit']}/{t['exit']}: {(f['tail'] or t['tail'])[-200:]}"}
    if f["mean"] != 0 or t["proved"] < 1:
        return {"verdict": "fails", "why": f"floor mean {f['mean']}, portfolio proved {t['proved']}"}
    return {"verdict": "holds", "why": f"controls right; run.py ran the task unchanged; lean-tactics proved {t['proved']} of "
                                       f"{t['n']} dev ({t['mean']:.3f}; tidy 0.168 in arXiv 2109.00110)"}
