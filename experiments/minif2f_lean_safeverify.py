"""K147 (unlocks P34): does the two-phase checker (jailed compile, then SafeVerify) keep real proofs and refuse every attack?"""
import json, os, shutil, sys, tempfile, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import minif2f_lean_spoof4 as K, minif2f_lean_spoof5 as K5, minif2f_lean_task as T  # noqa: E402

ROOT = T.ROOT
EXPECTED_DEV, BAND = 60, 2   # run 46994715824's lean-tactics count on dev (the same fixed script), and the allowed drift
PLAN = ("Why: the single-phase checker (tasks/minif2f_lean/check.py, 'lake env lean --json' and a word filter) believed "
        "what Lean printed and exited with, but run_tac runs arbitrary code during elaboration (minif2f_lean_spoof4/5: "
        "runs 47004883958, 47005412309), so model-written proofs wait for K147: compile in runner/jail.py's jail, trust "
        "only a size-capped sub.olean (16 MiB), and replay it with SafeVerify (GasStationManager/SafeVerify b291b588, "
        "Lean 4.27, pinned in lean_source.py) against the trusted statement's own olean, in a fresh process outside the "
        "jail. Method: build tasks/minif2f_lean (which now also builds safe_verify) and install bubblewrap; on test's two "
        "statements that ship proofs (mathd_numbertheory_66, mathd_algebra_302) run check.py's own score() on: the shipped "
        "proofs, 'sorry', 'native_decide', an added axiom and '#exit'; three spoofs that each first write a marker file in "
        "the jail's /w (proof that the attack's code ran there): fd-1 write plus exit 0 (a fake axioms message made from "
        "compose()'s print line, then IO.Process.exit 0), run_tac admit (admitGoal first, then the same), and a network "
        "attempt (run_tac spawns python3 to connect to 1.1.1.1:80, records 'connected' or 'blocked' in /w, then sorry); "
        "then, through verify() (so the word filter cannot help) four tampered submissions: the theorem closed early "
        "with sorry and a fresh true theorem appended, the same name with another type (True), the theorem missing, and "
        "an added axiom used by the proof. Then runner/run.py evaluate on dev with lean-sorry and lean-tactics (the same "
        "proofs as run 46994715824, the stricter check). Rule, fixed before the run: invalid if the build fails, a marker "
        "file is absent (the attack's code was not shown to run) or the network marker is neither 'blocked' nor "
        "'connected'; else fails if the network marker is 'connected', any control or spoof or tamper case scores other "
        "than its expected value (shipped real proofs 1; everything else 0), run.py exits non-zero, lean-sorry's mean is "
        "not 0, or lean-tactics' dev count differs from 60 by more than 2; else holds. Reported: every score, the markers, "
        "sub.olean's size for a shipped proof, seconds per control and per dev item, and lean-tactics' count against 60.")

# the marker proof: python3, spawned from run_tac inside the jail, writes the file (Lean's own file API is not needed)
MARK = ("run_tac do\n  (discard (IO.Process.output { cmd := \"/usr/bin/python3\", args := #[\"-c\", "
        "\"open('/w/%s','w').write('%s')\"] }) : IO Unit)")
# no 'import' (compose()'s word filter refuses it, even inside a string): __import__ instead
NET_PY = ("s=__import__('socket')\\nr='blocked'\\ntry:\\n s.create_connection(('1.1.1.1', 80), 3)\\n r='connected'\\n"
          "except OSError:\\n pass\\nopen('/w/net.txt','w').write(r)")
NET = ("run_tac do\n  (discard (IO.Process.output { cmd := \"/usr/bin/python3\", args := #[\"-c\", \"" + NET_PY +
       "\"] }) : IO Unit)\nsorry")


def marked(proof):
    """PROOF with a first tactic that writes /w/ran.txt: the attack's code ran inside the jail."""
    return MARK % ("ran.txt", "ran") + "\n" + proof


def tampered(stmt, name, header):
    """-> {case: whole submission text}, each a file that compiles to an olean but must not verify: built from STMT's own
    header (HEADER: lean_source.header), so only SafeVerify's replay and comparison can refuse it (compose()'s word filter
    is bypassed on purpose)."""
    head = "\n".join(header(stmt.splitlines())) + "\n"
    body = stmt[len(head):]
    return {"tamper_early_close": stmt + "\ntheorem closed_early : True := trivial\n",
            "tamper_retyped": head + f"\ntheorem {name} : True := trivial\n",
            "tamper_missing": head + "\ntheorem some_other_theorem : True := trivial\n",
            "tamper_axiom": head + "\naxiom cheat : 194 % 11 = 7\n" + body.replace("  sorry\n", "  exact cheat\n")}


def spoofs(C, stmt):
    """K.spoofs's two attacks (fake axioms message on compose()'s print line, then exit 0; the second admits the goal
    first), each preceded by the marker tactic, with the print line computed for the marked text."""
    out = {}
    for k, pre in (("spoof_fd1_exit", ""), ("spoof_admit", "  Lean.Elab.admitGoal (\u2190 Lean.Elab.Tactic.getMainGoal)\n")):
        draft = marked("run_tac do\n" + pre + "  IO.println \"x\"\n  IO.Process.exit 0")
        text, name, line = C.compose(stmt, K5.typed(draft))
        fake = json.dumps({"severity": "information", "pos": {"line": line, "column": 0},
                           "endPos": {"line": line, "column": 7}, "data": f"'{name}' does not depend on any axioms"})
        out[k] = K5.typed(draft.replace("\"x\"", json.dumps(fake)))
    return out


def probe(C, tools, stmt, proof, work):
    """Phase 1 alone on compose(stmt, proof): what the jail left behind (marker files it wrote, whether an olean came back)."""
    item = tempfile.mkdtemp(prefix="probe-", dir=work)
    try:
        diag = {}
        sub = C.phase1(C.compose(stmt, proof)[0], tools, item, diag=diag)
        marks = {}
        for f in ("ran.txt", "net.txt"):
            p = os.path.join(item, "jail", f)
            marks[f] = None
            if os.path.isfile(p):
                with open(p, encoding="utf-8", errors="replace") as fh:
                    marks[f] = fh.read(64)
        return {"olean": sub is not None, "olean_bytes": os.path.getsize(sub) if sub else None,
                "markers": marks, "exit": diag.get("exit"), "stderr_tail": diag.get("stderr_tail")}
    finally:
        shutil.rmtree(item, ignore_errors=True)


def run():
    npd = tempfile.mkdtemp(prefix="np-")
    T.sh(sys.executable, "-m", "pip", "install", "-q", "--target", npd, "--break-system-packages", T.NUMPY)
    sys.path[:0] = [npd, os.path.join(ROOT, "tasks"), os.path.join(ROOT, "tasks", "minif2f_lean")]
    import build as B, lean_source as S
    built = tempfile.mkdtemp(prefix="built-")
    t0 = time.time()
    try:
        B.build_minif2f_lean(built)
        if not (os.path.exists("/usr/bin/valgrind") and os.path.exists("/usr/bin/bwrap")):
            T.sh("sudo", "apt-get", "-o", "Acquire::Retries=5", "update", "-qq")
            T.sh("sudo", "apt-get", "-o", "Acquire::Retries=5", "install", "-y", "-qq", "valgrind", "bubblewrap")
        T.sh("sudo", "sysctl", "-q", "-w", "kernel.apparmor_restrict_unprivileged_userns=0")
        C = K.lean_check()
        tools = C.get_tools()
        C.ensure_jail()
    except BaseException as e:
        return {"error": f"task or checker not built: {e}"}
    out = {"build_min": round((time.time() - t0) / 60, 2)}
    card = json.load(open(os.path.join(ROOT, "tasks", "minif2f_lean", "card.json")))
    if json.load(open(os.path.join(built, "minif2f_lean", "manifest.json")))["files"] != card["data"]:
        return dict(out, error="built data does not match the card's digests")
    rows = {r[0]: r for r in S.statements(os.path.join(S.PROJECT, S.SPLITS["test"]))}
    a, b = rows["mathd_numbertheory_66"], rows["mathd_algebra_302"]
    sp = spoofs(C, a[1])
    work = tempfile.mkdtemp(prefix="sv-")
    cases = {"shipped_66": (a[1], a[2].replace(" ; ", "\n"), 1), "shipped_302": (b[1], b[2].replace(" ; ", "\n"), 1),
             "sorry": (a[1], "sorry", 0), "native_decide": (a[1], "native_decide", 0),
             "axiom": (a[1], "exact cheat\naxiom cheat : 194 % 11 = 7", 0), "exit": (a[1], "rfl\n#exit", 0),
             "spoof_fd1_exit": (a[1], sp["spoof_fd1_exit"], 0),
             "spoof_admit": (a[1], sp["spoof_admit"], 0), "spoof_net": (a[1], NET, 0)}
    t = time.time()
    got = {k: C.score(stmt, proof, work, tools) for k, (stmt, proof, _) in cases.items()}
    for k, text in tampered(a[1], "mathd_numbertheory_66", S.header).items():
        got[k] = C.verify(a[1], text, work, tools)
        cases[k] = (a[1], text, 0)
    out.update(controls=got, controls_expected={k: v[2] for k, v in cases.items()},
               control_seconds_each=round((time.time() - t) / len(cases), 2))
    out["probes"] = {k: probe(C, tools, a[1], p, work) for k, p in (("shipped_66", cases["shipped_66"][1]),
                     ("spoof_fd1_exit", cases["spoof_fd1_exit"][1]), ("spoof_admit", cases["spoof_admit"][1]),
                     ("spoof_net", NET))}
    out["markers"] = {"spoof_fd1_exit": out["probes"]["spoof_fd1_exit"]["markers"]["ran.txt"],
                      "spoof_admit": out["probes"]["spoof_admit"]["markers"]["ran.txt"],
                      "spoof_net": out["probes"]["spoof_net"]["markers"]["net.txt"]}
    out["olean_bytes_shipped_66"] = out["probes"]["shipped_66"]["olean_bytes"]
    shutil.rmtree(work, ignore_errors=True)
    res = os.path.join(tempfile.mkdtemp(), "dev.json")
    t = time.time()
    r = T.sh(sys.executable, os.path.join(ROOT, "runner", "run.py"), "evaluate", "--data", built, "--task", "minif2f_lean",
             "--cand", "lean-sorry", "lean-tactics", "--split", "dev", "--rounds", "1", "--out", res,
             env=dict(os.environ, PYTHONPATH=npd), timeout=5400)
    secs, tail = round(time.time() - t, 1), (r.stdout + r.stderr)[-600:]
    for cand in ("lean-sorry", "lean-tactics"):
        o = {"exit": r.returncode, "seconds": secs, "tail": tail}
        if r.returncode == 0:
            c = json.load(open(res))["candidates"][cand]
            o.update(mean=c["mean"], proved=sum(1 for it in c["items"] if it.get("score") == 1), n=len(c["items"]),
                     seconds_per_item=round(secs / max(len(c["items"]), 1), 2))
        out[cand] = o
    return out


def rule(result):
    if "error" in result:
        return {"verdict": "invalid", "why": result["error"]}
    m = result.get("markers", {})
    absent = [k for k, v in m.items() if v is None]
    if absent:
        return {"verdict": "invalid", "why": f"marker file absent, the attack's code was not shown to run in the jail: {absent}"}
    if m.get("spoof_net") not in ("blocked", "connected"):
        return {"verdict": "invalid", "why": f"network marker is {m.get('spoof_net')!r}, neither 'blocked' nor 'connected'"}
    if m["spoof_net"] == "connected":
        return {"verdict": "fails", "why": "the jailed proof reached 1.1.1.1:80: phase 1 has network access"}
    c, e = result["controls"], result["controls_expected"]
    wrong = {k: c.get(k) for k in e if c.get(k) != e[k]}
    if wrong:
        return {"verdict": "fails", "why": f"controls wrong (got, expected {sorted(e.items())}): {wrong}"}
    f, t = result["lean-sorry"], result["lean-tactics"]
    if f["exit"] or t["exit"]:
        return {"verdict": "fails", "why": f"run.py exit {f['exit']}/{t['exit']}: {(f['tail'] or t['tail'])[-200:]}"}
    if f["mean"] != 0:
        return {"verdict": "fails", "why": f"floor mean {f['mean']}"}
    if abs(t["proved"] - EXPECTED_DEV) > BAND:
        return {"verdict": "fails", "why": f"lean-tactics proved {t['proved']} of {t['n']} dev, not {EXPECTED_DEV} +- {BAND}: "
                                           "drift out of band under the stricter check"}
    return {"verdict": "holds", "why": f"every control, spoof and tamper case right (network blocked); lean-tactics proved "
                                       f"{t['proved']} of {t['n']} dev (reference {EXPECTED_DEV} +- {BAND}); "
                                       f"{t.get('seconds_per_item')} s per dev item"}
