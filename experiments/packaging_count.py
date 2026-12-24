"""Packaging cost count: what making the measuring core one package would touch (Q94)."""
import os, subprocess, sys, tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PLAN = ("Count python files and sys.path.insert lines in runner, tasks, counter, probe, record, store; find guard files "
        "that would need edits; probe a venv .pth install of a package. Rule, fixed before the run: invalid if no "
        "folders; no_install_path if the probe fails; mapping_no_guard if it works and no guard file has a path insert; "
        "mapping_guard otherwise. The verdict (since 2026-12-22): holds for both mappings, fails for no_install_path; why "
        "starts with the path's name.")

def guard():
    """The repository's own owner-only rule. It was read out of tier.py as text until 2026-12-24; #466 had moved it on 12-10, so
    nothing was found, no file counted as a guard, and both runs since said "no guard file needs an edit"."""
    sys.path.insert(0, os.path.join(ROOT, "worker"))
    import workflow_guard
    return workflow_guard.needs_owner

def files(d):
    for b, _, fs in os.walk(d):
        for f in fs:
            if f.endswith(".py"):
                yield os.path.join(b, f)

def count(G):
    folders, guard_edits = {}, []
    for name in ("runner", "tasks", "counter", "probe", "record", "store"):
        ps = list(files(os.path.join(ROOT, name)))
        n = 0
        for p in ps:
            s = open(p, encoding="utf-8", errors="replace").read()
            k = s.count("sys.path.insert")
            n += k
            rel = os.path.relpath(p, ROOT).replace(os.sep, "/")
            if k and G(rel):
                guard_edits.append(rel)
        folders[name] = {"files": len(ps), "path_inserts": n}
    return folders, guard_edits

def run():
    G = guard()
    folders, guard_edits = count(G)
    with tempfile.TemporaryDirectory() as d:
        v = os.path.join(d, "venv")
        subprocess.run([sys.executable, "-m", "venv", v], check=True, stdout=subprocess.DEVNULL)
        pkg = os.path.join(d, "pkg")
        os.makedirs(os.path.join(pkg, "probe_pkg"))
        open(os.path.join(pkg, "probe_pkg", "__init__.py"), "w").write("VALUE = 7\n")
        py = os.path.join(v, "bin", "python3")
        sp = subprocess.run([py, "-c", "import site; print(site.getsitepackages()[0])"], capture_output=True, text=True, check=True).stdout.strip()
        open(os.path.join(sp, "probe.pth"), "w").write(pkg + "\n")
        out = subprocess.run([py, "-I", "-c", "import probe_pkg; print(probe_pkg.VALUE)"], capture_output=True, text=True)
    return {"folders": folders, "guard_edits": guard_edits, "probe_ok": out.stdout.strip() == "7",
            "guard_known": bool(G("runner/jail.py")) and not G("runner/run.py")}   # one file it must name, one it must not

def rule(r):
    """The rule's conditions are the ones fixed before the first run. That run (48876314628, 2026-12-11) met "mapping_no_guard",
    a word run_one.py does not take, so it was recorded as no verdict and Q96 waited 11 days for it. Since 2026-12-22 the
    verdict is holds (an install path exists) or fails (none does), and `why` starts with the path the rule picked."""
    if not r.get("folders"):
        return {"verdict": "invalid", "why": "no folders counted"}
    if not r.get("guard_known"):
        return {"verdict": "invalid", "why": "the owner-only rule was not read, so no guard file could be found"}
    if not r.get("probe_ok"):
        return {"verdict": "fails", "why": "no_install_path: the .pth probe did not import"}
    if not r.get("guard_edits"):
        return {"verdict": "holds", "why": "mapping_no_guard: probe works and no guard file needs an edit"}
    return {"verdict": "holds", "why": "mapping_guard: probe works and guard files need path edits"}
