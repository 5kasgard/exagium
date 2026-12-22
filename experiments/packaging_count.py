"""Packaging cost count: what making the measuring core one package would touch (Q94)."""
import ast, os, re, subprocess, sys, tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PLAN = ("Count python files and sys.path.insert lines in runner, tasks, counter, probe, record, store; find guard files "
        "that would need edits; probe a venv .pth install of a package. Rule, fixed before the run: invalid if no "
        "folders; no_install_path if the probe fails; mapping_no_guard if it works and no guard file has a path insert; "
        "mapping_guard otherwise. The verdict (since 2026-12-22): holds for both mappings, fails for no_install_path; why "
        "starts with the path's name.")

def guard():
    t = open(os.path.join(ROOT, "worker", "tier.py"), encoding="utf-8").read()
    m = re.search(r"^GUARD\s*=\s*(?:re\.compile\()?([^)]+)\)?\s*$", t, re.M)
    if not m:
        return None
    try:
        p = ast.literal_eval(m.group(1).strip())
    except (ValueError, SyntaxError):
        return None
    return re.compile(p) if isinstance(p, str) else None

def files(d):
    for b, _, fs in os.walk(d):
        for f in fs:
            if f.endswith(".py"):
                yield os.path.join(b, f)

def run():
    folders, guard_edits, G = {}, [], guard()
    for name in ("runner", "tasks", "counter", "probe", "record", "store"):
        ps = list(files(os.path.join(ROOT, name)))
        n = 0
        for p in ps:
            s = open(p, encoding="utf-8", errors="replace").read()
            k = s.count("sys.path.insert")
            n += k
            rel = os.path.relpath(p, ROOT).replace(os.sep, "/")
            if k and G and G.search(rel):
                guard_edits.append(rel)
        folders[name] = {"files": len(ps), "path_inserts": n}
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
    return {"folders": folders, "guard_edits": guard_edits, "probe_ok": out.stdout.strip() == "7"}

def rule(r):
    """The rule's conditions are the ones fixed before the first run. That run (48876314628, 2026-12-11) met "mapping_no_guard",
    a word run_one.py does not take, so it was recorded as no verdict and Q96 waited 11 days for it. Since 2026-12-22 the
    verdict is holds (an install path exists) or fails (none does), and `why` starts with the path the rule picked."""
    if not r.get("folders"):
        return {"verdict": "invalid", "why": "no folders counted"}
    if not r.get("probe_ok"):
        return {"verdict": "fails", "why": "no_install_path: the .pth probe did not import"}
    if not r.get("guard_edits"):
        return {"verdict": "holds", "why": "mapping_no_guard: probe works and no guard file needs an edit"}
    return {"verdict": "holds", "why": "mapping_guard: probe works and guard files need path edits"}
