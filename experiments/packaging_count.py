"""Packaging cost count before any move (Q94): what making the measuring core one installable package would touch."""
import os, re, subprocess, sys, tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FOLDERS = ("runner", "tasks", "counter", "probe", "record", "store")

PLAN = ("Q94, before any move: count what one installable package for the measuring core would touch. For each of "
        "runner, tasks, counter, probe, record, store (repo root = parent of experiments/): the .py files and the lines "
        "with sys.path.insert. Guard files among them = paths matching worker/tier.py's GUARD (its regex text is read "
        "from the file with re; tier is not imported) that contain sys.path.insert. Probe: in a temp dir, make a venv "
        "(python3 -m venv); write package probe_pkg/__init__.py (VALUE = 7) and a .pth file into the venv's "
        "site-packages; run venv/bin/python3 -I -c 'import probe_pkg; print(probe_pkg.VALUE)' and record probe_ok = "
        "output is 7. Rule, fixed 2026-12-10 09:10Z before any run: invalid if folders is empty; no_install_path if "
        "not probe_ok (Q96's python3 -I -m plan fails as written); mapping_no_guard if probe_ok and guard_edits is "
        "empty (Q96 proceeds with a package_dir mapping, no guard merge); mapping_guard otherwise (Q96 proceeds; its "
        "PR is owner-only: guard-merge). Measured before (2026-12-03): 126 sys.path.insert sites repo-wide.")


def run():
    text = open(os.path.join(ROOT, "worker", "tier.py"), encoding="utf-8").read()
    g = eval(re.search(r"^GUARD = (re\.compile\(.*\))$", text, re.M).group(1))
    folders, guard_edits = {}, []
    for name in FOLDERS:
        py, ins = [], 0
        for base, _, files in os.walk(os.path.join(ROOT, name)):
            for f in files:
                if not f.endswith(".py"):
                    continue
                p = os.path.join(base, f)
                py.append(p)
                lines = open(p, encoding="utf-8", errors="replace").readlines()
                n = sum("sys.path.insert" in ln for ln in lines)
                ins += n
                rel = os.path.relpath(p, ROOT).replace(os.sep, "/")
                if n and g.match(rel) and rel not in guard_edits:
                    guard_edits.append(rel)
        folders[name] = {"files": len(py), "path_inserts": ins}
    probe_ok = False
    with tempfile.TemporaryDirectory() as t:
        v = os.path.join(t, "venv")
        subprocess.run([sys.executable, "-m", "venv", v], check=True, capture_output=True)
        pk = os.path.join(t, "pkg", "probe_pkg")
        os.makedirs(pk)
        open(os.path.join(pk, "__init__.py"), "w").write("VALUE = 7\n")
        import glob
        sp = glob.glob(os.path.join(v, "lib", "python3*", "site-packages")) or [os.path.join(v, "lib", "site-packages")]
        open(os.path.join(sp[0], "probe_pkg.pth"), "w").write(pk + "\n")
        out = subprocess.run([os.path.join(v, "bin", "python3"), "-I", "-c",
                              "import probe_pkg; print(probe_pkg.VALUE)"], capture_output=True, text=True)
        probe_ok = out.stdout.strip() == "7"
    return {"folders": folders, "guard_edits": guard_edits, "probe_ok": probe_ok}


def rule(r):
    if not r.get("folders"):
        return {"verdict": "invalid", "why": "no folders counted"}
    if not r.get("probe_ok"):
        return {"verdict": "no_install_path",
                "why": "probe package could not be imported with -I (Q96's python3 -I -m plan fails as written)"}
    if not r.get("guard_edits"):
        return {"verdict": "mapping_no_guard", "why": "probe imports; a package_dir mapping needs no guard merge"}
    return {"verdict": "mapping_guard", "why": "probe imports; guard-merge (owner-only): " + ", ".join(r["guard_edits"])}
