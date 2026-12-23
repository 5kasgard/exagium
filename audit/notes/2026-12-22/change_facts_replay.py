"""worker/change_facts.py over every recorded code draft, beside what really happened (queue Q100, PR #718). No model call.

    python3 -I change_facts_replay.py CODE_DIR ART_DIR TABLE WORKTREE OUT [PART/PARTS]

CODE_DIR holds the worker/ and router/ to test. ART_DIR/<run>/result/ is a run's `result` artifact (gh run download -n result).
TABLE names each draft's run and the main commit it was written against: change-facts-replay.tsv itself, or any file with its
first columns. WORKTREE is a checkout this script may move. For each draft: apply its edits to that commit, call look(), then
import the changed experiments the way experiments/run_one.py loads them (python3 -I) and the item's test file the way unittest
does, each in a fresh process without network (unshare -rn), 60 s at most. Importing runs the drafts' top level: use a sandbox."""
import json, os, re, subprocess, sys

PROBE = """import sys, os, json, traceback
mode, root, what = sys.argv[1:4]
real, sys.stdout = sys.stdout, open(os.devnull, "w")
said = "loads"
try:
    if mode == "E":
        import importlib.util
        spec = importlib.util.spec_from_file_location("run_one", root + "/experiments/run_one.py")
        m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); m.load(what)
    else:
        sys.path.insert(0, ""); __import__(what[:-3].replace("/", "."))
except BaseException as e:
    at = [f"{os.path.relpath(f.filename, root)}:{f.lineno}" for f in traceback.extract_tb(e.__traceback__) if os.path.abspath(f.filename).startswith(root)]
    said = f"{type(e).__name__}: {str(e)[:120]} ({at[-1] if at else '?'})"
real.write(" ".join(said.split())); real.flush(); os._exit(0)
"""
KINDS = (("refuses it", "contract"), ("run_one.py (a fresh", "experiment cannot be loaded"), ("unittest cannot load", "test file cannot be loaded"),
         ("only another function", "name of another function"), ("defines no", "name the module lacks"), ("finds nothing: no file", "module nobody has"),
         ("so outside it", "path out of the repository"), ("; it is ", "call does not fit"))


def load(p):
    try:
        return json.load(open(p, encoding="utf-8"))
    except (OSError, ValueError):
        return None


def probe(wt, mode, what):
    cmd = ["unshare", "-rn", "env", "-i", "PATH=" + os.environ["PATH"], "HOME=/tmp", "timeout", "60", sys.executable, "-I" if mode == "E" else "-B", "-c", PROBE, mode, wt, what]
    r = subprocess.run(cmd, capture_output=True, text=True, cwd=wt)
    return r.stdout or f"no answer (exit {r.returncode})"


def main(code, art, table, wt, out, part="0/1"):
    sys.path[:0] = [os.path.join(code, "worker"), os.path.join(code, "router")]
    import change_facts, code_job
    wt, (i, n), here = os.path.abspath(wt), map(int, part.split("/")), None
    git = lambda *a: subprocess.run(["git", "-C", wt, *a], check=True, capture_output=True)
    rows = [x.split("\t") for x in open(table, encoding="utf-8").read().split("\n")[1:] if x]
    rows = rows[len(rows) * i // n:len(rows) * (i + 1) // n]
    done = []
    for at, item, run, base, cls, *_ in rows:
        d = os.path.join(art, run, "result")
        b, dr, t = load(f"{d}/bundle.json"), load(f"{d}/draft.json"), load(f"{d}/test.json") or {}
        second = t.get("chosen") == "second" and dr.get("alt")
        edits, _ = code_job.check_edits(b["files"], ((dr["alt"] if second else dr).get("proposal") or {}).get("edits"))
        new = code_job.apply_edits(b["files"], edits)
        if base != here:
            git("checkout", "-q", "--force", "--detach", base); git("clean", "-fdqx"); here = base
        problems, _ = change_facts.look(wt, b["files"], new, b["item"])
        kinds = list(dict.fromkeys(next(k for word, k in KINDS if word in p) for p in problems))
        for p, s in new.items():
            os.makedirs(os.path.dirname(os.path.join(wt, p)) or wt, exist_ok=True)
            open(os.path.join(wt, p), "w", encoding="utf-8").write(s)
        own = [p for p in new if re.fullmatch(r"experiments/(?!test_|run_one\.)\w+\.py", p) and new[p] != b["files"].get(p)]
        exp = "; ".join(probe(wt, "E", os.path.basename(p)[:-3]) for p in own)
        test = (b["item"].get("code") or {}).get("test")
        tst = probe(wt, "T", test) if test and os.path.exists(os.path.join(wt, test)) else ""
        git("checkout", "-q", "--force", "."); git("clean", "-fdqx")
        done.append([at, item, run, base, cls, "passed" if t.get("passed") else "failed", "; ".join(kinds), exp, tst, " | ".join(problems)[:600]])
    with open(out, "w", encoding="utf-8") as f:
        f.write("\n".join("\t".join(" ".join(str(c).split()) for c in r) for r in
                          [["at", "item", "run", "main commit", "class", "recorded tests", "defects named", "run_one.py", "test file", "what look() said"]] + done) + "\n")


if __name__ == "__main__":
    main(*sys.argv[1:])
