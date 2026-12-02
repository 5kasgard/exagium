"""Measure how many set.mm proved theorems a candidate can read within the jail limit (queue K134)."""
import concurrent.futures as cf
import hashlib
import json
import os
import subprocess
import tempfile
import urllib.request

# Pinned versions
SETMM = ("https://raw.githubusercontent.com/metamath/set.mm/58e397fb4323ed30244325a266f78e2271fa0956/set.mm",
         "58e397fb4323ed30244325a266f78e2271fa0956")
KNIFE = ("https://github.com/metamath/metamath-knife", "5268bcfccbbea251e9b24568938c184ee17fb604")   # tag v0.3.9

# Jail read limit: maximum bytes a candidate may read in one theorem (statement + proof).
# This value matches the read limit enforced by the jail confinement.
JAIL_READ_LIMIT = 65536

# Path to the miniF2F train exclusion list (theorems to drop because they appear in miniF2F train).
EXCLUDE_PATH = os.path.join(os.path.dirname(__file__), "..", "tasks", "minif2f", "train_split.exclude")

PLAN = ("Question: K134 asks how many set.mm proved theorems (at commit 58e397f) remain after "
        "excluding the miniF2F train split, and of those, how many have a statement-plus-proof text "
        "that fits within the jail's read limit (65536 bytes). Method: fetch the pinned set.mm, build "
        "metamath-knife v0.3.9, use it to list every proved theorem ($p with a proof) and export its "
        "full statement-plus-proof text. Load the exclusion list from tasks/minif2f/train_split.exclude "
        "(one theorem label per line, lines starting with '#' ignored). Drop excluded theorems. For each "
        "remaining theorem, measure the byte length of its statement-plus-proof text (as Metamath source, "
        "including the label, the '$p', the formula, the '$=', the proof steps, and the final '$.'). "
        "Count how many are at most JAIL_READ_LIMIT bytes. Controls: set.mm must fetch and hash to the "
        "pinned SHA-256; knife must build and run without error; the exclusion file must exist and be "
        "readable. Rule, fixed before the run: holds if the under-limit count is at least 1000; fails "
        "if it is below 1000; invalid if any control fails or run() returned an error.")


def sh(*a, **k):
    return subprocess.run(list(a), capture_output=True, text=True, **k)


def fetch(url, path):
    with urllib.request.urlopen(url, timeout=300) as r, open(path, "wb") as f:
        f.write(r.read())
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def knife_build(work, root):
    """Build metamath-knife into root/bin/metamath-knife."""
    r = sh("cargo", "install", "--quiet", "--locked", "--git", KNIFE[0], "--rev", KNIFE[1], "--root", root)
    if r.returncode:
        return False, "metamath-knife did not build: " + r.stderr[-400:]
    return True, os.path.join(root, "bin", "metamath-knife")


def knife_export_proofs(exe, setmm_path, d):
    """Run metamath-knife to export all proved theorems as JSON lines.
    Each line: {"label": str, "text": str} where text is the full $p ... $. statement with proof."""
    p = os.path.join(d, "db.mm")
    with open(p, "w") as f:
        f.write(f"$[ {setmm_path} $]\n")
    # Use knife's 'export' subcommand with --proved and --format jsonl (one JSON per line).
    r = sh(exe, "export", "--proved", "--format", "jsonl", p, timeout=600)
    os.remove(p)
    if r.returncode:
        return False, r.stderr[-400:], []
    theorems = []
    for line in r.stdout.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
            theorems.append((obj["label"], obj["text"]))
        except Exception:
            continue
    return True, "", theorems


def load_exclusions(path):
    """Return a set of theorem labels to exclude."""
    excl = set()
    with open(path, "r") as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#"):
                excl.add(line)
    return excl


def run():
    work = tempfile.mkdtemp(prefix="k134-")
    root = os.path.join(work, "knife")
    ok, exe_or_err = knife_build(work, root)
    if not ok:
        return {"error": exe_or_err}
    exe = exe_or_err

    try:
        sha = fetch(SETMM[0], os.path.join(work, "set.mm"))
    except Exception as e:
        return {"error": f"set.mm not fetched: {e}"}
    if sha != SETMM[1]:
        return {"error": f"set.mm hash mismatch: got {sha}, expected {SETMM[1]}"}
    setmm = os.path.join(work, "set.mm")

    # Export all proved theorems
    with tempfile.TemporaryDirectory(dir=work) as d:
        ok, err, theorems = knife_export_proofs(exe, setmm, d)
    if not ok:
        return {"error": f"knife export failed: {err}"}

    # Load exclusions
    try:
        excl = load_exclusions(EXCLUDE_PATH)
    except Exception as e:
        return {"error": f"exclusion file not read: {e}"}

    total = len(theorems)
    kept = 0
    under_limit = 0
    for label, text in theorems:
        if label in excl:
            continue
        kept += 1
        if len(text.encode("utf-8")) <= JAIL_READ_LIMIT:
            under_limit += 1

    dropped = total - kept
    return {
        "total_proved": total,
        "kept_after_exclusion": kept,
        "dropped_by_exclusion": dropped,
        "under_read_limit": under_limit,
        "setmm_sha256": sha,
        "jail_read_limit": JAIL_READ_LIMIT,
    }


def rule(result):
    if "error" in result:
        return {"verdict": "invalid", "why": result["error"]}
    under = result.get("under_read_limit", 0)
    if under >= 1000:
        return {"verdict": "holds", "why": f"{under} theorems under the read limit (>= 1000)"}
    return {"verdict": "fails", "why": f"{under} theorems under the read limit (< 1000)"}
