"""Q103 step 2: git-verified load of the findings register and the queue at the pilot commit. The measure is not written yet."""
import json, os, subprocess

PLAN = ("Measure, read-only, over audit/findings/register.jsonl and audit/2026-11-17/queue.json at pilot commit "
        "aeb7af1049e80e0502136eda77f78de36c7c1782. "
        "Scope A: rows with status 'open' and dup_of null, each in exactly one class: unlinked and on Q92's id list; "
        "unlinked and not on it; linked with none done; linked with all done (a candidate fix, never a fix); mixed. "
        "Links to missing ids are counted as not done and listed. High is counted by own severity and by group highest. "
        "Scope B: links whose bracket note differs from the queue status; links with no note; duplicate groups whose kept "
        "row is below the group's highest ('?' is never below); fixed duplicates whose kept row is open. "
        "Exact holds counts: 238 rows, 141 open, 133 in scope A, 42/40/38/13 (6 high)/0 mixed/0 missing-id links, "
        "73 notes with 11 differing, 8 no-note links, 6 groups below highest, 1 fixed duplicate with open kept row, "
        "9 high by own severity, 10 by group highest. "
        "Rule, fixed before the run: invalid if the measure is missing; holds only if every count equals its stated value; "
        "otherwise fails, listing the counts that differ.")

COMMIT = "aeb7af1049e80e0502136eda77f78de36c7c1782"
REGISTER = "audit/findings/register.jsonl"
QUEUE = "audit/2026-11-17/queue.json"
BLOB_PREFIXES = {REGISTER: "6efb1bdf5a90", QUEUE: "6bc7dedbee90"}


def _git(args, root):
    return subprocess.run(["git"] + args, capture_output=True, text=True, cwd=root, check=True).stdout.strip()


def load(rev=COMMIT):
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    for path, want in BLOB_PREFIXES.items():
        if not _git(["rev-parse", f"{rev}:{path}"], root).startswith(want):
            raise ValueError(f"blob mismatch at {path}")
    show = lambda p: _git(["show", f"{rev}:{p}"], root)
    q = json.loads(show(QUEUE))
    reg = [json.loads(l) for l in show(REGISTER).splitlines() if l.strip()]
    return q, reg, rev


def run():
    try:
        q, reg, rev = load()
    except (subprocess.CalledProcessError, ValueError):
        return {"missing": True}
    return {"pilot_commit": rev, "items": len(q["items"]), "findings": len(reg)}


def rule(r):
    if r.get("missing"):
        return {"verdict": "invalid", "why": "measure not yet written (Q103 step 1 is a skeleton)"}
    return {"verdict": "invalid", "why": "no counts to compare against the stated values yet"}
