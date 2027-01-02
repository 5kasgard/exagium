"""Q103 step 2: git-verified load of the findings register and the queue at the pilot commit. The measure is not written yet."""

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
BLOBS = {"audit/findings/register.jsonl": "6efb1bdf5a90",
         "audit/2026-11-17/queue.json": "6bc7dedbee90"}


def load(commit=COMMIT):
    """(queue dict, findings list) at the pinned commit, or None when a blob hash does not match."""
    import json, os, subprocess
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    for path, prefix in BLOBS.items():
        blob = subprocess.run(["git", "rev-parse", f"{commit}:{path}"], cwd=root,
                              capture_output=True, text=True, check=True)
        if not blob.stdout.strip().startswith(prefix):
            return None
    show = lambda p: subprocess.run(["git", "show", f"{commit}:{p}"], cwd=root,
                                    capture_output=True, text=True, check=True).stdout
    q = json.loads(show("audit/2026-11-17/queue.json"))
    reg = [json.loads(l) for l in show("audit/findings/register.jsonl").splitlines() if l.strip()]
    return q, reg


def run():
    # The measure is not written yet: only the git-verified rows are returned.
    try:
        got = load()
    except Exception:
        return {"missing": True}
    if got is None:
        return {"missing": True}
    q, reg = got
    return {"queue": q, "findings": reg}


def rule(r):
    if r.get("missing"):
        return {"verdict": "invalid", "why": "measure not yet written (Q103 step 1 is a skeleton)"}
    return {"verdict": "invalid", "why": "no counts to compare against the stated values yet"}
