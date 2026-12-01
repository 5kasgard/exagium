"""How much queue.json churns per ISO week on the pilot branch, and what each claim commit moved."""
import os, subprocess
from datetime import datetime

PLAN = ("Measure: over the pilot branch's git history, for every commit that touches queue.json, the ISO week it lands "
        "in, the bytes of queue.json at that commit, and the bytes moved by each claim commit (size of its queue.json at "
        "the commit). The lost-race count and retry seconds live only in worker run logs (queue_ops TRIES), not in git, "
        "and are set to null with a note. Rule, fixed before the run: invalid when either field is null (they are not in "
        "git history); otherwise holds when, in any ISO week, lost races plus retries exceed 5% of worker runs (a "
        "shard); fails otherwise.")

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BRANCH = "origin/pilot/lgn-20261115"
PATH = "audit/2026-11-17/queue.json"


def _git(*a):
    return subprocess.run(["git", *a], capture_output=True, text=True, cwd=REPO)


def run():
    log = _git("log", "--follow", "--format=%H%x09%aI%x09%s", BRANCH, "--", PATH)
    note = "lost-race counts and retry seconds live only in worker run logs (queue_ops TRIES), not in git"
    if log.returncode:
        return {"weeks": {}, "claim_commits": [], "lost_races": None, "retries_seconds": None, "note": note}
    weeks = {}
    claims = []
    for line in log.stdout.splitlines():
        cols = line.split("\t")
        if len(cols) < 3:
            continue
        sha, aiso, subject = cols[0], cols[1], cols[2]
        try:
            dt = datetime.fromisoformat(aiso.replace("Z", "+00:00"))
        except ValueError:
            continue
        y, w, _ = dt.isocalendar()
        key = f"{y}-W{w:02d}"
        size_raw = _git("show", f"{sha}:{PATH}")
        size = len(size_raw.stdout.encode()) if size_raw.returncode == 0 else None
        wk = weeks.setdefault(key, {"commits": 0, "sizes": []})
        wk["commits"] += 1
        if size is not None:
            wk["sizes"].append(size)
        if subject.strip().lower().startswith("claim"):
            claims.append({"commit": sha[:8], "week": key, "size": size})
    return {"weeks": weeks, "claim_commits": claims, "lost_races": None, "retries_seconds": None, "note": note}


def rule(r):
    if r.get("lost_races") is None or r.get("retries_seconds") is None:
        return {"verdict": "invalid", "why": "lost-race and retry counts are not in git history"}
    weeks = r.get("weeks") or {}
    shards = list(weeks.values()) if isinstance(weeks, dict) and weeks else [r]
    for w in shards:
        runs = w.get("worker_runs") or 0
        lost = w.get("lost_races") or 0
        retries = w.get("retries_seconds") or 0
        if runs > 0 and (lost + retries) > 0.05 * runs:
            return {"verdict": "holds", "why": f"lost {lost} + retries {retries} over 5% of {runs} worker runs"}
    return {"verdict": "fails", "why": "lost races and retries stay within 5% of worker runs"}
