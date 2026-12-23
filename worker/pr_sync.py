#!/usr/bin/env python3
"""PR sync (queue P38, 2026-11-25): the queue learns when a code item's pull request was merged or closed by someone else.

    python3 -I worker/pr_sync.py QUEUE_WORKTREE [--dry-run]     # needs GH_TOKEN (read access to pull requests)

Why: on 2026-11-25, 4 of 9 code items "waiting on the owner" had PRs already merged (#40, #66, #80, #118) and nothing
moved them, so they sat as open work for days. It reads GitHub only; no model call. --dry-run reads the worktree as it
is and writes nothing (no fetch, no reset).

Rule, per item whose status is "waiting on the owner", "escalated" or "review" and whose LATEST worker event is that PR
(a later claim, redo or reopen means the PR is history: tier.py closes rejected PRs itself and sends the item back):
- PR merged to main  -> decide_done ("merged to main as <sha>"); one merged into another branch (a stacked PR) is not on main: nothing
- PR closed unmerged -> park (the PR holds the reason; a PR closed because another replaced it is parked too, and the
                        replacing PR's own item records the work); a code item still in review whose PR the tier itself closed
                        goes back to open: the tier closes a PR and then moves its item, and stopped between the two
- PR open or unknown -> nothing (an open PR is the owner's or the tier's to judge; a failed fetch changes nothing)
Items in "review" were left to worker/tier.py until 2026-12-22, but the tier judges open code PRs only. A research card
drawn from text anyone can write is merged by a person (worker/research_job.py), and nothing told its item: R150, R152
and R155 sat in review for 10 days after their PRs #483, #485 and #510 were merged. The tier's own moves are not raced:
both run in the tier job, this one first. Each move is decided again at write time, on the queue and the PR as they are then.
"""
import json, os, re, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import queue_ops as Q  # noqa: E402
import transitions as T  # noqa: E402

ACTOR = "pr-sync"
TIER_LOGIN = "github-actions[bot]"   # tier.yml's token closes PRs under this name (#723, #727, #728, #729)
WATCH = ("waiting on the owner", "escalated", "review")
PR_URL = re.compile(r"/pull/(\d+)")


def _actor():
    rid = str(os.environ.get("GITHUB_RUN_ID") or "").strip()
    return f"{ACTOR}-run{rid}" if rid.isdigit() else ACTOR
# events after which an earlier PR no longer speaks for the item (worker outcomes, a new claim, a tier or owner reopen)
LATER = set(T.WORKER) | {"claim", "redo", "decide_open", "resplit"}


def pr_number(item):
    """The PR number if the item's latest worker-side event is a PR, else None."""
    run = next((r for r in reversed(item.get("runs") or []) if r.get("outcome") in LATER), None)
    if not run or run.get("outcome") != "pr":
        return None
    m = PR_URL.search(str(run.get("where", "")))
    return int(m.group(1)) if m else None


def watched(item):
    """Items whose PR this job follows."""
    return item.get("status") in WATCH


def redos(item):
    """Retries given after a rejected PR: the tier's own (tier.tier_redos) and those this job gave in its place."""
    return sum(1 for r in item.get("runs") or [] if r.get("outcome") == "redo" and str(r.get("worker", "")).startswith(("tier-", ACTOR)))


def _max_redos():
    import tier   # its limit, not a copy (imported late: decide() stays cheap for items that never reach here)
    return tier.MAX_REDOS


def decide(item, pr):
    """(outcome, reason) for one item given its PR's state {"number", "state", "merged", "sha", "base", "closed_by"}, or None. Pure."""
    if not watched(item) or not isinstance(pr, dict) or pr.get("number") != pr_number(item):
        return None
    if pr.get("merged") is True:
        return ("decide_done", f"PR #{pr['number']} merged to main as {str(pr.get('sha') or '')[:7]} (found by {ACTOR})") if pr.get("base") == "main" else None
    if pr.get("state") == "closed" and pr.get("merged") is False:
        who = pr.get("closed_by")
        if item.get("code") and item.get("status") == "review" and who in (None, "", TIER_LOGIN):   # not known who: nothing
            if not who:
                return None
            # the tier's own rule (tier._close_and_retry): one retry, then a smaller split. Retries this job gave count too.
            if redos(item) >= _max_redos():
                return "resplit", f"PR #{pr['number']} was closed by the tier after its retry, which stopped before it parked the item for a smaller split (found by {ACTOR})"
            return "redo", f"PR #{pr['number']} was closed by the tier, which stopped before it sent the item back (found by {ACTOR})"
        return "park", f"PR #{pr['number']} closed without merging (found by {ACTOR}); the PR holds the reason"
    return None


def fetch(n, repo=None):
    repo = repo or os.environ.get("GITHUB_REPOSITORY", "5kasgard/exagium")

    def ask(path, want):
        try:
            r = subprocess.run(["gh", "api", f"repos/{repo}/{path}/{n}", "-q", want], capture_output=True, text=True, timeout=60)
            d = json.loads(r.stdout) if r.returncode == 0 else None
        except (subprocess.TimeoutExpired, json.JSONDecodeError):
            return None
        return d if isinstance(d, dict) else None
    d = ask("pulls", "{state, merged, sha: .merge_commit_sha, base: .base.ref}")
    if d is None:
        return None
    if d.get("state") == "closed" and d.get("merged") is False:   # only the issue of the same number says who closed it
        d.update(ask("issues", "{closed_by: .closed_by.login}") or {})
    return dict(d, number=n)


def plan(q, get=fetch):
    out = []
    for i in q["items"]:
        n = pr_number(i) if watched(i) else None
        pr = get(n) if n else None
        d = decide(i, pr) if pr else None
        if d:
            out.append((i["id"], n, *d))
    return out


def apply(wt, item_id, n, outcome, reason, get=fetch):
    """One move, if the rule gives the same again for the freshest queue and the PR as it is now (review 2026-11-25: plan-to-write
    gap; GPT, 2026-12-23: a PR can be reopened in it too). True if written, None if either changed (not a failure), False if
    the push kept losing."""
    act = _actor()
    for _ in range(Q.TRIES):
        Q.sync(wt)
        q = Q.load(wt)
        i = next((x for x in q["items"] if x["id"] == item_id), None)
        if i is None or pr_number(i) != n or decide(i, get(n)) != (outcome, reason):
            print(f"{item_id}: changed since the plan, left alone")
            return None
        to = T.next_status(i["status"], outcome)
        Q.event(i, act, outcome, i["status"], to, reason)
        i["status"] = to
        Q.save(wt, q)
        if Q.commit_push(wt, f"{act}: {item_id} {outcome} -> {to} (PR #{n})"):
            return True
    return False


def main(wt, dry=False, get=fetch, write=apply):
    if not dry:
        Q.sync(wt)
    todo = plan(Q.load(wt), get)
    failed = 0
    for item, n, outcome, reason in todo:
        print(f"{item}: {outcome}: {reason}" + (" (dry run)" if dry else ""))
        if not dry:
            try:
                ok = write(wt, item, n, outcome, reason, get)
            except (T.NotAllowed, subprocess.CalledProcessError, RuntimeError) as e:
                print(f"{item}: not moved: {e}")
                ok = False
            failed += ok is False
    print(f"pr-sync: {len(todo)} item(s), {failed} not moved")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], "--dry-run" in sys.argv[2:]))
