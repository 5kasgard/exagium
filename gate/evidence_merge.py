"""Evidence-gated merge (owner 2027-01-01, "Set it up" / "With gpt"; designed with gpt over Forge Mail, private thread
"Decide: evidence-gated auto-merge").

A pull request into main merges without a person when all of these hold at its exact head commit:
  1. Every change is covered. The file list comes from git on a trusted checkout of main (not the paginated API): only
     added or modified regular files, no rename, deletion, symlink, submodule or mode change. Each file passes every
     standing guard (workflow_guard.needs_owner, code_job.REFUSE, tier.MERGE_REFUSE, the deny list here) and is not run
     or imported by a job holding a key or a write token or by a control-plane (scoring) workflow, scanned in both the
     main tree and the head tree by main's own scanner, reading files only: no candidate code runs here.
  2. tests.yml's latest run for that head passed, with its `unit` and `workflow-audit` jobs, and no other check on the
     head failed or is still running. Jobs are read from the tests.yml run itself, so a same-named check from another
     workflow does not count.
  3. gpt's latest verdict record on that head is PASS and the latest agent-check record is PASS (Forge Mail, where each
     sender has its own key; on GitHub every agent writes as the owner's account). The mailbox gives back only the
     latest verdict per role, nothing else from private mail.
  4. main moves to the head commit only as a fast-forward (git ref update with force off): if main moved since the
     check, GitHub refuses and nothing merges. The commit on main is the commit tests.yml passed.
Two levels. MERGE: files the tier already merges unattended (experiment modules, tier.merge_allowed), now with gpt, a
separate agent and CI as well. REPORT: a wider set in .github/merge-policy.json that the gate only logs as "would merge",
so widening is decided on replayed evidence (gpt: report first, count false allows and missed ones). Everything else:
refuse. This file, the policy and the workflow are code guards (worker/workflow_guard.py): only the owner changes them.
"""
import json
import os
import re
import subprocess
import sys
import urllib.error
import urllib.parse
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "worker"))
import code_job as CJ          # noqa: E402  the code lane's refuse list
import tier                    # noqa: E402  MERGE_REFUSE, merge_allowed (experiment modules)
import workflow_guard as WG    # noqa: E402  code guards, workflows, .github/

POLICY = os.path.join(ROOT, ".github", "merge-policy.json")
SHA = re.compile(r"^[0-9a-f]{40}$")
REGULAR = "100644"


def load_policy(path=POLICY):
    with open(path) as f:
        p = json.load(f)
    out = {"report_allow": [re.compile(a) for a in p["report_allow"]], "deny": [re.compile(d) for d in p["deny"]],
           "required_jobs": list(p["required_jobs"]), "max_files": int(p["max_files"]),
           "closure_skip": set(p["closure_skip_workflows"])}
    if not out["required_jobs"] or not out["deny"] or out["max_files"] < 1:
        raise ValueError("policy: required_jobs, deny and max_files must be set")
    return out


def _scanner():
    """main's own scan (tests/test_workflows.py MergeAllowlist), loaded from this trusted checkout only."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("tw", os.path.join(ROOT, "tests", "test_workflows.py"))
    tw = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tw)
    return tw.MergeAllowlist()


def closure(tree=ROOT, skip=frozenset({"tests.yml"})):
    """Every file in `tree` that a job holding a key or a write token runs or imports, and every file a control-plane
    workflow runs or imports. tests.yml is left out on purpose: it holds nothing and runs every test. The scan reads
    files; it never imports or runs anything from `tree`. Raises rather than returning a partial set."""
    import glob
    import yaml
    scan = _scanner()
    out = set()
    for _, _, text in scan._privileged_jobs(tree):
        out |= scan._run_or_imported(text, tree)
    for f in sorted(glob.glob(os.path.join(tree, ".github", "workflows", "*.y*ml"))):
        if os.path.basename(f) in WG.CONTROL_WORKFLOWS and os.path.basename(f) not in skip:
            with open(f) as fh:
                jobs = (yaml.safe_load(fh) or {}).get("jobs") or {}
            for job in jobs.values():
                out |= scan._run_or_imported(yaml.dump(job or {}) + scan._local_actions(job or {}, tree), tree)
    if not out:
        raise RuntimeError("closure came back empty: the scan failed")
    return out


def parse_raw(text):
    """`git diff --raw -M --no-abbrev -z` output -> [{status, old_mode, new_mode, path, old_path}]."""
    parts, out, i = text.split("\0"), [], 0
    while i < len(parts) - 1:
        meta = parts[i].lstrip(":").split(" ")
        if len(meta) != 5:
            raise ValueError("unreadable diff line")
        st = meta[4]
        if st[:1] in "RC":
            out.append({"status": st[0], "old_mode": meta[0], "new_mode": meta[1], "old_path": parts[i + 1], "path": parts[i + 2]})
            i += 3
        else:
            out.append({"status": st[0], "old_mode": meta[0], "new_mode": meta[1], "old_path": None, "path": parts[i + 1]})
            i += 2
    return out


def change_reason(ch, policy, run_by):
    """("merge" | "report", None) if this change is covered at that level, else (None, why)."""
    path = ch.get("path")
    if not isinstance(path, str) or not path or path != os.path.normpath(path) or path.startswith(("/", "..")) \
            or any(c in path for c in "\n\r\t\\"):
        return None, "not a plain repository path"
    if ch.get("status") not in ("A", "M"):
        return None, f"status {ch.get('status')}: renames, copies, removals and type changes go to a person"
    if ch.get("new_mode") != REGULAR or (ch.get("status") == "M" and ch.get("old_mode") != REGULAR):
        return None, "not a plain file, or its mode changed (symlink, submodule, executable)"
    if WG.needs_owner(path):
        return None, "a code guard, workflow or CI config (worker/workflow_guard.py)"
    if CJ.REFUSE.search(path) or tier.MERGE_REFUSE.search(path):
        return None, "refused for unattended code (code_job.REFUSE / tier.MERGE_REFUSE)"
    if path in run_by:
        return None, "run or imported by a keyed or scoring workflow"
    if any(d.search(path) for d in policy["deny"]):
        return None, "denied by .github/merge-policy.json"
    if tier.merge_allowed(path):
        # experiments/test_*.py stays in: 36 of the 37 history PRs at this level change it with their module, so
        # reporting it would leave 1. A candidate's tests can shape its own CI result; gpt and the agent check read them.
        return "merge", None
    if any(a.fullmatch(path) for a in policy["report_allow"]):
        return "report", None
    return None, "covered by neither the tier's experiment modules nor the report list"


def fallback_used(v):
    """Which role a fallback reviewer filled on this head (fallback-review.yml, owner 2027-01-01 "Add the fallback"):
    only where the role's own reviewer has given no verdict at all. A verdict from gpt or the agent check, PASS or
    FIX-FIRST, always outranks the fallback."""
    if v.get("review") is None and v.get("fallback_review") is not None:
        return "review"
    if v.get("agent_check") is None and v.get("fallback_agent_check") is not None:
        return "agent_check"
    return None


def verdict_reasons(v):
    why = []
    review = v.get("review") if v.get("review") is not None else v.get("fallback_review")
    check = v.get("agent_check") if v.get("agent_check") is not None else v.get("fallback_agent_check")
    if v.get("review") is None and v.get("agent_check") is None:
        review = check = None   # a stand-in needs one of the two real reviewers beside it
    if review != "PASS":
        why.append(f"gpt's latest verdict on this head: {review or 'none'}")
    if check != "PASS":
        why.append(f"the agent check's latest verdict on this head: {check or 'none'}")
    return why


def decide(repo, pr, changes, api_count, tests_run, other_checks, statuses, compare, verdicts, policy, run_by):
    """("merge" | "report" | "refuse", reasons, evidence). Pure: every input is what git, GitHub and Forge Mail gave."""
    why, head = [], str((pr.get("head") or {}).get("sha", ""))
    if not SHA.match(head):
        return "refuse", ["no head sha"], {}
    if pr.get("state") != "open" or pr.get("draft") or pr.get("merged"):
        why.append("not an open, ready pull request")
    if ((pr.get("head") or {}).get("repo") or {}).get("full_name") != repo or (pr.get("base") or {}).get("ref") != "main":
        why.append("not a same-repository branch into main")
    if not changes or len(changes) != api_count or len(changes) > policy["max_files"]:
        why.append("file list empty, too long, or git and GitHub disagree on it")
    levels = set()
    for ch in changes:
        lvl, r = change_reason(ch, policy, run_by)
        if r:
            why.append(f"{ch.get('path')}: {r}")
        levels.add(lvl)
    t = tests_run or {}
    if t.get("path") != ".github/workflows/tests.yml" or t.get("head_sha") != head or t.get("status") != "completed" \
            or t.get("conclusion") != "success":
        why.append(f"tests.yml's latest run on {head[:12]} has not passed")
    for name in policy["required_jobs"]:
        if (t.get("jobs") or {}).get(name) != "success":
            why.append(f"tests.yml job {name} has not passed on this head")
    bad = sorted({c.get("name", "?") for c in other_checks if c.get("head_sha") == head and (
        c.get("status") != "completed" or c.get("conclusion") not in ("success", "neutral", "skipped"))})
    if bad:
        why.append("a check on the head failed or is still running: " + ", ".join(bad))
    if statuses.get("total_count") and statuses.get("state") != "success":
        why.append(f"the head's commit statuses are {statuses.get('state')}")
    if compare.get("behind_by") != 0 or compare.get("status") not in ("ahead", "identical"):
        why.append("the head does not contain the current main")
    v = verdicts if isinstance(verdicts, dict) else {}
    why += verdict_reasons(v)
    ev = {"head": head, "run": t.get("id"), "files": [c.get("path") for c in changes], "fallback": fallback_used(v),
          "file_level": "merge" if levels == {"merge"} else ("report" if levels <= {"merge", "report"} else None)}
    if why:
        return "refuse", why, ev
    return ("merge" if levels == {"merge"} else "report"), [], ev


# ---------- I/O: GitHub REST with the job's token, Forge Mail with the job's OIDC identity, git on this checkout ----------
def _req(url, token, method="GET", body=None, scheme="Bearer"):
    h = {"accept": "application/vnd.github+json", "user-agent": "exagium-evidence-merge", "authorization": f"{scheme} {token}"}
    data = None if body is None else json.dumps(body).encode()
    if data is not None:
        h["content-type"] = "application/json"
    with urllib.request.urlopen(urllib.request.Request(url, data=data, headers=h, method=method), timeout=30) as r:
        return json.loads(r.read() or b"null")


def gh(path, method="GET", body=None):
    return _req("https://api.github.com/" + path.lstrip("/"), os.environ["GH_TOKEN"], method, body)


def gh_all(path, key=None):
    out = []
    for page in range(1, 31):
        got = gh(f"{path}{'&' if '?' in path else '?'}per_page=100&page={page}")
        got = got[key] if key else got
        out += got
        if len(got) < 100:
            return out
    raise RuntimeError(f"{path}: more than 30 pages")


def git(*a):
    return subprocess.run(["git", "-C", ROOT, *a], capture_output=True, text=True, check=True).stdout


def pick_run(runs, pr, repo, prs_from_branch, prs_with_head, since):
    """tests.yml's latest pull_request run on this head that can only have been this PR into main. GitHub's run
    `pull_requests` lists the PRs open now with that head, not the one that started the run, and commits/{sha}/pulls
    leaves out closed, unmerged PRs (separate agent checks of #1068). So the run is tied to the PR's own branch, and no
    other PR, open or closed, may ever have come from that branch or shown this head; and the run must have started after
    the PR last got its base."""
    n, head = pr.get("number"), (pr.get("head") or {}).get("sha")
    branch = (pr.get("head") or {}).get("ref")
    if sorted(set(prs_from_branch)) != [n] or sorted(set(prs_with_head)) != [n] or not since or not branch:
        return None
    mine = [r for r in runs if r.get("head_sha") == head and r.get("path") == ".github/workflows/tests.yml"
            and r.get("event") == "pull_request" and r.get("head_branch") == branch
            and ((r.get("head_repository") or {}).get("full_name")) == repo and str(r.get("created_at", "")) > since
            and any(p.get("number") == n and (p.get("base") or {}).get("ref") == "main" for p in r.get("pull_requests") or [])]
    return max(mine, key=lambda r: (r["created_at"], r["id"])) if mine else None


BASE_EVENTS = ("base_ref_changed", "automatic_base_change_succeeded", "base_ref_force_pushed")


def base_since(pr, timeline):
    """When PR n last got its current base (changed by hand or by GitHub, or the base force-pushed), else when it opened."""
    moved = [str(e.get("created_at")) for e in timeline if e.get("event") in BASE_EVENTS and e.get("created_at")]
    return max(moved) if moved else str(pr.get("created_at") or "")


def tests_run(repo, head, pr):
    n, owner = pr["number"], repo.split("/")[0]
    runs = gh(f"repos/{repo}/actions/workflows/tests.yml/runs?head_sha={head}&per_page=100").get("workflow_runs") or []
    head_q = urllib.parse.quote(f"{owner}:{pr['head']['ref']}", safe=":/")
    from_branch = [p["number"] for p in gh_all(f"repos/{repo}/pulls?state=all&head={head_q}")]
    with_head = [p["number"] for p in gh_all(f"repos/{repo}/commits/{head}/pulls")]
    # base changes from both the timeline and the documented events list: GitHub documents them only for the latter,
    # though today both carry them (fourth separate agent check of #1068)
    events = gh_all(f"repos/{repo}/issues/{n}/timeline") + gh_all(f"repos/{repo}/issues/{n}/events")
    r = pick_run(runs, pr, repo, from_branch, with_head, base_since(pr, events))
    if not r:
        return None
    jobs = gh_all(f"repos/{repo}/actions/runs/{r['id']}/attempts/{r['run_attempt']}/jobs", "jobs")
    return {"id": r["id"], "path": r["path"], "head_sha": r["head_sha"], "status": r["status"], "conclusion": r["conclusion"],
            "updated_at": r.get("updated_at"), "jobs": {j["name"]: j["conclusion"] for j in jobs}}


def oidc():
    """A fresh token for each call: they last minutes, and one run can take longer (separate agent check of #1068)."""
    return _req(os.environ["ACTIONS_ID_TOKEN_REQUEST_URL"] + "&audience=forge-mail", os.environ["ACTIONS_ID_TOKEN_REQUEST_TOKEN"],
                scheme="bearer")["value"]


def verdicts_for(repo, n, head):
    try:
        return _req(os.environ["MAIL_URL"].rstrip("/") + "/bridge/gate-verdicts", oidc(), "POST", {"repo": repo, "pr": n, "head": head})
    except Exception as e:   # unreachable, refused or not JSON: no evidence
        return {"error": type(e).__name__}


def public(why):
    """Actions logs on this public repo are public: a private review's outcome is not printed, only that it is missing."""
    return ["review evidence incomplete" if ("verdict on this head" in w) else w for w in why]


def judge(repo, n, main_sha, base_run_by, policy, verdicts=None):
    pr = gh(f"repos/{repo}/pulls/{n}")
    head = pr["head"]["sha"]
    if not SHA.match(head):
        return pr, "refuse", ["no head sha"], {}
    git("fetch", "--quiet", "--no-tags", "origin", f"+refs/pull/{n}/head:refs/gate/{n}")
    if git("rev-parse", f"refs/gate/{n}").strip() != head:
        return pr, "refuse", ["the fetched head is not the PR's head"], {}
    changes = parse_raw(git("diff", "--raw", "-M", "--no-abbrev", "-z", main_sha, head))
    tree = os.path.join(os.environ.get("RUNNER_TEMP", "/tmp"), f"gate-{n}")
    subprocess.run(["rm", "-rf", tree], check=True)
    os.makedirs(tree)
    arch = subprocess.run(["git", "-C", ROOT, "archive", head], capture_output=True, check=True).stdout
    subprocess.run(["tar", "-x", "-C", tree], input=arch, check=True)   # the head's files, read by the scan, never run
    run_by = base_run_by | closure(tree, policy["closure_skip"])
    # filter=all on purpose: a failed attempt re-run green still refuses the head. Push a new commit to clear it.
    checks = gh_all(f"repos/{repo}/commits/{head}/check-runs?filter=all", "check_runs")
    statuses = gh(f"repos/{repo}/commits/{head}/status")
    compare = gh(f"repos/{repo}/compare/{main_sha}...{head}")
    run = tests_run(repo, head, pr)
    level, why, ev = decide(repo, pr, changes, pr.get("changed_files"), run, checks, statuses, compare,
                            (verdicts or verdicts_for)(repo, n, head), policy, run_by)
    ev["tests_done"] = (run or {}).get("updated_at")
    return pr, level, why, ev


MARK = re.compile(r"<!-- evidence-gate fallback=(review|agent_check) head=([0-9a-f]{40}) -->")
FLAGGED = "<!-- evidence-gate overturned head={} -->"


def overturned(marks, verdicts):
    """The fallback merges whose stood-in reviewer has since answered FIX-FIRST on that head."""
    out = []
    for role, head in marks:
        v = verdicts(head) or {}
        if (role == "review" and v.get("review") == "FIX-FIRST") or (role == "agent_check" and v.get("agent_check") == "FIX-FIRST"):
            out.append((role, head))
    return out


GATE_BOT = "github-actions[bot]"   # the job's own token writes as this account; nobody else can


def marks_of(comments, merged_head):
    """The gate's own fallback marks for the head that was merged, and whether it already flagged one. A comment counts
    only from the gate's account, so nobody can hide a real overturn or invent one."""
    mine = [c.get("body") or "" for c in comments if (c.get("user") or {}).get("login") == GATE_BOT]
    marks = [m.groups() for b in mine for m in MARK.finditer(b) if m.group(2) == merged_head]
    return marks, any(FLAGGED.format(merged_head) in b for b in mine)


def flag_overturns(repo, dry, days=14):
    """A fallback merge that gpt or the agent check later overturns is flagged in an issue and on the PR, once."""
    import datetime
    since = (datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(days=days)).strftime("%Y-%m-%dT%H:%M:%SZ")
    flagged = []
    for page in range(1, 31):
        prs = gh(f"repos/{repo}/pulls?state=closed&base=main&sort=updated&direction=desc&per_page=100&page={page}")
        for pr in prs:
            if not pr.get("merged_at") or pr["merged_at"] < since:
                continue
            n = pr["number"]
            marks, done = marks_of(gh_all(f"repos/{repo}/issues/{n}/comments"), pr["head"]["sha"])
            if not marks or done:
                continue
            hit = overturned(marks, lambda h: verdicts_for(repo, n, h))
            if not hit:
                continue
            flagged.append(n)
            if dry:
                continue
            role, head = hit[0]
            who = "gpt" if role == "review" else "the agent check"
            title = f"Revert or fix #{n}: {who} overturned its fallback review"
            q = urllib.parse.quote(f'repo:{repo} is:issue in:title "Revert or fix #{n}:"')
            if not (gh(f"search/issues?q={q}").get("total_count") or 0):   # never a second issue if the comment failed
                gh(f"repos/{repo}/issues", "POST", {"title": title,
                    "body": f"The evidence gate merged #{n} at `{head}` on a fallback review. {who} has since "
                            f"answered FIX-FIRST on that head. Revert it, or fix it in a new pull request."})
            gh(f"repos/{repo}/issues/{n}/comments", "POST", {"body": (   # after the issue, so a failed issue is tried again
                f"{FLAGGED.format(head)}\n{who} has now answered FIX-FIRST on `{head}`, the head the evidence gate merged on a fallback review. "
                f"An issue asks to revert or fix it; the findings are in Forge Mail.")})
        if len(prs) < 100 or all((p.get("updated_at") or "") < since for p in prs):
            break
    return flagged


def main():
    repo, dry = os.environ["REPO"], os.environ.get("DRY_RUN") == "1"
    policy = load_policy()
    main_sha = git("rev-parse", "HEAD").strip()
    base_run_by = closure(ROOT, policy["closure_skip"])
    log = []
    for pr in sorted(gh_all(f"repos/{repo}/pulls?state=open&base=main"), key=lambda p: p["number"]):
        n = pr["number"]
        # only same-repository, ready PRs into main are fetched and scanned at all (separate agent check of #1068)
        if pr.get("draft") or ((pr.get("head") or {}).get("repo") or {}).get("full_name") != repo or (pr.get("base") or {}).get("ref") != "main":
            continue
        try:
            pr, level, why, ev = judge(repo, n, main_sha, base_run_by, policy)
        except Exception as e:   # one PR's failure refuses that PR and stops nothing else
            log.append({"pr": n, "level": "refuse", "why": [f"could not be judged: {type(e).__name__}"]})
            continue
        log.append({"pr": n, "level": level, "why": public(why)[:8], "files": ev.get("files", [])[:20]})
        if level != "merge" or dry:
            continue
        head = ev["head"]
        try:   # fast-forward only: GitHub refuses if main moved since main_sha, so nothing untested lands
            gh(f"repos/{repo}/git/refs/heads/main", "PATCH", {"sha": head, "force": False})
        except urllib.error.HTTPError as e:
            log[-1]["merge_refused"] = e.code
            continue
        except Exception as e:   # no answer: main may or may not have moved, so stop and let the next run see which
            log[-1]["merge_unknown"] = type(e).__name__
            break
        log[-1]["merged"] = head
        who = {"review": "a fallback reviewer in gpt's place (gpt had not answered)",
               "agent_check": "a fallback reviewer in the agent check's place (it had not answered)"}.get(ev.get("fallback"))
        try:
            gh(f"repos/{repo}/issues/{n}/comments", "POST", {"body": (
            (f"<!-- evidence-gate fallback={ev['fallback']} head={head} -->\n" if who else "") +
            f"Merged by the evidence gate (.github/workflows/evidence-merge.yml): main fast-forwarded to this head `{head}` "
            f"(judged against main at `{main_sha}`), the commit tests.yml run {ev['run']} passed as this pull request into main. "
            + (f"The review on this head came from {who}; the other review is PASS in Forge Mail. If gpt or the agent check "
               f"later answers FIX-FIRST on this head, the gate flags it here for a revert. " if who else
               "gpt's verdict and a separate agent's check on this head are PASS in Forge Mail. ") +
            f"Every file is an experiment module the tier already "
            f"merges unattended, outside every standing guard and every keyed or scoring workflow: {', '.join(ev['files'])}.")})
        except Exception as e:
            log[-1]["comment_failed"] = type(e).__name__
        break   # one merge per run: the rest are judged against the new main next run
    try:
        log.append({"overturned_fallback_merges_flagged": flag_overturns(repo, dry)})
    except Exception as e:
        log.append({"overturn_check_failed": type(e).__name__})
    print(json.dumps(log, indent=1))


if __name__ == "__main__":
    main()
