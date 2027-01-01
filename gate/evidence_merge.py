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
        return "merge", None
    if any(a.fullmatch(path) for a in policy["report_allow"]):
        return "report", None
    return None, "covered by neither the tier's experiment modules nor the report list"


def decide(repo, pr, changes, api_count, tests_run, other_checks, compare, verdicts, policy, run_by):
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
    if compare.get("behind_by") != 0 or compare.get("status") not in ("ahead", "identical"):
        why.append("the head does not contain the current main")
    v = verdicts if isinstance(verdicts, dict) else {}
    if v.get("review") != "PASS":
        why.append(f"gpt's latest verdict on this head: {v.get('review') or 'none'}")
    if v.get("agent_check") != "PASS":
        why.append(f"the agent check's latest verdict on this head: {v.get('agent_check') or 'none'}")
    ev = {"head": head, "run": t.get("id"), "files": [c.get("path") for c in changes]}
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


def tests_run(repo, head):
    runs = gh(f"repos/{repo}/actions/workflows/tests.yml/runs?head_sha={head}&per_page=20").get("workflow_runs") or []
    runs = [r for r in runs if r.get("head_sha") == head and r.get("path") == ".github/workflows/tests.yml"]
    if not runs:
        return None
    r = max(runs, key=lambda r: (r["created_at"], r["id"]))
    jobs = gh_all(f"repos/{repo}/actions/runs/{r['id']}/attempts/{r['run_attempt']}/jobs", "jobs")
    return {"id": r["id"], "path": r["path"], "head_sha": r["head_sha"], "status": r["status"], "conclusion": r["conclusion"],
            "jobs": {j["name"]: j["conclusion"] for j in jobs}}


def main():
    repo, dry = os.environ["REPO"], os.environ.get("DRY_RUN") == "1"
    policy = load_policy()
    main_sha = git("rev-parse", "HEAD").strip()
    base_run_by = closure(ROOT, policy["closure_skip"])
    oidc = _req(os.environ["ACTIONS_ID_TOKEN_REQUEST_URL"] + "&audience=forge-mail", os.environ["ACTIONS_ID_TOKEN_REQUEST_TOKEN"],
                scheme="bearer")["value"]
    log, merged = [], False
    for pr in sorted(gh_all(f"repos/{repo}/pulls?state=open&base=main"), key=lambda p: p["number"]):
        if pr.get("draft"):
            continue
        n = pr["number"]
        pr = gh(f"repos/{repo}/pulls/{n}")
        head = pr["head"]["sha"]
        if not SHA.match(head):
            continue
        git("fetch", "--quiet", "--no-tags", "origin", f"+refs/pull/{n}/head:refs/gate/{n}")
        if git("rev-parse", f"refs/gate/{n}").strip() != head:
            log.append({"pr": n, "level": "refuse", "why": ["the fetched head is not the PR's head"]})
            continue
        changes = parse_raw(git("diff", "--raw", "-M", "--no-abbrev", "-z", main_sha, head))
        tree = os.path.join(os.environ.get("RUNNER_TEMP", "/tmp"), f"gate-{n}")
        subprocess.run(["rm", "-rf", tree], check=True)
        os.makedirs(tree)
        arch = subprocess.run(["git", "-C", ROOT, "archive", head], capture_output=True, check=True).stdout
        subprocess.run(["tar", "-x", "-C", tree], input=arch, check=True)   # the head's files, read by the scan, never run
        run_by = base_run_by | closure(tree, policy["closure_skip"])
        checks = gh_all(f"repos/{repo}/commits/{head}/check-runs", "check_runs")
        compare = gh(f"repos/{repo}/compare/{main_sha}...{head}")
        try:
            verdicts = _req(os.environ["MAIL_URL"].rstrip("/") + "/gate/verdicts", oidc, "POST", {"repo": repo, "pr": n, "head": head})
        except urllib.error.HTTPError as e:
            verdicts = {"error": e.code}
        level, why, ev = decide(repo, pr, changes, pr.get("changed_files"), tests_run(repo, head), checks, compare, verdicts,
                                policy, run_by)
        log.append({"pr": n, "level": level, "why": why[:8], "files": ev.get("files", [])[:20]})
        if level != "merge" or dry or merged:
            continue
        try:   # fast-forward only: GitHub refuses if main moved since main_sha, so nothing untested lands
            gh(f"repos/{repo}/git/refs/heads/main", "PATCH", {"sha": head, "force": False})
        except urllib.error.HTTPError as e:
            log[-1]["merge_refused"] = e.code
            continue
        merged = True   # one merge per run: the rest are judged against the new main next run
        log[-1]["merged"] = head
        gh(f"repos/{repo}/issues/{n}/comments", "POST", {"body": (
            f"Merged by the evidence gate (.github/workflows/evidence-merge.yml): main fast-forwarded from `{main_sha}` to this "
            f"head `{head}`, the commit tests.yml run {ev['run']} passed. gpt's verdict and a separate agent's check on this head "
            f"are PASS in Forge Mail. Every file is an experiment module the tier already merges unattended, outside every "
            f"standing guard and every keyed or scoring workflow: {', '.join(ev['files'])}.")})
    print(json.dumps(log, indent=1))


if __name__ == "__main__":
    main()
