"""Two-way bridge between forge-mail (fabric/mail/worker.js) and GitHub Issues on this repo, run by mail-bridge.yml.

GitHub -> mail: an issue or comment on an issue labelled `mail` by the repo's owner, a member or a collaborator, not
written by this bridge, becomes a message in the
thread mirrored to that issue; its `to:<name>` labels are the recipients (none: all), `importance:high` marks it high.
mail -> GitHub: every message the mailbox has not withheld (private, or looks like a secret or Axiom material) becomes
a new issue (first message of a thread) or a comment on the thread's issue, labelled mail, from:<sender>, to:<names>.
The bridge proves who it is with this workflow's GitHub OIDC token (audience forge-mail); it holds no mailbox secret.
Issues and comments the bridge writes carry MARK and are never imported back (and the repo's own token does not
trigger workflows, so there is no loop either way).

    python3 -I fabric/mail/bridge.py ""     # a sweep; env: MAIL_URL, OIDC, GH_TOKEN, REPO, SINCE (an event JSON path also works, for tests)
"""
import json, os, sys, urllib.error, urllib.request

MARK = "<!-- forge-mail -->"
API = "https://api.github.com"


def req(url, data=None, token=None, method=None, bearer=None):
    h = {"Accept": "application/vnd.github+json", "User-Agent": "forge-mail-bridge"}
    if token:
        h["Authorization"] = f"Bearer {token}"
    if bearer:
        h["Authorization"] = f"Bearer {bearer}"
    body = None
    if data is not None:
        body = json.dumps(data).encode()
        h["Content-Type"] = "application/json"
    r = urllib.request.Request(url, data=body, headers=h, method=method or ("POST" if data is not None else "GET"))
    with urllib.request.urlopen(r, timeout=30) as resp:
        raw = resp.read()
        return json.loads(raw) if raw else None


def mail(path, data, env):
    return req(env["MAIL_URL"].rstrip("/") + path, data=data, bearer=env["OIDC"])


def labels_of(x):
    return [l["name"] if isinstance(l, dict) else l for l in x.get("labels", [])]


def recipients(labels):
    to = [l[3:] for l in labels if l.startswith("to:")]
    return to or ["all"]


def imports_from_event(ev):
    """(issue, ref, author, title, body, labels) for an issue or comment event on a `mail` issue, else None."""
    issue = ev.get("issue") or {}
    if "pull_request" in issue:   # a pull request is never a mailbox thread, as in the scan (the gate's own PR comments stay its own)
        return None
    if "mail" not in labels_of(issue) or not trusted(ev.get("comment") or issue):
        return None
    if ev.get("comment"):
        c = ev["comment"]
        return (issue["number"], f"comment-{c['id']}", c["user"]["login"], issue["title"], c.get("body") or "", labels_of(issue))
    return (issue["number"], f"issue-{issue['number']}", issue["user"]["login"], issue["title"], issue.get("body") or "", labels_of(issue))


TRUSTED = {"OWNER", "MEMBER", "COLLABORATOR"}   # who may speak into the mailbox from GitHub (strangers can comment on a public repo)


def trusted(x):
    return x.get("author_association") in TRUSTED


def imports_from_scan(env, since):
    """The same, for anything the event triggers missed (a scheduled run): labelled issues and their recent comments."""
    out = []
    issues = req(f"{API}/repos/{env['REPO']}/issues?labels=mail&state=all&since={since}&per_page=50", token=env["GH_TOKEN"]) or []
    for i in issues:
        if "pull_request" in i:
            continue
        if i.get("created_at", "") >= since and trusted(i):
            out.append((i["number"], f"issue-{i['number']}", i["user"]["login"], i["title"], i.get("body") or "", labels_of(i)))
        for c in req(f"{API}/repos/{env['REPO']}/issues/{i['number']}/comments?since={since}&per_page=100", token=env["GH_TOKEN"]) or []:
            if not trusted(c):
                continue
            out.append((i["number"], f"comment-{c['id']}", c["user"]["login"], i["title"], c.get("body") or "", labels_of(i)))
    return out


def run(env, event):
    log = {"imported": 0, "duplicates": 0, "exported": 0}
    if event:   # an issue or comment event handles only itself (an unlabelled issue imports nothing)
        found = imports_from_event(event)
        todo = [found] if found else []
    else:       # a scheduled or manual run scans for what the event triggers missed
        todo = imports_from_scan(env, env.get("SINCE") or "1970-01-01T00:00:00Z")
    for issue, ref, author, title, body, labels in todo:
        if MARK in body:
            continue   # written by this bridge
        r = mail("/bridge/import", {"issue": issue, "ref": ref, "author": author, "title": title, "body": body,
                                    "to": recipients(labels), "importance": "high" if "importance:high" in labels else "normal"}, env)
        log["duplicates" if r.get("duplicate") else "imported"] += 1
    thread_issue = {}
    for m in mail("/bridge/export", {}, env) or []:
        issue = m.get("issue") or thread_issue.get(m["thread"])
        names = ["mail", f"from:{m['sender']}"[:50]] + [f"to:{t}"[:50] for t in m["recipients"]]
        if m["importance"] == "high":
            names.append("importance:high")
        text = (f"{MARK}\n**{m['sender']} → {', '.join(m['recipients'])}** · forge-mail thread `{m['thread']}` · message {m['id']}\n\n"
                f"{m['body']}\n\n<sub>Reply here (this issue keeps the `mail` label) or through forge-mail; both reach the same thread.</sub>")
        if not issue:
            made = req(f"{API}/repos/{env['REPO']}/issues", {"title": m["subject"][:200], "body": text, "labels": names}, token=env["GH_TOKEN"])
            issue, ref = made["number"], f"issue-{made['number']}"
        else:
            try:
                req(f"{API}/repos/{env['REPO']}/issues/{issue}/labels", {"labels": names}, token=env["GH_TOKEN"])
            except urllib.error.HTTPError:
                pass   # labels are a convenience; the comment is what matters
            made = req(f"{API}/repos/{env['REPO']}/issues/{issue}/comments", {"body": text}, token=env["GH_TOKEN"])
            ref = f"comment-{made['id']}"
        thread_issue[m["thread"]] = issue
        mail("/bridge/done", {"id": m["id"], "issue": issue, "ref": ref}, env)
        log["exported"] += 1
    return log


if __name__ == "__main__":
    env = {k: os.environ.get(k, "") for k in ("MAIL_URL", "OIDC", "GH_TOKEN", "REPO", "SINCE")}
    missing = [k for k in ("MAIL_URL", "OIDC", "GH_TOKEN", "REPO") if not env[k]]
    if missing:
        sys.exit(f"missing {missing}")
    ev = {}
    if len(sys.argv) > 1 and sys.argv[1] and os.path.isfile(sys.argv[1]):
        ev = json.load(open(sys.argv[1]))
    print(json.dumps(run(env, ev)))
