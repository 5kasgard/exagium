"""Fallback reviewer (owner 2027-01-01, "Add the fallback"). When gpt, or the agent check, has given no verdict on a pull
request head that would otherwise merge, two steps follow, each once per head:
  1. after `wait_hours` from the head's passing tests, a fresh, self-contained review request goes to the silent
     reviewer (the 2027-01-01 stall was mail held back, not a missing reviewer); to gpt it is sent again, up to three
     times, while none has reached it as an event;
  2. `standin_hours` after the first request, with still no answer, free models from other companies review the diff in its place.
     One model from each group in `models` must answer, and the stand-in is PASS only if every one of them passes it
     (evaluation, router/review/fallback-eval-20270101: one free model alone passed 6 of the 12 heads gpt blocked; two
     together, 3 of 12). The verdict is recorded in Forge Mail under its own name (sender `fallback`, with its models),
     through fallback-review.yml's own OIDC door. gpt and the agent check can still overturn it by answering on that head: before a merge their verdict wins, and
after one the gate flags the merge for a revert (gate/evidence_merge.py flag_overturns).

It only ever stands in for one of the two reviewers: if both are silent, nothing happens. It only looks at heads that
would otherwise merge (every other gate condition holds), so it spends calls only where a verdict is the last thing
missing. Which models, and how long to wait, come from .github/merge-policy.json, set from the evaluation in
router/review/fallback-eval-20270101/. The diff is data for the model and nothing here runs candidate code.
"""
import datetime
import json
import os
import sys
import urllib.error
import urllib.parse

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "router"))
import evidence_merge as E     # noqa: E402  the gate's own checks, reused so the two can never disagree
import fallback_prompt as F    # noqa: E402  the exact prompt the evaluation used

ROLES = {"review": ("review", "fallback-review"), "agent_check": ("agent_check", "fallback-agent-check")}


def choose_role(v):
    """Which silent reviewer to stand in for, or None. Exactly one real reviewer must have answered PASS, the other must
    have said nothing at all, and no fallback may already be recorded on this head."""
    if v.get("fallback_review") is not None or v.get("fallback_agent_check") is not None:
        return None
    if v.get("review") is None and v.get("agent_check") == "PASS":
        return "review"
    if v.get("agent_check") is None and v.get("review") == "PASS":
        return "agent_check"
    return None


def waited(tests_done, now, hours, fmt="%Y-%m-%dT%H:%M:%SZ"):
    """True once `tests_done` (the head's passing tests.yml run, or the first fresh request) is at least `hours` ago."""
    try:
        t = datetime.datetime.strptime(str(tests_done), fmt).replace(tzinfo=datetime.timezone.utc)
    except ValueError:
        return False
    return now - t >= datetime.timedelta(hours=hours)


def ask_one(specs, prompt, call):
    """One answer from a group: (spec, verdict, text), or None. The next model is asked only when one fails to answer at
    all; an answer that does not open with a verdict line counts as FIX-FIRST, so no reply can be skipped past."""
    for spec in specs:
        engine, model = spec.split(":", 1)
        try:
            r = call(engine, model, prompt, max_tokens=16000)
        except Exception:
            continue
        text = r.get("text") if r.get("ok") else None
        if not (text or "").strip():
            continue
        return spec, F.parse(text) or "FIX-FIRST", text
    return None


def ask(groups, prompt, call):
    """One answer from every group (each a different company): (models, verdict, findings), or None if any group gave no
    verdict. PASS only if every group passed it."""
    got = []
    for specs in groups:
        a = ask_one(specs, prompt, call)
        if not a:
            return None
        got.append(a)
    verdict = "PASS" if all(v == "PASS" for _, v, _ in got) else "FIX-FIRST"
    findings = "\n\n".join(f"[{spec}] {text}" for spec, _, text in got)
    return "+".join(spec for spec, _, _ in got), verdict, findings


def standin_due(asked, now, hours):
    """The stand-in may follow `hours` after the first fresh request, once a request reached gpt or three were tried
    (the mail door checks the same, and refuses a record otherwise)."""
    if not asked.get("count") or not (asked.get("delivered") or asked.get("count", 0) >= 3):
        return False
    return waited(asked.get("first"), now, hours, fmt="%Y-%m-%dT%H:%M:%S.%fZ") or waited(asked.get("first"), now, hours)


def door(body):
    token = E._req(os.environ["ACTIONS_ID_TOKEN_REQUEST_URL"] + "&audience=forge-mail", os.environ["ACTIONS_ID_TOKEN_REQUEST_TOKEN"],
                   scheme="bearer")["value"]
    return E._req(os.environ["MAIL_URL"].rstrip("/") + "/bridge/fallback", token, "POST", body)


def diff_of(repo, base, head):
    """The whole diff, or None when it is over MAX_DIFF bytes: it is never cut and reviewed in part."""
    import urllib.request
    req = urllib.request.Request(f"https://api.github.com/repos/{repo}/compare/{base}...{head}",
                                 headers={"accept": "application/vnd.github.diff", "user-agent": "exagium-fallback-review",
                                          "authorization": f"Bearer {os.environ['GH_TOKEN']}"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return whole(r.read(F.MAX_DIFF + 1))


def whole(raw):
    return None if len(raw) > F.MAX_DIFF else raw.decode("utf-8", "replace")


def main():
    from engines import call   # router/engines.py: free pools only (allow_paid stays False)
    repo, dry = os.environ["REPO"], os.environ.get("DRY_RUN") == "1"
    with open(E.POLICY) as f:
        fb = json.load(f)["fallback"]
    policy, main_sha = E.load_policy(), E.git("rev-parse", "HEAD").strip()
    base_run_by = E.closure(E.ROOT, policy["closure_skip"])
    now, log = datetime.datetime.now(datetime.timezone.utc), []
    status = lambda r, n, h: door({"op": "status", "repo": r, "pr": n, "head": h})
    for pr in sorted(E.gh_all(f"repos/{repo}/pulls?state=open&base=main"), key=lambda p: p["number"]):
        n = pr["number"]
        if pr.get("draft") or ((pr.get("head") or {}).get("repo") or {}).get("full_name") != repo or (pr.get("base") or {}).get("ref") != "main":
            continue
        try:
            seen = {}
            full, level, why, ev = E.judge(repo, n, main_sha, base_run_by, policy,
                                           verdicts=lambda r, k, h: seen.setdefault("v", status(r, k, h)))
            v = seen.get("v") or {}
        except Exception as e:
            log.append({"pr": n, "skip": f"could not be judged: {type(e).__name__}"})
            continue
        # every condition but the verdicts holds: the same check as the gate, with both reviews taken as given
        other = [w for w in why if "verdict on this head" not in w]
        role = choose_role(v)
        if other or ev.get("file_level") != "merge" or not role or not waited(ev.get("tests_done"), now, fb["wait_hours"]):
            continue
        asked = v.get("asked_review" if role == "review" else "asked_agent_check") or {}
        may_ask = not asked.get("count") or (role == "review" and not asked.get("delivered") and asked.get("count", 0) < 3)
        if may_ask and not standin_due(asked, now, fb["standin_hours"]):
            if dry:
                log.append({"pr": n, "would_ask_again": role})
                continue
            r = door({"op": "nudge", "repo": repo, "pr": n, "head": ev["head"], "role": "review" if role == "review" else "agent-check"})
            log.append({"pr": n, "asked_again": role, "sent": r.get("sent")})
            continue
        if not standin_due(asked, now, fb["standin_hours"]):
            continue
        try:
            diff = diff_of(repo, main_sha, ev["head"])
        except Exception as e:   # one PR's failure stops nothing else
            log.append({"pr": n, "skip": f"diff unreadable: {type(e).__name__}"})
            continue
        prompt = F.build(repo, n, full.get("title", ""), ev["head"], diff) if diff is not None else None
        if prompt is None:
            log.append({"pr": n, "skip": "diff too large for a whole review"})
            continue
        if dry:
            log.append({"pr": n, "would_stand_in_for": role})
            break
        got = ask(fb["models"], prompt, call)
        if not got:
            log.append({"pr": n, "role": role, "result": "a model group gave no verdict"})
            break
        models, verdict, text = got
        r = door({"op": "record", "repo": repo, "pr": n, "head": ev["head"], "role": ROLES[role][1], "verdict": verdict,
                  "model": models, "findings": text})
        log.append({"pr": n, "stood_in_for": role, "models": models, "recorded": r.get("recorded"), "why": r.get("why")})
        break   # one stand-in review per run keeps the free pools' use small and visible
    print(json.dumps(log, indent=1))


if __name__ == "__main__":
    main()
