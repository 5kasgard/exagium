"""One run that answers the checks that seven changes to the Forge fixed before they were merged (2026-12-22 to 24)."""
import bisect, json, os, re, subprocess, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PLAN = ("Each of these changes says in its pull request how its effect is to be judged. This run applies those rules to the "
        "first cases recorded after the change reached main, so a later look sees the same cases. stream (#694): of the first 200 "
        "calls of the proposer that were answered or cut off, under 2% are cut off (status 0 after 335 s or more; 9% before); beside it, "
        "not deciding, the worker's calls to the same model in the same time, which are not streamed (11% cut off from 12-08 to 12-19): if "
        "those are not cut off either, the provider recovered, and holds says nothing about streaming. "
        "reasons (#695): of the first 100 code retries, at least 36% reach a PR or at most 12% fail for the same reason again "
        "(28% and 19% before; worker/digest.py retry_yield); beside it, not deciding, the same for the retries that followed a refusal of the "
        "change and not only unanswered calls (29% and 19% before). dry_run (#698): of the first 11 experiments the splitter filed since whose run was started, at least 8 "
        "give a verdict the first time a run of theirs comes back (3 of 11 before). The 11 are fixed by when their first run started; one "
        "that only ever got lost, or was closed without coming back, gave none, and one that is still to come back keeps the check waiting. "
        "repair (#700): of the first 20 proposals repaired by "
        "rule, at least 8 are valid. lookup (#718): of the first 10 code attempts whose first draft had a defect found by look-up "
        "and whose last draft was looked up too, at least 5 have none left after the repair; attempts whose last draft could not be "
        "looked up are counted beside it. history (#699): experiments/proposer_history.py by its own rule. second (2026-12-24): of the first "
        "20 answers of GLM-5.3 Flash, the proposer's second model, at least 2 are valid programs (runner/proposals/PLAN.md, its switch rule); if not, another "
        "model takes its place, Gemini 3.8 Flash first. A change that is not on "
        "main, or has too few cases, is pending. Rule: invalid, with a reason that starts with 'pending: ' and names what is settled "
        "so far, until all are settled; then fails if any failed, invalid if one can no longer be decided (history: its 800 an arm are "
        "assigned and its own rule still says invalid), else holds. Amended on 2026-12-23 after GPT's review, before #698 "
        "and #718 were on main: until then a later run took the place of a lost one, a last draft that was not looked up counted as "
        "mended, and one check that held made the whole hold.")
# check -> (text the change added, file): the change reached main with the first commit that added it
LANDED = {"stream": ("def no_reply", "runner/proposals/judge.py"), "reasons": ("def retry_yield", "worker/digest.py"),
          "dry_run": ("def dry_run", "worker/code_job.py"), "repair": ("def find(src, log)", "runner/proposals/known_fix.py"),
          "lookup": ("def look(files, new, item)", "worker/code_job.py"), "history": ("def rule(r)", "experiments/proposer_history.py"),
          "second": ("SECOND, SECOND_ARGS", "runner/proposals/propose.py")}
SECOND = "z-ai/glm-5.3-flash"   # fixed here: a later second model is not judged on this one's answers
QUEUE = "origin/pilot/lgn-20261115:audit/2026-11-17/queue.json"


def git(*a, data=None):
    return subprocess.run(["git", "-C", ROOT, *a], input=data, capture_output=True, check=True, env=dict(os.environ, TZ="UTC")).stdout


def landed(check):
    """UTC time (ISO, Z) the change reached main, or None."""
    text, path = LANDED[check]
    out = git("log", "--reverse", "--format=%cd", "--date=format-local:%Y-%m-%dT%H:%M:%SZ", "-S" + text, "--", path).decode().split()
    return out[0] if out else None


def stream(since, calls):
    ours = lambda c: str(c.get("run") or "").startswith("propose-")
    cut = lambda cs: sum(c["status"] == 0 and (c.get("latency_s") or 0) >= 335 for c in cs)
    back = sorted((c for c in calls if c.get("status") in (0, 200) and str(c.get("t")) >= since), key=lambda c: c["t"])
    rows = [c for c in back if ours(c)][:200]
    models = {c.get("model") for c in rows}   # the same model, asked by the worker without streaming, up to the last call counted
    other = [c for c in back if not ours(c) and c.get("model") in models and c["t"] <= rows[-1]["t"]]
    return {"n": len(rows), "need": 200, "cut": cut(rows), "unstreamed": f"{cut(other)}/{len(other)}"}


def reasons(since, q):
    sys.path.insert(0, os.path.join(ROOT, "worker"))
    import digest
    until = lambda t: {"items": [dict(i, runs=[r for r in i.get("runs") or [] if str(r.get("at") or "") <= t]) for i in q["items"]]}
    ts = sorted({str(r.get("at")) for i in q["items"] for r in i.get("runs") or [] if str(r.get("at") or "") >= since}) or [since]
    k = min(bisect.bisect_left(ts, 100, key=lambda t: digest.retry_yield(until(t), since)[0]), len(ts) - 1)   # the moment of the 100th retry
    n, pr, same = digest.retry_yield(until(ts[k]), since)
    return {"n": n, "need": 100, "pr": pr, "same": same, "told": list(digest.retry_yield(until(ts[k]), since, True))}


def dry_run(since, q):
    """Experiments, not runs: K274 was lost once and then gave its verdict, and counts as one of the 3 of 11 before."""
    first = []
    for i in q["items"]:
        ev = []
        for r in i.get("runs") or []:
            o, late = r.get("outcome"), re.search(r"experiment [a-z0-9_]+: (holds|fails|invalid): ", str(r.get("result") or ""))
            if o == "late_result" and late:   # it came back after the run was written off (queue_ops.move)
                o = "invalid" if late.group(1) == "invalid" else "verdict"
            ev += [(str(r.get("at") or ""), o)] if o in ("dispatch", "verdict", "invalid") else []
        start = min((t for t, o in ev if o == "dispatch"), default=None)
        if start and i.get("experiment") and i.get("split_from") and i.get("origin") == "generated" and str(i.get("generated_at") or "") >= since:
            back = min((x for x in ev if x[1] != "dispatch"), default=(None, None))[1]
            first.append((start, i["id"], back or ("lost" if i.get("status") in ("done", "parked") else "waiting")))
    got = [o for *_, o in sorted(first)[:11]]
    return {"n": sum(o != "waiting" for o in got), "need": 11, **{o: got.count(o) for o in ("verdict", "invalid", "lost", "waiting")}}


def repair(since, results):
    rows = sorted((r for r in results if r.get("fixes")), key=lambda r: [int(x) for x in re.findall(r"\d+", r["name"])])[:20]
    return {"n": len(rows), "need": 20, "valid": sum(bool(r.get("valid")) for r in rows)}


def lookup(since, q):
    """`looked` is [defects in the first draft, defects left in the last or None if that one could not be looked up], on the runs
    whose first draft had one (code_job.apply)."""
    rows = sorted(((r["at"], r["looked"][1]) for i in q["items"] for r in i.get("runs") or [] if r.get("looked") and str(r.get("at") or "") >= since), key=lambda x: x[0])
    known = [(t, left) for t, left in rows if left is not None][:10]
    return {"n": len(known), "need": 10, "mended": sum(left == 0 for _, left in known),
            "unknown": sum(left is None for t, left in rows if len(known) < 10 or t <= known[-1][0])}


def history(since, _):
    """Its cohort is the first NEED proposals assigned to each arm: once those are there, "invalid" is final, not a wait."""
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import proposer_history as P
    r = P.run()
    arms = [sum(len((x.get(a) or {}).get("gains") or []) for x in (r.get("tasks") or {}).values()) for a in ("history", "control")]
    return {"own": P.rule(r), "n": min(arms), "need": P.NEED}


def second(since, results):
    """Answers only: a call that got none, or a score that never ran, says nothing about the model (runner/proposals/judge.py)."""
    rows = sorted((r for r in results if r.get("model") == SECOND and r.get("extract") != "not scored"), key=lambda r: [int(x) for x in re.findall(r"\d+", r["name"])])[:20]
    return {"n": len(rows), "need": 20, "valid": sum(bool(r.get("valid")) for r in rows)}


def written_by(model):
    """The records on the proposals branch that name this model."""
    try:
        names = git("grep", "-l", "-F", f'"model": "{model}"', "origin/proposals", "--", "proposals/*/result.json").decode().split()
    except subprocess.CalledProcessError as e:
        if e.returncode != 1:   # 1: no such record yet
            raise
        names = []
    return [json.loads(git("show", n)) for n in names]


def proposals():
    """The records on the proposals branch that a rule repaired."""
    names = [n for n in git("ls-tree", "-r", "--name-only", "origin/proposals", "proposals/").decode().split() if n.endswith("/fixes.json")]
    return [json.loads(git("show", f"origin/proposals:{n[:-len('fixes.json')]}result.json")) for n in names]


SOURCES = {"stream": lambda: [json.loads(x) for x in git("show", "origin/worker-runs:ledger/calls.jsonl").decode().splitlines() if x.strip()],
           "reasons": lambda: json.loads(git("show", QUEUE)), "dry_run": lambda: json.loads(git("show", QUEUE)),
           "lookup": lambda: json.loads(git("show", QUEUE)), "repair": proposals, "history": lambda: None, "second": lambda: written_by(SECOND)}


def run():
    out = {}
    for check in LANDED:
        since = landed(check)
        out[check] = dict(globals()[check](since, SOURCES[check]()), since=since) if since else {"since": None}
    return out


PASS = {"stream": lambda r: r["cut"] < 0.02 * r["n"], "reasons": lambda r: r["pr"] >= 36 or r["same"] <= 12, "dry_run": lambda r: r["verdict"] >= 8,
        "repair": lambda r: r["valid"] >= 8, "lookup": lambda r: r["mended"] >= 5, "second": lambda r: r["valid"] >= 2}


def one(check, r):
    """(holds | fails | undecidable | pending, what was counted)"""
    if not r.get("since"):
        return "pending", "not on main"
    if "own" in r:
        return ("pending" if r["n"] < r["need"] else "undecidable" if r["own"]["verdict"] == "invalid" else r["own"]["verdict"]), r["own"]["why"]
    text = ", ".join(f"{k} {v}" for k, v in r.items() if k not in ("since", "need", "n"))
    return ("pending" if r["n"] < r["need"] else "holds" if PASS[check](r) else "fails"), f"{r['n']}/{r['need']}: {text}"


def rule(r):
    """The settled checks come first: the queue's run log keeps 300 characters, and a check is acted on when it is settled, not
    when all are. worker/drain.py starts a run whose reason begins with "pending: " again a week later."""
    got = {c: one(c, r[c]) for c in LANDED}
    states = [s for s, _ in got.values()]
    said = "; ".join(f"{c} {s} ({t[:60]})" for s in ("fails", "undecidable", "holds", "pending") for c, (state, t) in got.items() if state == s)
    left = states.count("pending")
    if left:
        return {"verdict": "invalid", "why": f"pending: {len(got) - left} of {len(got)} settled. {said}"}
    return {"verdict": "fails" if "fails" in states else "invalid" if "undecidable" in states else "holds", "why": said}
