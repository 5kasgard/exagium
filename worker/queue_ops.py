"""Queue worker, claims and leases (queue P8). Git is the coordinator: a claim is a commit to the queue branch, and
git refuses the second of two concurrent pushes, so two workers can't hold one item.

python3 worker/queue_ops.py claim WT WORKER_ID OUT_JSON [TYPES] --main-red-result FILE   # WT: a worktree of the queue branch
python3 worker/queue_ops.py main-red OUT_JSON [--known-green TEST ...]   # read-only job: run main's shared checks, write FILE
python3 worker/queue_ops.py release WT WORKER_ID ITEM STATUS NOTE_JSON
python3 worker/queue_ops.py ready WT                          # list ready items (no write)

Rules (P8, owner 2026-11-18; a hypothesis to measure, not a final design):
- ready: status "open", every blocker done, the item carries a job the worker can do, and no live claim touches any
  of its "touches". Job types, by what the item carries: "targets" (exact files and line ranges a script can check)
  -> a doc job (worker/doc_job.py); "research" (a question and search queries) -> a research job that writes a
  literature card (worker/research_job.py, queue P7);
- a lease lasts LEASE_HOURS; an expired worker lease reopens its item; a chat's claim ("chat-...") always wins and is
  never expired or taken by a worker;
- order is the queue's own order (it is ordered by how the work actually happens).
Access layout (2027-01-02): claim runs in worker.yml's job that holds the write token, so it runs no repo tests. The shared
checks (code_job.CI_TESTS) run in a read-only job with no secrets (`main-red`), whose result file `claim` reads back
through a closed schema (read_main_red). The queue is checked by main's render.py (RENDER_PATH), never by the copy on
the queue branch: that branch takes pushes from many writers, and what it holds is data.
Exit codes: 0 done (claim: an item was claimed, or none was ready, see OUT_JSON); 1 lost the race too often; 3 failure.
"""
import datetime as dt, hashlib, json, os, re, subprocess, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import transitions as T  # noqa: E402  the only place an item's next status is decided (Q60)

QUEUE = "audit/2026-11-17/queue.json"
RENDER = "audit/2026-11-17/render.py"
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # the checkout this file runs from (main in every workflow)
RENDER_PATH = os.path.join(ROOT, RENDER)   # main's copy; the queue branch's copy at WT/RENDER is never run
QUEUE_MD = "audit/2026-11-17/QUEUE.md"
BRANCH = "pilot/lgn-20261115"
LEASE_HOURS = 2
TRIES = 5
SCHEDULED_TTL_H = 8   # experiment.yml: 60 + 10 min a run, and runs of one experiment queue one after another (review)
MAX_FAILURES = T.MAX_FAILURES   # kept for readers; the rule lives in transitions.py
ID = re.compile(r"[A-Za-z0-9._-]+")


def now():
    return dt.datetime.now(dt.timezone.utc).replace(microsecond=0)


def iso(t):
    return t.strftime("%Y-%m-%dT%H:%M:%SZ")


def parse(s):
    return dt.datetime.strptime(s, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=dt.timezone.utc)


def git(wt, *a, check=True):
    return subprocess.run(["git", "-C", wt, *a], capture_output=True, text=True, check=check)


def sync(wt):
    git(wt, "fetch", "-q", "--depth", "20", "origin", BRANCH)
    git(wt, "reset", "-q", "--hard", "FETCH_HEAD")


def load(wt):
    return json.load(open(os.path.join(wt, QUEUE)))


def save(wt, q, render=None):
    """Write the queue only if render.py accepts it. A refused queue is never left on disk: on 2026-12-16 a refused
    queue stayed written, a caller that did not stop on the exception committed and pushed it, and every other writer's
    render then failed against that HEAD until it was reverted (pilot 3924a4b, reverted in 2022ffd).
    render: the checker to run, main's RENDER_PATH unless a test passes another. Until 2027-01-02 this ran WT/RENDER, the
    copy on the queue branch, in jobs that hold a write token; that branch is not protected like main. The queue branch's
    copy is only compared, so a drift between the two shows in the log."""
    render = render or RENDER_PATH
    theirs = os.path.join(wt, RENDER)
    if os.path.isfile(theirs) and os.path.isfile(render) and open(theirs, "rb").read() != open(render, "rb").read():
        print(f"note: {RENDER} on the queue branch differs from main's; main's is the one run", file=sys.stderr)
    p = os.path.join(wt, QUEUE)
    before = open(p).read() if os.path.exists(p) else None
    with open(p, "w") as f:
        json.dump(q, f, indent=1, ensure_ascii=False)
        f.write("\n")
    env = dict(os.environ, EXAGIUM_TRANSITIONS=os.path.join(os.path.dirname(os.path.abspath(__file__)), "transitions.py"))
    r = subprocess.run([sys.executable, "-I", render, p], capture_output=True, text=True, env=env)
    if r.returncode:
        if before is None:
            os.remove(p)
        else:
            open(p, "w").write(before)
        raise RuntimeError(f"render.py refused the queue: {r.stderr[-500:]}")
    open(os.path.join(wt, QUEUE_MD), "w").write(r.stdout)


def live_claim(i, t):
    """True if the item is held: by a chat for CHAT_TTL_H hours from its claim, or by a worker whose lease has not expired."""
    if i.get("status") != "in progress" or not i.get("claimed_by"):
        return False
    if not i["claimed_by"].startswith("worker-"):
        return parse(i.get("claimed_at", "1970-01-01T00:00:00Z")) >= t - dt.timedelta(hours=CHAT_TTL_H)
    return parse(i.get("lease_until", "1970-01-01T00:00:00Z")) > t


CHAT_TTL_H = 24   # GLM review F017: a chat's claim never expired; P3 and P5 (held since 2026-11-19) blocked 10 open items


def expire(q, t):
    """Reopen items whose worker lease has run out, items 'in progress' with no claim at all (F016: Q58 sat there with no
    exit), and chat claims older than CHAT_TTL_H hours (F017). Returns their ids."""
    out = []
    for i in q["items"]:
        if i.get("status") == "scheduled" and i.get("experiment") and i.get("runs") and i["runs"][-1].get("outcome") == "dispatch" \
                and parse(i["runs"][-1].get("at", "1970-01-01T00:00:00Z")) < t - dt.timedelta(hours=SCHEDULED_TTL_H):
            # the experiment run was cancelled or never recorded: nothing else moves it (audit 2026-11-21, GLM F123). Only a
            # dispatched experiment: 'scheduled' is also the owner's decide_scheduled, which waits on purpose (review)
            e = event(i, "expiry", "lost", "scheduled", None, f"no experiment result within {SCHEDULED_TTL_H} h", t)
            i["status"] = e["to"] = T.next_status("scheduled", "lost", failures(i))
            out.append(i["id"])
            continue
        if i.get("status") != "in progress":
            continue
        who = str(i.get("claimed_by") or "")
        stale_chat = who and not who.startswith("worker-") and parse(i.get("claimed_at", "1970-01-01T00:00:00Z")) < t - dt.timedelta(hours=CHAT_TTL_H)
        if not who or stale_chat:
            e = event(i, who or "nobody", "lease_expired", "in progress", None,
                      "no claim held" if not who else f"chat claim older than {CHAT_TTL_H} h", t)
            i["status"] = e["to"] = T.next_status("in progress", "lease_expired", failures(i))   # counted, like a worker lease (GLM F117)
            for k in ("claimed_by", "claimed_at", "lease_until"):
                i.pop(k, None)
            out.append(i["id"])
            continue
        if who.startswith("worker-") and not live_claim(i, t):
            e = event(i, i["claimed_by"], "lease_expired", "in progress", None, "lease expired", t)
            i["status"] = e["to"] = T.next_status("in progress", "lease_expired", failures(i))   # counted with this run (GLM F018)
            for k in ("claimed_by", "claimed_at", "lease_until"):
                i.pop(k, None)
            out.append(i["id"])
    return out


def ready(q, t):
    by = {i["id"]: i for i in q["items"]}
    held = set()
    for i in q["items"]:
        if live_claim(i, t):
            held.update(i.get("touches", []))
    out = []
    for i in q["items"]:
        if i.get("status") != "open" or not job_type(i) or not ID.fullmatch(str(i.get("id"))) or not covered(i):
            continue
        if any(by.get(b, {}).get("status") != "done" for b in i.get("blocked_by", [])):
            continue
        if "requires_success" in i:
            import plan_links as PL
            relation, sources = PL.state(q, i)
            if relation != "ready":
                continue
            refs = [event_ref(source, n) for source, n in sources]
            accepted = [e for e in i.get("runs", []) if isinstance(e, dict)
                        and e.get("from") == "proposed" and e.get("outcome") == "accept" and e.get("to") == "open"
                        and str(e.get("result", "")).startswith("decision model p=")]
            if (len(accepted) != 1 or any(ref is None for ref in refs)
                    or accepted[0].get("prerequisite_evidence") != refs):
                continue
        if not owner_feedback_current(q, i):
            continue
        if any(_overlap(x, h) for x in i.get("touches", []) for h in held):
            continue
        out.append(i)
    return sorted(out, key=outages)   # stable: after an outage the next item gets its turn first


def _overlap(a, b):
    a, b = a.rstrip("/"), b.rstrip("/")
    return a == b or a.startswith(b + "/") or b.startswith(a + "/")


def job_type(i):
    return "doc" if i.get("targets") else "research" if i.get("research") else "code" if i.get("code") else None


def covered(i):
    """Everything the job writes is declared in touches, so the overlap rule sees it (review m2)."""
    t = set(i.get("touches", []))
    if job_type(i) == "doc":
        return all(isinstance(x, dict) and x.get("path") in t for x in i["targets"])
    if job_type(i) == "code":
        c = i.get("code") or {}
        return bool(c.get("files")) and all(f in t for f in c["files"] + ([c["test"]] if c.get("test") else []))
    return f"research/cards/{i.get('id')}.md" in t


def feedback_touch_scope(paths):
    """Canonical conservative repo-relative write scope for a feedback branch."""
    if not isinstance(paths, list) or not paths:
        return None
    result = []
    for path in paths:
        if (not isinstance(path, str) or path.startswith("/") or path != path.strip()
                or any(ord(c) < 32 or c in ":*?[]\\" for c in path)):
            return None
        clean = path.rstrip("/")
        if not clean or any(x in ("", ".", "..") for x in clean.split("/")):
            return None
        result.append(clean)
    return sorted(set(result))


def held_feedback_scope(item):
    """Unknown or understated owner-held scope is not provably independent."""
    scope = feedback_touch_scope(item.get("touches"))
    if scope is None or sum(bool(item.get(k)) for k in ("code", "targets", "research", "experiment")) != 1:
        return None
    kind = job_type(item)
    if not kind:
        return None
    if kind == "code":
        c = item.get("code")
        if (not isinstance(c, dict) or not isinstance(c.get("files"), list)
                or not c["files"] or not isinstance(c.get("test"), str) or not c["test"]
                or feedback_touch_scope(c["files"] + [c["test"]]) is None):
            return None
    try:
        if not covered(item):
            return None
    except (TypeError, AttributeError, KeyError, ValueError):
        return None
    return scope


def feedback_route(parent):
    # Copy the routing assumptions, not a new classifier or authority.
    route = {k: parent.get(k) for k in ("needs", "kind", "blocked_by", "work_types", "work_types_key")}
    return hashlib.sha256(json.dumps(route, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
                          .encode("utf-8", errors="surrogatepass")).hexdigest()


def owner_feedback_current(q, item):
    """Recheck the narrow owner-feedback branch at gate and claim snapshots.

    No status or write permission is granted here. A changed source/overlap
    withholds eligibility rather than altering an owner's pending decision.
    """
    if "owner_feedback_required" not in item and "owner_feedback" not in item:
        direct = item.get("formulation_inputs")
        if isinstance(direct, dict) and "owner_feedback" in direct:
            return False
        pointer = item.get("formulation_inputs_ref")
        if isinstance(pointer, dict):
            for first in q["items"]:
                if first.get("id") == pointer.get("item"):
                    m = first.get("formulation_inputs")
                    if isinstance(m, dict) and "owner_feedback" in m:
                        return False
        return True
    proof = item.get("owner_feedback")
    if (item.get("owner_feedback_required") is not True or not isinstance(proof, dict)
            or item.get("needs") == "the owner"):
        return False
    try:
        pid = item["split_from"]
        by = {}
        for row in q["items"]:
            if row["id"] in by:
                return False
            by[row["id"]] = row
        parent = by[pid]
        objective = json.dumps([pid, parent["title"], parent.get("next", "")[:3000]], ensure_ascii=True)
        if (proof["parent"] != pid or parent["status"] != "open" or parent.get("needs") == "the owner"
                or job_type(parent) or parent.get("experiment") or feedback_route(parent) != proof["parent_route"]
                or any(by[b]["status"] != "done" for b in parent.get("blocked_by", []))
                or hashlib.sha256(objective.encode("utf-8", errors="surrogatepass")).hexdigest() != proof["objective_sha256"]):
            return False
        manifest = item.get("formulation_inputs")
        pointer = item.get("formulation_inputs_ref")
        if manifest is None and isinstance(pointer, dict) and set(pointer) == {"item", "sha256"}:
            first = by[pointer["item"]]
            if first.get("formulation_inputs_ref") is not None:
                return False
            manifest = first.get("formulation_inputs")
            digest = hashlib.sha256(json.dumps(manifest, sort_keys=True, separators=(",", ":"),
                                               ensure_ascii=True).encode("utf-8", errors="surrogatepass")).hexdigest()
            if digest != pointer["sha256"]:
                return False
        elif pointer is not None:
            return False
        if not isinstance(manifest, dict) or manifest.get("owner_feedback") != proof:
            return False
        if not proof["events"] or not proof["holds"]:
            return False
        for ref in proof["events"]:
            source = by[ref["item"]]
            event = resolve_event(q, ref)
            if (event is None or source.get("split_from") != pid or source["status"] != "done"
                    or source.get("experiment", {}).get("name") != proof["names"][ref["item"]]
                    or event.get("outcome") != "verdict" or event.get("to") != "done"
                    or not re.fullmatch(r"experiment-run[0-9]+", str(event.get("worker", "")))):
                return False
            if any(re.fullmatch(r"experiment-run[0-9]+", str(r.get("worker", "")))
                   for r in source["runs"][ref["ordinal"] + 1:]):
                return False
            if sum(r.get("worker") == event["worker"] and r.get("outcome") in ("verdict", "invalid")
                   for row in q["items"] for r in row.get("runs", []) if isinstance(r, dict)) != 1:
                return False
        scope = held_feedback_scope(item)
        if scope is None:
            return False
        if any(resolve_event(q, h["event"]) is None or h["id"] != h["event"]["item"]
               for h in proof["holds"]):
            return False
        original = {h["id"]: h["scope"] for h in proof["holds"]}
        for h in q["items"]:
            if h.get("split_from") != pid or h.get("status") != "waiting on the owner":
                continue
            current = held_feedback_scope(h)
            if (current is None or (h["id"] in original and current != original[h["id"]])
                    or any(_overlap(a, b) for a in scope for b in current)):
                return False
        return True
    except (AttributeError, KeyError, TypeError, ValueError):
        return False


def failures(i):
    """Consecutive failed runs at the end of the item's history (review N1: a budget refusal is not a failure, and a
    success resets the count)."""
    n = 0
    for r in reversed(i.get("runs", [])):
        res = str(r.get("result", ""))
        # a dispatch only starts the experiment run: it is neither a success nor a failure, so it must not end the count
        # (audit 2026-11-21, A F4 / R2 F5: dispatch reset it, and a run that never gave a verdict looped forever)
        if res.startswith("not started") or r.get("outcome") in ("budget", "retry", "dispatch", "late_result", "defer", "claim", "outage"):
            continue
        if r.get("result") == "lease expired":   # the run was killed before it released: a failure (review of Q60, 10)
            n += 1; continue
        if r.get("outcome") in ("failed", "lost", "lease_expired") or (not r.get("outcome") and res.startswith("failed")):   # outcome when recorded (Q60)
            n += 1; continue
        break
    return n


MAX_OUTAGES = 8     # runs in a row without an answer before the item itself is looked at, and
OTHERS_ANSWERED = 3   # how many answered runs of other items there must be for each of theirs without one: both starting hypotheses


def outages(i):
    """Runs in a row, at the end of the item's history, in which no provider answered."""
    n = 0
    for r in reversed(i.get("runs", [])):
        if r.get("outcome") == "outage":
            n += 1
        elif r.get("outcome") not in ("claim", "budget", "retry"):
            break
    return n


def own_fault(q, i):
    """True when this item's outages, the one now ending included, say something about the item: it met MAX_OUTAGES in a row while the
    providers mostly answered other items, so its own prompt may be what none of them finishes. In a real outage the others
    get no answer either, and nothing is held against anybody, however long it lasts (2026-12-22 to 26: four days)."""
    if outages(i) + 1 < MAX_OUTAGES:
        return False
    since = ""
    for r in reversed(i.get("runs", [])):
        if r.get("outcome") == "outage":
            since = str(r.get("at") or "")
        elif r.get("outcome") not in ("claim", "budget", "retry"):
            break
    away = answered = 0
    for x in q["items"]:
        for r in x.get("runs", []) if x is not i and job_type(x) == job_type(i) else []:   # code, doc and research ask different providers
            if str(r.get("worker") or "").startswith("worker-") and str(r.get("at") or "") >= since:
                away += r.get("outcome") == "outage"
                answered += r.get("outcome") in ("merged", "unchanged", "pr", "pr_not_created", "guard_blocked", "no_claims", "failed")
    return answered >= OTHERS_ANSWERED * max(1, away)


def commit_push(wt, msg):
    git(wt, "add", QUEUE, QUEUE_MD)
    git(wt, "-c", "user.name=exagium-worker", "-c", "user.email=worker@exagium.invalid", "commit", "-qm", msg)
    return git(wt, "push", "-q", "origin", f"HEAD:{BRANCH}", check=False).returncode == 0


def event_ref(item, ordinal):
    """Content-address one queue event, without claiming that the logger was correct."""
    if type(ordinal) is not int or ordinal < 0:
        return None
    iid, runs = item.get("id"), item.get("runs")
    if not isinstance(iid, str) or not iid or not isinstance(runs, list) or ordinal >= len(runs):
        return None
    if not isinstance(runs[ordinal], dict):
        return None
    try:
        encoded = json.dumps(runs[ordinal], sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                             allow_nan=False).encode("utf-8")
    except (ValueError, TypeError, UnicodeError):
        return None
    return {"item": iid, "ordinal": ordinal, "sha256": hashlib.sha256(encoded).hexdigest()}


def resolve_event(q, ref):
    """Resolve only an exact, unambiguous observation in this snapshot."""
    if not isinstance(ref, dict) or set(ref) != {"item", "ordinal", "sha256"}:
        return None
    matches = [i for i in q["items"] if i.get("id") == ref["item"]]
    if len(matches) != 1 or event_ref(matches[0], ref["ordinal"]) != ref:
        return None
    return matches[0]["runs"][ref["ordinal"]]


def event(i, actor, outcome, frm, to, result, t=None, **extra):
    """Append one structured event to the item's run log: every status write goes through here (queue P37b; the P37
    replay rebuilt only 230 of 339 items from their logs, because claims and hand edits left no from/to)."""
    e = dict(extra)
    e.update({"at": iso(t or now()), "worker": actor, "result": result, "outcome": outcome, "from": frm, "to": to})
    i.setdefault("runs", []).append(e)
    return e


def main_red(repo=None, known_green=()):
    """The shared checks every code item must pass (code_job.CI_TESTS), run on the worker's own checkout of main, the
    same way code_job runs them. Returns the failing files; [] means green. On 2026-12-01 main was red from 11:30Z to
    20:36Z (PR #271 merged with tests.yml red); 9 code attempts (K95, K102, K103) failed on those checks alone and the tier
    then spent redo, escalate and resplit decisions on them (queue run logs; PR #275).
    It runs repo code (every experiment module's top level, through experiments/test_experiments.py), so only a job with
    a read-only token and no secrets calls it: worker.yml's claim-tests job, through `main-red`. known_green: tests that
    job has just passed at the same commit (worker/test_worker.py, its own step), not run twice."""
    import code_job
    repo = repo or ROOT
    bad = []
    for t in code_job.CI_TESTS:
        if t in known_green:
            continue
        r = subprocess.run([sys.executable, "-m", "unittest", t], cwd=repo, capture_output=True, text=True, timeout=600,
                           env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))
        if r.returncode:
            bad.append(t)
    return bad


RESULT_KEYS = {"head", "main_red", "failing"}
RESULT_MAX_BYTES = 65536
TEST_PATH = re.compile(r"[\w-]+(?:/[\w-]+)*/test_[\w-]+\.py")
SHA = re.compile(r"[0-9a-f]{40}(?:[0-9a-f]{24})?")


def head(repo=None):
    """The commit this checkout is at: the test job and the claim job of one run check out the same one."""
    return git(repo or ROOT, "rev-parse", "HEAD").stdout.strip()


def write_main_red(out, known_green=()):
    """The read-only job's half: run main_red here and write its result for the claim job of the same run."""
    bad = main_red(known_green=known_green)
    json.dump({"head": head(), "main_red": bool(bad), "failing": bad}, open(out, "w"))
    return bad


def read_main_red(path, want_head):
    """The claim job's half: the result file from the read-only job, refused unless it is exactly
    {"head": <this checkout's commit>, "main_red": bool, "failing": [test paths]} with main_red == bool(failing).
    The file comes from a job that ran repo code, so nothing in it is run or trusted beyond these fields."""
    try:
        if os.path.getsize(path) > RESULT_MAX_BYTES:
            raise ValueError("too large")
        r = json.load(open(path))
    except (OSError, ValueError) as e:
        raise RuntimeError(f"main_red result unreadable: {e}")
    if type(r) is not dict or set(r) != RESULT_KEYS:
        raise RuntimeError(f"main_red result has keys {sorted(r) if type(r) is dict else type(r).__name__}, not {sorted(RESULT_KEYS)}")
    if type(r["head"]) is not str or not SHA.fullmatch(r["head"]) or r["head"] != want_head:
        raise RuntimeError(f"main_red result is for {str(r['head'])[:64]!r}, not this checkout {want_head!r}")
    f = r["failing"]
    if type(r["main_red"]) is not bool or type(f) is not list or len(f) > 50 or len(set(map(str, f))) != len(f) \
            or any(type(x) is not str or not TEST_PATH.fullmatch(x) or ".." in x for x in f) or r["main_red"] != bool(f):
        raise RuntimeError("main_red result: main_red must be a bool equal to bool(failing), failing a list of test paths")
    return f


def not_checked():
    """claim's default: no result given, so main counts as red and no code item is claimed (fail closed)."""
    return ["main not checked"]


def gate_code(items, check):
    """Drop code items while main is red: an attempt cannot pass checks that fail without it. check() runs only when a
    code item is ready, once. Returns (items, failing checks or None when not checked)."""
    if not any(job_type(i) == "code" for i in items):
        return items, None
    bad = check()
    return ([i for i in items if job_type(i) != "code"] if bad else items), bad


def claim(wt, worker, out, types=None, check=not_checked):
    """types: job types the budget can still pay for today (None = any). A research item short of Cloudflare neurons must
    not stop doc items that run on other pools (2026-11-19 20:24Z: the worker stopped with E1-E4 ready; Q59).
    While main is red no code item is claimed (gate_code); the failing checks are written to OUT_JSON as main_red.
    check: returns the failing checks; the CLI reads them from the read-only job's result (read_main_red), so claim
    itself runs no tests. With none given, main counts as red."""
    red = None
    for attempt in range(TRIES):
        sync(wt)
        q, t = load(wt), now()
        expired = expire(q, t)
        r = [i for i in ready(q, t) if types is None or job_type(i) in types]
        if red is None:
            r, red = gate_code(r, check)
        elif red:
            r = [i for i in r if job_type(i) != "code"]
        if not r:
            if expired:
                save(wt, q)
                if not commit_push(wt, f"worker: leases expired {expired}"):
                    continue
            json.dump({"item": None, "expired": expired, "attempts": attempt + 1, "main_red": red}, open(out, "w"))
            return 0
        i = r[0]
        to = T.next_status(i["status"], "claim")
        event(i, worker, "claim", i["status"], to, "claimed", t)
        i.update(status=to, claimed_by=worker, claimed_at=iso(t), lease_until=iso(t + dt.timedelta(hours=LEASE_HOURS)))
        save(wt, q)
        if commit_push(wt, f"worker: {worker} claims {i['id']}" + (f" (leases expired {expired})" if expired else "")):
            json.dump({"item": i, "expired": expired, "attempts": attempt + 1, "main_red": red}, open(out, "w"), indent=1)
            return 0
    json.dump({"item": None, "lost_races": TRIES}, open(out, "w"))
    return 1


def release(wt, worker, item_id, outcome, note_path):
    """outcome: one of transitions.WORKER; the next status comes from transitions.next_status, never from the caller."""
    if outcome not in T.WORKER:
        raise ValueError(f"not a worker outcome: {outcome!r}")
    try:
        note = json.load(open(note_path))
        assert isinstance(note, dict)
    except (OSError, ValueError, AssertionError):
        note = {"result": "failed: the note was missing or not JSON"}
    for _ in range(TRIES):
        sync(wt)
        q = load(wt)
        i = next((x for x in q["items"] if x["id"] == item_id), None)
        if i is None:
            raise RuntimeError(f"no item {item_id}")
        lost = i.get("claimed_by") != worker
        if outcome == "outage" and own_fault(q, i):
            outcome = "failed"
        i.setdefault("runs", []).append(dict(note, worker=worker, at=iso(now()), lost_lease=lost))
        i["runs"][-1]["outcome"] = outcome
        status = i["status"]
        i["runs"][-1]["from"] = status
        if not lost:
            try:
                status = T.next_status(i["status"], outcome, failures(i))
            except T.NotAllowed as e:   # someone moved the item while this run held it: record, do not overwrite
                i["runs"][-1]["refused"] = str(e)
                status = i["status"]
            if outcome in ("failed", "lease_expired") and status == "escalated" and "refused" not in i["runs"][-1]:
                i["runs"][-1]["escalated"] = f"failed {failures(i)} times in a row"
            i["status"] = status
            for k in ("claimed_by", "claimed_at", "lease_until"):
                i.pop(k, None)
        i["runs"][-1]["to"] = status
        save(wt, q)
        if commit_push(wt, f"worker: {worker} {'releases' if not lost else 'records (lease lost)'} {item_id} -> {status}"):
            print(f"released-status={status if not lost else 'lease lost'}")   # the chain reads the real outcome (review of Q60, 8)
            return 0
    return 1


def held(wt, worker, item_id):
    """0 if this worker still holds a live claim on the item: checked right before a merge or PR (review of Q60, 5)."""
    sync(wt)
    i = next((x for x in load(wt)["items"] if x["id"] == item_id), None)
    return 0 if i and i.get("claimed_by") == worker and live_claim(i, now()) else 1


TIER_OUTCOMES = {"achieved", "confirm", "redo", "escalate", "defer", "hold", "solved", "accept", "reject", "decide_done", "decide_open", "park", "decide_blocked",
                 "decide_scheduled", "decide_owner", "dispatch", "verdict", "invalid", "resplit"}
EXPERIMENT_FAILED = "lost"   # only the experiment record job moves scheduled -> open with it (move(..., allow_failed=True))


def move(wt, actor, item_id, outcome, reason, allow_failed=False, **extra):
    """The tier above the workers (the Claude session, the owner's chat) moves an item: the same table, the same record.
    extra: more fields of the event (why=[...], the reasons for a refusal, uncut).
    Chat edits used to set status by hand, past transitions.py (Q60 open point)."""
    if outcome not in TIER_OUTCOMES and not (allow_failed and outcome == EXPERIMENT_FAILED):
        raise SystemExit(f"not a tier or owner outcome: {outcome!r} (worker outcomes go through release)")
    if outcome == "escalate" and not T.owner_only(reason):   # owner 2026-11-25: only owner-only categories reach the owner
        raise SystemExit(f"escalate refused: the reason must start with 'owner-only: <{'|'.join(T.OWNER_ONLY)}>'; "
                         "decide everything else by data (redo, resplit, solved with a recorded null result, hold for the Claude tier)")
    for _ in range(TRIES):
        sync(wt)
        q = load(wt)
        i = next((x for x in q["items"] if x["id"] == item_id), None)
        if i is None:
            raise SystemExit(f"no item {item_id}")
        if outcome in ("verdict", "invalid", EXPERIMENT_FAILED) and i["status"] != "scheduled":
            # a result that arrives after expiry moved the item on: keep it on the record, move nothing (review 2026-11-21)
            event(i, actor, "late_result", i["status"], i["status"], "late, after the item left scheduled: " + reason)
            save(wt, q)
            if commit_push(wt, f"{actor}: {item_id} late {outcome} recorded (status {i['status']} kept)"):
                print(f"{item_id}: {i['status']} (late {outcome} recorded)")
                return 0
            continue
        to = T.next_status(i["status"], outcome, failures(i) + 1 if outcome == EXPERIMENT_FAILED else 0)   # raises NotAllowed for a move the table does not have
        event(i, actor, outcome, i["status"], to, reason, **extra)
        i["status"] = to
        save(wt, q)
        if commit_push(wt, f"{actor}: {item_id} {outcome} -> {to}"):
            print(f"{item_id}: {to}")
            return 0
    return 1


def _flag(a, name):
    """Remove `name VALUE` from the argument list a; returns (VALUE or None, the rest)."""
    if name not in a:
        return None, a
    k = a.index(name)
    if k + 1 >= len(a):
        raise RuntimeError(f"{name} needs a value")
    return a[k + 1], a[:k] + a[k + 2:]


def main(a):
    if a[0] == "claim":
        path, a = _flag(a, "--main-red-result")
        if path is None:   # the CLI never runs main_red itself: it runs in the job that holds the write token
            raise RuntimeError("claim needs --main-red-result FILE (written by `main-red` in a read-only job)")
        failing = read_main_red(path, head())
        return claim(a[1], a[2], a[3], a[4].split(",") if len(a) > 4 and a[4] else None, check=lambda: failing)
    if a[0] == "main-red":
        known = a[a.index("--known-green") + 1:] if "--known-green" in a else []
        bad = write_main_red(a[1], known_green=known)
        print(f"main_red: {bad or 'green'}")
        return 0
    if a[0] == "release":
        return release(a[1], a[2], a[3], a[4], a[5])
    if a[0] == "held":
        return held(a[1], a[2], a[3])
    if a[0] == "move":
        return move(a[1], a[2], a[3], a[4], a[5])
    if a[0] == "ready":
        for i in ready(load(a[1]), now()):
            print(i["id"], i["title"][:100])
        return 0
    raise SystemExit("usage: see the docstring")


if __name__ == "__main__":
    try:
        sys.exit(main(sys.argv[1:]))
    except (RuntimeError, subprocess.CalledProcessError) as e:
        print("FAILURE", e, getattr(e, "stderr", ""), file=sys.stderr)
        sys.exit(3)
