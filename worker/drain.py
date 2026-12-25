"""Settle parked items that a machine parked, by rule, with no model call (S1-F014, 2026-12-12).

Why: every exit from "parked" on record was written by a Claude shift or a chat (136 decide_* events: Claude shifts 88,
chats 40, other 8; queue.json 2026-12-12); no automated part ever closed one, and Claude shifts were cut to nightly on
2026-12-11. Parked items had sat a median 14 days since their last event.

Settled (closed with decide_done through the transition table, actor "drain-script", one commit):
- a failed sub-item (last outcome resplit, or parked for a smaller split / failed after its retry), whether its parent
  is done or live: its failure stays on its own record, and worker/split.py shows it to the next split of the parent as
  "failed, closed" with its last reason. An unstarted sibling of the same split that waits only on it (an orphan:
  it can never start) closes with it (2026-12-17), and so does a chain of such siblings (2026-12-18). A retry that carried its rejection reason reached a PR 34% of the time (53/154)
  against 18% without (25/137), so the reason is the useful part, not another copy of the item;
- a proposal the generator's own gate rejected.

Experiment runs without a verdict (2026-12-22). "invalid" moved a run to escalated, and nothing ever took it from there:
of 11 such runs a person moved 4 (median 14 h); 7 sat for 3 to 12 days, and an escalated sub-item keeps its goal busy, so
the splitter could not cut P42, Q99, P20e, Q69 and Q72 again. Now, for a run the experiment job escalated:
- a verdict that came in after the run was written off settles it;
- experiments/<name>.py or run_one.py changed on main since the run was started: redo, and dispatch_experiments.py starts it
  again (one more run per change, so it cannot loop);
- lost twice (never started, or no result came back): that is the machinery first, so one more try a day later;
- its rule said "pending: ..." (its data are still being collected): run again a week later, WAITS times at most;
- otherwise it is closed as a failed sub-item, with the reason; the splitter shows it to the goal's next split.
An open run that can never start is closed too: its goal is done, or its code item closed over a day ago without the file
ever reaching main. Kept: a run with no goal to cut again (worker/backlog.py lists it as an orphan), one another live item
waits on, and one a person reopened.

Kept parked (independent review, 2026-12-12): anything whose last event a person or Claude wrote (a shift or chat park
is a ruling, often with a written re-cut condition), anything with an owner parked_reason or owner wording, anything with
a wake condition (backlog.wake_state), anything another live item is blocked by (closing it would unblock that item
wrongly), and anything no rule matches.

The plan is made, GitHub is asked, and only then is the queue fetched again and written. So the plan is made a second time on
the queue as it is at the write, and only what both plans say word for word is done (apply; GPT's review, 2026-12-23: an item
that began to wait on a run in between was let loose by closing it, because the run's own status had not changed).

Usage: python3 -I worker/drain.py WT [--apply]     (without --apply: prints the plan, writes nothing)
The runs need GH_TOKEN (reads commits); without it they are left alone.
"""
import datetime as dt, json, os, re, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)   # -I also implies -P (3.11+): the script's folder is not searched otherwise (review 2026-12-12)

import queue_ops as Q  # noqa: E402
import transitions as T  # noqa: E402

ACTOR = "drain-script"
NOTE_MAX = 400
MACHINE = ("tier", "generator", "gen", "split", "gate", "worker")   # actor prefixes of automated writers in run logs


def _actor():
    rid = str(os.environ.get("GITHUB_RUN_ID") or "").strip()
    return f"{ACTOR}-run{rid}" if rid.isdigit() else ACTOR


def _last(i):
    return (i.get("runs") or [{}])[-1]


def _machine_parked(i):
    w = str(_last(i).get("worker") or "").lower()
    return w.split("-")[0].split(" ")[0] in MACHINE or w.startswith("pr-sync")   # pr_sync.py sends an item to a smaller split in the tier's place


# "owner ruling" counts only as a ruling's head ("owner ruling: ...", "owner ruling (2026-..)", "owner ruling 2026-..."), not
# as words of a spec: K492's next ("... a wake condition or owner ruling gives 'deferred' ...") kept a failed sub-item
# parked and its sibling K493 an orphan (2026-12-26 shift; the only item in the queue with the phrase).
OWNER_RULING = re.compile(r"owner ruling\s*[:(\d]")


def _owner_ruled(i):
    r = _last(i)
    text = f"{r.get('result', '')} {i.get('next', '')}".lower()
    return (str(i.get("parked_reason") or "").lower().startswith("owner") or bool(T.owner_only(r.get("result")))
            or "owner:" in text or bool(OWNER_RULING.search(text)) or "(owner" in text)


def _waiters(q):
    out = {}
    for i in q["items"]:
        if i.get("status") not in ("done", "parked"):
            for b in i.get("blocked_by", []):
                out.setdefault(b, []).append(i)
    return out


def orphan_chain(b, by, waiters):
    """The unstarted siblings that can never start once the failed sub-item b closes: open, from b's split, and
    blocked only by b, by each other, or by parked or done items. A chain counts, not only a pair (orphans K262,
    K263, K266 on 2026-12-18: K266 waits on the failed K264, K262 on K266, K263 on K262 and K264; the pair rule of
    2026-12-17 kept all four because K263's blocker K262 was live). None if any live waiter of b or of the chain is
    outside it (a started item, another split's item, or one blocked by a live item outside the chain)."""
    sf = b.get("split_from")
    chain, grew = {}, True
    while grew:
        grew = False
        for x in [b] + list(chain.values()):
            for w in waiters.get(x["id"], []):
                if w["id"] in chain or w.get("status") != "open" or not sf or w.get("split_from") != sf:
                    continue
                if all(y == b["id"] or y in chain or by.get(y, {}).get("status", "parked") in ("parked", "done")
                       for y in w.get("blocked_by", [])):
                    chain[w["id"]] = w
                    grew = True
    for x in [b] + list(chain.values()):
        if any(w["id"] not in chain for w in waiters.get(x["id"], [])):
            return None
    return list(chain.values())


def _closing(i, ws, parent, why):
    """[(id, reason)]: a failed sub-item, then the siblings that waited on it."""
    state = "done" if parent.get("status") == "done" else "live"
    out = [(i["id"], f"closed by rule: failed sub-item of {parent['id']} (parent {state}); last: {why}"[:NOTE_MAX])]
    return out + [(w["id"], f"closed by rule: waited on {i['id']} (directly or through a sibling), a failed sub-item of {parent['id']} closed "
                            f"with it; the parent's next split cuts a new pair"[:NOTE_MAX]) for w in ws]


def plan(q, wake=None):
    """Pure: [(id, reason)] to close for queue q. wake(i) -> truthy if the item has a wake condition."""
    by, waiters = {i["id"]: i for i in q["items"]}, _waiters(q)
    closes = []
    for i in q["items"]:
        if i.get("status") != "parked" or not _machine_parked(i) or _owner_ruled(i) or (wake and wake(i)):
            continue
        ws = orphan_chain(i, by, waiters)
        if ws is None:
            continue
        last = _last(i)
        why = str(last.get("result") or "").strip()
        if last.get("outcome") == "resplit" or "parked for a smaller split" in why or "failed after its retry" in why:
            parent = by.get(i.get("split_from") or "")
            if parent is None:
                continue
            closes += _closing(i, ws, parent, why)
            continue
        elif not ws and last.get("outcome") == "reject" and (i.get("origin") == "generated" or any(r.get("from") == "proposed" for r in i.get("runs") or [])):
            # the gate's reject events carry no from/to (S1-F008): matched on the outcome and the generated origin
            closes.append((i["id"], f"closed by rule: rejected at the generator gate; last: {why}"[:NOTE_MAX]))
    return closes


RUN_NAME = re.compile(r"[a-z0-9_]+")
PENDING = re.compile(r"experiment [a-z0-9_]+: invalid: pending: ")   # experiment.yml's record of a rule that waits for data (experiments/README.md)
WAIT_D, WAITS = 7, 12   # days between two runs, and how many: guesses (a run is a minute of free compute; a quarter of a year is long enough to ask why)
JOB = ("experiment", "expiry", "generator", "gate", "split", "drain")   # actor prefixes of the parts that write a run item


def _events(i):
    """The run log without notes: a note moves nothing."""
    return [r for r in i.get("runs") or [] if r.get("outcome") != "note"] or [{}]


def no_verdict(i):
    """An escalated experiment run whose last event is its own job's: no usable verdict, or lost twice."""
    r = _events(i)[-1]
    return (i.get("status") == "escalated" and bool((i.get("experiment") or {}).get("name")) and r.get("outcome") in ("invalid", "lost", "late_result")
            and str(r.get("worker") or "").startswith(("experiment", "expiry")))


def waits(i):
    """A run whose rule said "pending: ..." (its data are still being collected), up to WAITS times: neither a failure nor work in hand."""
    return no_verdict(i) and bool(PENDING.match(str(_events(i)[-1].get("result") or ""))) \
        and sum(bool(PENDING.match(str(r.get("result") or ""))) for r in _events(i)) <= WAITS


def late_verdict(i):
    """The verdict of a result that arrived after the run was written off (queue_ops.move keeps it as late_result), or None."""
    r = _events(i)[-1]
    m = re.search(r"experiment [a-z0-9_]+: (holds|fails|invalid): ", str(r.get("result") or "")) if r.get("outcome") == "late_result" else None
    return m and m.group(1)


def never_starts(i, by, now):
    """An open run, last touched by a machine, that waits for nothing and still cannot start: its goal is done (the dispatcher
    skips it, dispatch_experiments.moot), or its code items all closed over a day ago (a day: this job's checkout of main can be
    older than the queue it reads). In the second case code_state says whether the file is really missing."""
    bl = [by.get(b) or {} for b in i.get("blocked_by") or []]
    return (i.get("status") == "open" and bool((i.get("experiment") or {}).get("name")) and all(b.get("status") == "done" for b in bl)
            and str(_events(i)[-1].get("worker") or "generator").startswith(JOB)
            and ((by.get(i.get("split_from") or "") or {}).get("status") == "done"
                 or bool(bl) and max(str(_last(b).get("at") or "9") for b in bl) < Q.iso(now - dt.timedelta(days=1))))


def code_state(i, repo=None):
    """The code behind a run: "missing" (no such file on main), "changed" on main since the run was last started, "same", or
    None if GitHub did not say. Since the start, not since the verdict: a fix can land while the run is going. A squash
    merge's commit date is the merge, so "since" counts what landed, not when it was written."""
    name, repo = str(i["experiment"]["name"]), repo or os.environ.get("GITHUB_REPOSITORY", "5kasgard/exagium")
    if not RUN_NAME.fullmatch(name):
        return None
    if not os.path.isfile(os.path.join(os.path.dirname(HERE), "experiments", name + ".py")):
        return "missing"
    start = next((r.get("at") for r in reversed(_events(i)) if r.get("outcome") == "dispatch"), None) or _events(i)[-1].get("at")
    for f in (f"experiments/{name}.py", "experiments/run_one.py"):
        try:
            r = subprocess.run(["gh", "api", "-X", "GET", f"repos/{repo}/commits", "-f", "sha=main", "-f", f"path={f}",
                                "-f", f"since={start}", "-F", "per_page=1", "-q", "length"], capture_output=True, text=True, timeout=60)
        except (OSError, subprocess.TimeoutExpired):
            return None
        if r.returncode or not r.stdout.strip().isdigit():
            return None
        if r.stdout.strip() != "0":
            return "changed"
    return "same"


def plan_runs(q, state, now):
    """Pure but for state(item) (code_state): groups of (id, from, outcome, reason) for the experiment runs no other part
    moves; a group is applied whole or not at all."""
    import dispatch_experiments as DE
    by, waiters = {i["id"]: i for i in q["items"]}, _waiters(q)
    groups = []
    for i in q["items"]:
        dead, stuck = no_verdict(i), never_starts(i, by, now)
        if not dead and not stuck:
            continue
        last, name = _events(i)[-1], i["experiment"]["name"]
        why, frm = str(last.get("result") or "").strip(), i["status"]
        parent, ws = by.get(i.get("split_from") or ""), orphan_chain(i, by, waiters)
        closed = parent is not None and parent.get("status") == "done"
        if dead and late_verdict(i) in ("holds", "fails"):
            groups.append([(i["id"], frm, "decide_done", f"closed by its own verdict, which arrived after the run was written off: {why}"[:NOTE_MAX])])
            continue
        st = None if closed else state(i)
        again = dead and not DE.moot(q, i)   # a run whose goal is parked would be reopened only to wait for ever
        if again and st == "changed":
            groups.append([(i["id"], frm, "redo", f"run again: experiments/{name}.py or run_one.py changed on main since; last: {why}"[:NOTE_MAX])])
            continue
        if again and st == "same" and last.get("outcome") == "lost" and not any(str(r.get("result") or "").startswith("run again once") for r in _events(i)):
            if str(last.get("at") or "9") < Q.iso(now - dt.timedelta(days=1)):
                groups.append([(i["id"], frm, "redo", f"run again once, a day later: no result came back, which says nothing about the experiment; last: {why}"[:NOTE_MAX])])
            continue
        if again and st == "same" and waits(i):
            if str(last.get("at") or "9") < Q.iso(now - dt.timedelta(days=WAIT_D)):
                groups.append([(i["id"], frm, "redo", f"run again, {WAIT_D} days later: its data are still being collected; last: {why}"[:NOTE_MAX])])
            continue
        if parent is None or ws is None or not (closed or st == "missing" or (dead and st == "same")):
            continue
        if stuck and closed:
            why = f"its goal {parent['id']} is done, so the dispatcher never starts it; its last event: {why}"
        elif stuck:
            b = by[i["blocked_by"][-1]]
            why = f"experiments/{name}.py never reached main, so this run cannot start; its code item {b['id']} closed: {_last(b).get('result')}"
        groups.append([(k, frm if k == i["id"] else "open", "decide_done", r) for k, r in _closing(i, ws, parent, why)])
    return groups


def apply(wt, groups, replan):
    """One commit: each group of (id, from, outcome, reason) through the transition table, whole or not at all. A group is
    left for the next run unless replan(the queue as it is now) gives it again word for word: a status alone does not show a
    new waiter, a wake condition, an owner's ruling or a verdict that came in since. Returns the number moved, 0 with no
    commit when nothing is left to move, -1 if every push lost the race."""
    act = _actor()
    for _ in range(Q.TRIES):
        Q.sync(wt)
        q = Q.load(wt)
        by, still = {i["id"]: i for i in q["items"]}, [list(g) for g in replan(q)]
        done = 0
        for g in groups:
            if list(g) not in still or any((by.get(iid) or {}).get("status") != frm for iid, frm, _, _ in g):   # the status again: an earlier group may have moved it
                continue
            for iid, frm, outcome, reason in g:
                to = T.next_status(frm, outcome)
                # a real verdict, only late: under the drain's own name it would read as a failure (split.outcome_line, provenance.py)
                Q.event(by[iid], act.replace(ACTOR, "experiment-late") if reason.startswith("closed by its own verdict") else act, outcome, frm, to, reason)
                by[iid]["status"] = to
                done += 1
        if not done:
            return 0
        Q.save(wt, q)
        if Q.commit_push(wt, f"{act}: settled {done} item(s) by rule (worker/drain.py)"):
            return done
    return -1


def main(a, state=code_state):
    wt, go = a[0], "--apply" in a
    import backlog as B
    now, asked = Q.now(), {}

    def code(i):   # GitHub is asked once for a run and its history, not again between the fetch and the push
        k = (i["id"], len(i.get("runs") or []))
        if k not in asked:
            asked[k] = state(i)
        return asked[k]

    def make(q):
        by = {i["id"]: i for i in q["items"]}
        return plan_runs(q, code, now), [[(i, by[i]["status"], "decide_done", r)] for i, r in plan(q, wake=lambda i: B.wake_state(i, by, q["items"], now))]
    q = Q.load(wt)
    runs, closes = make(q)
    print(json.dumps({"parked": sum(i["status"] == "parked" for i in q["items"]), "closes": len(closes),
                      "failed_sub_items": sum("failed sub-item" in g[0][3] for g in closes),
                      "gate_rejected": sum("generator gate" in g[0][3] for g in closes),
                      "runs": [[i, o, r[:200]] for g in runs for i, _, o, r in g]}, indent=1))
    if go and runs + closes:
        n = apply(wt, runs + closes, lambda q: sum(make(q), []))
        print(f"applied: {n}")
        return 0 if n >= 0 else 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
