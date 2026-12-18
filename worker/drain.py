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

Kept parked (independent review, 2026-12-12): anything whose last event a person or Claude wrote (a shift or chat park
is a ruling, often with a written re-cut condition), anything with an owner parked_reason or owner wording, anything with
a wake condition (backlog.wake_state), anything another live item is blocked by (closing it would unblock that item
wrongly), and anything no rule matches.

Usage: python3 -I worker/drain.py WT [--apply]     (without --apply: prints the plan, writes nothing)
"""
import json, os, sys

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
    return str(_last(i).get("worker") or "").split("-")[0].split(" ")[0].lower() in MACHINE


def _owner_ruled(i):
    r = _last(i)
    text = f"{r.get('result', '')} {i.get('next', '')}".lower()
    return (str(i.get("parked_reason") or "").lower().startswith("owner") or bool(T.owner_only(r.get("result")))
            or "owner:" in text or "owner ruling" in text or "(owner" in text)


def plan(q, wake=None):
    """Pure: [(id, reason)] to close for queue q. wake(i) -> truthy if the item has a wake condition."""
    by = {i["id"]: i for i in q["items"]}
    waiters = {}
    for i in q["items"]:
        if i.get("status") not in ("done", "parked"):
            for b in i.get("blocked_by", []):
                waiters.setdefault(b, []).append(i)

    def orphan_chain(b):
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

    closes = []
    for i in q["items"]:
        if i.get("status") != "parked" or not _machine_parked(i) or _owner_ruled(i) or (wake and wake(i)):
            continue
        ws = orphan_chain(i)
        if ws is None:
            continue
        last = _last(i)
        why = str(last.get("result") or "").strip()
        if last.get("outcome") == "resplit" or "parked for a smaller split" in why or "failed after its retry" in why:
            parent = by.get(i.get("split_from") or "")
            if parent is None:
                continue
            state = "done" if parent.get("status") == "done" else "live"
            closes.append((i["id"], f"closed by rule: failed sub-item of {parent['id']} (parent {state}); last: {why}"[:NOTE_MAX]))
            for w in ws:
                closes.append((w["id"], f"closed by rule: waited on {i['id']} (directly or through a sibling), a failed sub-item of {parent['id']} closed "
                                        f"with it; the parent's next split cuts a new pair"[:NOTE_MAX]))
            continue
        elif not ws and last.get("outcome") == "reject" and (i.get("origin") == "generated" or any(r.get("from") == "proposed" for r in i.get("runs") or [])):
            # the gate's reject events carry no from/to (S1-F008): matched on the outcome and the generated origin
            closes.append((i["id"], f"closed by rule: rejected at the generator gate; last: {why}"[:NOTE_MAX]))
    return closes


def apply(wt, closes):
    """One commit: each close through the transition table. Returns the number closed, 0 with no commit when nothing
    is left to close, -1 if every push lost the race."""
    act = _actor()
    for _ in range(Q.TRIES):
        Q.sync(wt)
        q = Q.load(wt)
        by = {i["id"]: i for i in q["items"]}
        done = 0
        for iid, reason in closes:
            i = by.get(iid)
            want = "open" if reason.startswith("closed by rule: waited on") else "parked"
            if i is None or i["status"] != want:   # moved since the plan: leave it
                continue
            to = T.next_status(i["status"], "decide_done")
            Q.event(i, act, "decide_done", i["status"], to, reason)
            i["status"] = to
            done += 1
        if not done:
            return 0
        Q.save(wt, q)
        if Q.commit_push(wt, f"{act}: closed {done} machine-parked items by rule (worker/drain.py)"):
            return done
    return -1


def main(a):
    wt, go = a[0], "--apply" in a
    import backlog as B
    q = Q.load(wt)
    by, now = {i["id"]: i for i in q["items"]}, Q.now()
    closes = plan(q, wake=lambda i: B.wake_state(i, by, q["items"], now))
    print(json.dumps({"parked": sum(i["status"] == "parked" for i in q["items"]), "closes": len(closes),
                      "failed_sub_items": sum("failed sub-item" in r for _, r in closes),
                      "gate_rejected": sum("generator gate" in r for _, r in closes)}, indent=1))
    if go and closes:
        n = apply(wt, closes)
        print(f"applied: {n}")
        return 0 if n >= 0 else 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
