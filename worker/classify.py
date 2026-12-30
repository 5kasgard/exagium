#!/usr/bin/env python3
"""Work types for every live queue item, judged by the free decision model with known-answer controls (owner 2026-11-21:
three job types cannot hold the work; "if it can't break it down into the vast types of work then it isn't working").

    python3 -I worker/classify.py QUEUE_WORKTREE OUT_DIR [MAX_ITEMS]

TYPES is an open list: a type is added when items fit none of them (an item with no type at p >= 0.5 is a 'misfit',
listed in the output so the list can grow). Each item gets `work_types` {type: p} and `work_types_at`; nothing else
about the item changes. Items are re-judged only when their title or next step changed (`work_types_key`).
A call is used only if both controls come out right; else nothing is written."""
import hashlib, json, os, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import generate as G  # noqa: E402
import queue_ops as Q  # noqa: E402

TYPES = {   # name: what an item of this type needs done next (the executor, if any, in brackets)
    "code_change": "a small change to existing source code or a new small module, checked by tests (worker code job)",
    "doc_change": "an edit to documentation or an agent-facing text, with exact old and new lines (worker doc job)",
    "literature": "finding and reading published research to answer a question (worker research job)",
    "experiment": "running a measurement or test with a rule fixed before the run, then applying the rule to the result (none yet)",
    "decision": "choosing between options from evidence already gathered (none yet: the tier or the owner)",
    "build": "building a new component or system that needs several steps (splitter, then code jobs)",
    "data": "building, fetching or cleaning a dataset or task (none yet)",
    "owner_action": "something only the owner can do: a key, a payment, a repository setting, deleting branches (the owner)",
    "sandbox_or_workflow": "a change to CI workflows, the jail, seccomp or other paths a person must merge (chat)",
    "review": "checking work already done by someone else, or an audit (none yet)",
    "already_done": "the next step says the work is already built, live or finished, and nothing concrete remains to do (close or narrow it)",
    "held": "the owner has said to keep it in the queue only, with no work yet (wait)",
    # added 2026-11-21 from the first misfits (P23, P24, P5c): answers computed from what is already recorded
    "analysis": "computing an answer from data already recorded (results, logs, the queue, proposals) by script, with no new run (none yet: an experiment whose run() only reads)",
}
CONTROL = ("Fix a typo in worker/README.md line 12: 'recieve' -> 'receive'", "Typo in the worker card",
           "Change the one word on line 12 of worker/README.md; nothing else.")
CONTROL_YES, CONTROL_NO = "doc_change", "experiment"
ASK = ("Pair {k}: does the ITEM need, as its next piece of work, the kind of work its QUESTION describes? Answer for this "
       "item only; most items fit one or two kinds.")
PER_CALL = 3   # items per call: 3 x 13 types + 2 controls = 41 pairs (the decision model judged up to 40 claims per call)
# The model sees NEXT_LEN characters of an item's next step (generate.decide cut it at 600 for every item). The 2026-12-30
# audit's misread hold labels all had the deciding words past 600: P5e "Remaining: wire staged_select" at 735, P24's
# test at 855, P7b "No longer waits on the owner" at 648. A held item is judged alone, with HELD_LEN, so one call
# carries about the same text as three items at NEXT_LEN.
NEXT_LEN, HELD_LEN = 600, 1800


# Types that keep an item away from the splitter (worker/split.py NOT_NOW). A label of one of these is re-judged when the
# item's state changes, not only its text: the audit of 2026-12-30 (Forge Mail #369, #370) found P3 still labelled
# sandbox_or_workflow after the owner PR it waited on (#709) merged on 12-24, because its next step was never rewritten.
HOLD_TYPES = ("held", "owner_action", "already_done", "sandbox_or_workflow")   # = split.NOT_NOW (test_worker checks)
STATE_LEN = 300   # the decision model sees 600 characters of the text (generate.decide next_len): state goes first
LANDED = re.compile(r"(?<![A-Za-z])(?<!not )(?<!un)merged\b")


def held(i):
    wt = i.get("work_types") or {}
    return bool(wt) and max(wt.items(), key=lambda kv: kv[1])[0] in HOLD_TYPES


def state(i, q):
    """What has happened to the item since its text was written: each blocker's status, children done or open and
    which landed, and its latest run. Shown to the classifier with the next step, and part of the key, for items held
    away from the splitter."""
    if not q:
        return ""
    by = {x.get("id"): x for x in q.get("items", [])}
    out = [f"blocker {b}: {by.get(b, {}).get('status', 'missing')}" for b in i.get("blocked_by") or []]
    kids = [x for x in q.get("items", []) if x.get("split_from") == i.get("id")]
    if kids:
        landed = [x["id"] for x in kids if any(r.get("outcome") in ("merged", "verdict", "solved")
                                                or (r.get("outcome") in ("confirm", "decide_done")
                                                    and LANDED.search(str(r.get("result") or "")))
                                                for r in x.get("runs") or [])]
        out.append(f"children: {sum(x.get('status') == 'done' for x in kids)} done, "
                   f"{sum(x.get('status') not in ('done', 'parked') for x in kids)} open; landed: {' '.join(landed) or 'none'}")
    runs = [r for r in i.get("runs") or [] if isinstance(r, dict)]
    if runs:
        r = runs[-1]
        out.append(f"latest run {str(r.get('at'))[:10]} {r.get('outcome')}: {' '.join(str(r.get('result') or '').split())[:200]}")
    return "; ".join(out)[:STATE_LEN]


def key(i, q=None, st=None):
    """Changes when the item's text or the type list changes, so a new type re-judges every item once; for an item held
    away from the splitter, also when its state() changes (st, when given, is the state the judging saw)."""
    if st is None:
        st = state(i, q) if q and held(i) else ""
    extra = "\n" + st if st and held(i) else ""
    return hashlib.sha256((i["title"] + "\n" + i.get("next", "") + "\n" + ",".join(TYPES) + extra).encode()).hexdigest()[:16]


def todo(q, n):
    live = [i for i in q["items"] if i.get("status") not in ("done", "parked")]
    return [i for i in live if i.get("work_types_key") != key(i, q)][:n]


def judge(items, decide_fn, q=None):
    """{item id: {type: p}} for the items, or None if the controls failed or the call did."""
    names = list(TYPES)
    pairs = [(TYPES[CONTROL_YES], CONTROL[1], CONTROL[2]), (TYPES[CONTROL_NO], CONTROL[1], CONTROL[2])]
    for i in items:
        st = state(i, q) if q and held(i) else ""
        nx = i.get("next", "")[:HELD_LEN if q and held(i) else NEXT_LEN]
        text = (f"STATE NOW (newer than the next step below where they differ): {st}\n" if st else "") + nx
        pairs += [(TYPES[t], i["title"], text) for t in names]
    ps, err = decide_fn(pairs)
    if ps is None or len(ps) != len(pairs) or not (ps[0] >= 0.5 and ps[1] < 0.5):
        print(f"classify: controls failed or no answer (p={ps and ps[:2]}, err={err})")
        return None
    out, k = {}, 2
    for i in items:
        out[i["id"]] = {t: round(ps[k + j], 3) for j, t in enumerate(names)}
        k += len(names)
    return out


def run(wt, out, max_items=12, decide_fn=None):
    os.makedirs(out, exist_ok=True)
    calls, log = [], []
    decide_fn = decide_fn or (lambda pairs: G.decide(pairs, calls, ask=ASK, label="QUESTION", next_len=STATE_LEN + 80 + HELD_LEN))
    try:
        Q.sync(wt)
        q0 = Q.load(wt)
        items = todo(q0, max_items)
        got = {}
        groups = [[i] for i in items if held(i)]
        rest = [i for i in items if not held(i)]
        groups += [rest[s:s + PER_CALL] for s in range(0, len(rest), PER_CALL)]
        for g in groups[:-(-max_items // PER_CALL)]:   # no more calls than the run reserved (worker.yml 4, make-work.yml 8)
            r = judge(g, decide_fn, q0)
            if r:
                got.update(r)
            log.append({"items": [i["id"] for i in g], "ok": r is not None})
        if not got:
            print("classify: nothing judged"); return 0
        for _ in range(Q.TRIES):
            Q.sync(wt)
            q = Q.load(wt)
            for i in q["items"]:
                if i["id"] in got:
                    i["work_types"] = {t: p for t, p in sorted(got[i["id"]].items(), key=lambda kv: -kv[1]) if p >= 0.2}
                    seen = next((x for x in q0["items"] if x.get("id") == i["id"]), i)
                    k = key(i, st=state(seen, q0) if held(i) else "")
                    if held(i) and not held(seen):
                        k += ":600"   # newly held but read at NEXT_LEN: judge once more at HELD_LEN (review of #1036)
                    i["work_types_key"], i["work_types_at"] = k, Q.iso(Q.now())
            Q.save(wt, q)
            if Q.commit_push(wt, f"classify: work types for {', '.join(sorted(got))}"):
                break
        misfit = [k for k, v in got.items() if max(v.values()) < 0.5]
        log.append({"judged": got, "misfit": misfit})
        print(f"classify: {len(got)} judged; misfits (no type at 0.5): {misfit}")
        for k, v in got.items():
            print(f"  {k}: " + ", ".join(f"{t} {p:.2f}" for t, p in sorted(v.items(), key=lambda kv: -kv[1]) if p >= 0.5))
        return 0
    finally:
        json.dump(log, open(os.path.join(out, "classify.json"), "w"), indent=1)
        with open(os.path.join(out, "calls.jsonl"), "w") as f:
            for c in calls:
                f.write(json.dumps(c) + "\n")


if __name__ == "__main__":
    a = sys.argv[1:]
    sys.exit(run(a[0], a[1], int(a[2]) if len(a) > 2 else 12))
