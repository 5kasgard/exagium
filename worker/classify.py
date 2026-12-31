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


def key(i):
    """Changes when the item's text or the type list changes, so a new type re-judges every item once."""
    return hashlib.sha256((i["title"] + "\n" + i.get("next", "") + "\n" + ",".join(TYPES)).encode()).hexdigest()[:16]


def todo(q, n):
    live = [i for i in q["items"] if i.get("status") not in ("done", "parked")]
    return [i for i in live if i.get("work_types_key") != key(i)][:n]


# Shadow re-reading of hold labels (2026-12-30 audit, Forge Mail #369-#377). A label that keeps an item from the
# splitter (split.NOT_NOW) was judged on the first 600 characters of its next step, and every misread the audit found
# had its deciding words later (P5e "Remaining" at 735, P24's test at 855, P7b "No longer waits on the owner" at 648).
# GPT #377: test before rollout. So held items are judged again in three arms, one item per call, and the results go to
# work_types_shadow only: nothing the splitter reads changes. experiments/hold_label_shadow.py scores the arms against
# dispositions frozen before any shadow output (experiments/data/hold_label_expected_20261230.json).
HOLD_TYPES = ("held", "owner_action", "already_done", "sandbox_or_workflow")   # = split.NOT_NOW (test_worker checks)
NEXT_LEN, HELD_LEN, STATE_LEN = 600, 1800, 300
ARMS = {"short": (NEXT_LEN, False), "long": (HELD_LEN, False), "long_state": (HELD_LEN, True)}
STATE_HEAD = "STATE NOW (newer than the next step below where they differ): "
DECIDE_LEN = len(STATE_HEAD) + STATE_LEN + 1 + HELD_LEN   # generate.decide's cut, above the longest arm text
LANDED = re.compile(r"(?<![A-Za-z])(?<!not )(?<!un)merged\b")


def held(i):
    wt = i.get("work_types") or {}
    return bool(wt) and max(wt.items(), key=lambda kv: kv[1])[0] in HOLD_TYPES


def state(i, q):
    """What has happened to the item since its text was written: each blocker's status, children done or open and
    which landed, and its latest run."""
    by = {x.get("id"): x for x in q.get("items", [])}
    out = [f"blocker {b}: {by.get(b, {}).get('status', 'missing')}" for b in i.get("blocked_by") or []]
    kids = [x for x in q.get("items", []) if x.get("split_from") == i.get("id")]
    if kids:
        landed = [x["id"] for x in kids if any(r.get("outcome") in ("merged", "verdict", "solved")
                                                or (r.get("outcome") in ("confirm", "decide_done")
                                                    and LANDED.search(str(r.get("result") or "")))
                                                for r in x.get("runs") or [] if isinstance(r, dict))]
        out.append(f"children: {sum(x.get('status') == 'done' for x in kids)} done, "
                   f"{sum(x.get('status') not in ('done', 'parked') for x in kids)} open; landed: {' '.join(landed) or 'none'}")
    runs = [r for r in i.get("runs") or [] if isinstance(r, dict)]
    if runs:
        r = runs[-1]
        out.append(f"latest run {str(r.get('at'))[:10]} {r.get('outcome')}: {' '.join(str(r.get('result') or '').split())[:200]}")
    return "; ".join(out)[:STATE_LEN]


def arm_text(i, q, arm):
    """The next-step text the model gets for one shadow arm (generate.decide is called with next_len >= its length)."""
    n, with_state = ARMS[arm]
    st = state(i, q) if with_state else ""
    return (STATE_HEAD + st + "\n" if st else "") + i.get("next", "")[:n]


def shadow_key(i, q, arm):
    """Binds an answer to everything that made it: the exact text sent, the type questions, the ask, the known-answer
    controls and the model. A change to any of them makes the answer stale (GPT #379)."""
    frame = json.dumps([G.DECIDER, ASK, CONTROL, CONTROL_YES, CONTROL_NO, TYPES], sort_keys=True)
    return hashlib.sha256((i["title"] + "\n" + arm_text(i, q, arm) + "\n" + frame).encode()).hexdigest()[:16]


def shadow_todo(q, n):
    """(item, arm) pairs whose shadow label is missing or stale (its input changed): open items first, then by id."""
    live = sorted((i for i in q["items"] if i.get("status") not in ("done", "parked") and held(i)),
                  key=lambda i: (i.get("status") != "open", str(i.get("id"))))
    out = [(i, a) for i in live for a in ARMS
           if ((i.get("work_types_shadow") or {}).get(a) or {}).get("key") != shadow_key(i, q, a)]
    return out[:n]


def judge(items, decide_fn, texts=None):
    """{item id: {type: p}} for the items, or None if the controls failed or the call did. texts: {id: next-step text}
    in place of the item's own (cut to NEXT_LEN), for the shadow arms."""
    names = list(TYPES)
    pairs = [(TYPES[CONTROL_YES], CONTROL[1], CONTROL[2]), (TYPES[CONTROL_NO], CONTROL[1], CONTROL[2])]
    for i in items:
        text = (texts or {}).get(i["id"], i.get("next", "")[:NEXT_LEN])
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
    """Judge stale items, PER_CALL to a call; spare calls of the run's budget (max_items / PER_CALL, as reserved in
    worker.yml and make-work.yml) go to shadow arms, one item per call."""
    os.makedirs(out, exist_ok=True)
    calls, log = [], []
    decide_fn = decide_fn or (lambda pairs: G.decide(pairs, calls, ask=ASK, label="QUESTION",
                                                     next_len=DECIDE_LEN))
    budget = -(-max_items // PER_CALL)
    try:
        Q.sync(wt)
        q0 = Q.load(wt)
        rev0 = (Q.git(wt, "rev-parse", "--short=10", "HEAD", check=False).stdout or "").strip() or None   # queue the arms read
        items = todo(q0, max_items)
        got, shadow, used = {}, {}, 0
        for s in range(0, len(items), PER_CALL):
            r = judge(items[s:s + PER_CALL], decide_fn)
            used += 1
            if r:
                got.update(r)
            log.append({"items": [i["id"] for i in items[s:s + PER_CALL]], "ok": r is not None})
        for i, arm in shadow_todo(q0, max(0, budget - used)):
            before = len(calls)
            r = judge([i], decide_fn, {i["id"]: arm_text(i, q0, arm)})
            for c in calls[before:]:
                c["shadow"] = f"{i['id']}:{arm}"     # the ledger row shows which calls the shadow took from the day's pool
            log.append({"shadow": [i["id"], arm], "ok": r is not None})
            prev = ((i.get("work_types_shadow") or {}).get(arm) or {})
            calls_n = prev.get("calls", 0) + 1      # every call the arm took, answered or not (GPT #377: displaced calls)
            if r:
                shadow.setdefault(i["id"], {})[arm] = {"types": {t: p for t, p in sorted(r[i["id"]].items(), key=lambda kv: -kv[1])
                                                                 if p >= 0.2},
                                                       "key": shadow_key(i, q0, arm), "at": Q.iso(Q.now()), "calls": calls_n,
                                                       "model": G.DECIDER, "rev": rev0}
            else:     # no answer or failed controls: the earlier answer, if any, stays as it was; only the count moves
                shadow.setdefault(i["id"], {})[arm] = {"failed_call": True}
        if not got and not shadow:
            print("classify: nothing judged"); return 0
        for _ in range(Q.TRIES):
            Q.sync(wt)
            q = Q.load(wt)
            for i in q["items"]:
                if i["id"] in got:
                    i["work_types"] = {t: p for t, p in sorted(got[i["id"]].items(), key=lambda kv: -kv[1]) if p >= 0.2}
                    i["work_types_key"], i["work_types_at"] = key(i), Q.iso(Q.now())
                if i["id"] in shadow:
                    cur = i.setdefault("work_types_shadow", {})
                    for arm, e in shadow[i["id"]].items():
                        if e.get("failed_call"):    # count it on what is there now; a concurrent answer is not undone
                            cur[arm] = dict(cur.get(arm) or {}, calls=(cur.get(arm) or {}).get("calls", 0) + 1)
                        else:
                            cur[arm] = e
            Q.save(wt, q)
            names = sorted(got) + [f"{k} (shadow {','.join(v)})" for k, v in sorted(shadow.items())]
            if Q.commit_push(wt, f"classify: work types for {', '.join(names)}"):
                break
        misfit = [k for k, v in got.items() if max(v.values()) < 0.5]
        log.append({"judged": got, "misfit": misfit, "shadow": shadow})
        print(f"classify: {len(got)} judged, {sum(len(v) for v in shadow.values())} shadow arms; misfits (no type at 0.5): {misfit}")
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
