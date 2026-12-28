"""Splitter (owner 2026-11-20: big items are not worker-sized). When no item is ready, break up to MAX_PARENTS open
build/fix items a day into at most 3 code sub-items each, every one sized for worker/code_job.py.

python3 -I worker/split.py QUEUE_WT REPO OUT_DIR   (needs CLAUDE_API_KEY and OPENROUTER_API_KEY; writes OUT_DIR/calls.jsonl)

Pipeline, the generator's pattern (worker/generate.py):
1. pick (script): open build/fix items with no job type, not blocked, not the owner's, never split before.
2. draft (Claude Haiku 5.5 on the owner's API credit): sub-items as JSON, given the item and the repository's code files
   with their line counts.
3. check (script): each sub-item names 1-2 existing files the code job may change (code_job.allowed, at most 600 lines)
   and an existing tests file; at most 3 per parent.
4. born "proposed"; the decision model (another family) gates them with two frozen controls, as the generator does.
Nothing the model writes is executed here; a sub-item's code runs only in the code job's no-secrets test job.
"""
import json, os, re, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "router"))
import queue_ops as Q
import transitions as T
import generate as G
import code_job as CJ
import tier
import plan_links as PL

MODEL = "claude-haiku-5-5"
MAX_PARENTS = 6   # items asked per run (about $0.0007 each); an item judged not worker-sized is skipped for RETRY_DAYS
RETRY_DAYS = 7
MAX_SUB = 3
DIRS = ("worker", "router", "runner", "tasks", "store", "facts", "transfer", "experiments")

PROMPT = """Split one queue item into at most 3 small code changes, each doable by one model call that edits 1 or 2
files (existing, or at most one new file of under 80 lines in an existing folder: the merge gate takes 80 changed lines) and keeps the tests passing. Only steps that move the item's NEXT STEP forward. If no part of the item can
be done this way (it needs a person, money, new infrastructure or data that does not exist), reply {{"subitems": []}}.
Only experiments/<name>.py and experiments/test_experiments.py merge without a person; when the step is a measurement, prefer an experiment.

ITEM {id}: {title}
NEXT STEP: {next}

EARLIER SUB-ITEMS OF THIS ITEM AND WHAT HAPPENED (do not repeat a done one; where one failed, "refused for" says why: cut
the new step so that this reason cannot recur, e.g. name the existing test to update or the file that shows the data format
as context, and cut smaller only when size was the reason):
{history}

THE PARTS MOST RELATED TO THIS ITEM (module purpose, functions with their first docstring line, and the tests that
cover them; from worker/repo_index.py):
{parts}

ALL CODE FILES (path, lines):
{files}

TEST FILES: {tests}

Each sub-item edits its 1-2 files and may add tests to its test file. Name up to 2 other files the coder must read to
get data formats and interfaces right ("context"); it sees nothing else. Say in "next" which test to add.

A sub-item that creates a file lists it in "files" and in "new". Building something new is fine when it is small: a new
module of a few functions, with its tests, is one sub-item.

If one proposed code step genuinely requires another proposed step to complete successfully first, give all steps unique
local "key" strings and each step a "requires" array of those keys (empty when independent). You may refer forward or
backward within this reply; these are success-before blockers, not feedback loops. Do not invent ordering when parallel
work is valid. A dependent can name a new read-only context path produced by a required step; its editable files and test
must still satisfy the ordinary rules. Dependent gates wait for the recorded successful closure of all their prerequisites.
For independent steps the old shape without key/requires remains valid.

If the item is a measurement or test with a rule (an experiment), one sub-item may write experiments/<name>.py (new) with
PLAN (what is measured, on what, and the pass rule, in words), run() returning a JSON-able dict and rule(result) returning
{{"verdict": "holds"|"fails"|"invalid", "why": "..."}}, test experiments/test_experiments.py. Give "experiment": "<name>"
(lowercase letters, digits, underscores) to the sub-item after which run() and rule() can say holds or fails on data that
exist today: it is run once before it lands and refused if it gives no verdict, and once it lands it runs by itself, with
no secrets. PLAN, run() and rule() must all exist from the file's first commit (a test loads every experiments/*.py). When
cutting smaller, the first sub-item may stub rule() to return "invalid", without "experiment"; the later one that completes
the file (it edits it) gets "experiment".

If the EARLIER SUB-ITEMS listed above already do what this item's NEXT STEP asks, reply {{"subitems": [], "achieved": true,
"why": "which sub-items did it, and how"}}: a separate check confirms it before the item is closed.

Reply with JSON only: {{"subitems": [{{"title": "...", "files": ["path.py"], "new": [], "test": "path/test_x.py", "context": ["path.py"],
"next": "exactly what to change, and the test that shows it is right"}}]}}"""

# K260 trace (2026-12-18, audit/notes/2026-12-18/first-loop-trace-K260.md): 11 of 22 worker attempts on K260's
# sub-items (2026-12-16..17) failed experiments/test_experiments.py Contract ("proposer_stall: no run/rule/PLAN"):
# split steps said "do not add run() or rule() yet", and the coder never sees experiments/README.md. Stated in code, not
# left to the model: every sub-item that creates an experiment carries the contract in its next step.
EXP_FILE = re.compile(r"experiments/(?!test_)[a-z0-9_]+\.py")
EXP_CONTRACT = ("Contract (experiments/test_experiments.py loads every experiments/*.py): the new file must define PLAN (str), "
                "run() returning a JSON-able dict and rule(r) returning {'verdict': 'holds'|'fails'|'invalid', 'why': str} in "
                "this same change; a stub rule() returning invalid is fine.")
# 2026-12-22: the line above went to every experiment, also to those whose run starts as soon as they land: 8 of the 11 runs
# the splitter had cut gave no verdict (stubs, missing inputs, other verdict words). A paired one is told what is checked.
EXP_CONTRACT_PAIRED = ("Contract: experiments/<name>.py defines PLAN (str), run() returning a JSON-able dict and rule(r) returning "
                       "{'verdict': 'holds'|'fails'|'invalid', 'why': str}, no other verdict words. It is run once before this "
                       "lands and refused if it crashes or says invalid, so no stub: read only data that exist today.")
ASK = ("Pair {k}: is its SUBITEM a correct, self-contained small code change that moves its ITEM's NEXT STEP forward, sized "
       "for one model call that edits the 1 or 2 files named? Vague, off-topic, too large, or not what the item needs: no.")
# controls (2026-11-20): the first live gate used the research generator's question ("would published research ... inform"),
# which does not fit code tasks: the good control scored 0.19 and every sub-item 0.07-0.26
CONTROL_PARENT = ("Failure classes are listed in two places", "Expose the failure class names from worker/diagnose.py.")
CONTROL_GOOD = "Add classes() to worker/diagnose.py returning the sorted rule names plus 'unknown'"
CONTROL_BAD = "Rewrite the whole queue renderer in Rust and move the queue to a database"


def repo_files(repo):
    code, tests = [], []
    for d in DIRS:
        for root, _, fs in os.walk(os.path.join(repo, d)):
            for f in fs:
                if f.endswith(".py"):
                    p = os.path.relpath(os.path.join(root, f), repo)
                    (tests if re.match(r"test_", f) else code).append(p)
    lines = {p: open(os.path.join(repo, p), encoding="utf-8", errors="replace").read().count("\n") for p in code}
    return lines, sorted(tests)


def first_json(text):
    """The first JSON object in a reply that parses (a greedy {...} match failed on 4 of 6 replies on 2026-11-21, run
    44820822737: replies with prose or a second brace after the object). {} if none."""
    dec = json.JSONDecoder()
    for m in re.finditer(r"\{", text):
        try:
            d, _ = dec.raw_decode(text[m.start():])
            if isinstance(d, dict) and "subitems" in d:
                return d
        except json.JSONDecodeError:
            continue
    return {}


def outcome_line(k):
    """One earlier sub-item for the prompt: its state, title and, if it failed, the reason its newest refused attempt was
    given. It showed the last log line instead, which is the drain's "closed by rule: ... last: no accepted edit": of the 10
    sub-items cut from P44 for one step (2026-12-08..14), 4 died on the same existing test, and no split was told."""
    runs = k.get("runs") or []
    # a sub-item worker/drain.py closed is a failure, not done work: the prompt says "do not repeat a done one"
    failed = str((runs or [{}])[-1].get("worker") or "").startswith("drain-script") or k.get("status") == "parked"
    line = f"- {k['id']} ({'failed, closed' if failed and k['status'] == 'done' else k['status']}): {k['title'][:120]}"
    why = next((w for w in (CJ.refusal(r) for r in reversed(runs)) if w), None) if failed else None
    if why:
        return line + f" | refused for: {' '.join(why.split())[:300]}"
    return line + (f" | last: {str(runs[-1].get('result') or '')[:200]}" if runs else "")


def check(sub, lines, tests, future_context=()):
    if not isinstance(sub, dict) or not isinstance(sub.get("title"), str) or not isinstance(sub.get("next"), str):
        return None, "not the asked shape"
    files, test = sub.get("files"), sub.get("test")
    # P38 (2026-12-10): the code job makes the item's test editable by itself (code_job.context, "the item's test file
    # is editable too") and slices it for the prompt, so naming the test in files as well is redundant, not a reason to
    # drop the sub-item. Measured: half of this check's dominant rejection (18 of 36 'file not allowed, missing or too
    # long', idle-job logs 2026-11-30..12-10) was exactly that; replaying check() on the 39 rejected sub-items with this
    # one change takes passes from 2 to 15, all 13 gained also passing code_job's entry checks.
    if isinstance(files, list) and isinstance(test, str):
        files = [f for f in files if f != test]
    if not isinstance(files, list) or not 1 <= len(files) <= 2:
        return None, "1 or 2 files"
    new = sub.get("new") or []
    if not isinstance(new, list) or len([f for f in new if f != test]) > 1 or any(f not in files and f != test for f in new):
        return None, "at most one new file (plus a new tests file), each in files or the test"
    dirs = {os.path.dirname(p) for p in lines}
    for f in files:
        if f in new:   # owner 2026-11-21: the worker builds, not only edits; a new file in a folder that already exists
            if not isinstance(f, str) or f in lines or not CJ.allowed(f) or not f.endswith(CJ.NEW_EXT) or os.path.dirname(f) not in dirs:
                return None, f"new file not allowed: {f}"
        elif f not in lines or not CJ.allowed(f) or lines[f] > CJ.MAX_LINES:
            return None, f"file not allowed, missing or too long: {f}"
    if test not in tests and not (test in new and isinstance(test, str) and CJ.TEST.fullmatch(test) and CJ.allowed(test)
                                  and os.path.dirname(test) in dirs):
        return None, f"no such tests file: {test}"
    if not 10 <= len(sub["title"]) <= 160 or len(sub["next"]) < 20:
        return None, "title or next too short"
    ctx = [c for c in (sub.get("context") or []) if isinstance(c, str) and (c in lines or c in future_context) and CJ.allowed(c) and c not in files][:2]
    exp = sub.get("experiment")
    if exp is not None and not (isinstance(exp, str) and CJ.EXPERIMENT.fullmatch(f"experiments/{exp}.py") and f"experiments/{exp}.py" in files):
        return None, "an experiment sub-item must create or complete experiments/<name>.py"
    lane = "auto" if all(tier.merge_allowed(p) for p in list(files) + [test]) else "owner"
    nxt = sub["next"][:1500]
    contract = EXP_CONTRACT_PAIRED if exp else EXP_CONTRACT if any(EXP_FILE.fullmatch(f) for f in new) else ""
    if contract and contract not in nxt:
        nxt = nxt[:1500 - len(contract) - 1].rstrip() + " " + contract
    return {"title": " ".join(sub["title"].split()), "files": files, "new": new, "test": test, "context": ctx, "next": nxt,
            "experiment": exp, "lane": lane}, None


ASK_ACHIEVED = ("Pair {k}: given what its OUTCOMES record was done, is its ITEM's NEXT STEP fully achieved? Partly done, "
                "different work, failed or unrelated outcomes: no.")
CONTROL_ACHIEVED = ("Add count_closed(items) to worker/digest.py and a test for it",
                    "Add count_closed(items) to worker/digest.py with a unit test.")
CONTROL_ACH_GOOD = "K1 merged PR #10: worker/digest.py gains count_closed(items); its test in worker/test_worker.py passes in CI."
CONTROL_ACH_BAD = "K1 failed: no accepted edit. K2 failed: the reviewer rejected it. Nothing was merged."
CONTROL_ACHIEVED_2 = ("Add count_closed(items) and count_open(items) to worker/digest.py, each with a test",
                      "Add count_closed(items) and count_open(items) to worker/digest.py, each with a unit test.")
CONTROL_ACH_PART = ("K1 done (merged PR #10): count_closed(items) added to worker/digest.py with its test. "
                    "K2 failed: no accepted edit (count_open). Nothing else was merged.")   # partly done: must be no
VERIFIED_SUB = ("verified",)   # worker/provenance.py closure classes that count as a sub-item having done work


def evidence(parent, q):
    """(verified, all_lines): the sub-items whose work is on the record (provenance.classify_closure 'verified': closures
    a cleanup script made, superseded ones and nulls don't count), and EVERY sub-item with its state, failed and parked
    ones included, so the judge sees what was not done as well as what was (review 2026-12-16: shown only the verified
    ones, partial work read as complete)."""
    # by path: CI runs facts/test_check.py in the same process, and its facts/provenance.py can be loaded under the
    # same name first (run 49772198449: "module 'provenance' has no attribute 'classify_closure'")
    import importlib.util
    spec = importlib.util.spec_from_file_location("worker_provenance", os.path.join(os.path.dirname(os.path.abspath(__file__)), "provenance.py"))
    P = importlib.util.module_from_spec(spec); spec.loader.exec_module(P)
    verified, lines = [], []
    for k in q["items"]:
        if k.get("split_from") != parent["id"]:
            continue
        last = (k.get("runs") or [{}])[-1]
        cls = P.classify_closure(k) if k.get("status") == "done" else k.get("status")
        line = (f"{k['id']} [{cls}] {last.get('outcome')}: {k['title'][:120]} | "
                f"{str(k.get('where') or last.get('result') or '')[:160]}")
        lines.append(line)
        if cls in VERIFIED_SUB:
            verified.append(k["id"])
    return verified, lines


def close_achieved(wt, found, decide_fn):
    """found: [(goal, evidence lines, model's why)]. A goal is closed only when a decision model of another family than
    the splitter says yes with both known-answer controls right (the same gate the sub-items pass)."""
    if not found:
        return []
    pairs = [(CONTROL_ACH_GOOD, *CONTROL_ACHIEVED), (CONTROL_ACH_BAD, *CONTROL_ACHIEVED), (CONTROL_ACH_PART, *CONTROL_ACHIEVED_2)]
    pairs += [("; ".join(lines)[:3000], g["title"], g.get("next", "")) for g, (_, lines), _ in found]
    try:
        ps, err = decide_fn(pairs)
    except Exception as x:   # the judge is optional work: its failure closes nothing and never crashes the split run
        ps, err = None, f"{type(x).__name__}: {str(x)[:200]}"
    ok = isinstance(ps, list) and len(ps) == len(found) + 3 and ps[0] >= 0.5 and ps[1] < 0.5 and ps[2] < 0.5
    print(f"split: goals judged achieved {[g['id'] for g, _, _ in found]} p={ps} err={err} controls_ok={ok}")
    closed = []
    if not ok:   # no judgement (outage, garbage, a control wrong): nothing closes
        return closed
    for k, (g, (ver, _), why) in enumerate(found):
        if ps[3 + k] >= 0.5:
            reason = (f"achieved by its sub-items (verified: {', '.join(ver)}); splitter: {why[:300]}; decision model "
                      f"p={ps[3 + k]:.3f}, controls {ps[0]:.3f}/{ps[1]:.3f}/{ps[2]:.3f} (yes/no/partly)")
            if Q.move(wt, f"split-{os.environ.get('GITHUB_RUN_ID', 'local')}", g["id"], "achieved", reason[:800]) == 0:
                closed.append(g["id"])
    return closed


def fresh_outcome(i, q):
    """A sub-item of i finished (done or parked) after i's last split attempt: new evidence, so the goal is re-planned now
    instead of waiting out RETRY_DAYS. Measured 2026-12-16: 23 parents whose sub-items had all finished sat behind the
    7-day clock, and 18 failed items with no parent had no re-plan path at all (queue.json; outcome -> goal)."""
    t = i.get("split_tried")
    if not t:
        return False
    return any(k.get("split_from") == i["id"] and k.get("status") in ("done", "parked")
               and str((k.get("runs") or [{}])[-1].get("at") or "") > t for k in q["items"])


def failed_leaf(i):
    """An item parked for a smaller split that has no parent to re-cut it becomes its own goal: the splitter cuts it, and
    its sub-items carry split_from = its id. Owner-held items and experiments stay where they are."""
    last = (i.get("runs") or [{}])[-1]
    return (i.get("status") == "parked" and not i.get("split_from") and not i.get("experiment")
            and i.get("needs") != "the owner" and not str(i.get("parked_reason") or "").lower().startswith("owner")
            and not T.owner_only(last.get("result"))
            and (last.get("outcome") == "resplit" or "parked for a smaller split" in str(last.get("result") or "")))


def recently_tried(i, q=None):
    import datetime as dt
    t = i.get("split_tried")
    if not t or (q is not None and fresh_outcome(i, q)):
        return False
    return dt.datetime.now(dt.timezone.utc) - dt.datetime.fromisoformat(t.replace("Z", "+00:00")) < dt.timedelta(days=RETRY_DAYS)


def mark_tried(wt, ids):
    """Record on each item that the splitter found nothing worker-sized in it (not a status change)."""
    if not ids:
        return
    for _ in range(Q.TRIES):
        Q.sync(wt)
        q = Q.load(wt)
        for i in q["items"]:
            if i["id"] in ids:
                i["split_tried"] = Q.iso(Q.now())
        Q.save(wt, q)
        if Q.commit_push(wt, f"splitter: nothing worker-sized in {', '.join(sorted(ids))} (retry after {RETRY_DAYS} days)"):
            return


SPLITTABLE = ("build", "code_change", "experiment")   # worker/classify.py types the splitter can move a rung
NOT_NOW = ("held", "owner_action", "already_done", "sandbox_or_workflow")


def splittable(i):
    """By the classifier's types when it has judged the item (owner 2026-11-21: work types, not three job kinds); by the
    item's kind otherwise."""
    wt = i.get("work_types")
    if wt:
        top = max(wt.items(), key=lambda kv: kv[1])[0]
        # shift 2026-12-23: an item whose most likely type is splittable is a candidate below 0.5 too. Measured: the
        # splitter had no candidate in 250 of 269 idle runs (2026-12-21 10:09Z..12-23 17:05Z) while the claude lane held
        # 71; 6 of them (P21 P34 P38 K127 Q54 P10) had a splittable top type at p 0.21-0.48 and were never asked.
        return (top in SPLITTABLE or any(wt.get(t, 0) >= 0.5 for t in SPLITTABLE)) and top not in NOT_NOW
    return i.get("kind") in ("build", "fix")


def candidates(q):
    import drain as DR
    by = {i["id"]: i for i in q["items"]}
    kids = {}
    for i in q["items"]:
        if i.get("split_from"):
            # a sub-item blocked by a parked item (an orphan) cannot move until the parent is re-planned, so it does not
            # hold the parent busy (shift 2026-12-16: Q86 behind K259 -> K258, K260 behind its own sub-item K265; the
            # drain also keeps the parked blocker, so neither path ever ran: a deadlock, orphans 6)
            orphan = any(by.get(b, {}).get("status") == "parked" for b in i.get("blocked_by", []))
            # nor does a run that waits for data: it can take weeks (drain.waits), and the goal has other steps
            kids.setdefault(i["split_from"], []).append("parked" if orphan or DR.waits(i) else i.get("status"))
    # a parent is split again once every earlier sub-item is finished (done or parked): its next step, not a repeat
    busy = {p for p, ss in kids.items() if any(s not in ("done", "parked") for s in ss)}
    goal = lambda i: ((i.get("status") == "open" and splittable(i) and not Q.job_type(i) and not i.get("experiment")
                       and i.get("needs") != "the owner") or failed_leaf(i))
    out = [i for i in q["items"] if goal(i) and i["id"] not in busy and not recently_tried(i, q)
           and all(by.get(b, {}).get("status") == "done" for b in i.get("blocked_by", []))]
    return sorted(out, key=lambda i: ({"high": 0, "medium": 1, "low": 2}.get(i.get("value"), 3), G.area_rank(i), i["id"]))


def verdicts(log):
    """One compact line per parent of a split run: the parent, whether a sub-item passed check(), and each reason given
    (the model's empty reply, a reply that was not the JSON, or check()'s refusal), so the logs show why goals stay
    unsplit (fault (c): worker lane empty while the claude lane holds 70+)."""
    out = {}
    for e in log:
        if "parent" not in e or e.get("achieved_claim"):
            continue
        v = out.setdefault(e["parent"], {"parent": e["parent"], "passed": 0, "why": []})
        if e.get("ok"):
            v["passed"] += 1
        else:
            v["why"].append(str(e.get("why", ""))[:160])
    return list(out.values())


def gate_fn(calls):
    return lambda pr: G.decide(pr, calls, ask=ASK, label="SUBITEM")


def gate_fn_achieved(calls):
    return lambda pr: G.decide(pr, calls, ask=ASK_ACHIEVED, label="OUTCOMES", next_len=3000)   # the pass rules sit past 600 chars


def plan_evidence(q, item):
    state, sources = PL.state(q, item)
    refs = [G.event_ref(source, n) for source, n in sources]
    if any(ref is None for ref in refs):
        return "invalid", []
    return state, refs


def failed_prerequisite(q, item):
    status, refs = plan_evidence(q, item)
    if status == "failed":
        return "reject", "declared successful-closure prerequisite failed", refs
    return None


def gate_context(q, item):
    status, refs = plan_evidence(q, item)
    return {"prerequisite_evidence": refs} if status == "ready" and refs else {} if status == "ready" else None


def gate_text(item, q):
    text = f"{item['title']} (files: {', '.join(item['code']['files'])})"
    if "requires_success" in item:
        status, refs = plan_evidence(q, item)
        if status == "ready":
            text += "\nDeclared successful prerequisites: " + "; ".join(
                f"{ref['item']}: {str(G.resolve_event(q, ref).get('result', ''))[:300]}" for ref in refs)
            text += "\nProposed next: " + item.get("next", "")
    return text


def paired_gate(q, run):
    """Derive the run's gate from its exact generated code sibling, not mutable status.
    Missing/contradictory history and later owner overrides are not new model verdicts."""
    blockers, exp, parent = run.get("blocked_by"), run.get("experiment"), run.get("split_from")
    if (run.get("origin") != "generated" or run.get("code") or not isinstance(parent, str) or not parent
            or not isinstance(exp, dict) or not isinstance(exp.get("name"), str) or not exp["name"]
            or not isinstance(blockers, list) or len(blockers) != 1 or blockers[0] == run.get("id")):
        return None
    matches = [i for i in q["items"] if i.get("id") == blockers[0]]
    if len(matches) != 1:
        return None
    source = matches[0]
    code, history = source.get("code"), source.get("runs")
    if (source.get("origin") != "generated" or source.get("split_from") != parent or source.get("experiment")
            or not isinstance(code, dict) or code.get("experiment") != exp["name"]
            or not isinstance(history, list) or any(not isinstance(e, dict) for e in history)):
        return None
    gates = [(n, e) for n, e in enumerate(history) if e.get("outcome") in ("accept", "reject")]
    if len(gates) != 1:
        return None
    n, gate = gates[0]
    outcome = gate["outcome"]
    target = T.next_status("proposed", outcome)
    if (gate.get("from") != "proposed" or gate.get("to") != target
            or not str(gate.get("worker", "")).startswith("generator-run")):
        return None
    if not str(gate.get("result", "")).startswith("decision model p="):
        witnesses = gate.get("derived_from")
        if (outcome != "reject" or not str(gate.get("result", "")).startswith("derived decision: ")
                or not isinstance(witnesses, list) or not witnesses
                or any(G.resolve_event(q, ref) is None or ref["item"] == source["id"] for ref in witnesses)
                or len({(ref["item"], ref["ordinal"]) for ref in witnesses}) != len(witnesses)):
            return None
    refs = [G.event_ref(source, n)]
    status = source.get("status")
    # Follow the recorded transition chain after the gate. Notes without a
    # transition do not change state, but partial/contradictory chains abstain.
    state = target
    last = None
    for j, e in enumerate(history[n + 1:], n + 1):
        frm, to, action = e.get("from"), e.get("to"), e.get("outcome")
        if action is not None and not isinstance(action, str):
            return None
        known = any(action == o for _, o in T.TABLE)
        if frm is None and to is None:
            if known:
                return None
            continue
        if frm != state or to not in T.STATES:
            return None
        expected = T.TABLE.get((frm, action))
        if to != expected and (known or to != frm):
            if not (expected == "open" and to == "escalated" and action in ("failed", "lease_expired", "lost")):
                return None
        if to != frm:
            last = (j, e)
            refs.append(G.event_ref(source, j))
        state = to
    if state != status:
        return None
    if outcome == "reject":
        if status == "parked" and last is None:
            return "reject", "source code gate rejected", refs
        if (status == "done" and last is not None and last[1].get("from") == "parked"
                and str(last[1].get("worker", "")).startswith("drain-script")
                and all(e.get("to") in (None, "parked", "done") for e in history[n + 1:])):
            return "reject", "source code gate rejected; later administratively drained", refs
        return None
    if status == "parked" and last is not None:
        return "reject", "source code gate accepted but subsequently parked", refs
    if status == "done":
        if last is None or last[1].get("outcome") not in ("merged", "confirm", "solved"):
            return None
    elif status not in ("open", "in progress", "review", "escalated", "waiting on the owner", "blocked", "scheduled"):
        return None
    # An intervening park or owner settlement invalidates inherited acceptance.
    if any(e.get("to") in ("parked", "proposed") or e.get("outcome") in
           ("decide_done", "decide_open", "park", "decide_blocked", "decide_scheduled", "decide_owner")
           for e in history[n + 1:]):
        return None
    return "accept", "source code gate accepted", refs


def regate(wt, decide_fn, calls):
    """Resolve generated prerequisites first; gate only eligible proposed code."""
    Q.sync(wt)
    q = Q.load(wt)
    pending = {i["id"] for i in q["items"] if i.get("status") == "proposed" and i.get("code") and "requires_success" in i}
    moved = []
    while pending:
        failed = [i["id"] for i in q["items"] if i["id"] in pending and failed_prerequisite(q, i) is not None]
        derived = G.move_derived(wt, failed, failed_prerequisite)
        if not derived:
            break
        moved += derived
        pending.difference_update(rid for rid, _ in derived)
        Q.sync(wt)
        q = Q.load(wt)
    follow = [i["id"] for i in q["items"] if i.get("status") == "proposed"
              and i.get("experiment") and i.get("blocked_by") and paired_gate(q, i) is not None]
    moved += G.move_derived(wt, follow, paired_gate)
    Q.sync(wt)
    q = Q.load(wt)
    by = {i["id"]: i for i in q["items"]}
    pend = [i for i in q["items"] if i.get("status") == "proposed" and i.get("split_from") in by and i.get("code")
            and gate_context(q, i) is not None][:6]
    if not pend:
        return moved
    expected = {i["id"]: gate_context(q, i) for i in pend}
    def still(q, i):
        context = gate_context(q, i)
        return context if context == expected.get(i["id"]) else None
    pairs = [(CONTROL_GOOD, *CONTROL_PARENT), (CONTROL_BAD, *CONTROL_PARENT)]
    pairs += [(gate_text(i, q), by[i["split_from"]]["title"], by[i["split_from"]].get("next", ""))
              for i in pend]
    ps, err = decide_fn(pairs)
    outcomes = G.gate_outcomes(ps, len(pend))
    print(f"split regate: {[i['id'] for i in pend]} p={ps} err={err}")
    return moved + (G.move_all(wt, [i["id"] for i in pend], outcomes, ps, precondition=still) if outcomes else [])


def run(wt, repo, out, ask=None, decide_fn=None):
    os.makedirs(out, exist_ok=True)
    calls, log = [], []
    if ask is None:
        import engines

        def ask(prompt):
            r = engines.anthropic_call(MODEL, prompt, max_tokens=4000)   # replies with more context ran longer
            calls.append({k: r.get(k) for k in ("t", "engine", "model", "ok", "status", "latency_s", "usage", "error")})
            return r.get("text")
    try:
        regated = regate(wt, decide_fn or gate_fn(calls), calls)
        if regated:
            print(f"split: regated {regated}")
        Q.sync(wt)
        q = Q.load(wt)
        lines, tests = repo_files(repo)
        import repo_index as RI
        mods = [m for m in RI.build(repo) if CJ.allowed(m["path"])]   # it proposed audit/ files the code job refuses (6 of 7 refusals, run 44821449448)
        listing = "\n".join(f"{p} ({n})" for p, n in sorted(lines.items()) if CJ.allowed(p))
        subs, achieved = [], []
        tried = set()
        for parent in candidates(q)[:MAX_PARENTS]:
            parts = RI.show(RI.rank(mods, parent["title"] + " " + parent.get("next", ""), 8))
            hist = [outcome_line(k) for k in q["items"] if k.get("split_from") == parent["id"]]
            reply = ask(PROMPT.format(id=parent["id"], title=parent["title"], next=parent.get("next", "")[:3000],
                                      files=listing, tests=", ".join(tests), parts=parts or "(none matched)",
                                      history="\n".join(hist) or "(none)"))
            d = first_json(reply or "")
            if isinstance(d, dict) and d.get("achieved") is True:
                ev = evidence(parent, q)
                log.append({"parent": parent["id"], "achieved_claim": True, "evidence": ev[1], "why": str(d.get("why", ""))[:300]})
                if ev[0]:   # a claim with no verified sub-item is not evidence
                    achieved.append((parent, ev, str(d.get("why", ""))))
                    continue
            if not isinstance(d, dict) or not isinstance(d.get("subitems"), list):
                log.append({"parent": parent["id"], "ok": False, "why": "reply not the asked JSON", "raw": (reply or "")[:2500]})
                d = {}
            elif not d["subitems"]:
                log.append({"parent": parent["id"], "ok": False, "why": "model: nothing worker-sized", "raw": (reply or "")[:600]})
            got = 0
            raw = d.get("subitems") or []
            checked, reasons = PL.compile_plan(raw, lambda x, future: check(x, lines, tests, future), MAX_SUB)
            for sub, ok, why in zip(raw, checked, reasons):
                log.append({"parent": parent["id"], "ok": bool(ok), "why": why, "sub": sub})
                if ok:
                    subs.append((parent, ok)); got += 1
            if not got:
                tried.add(parent["id"])
        # every run prints why each parent gave nothing: split.json is not uploaded, and the "nothing passed" line below
        # only runs when no parent gave a sub-item, so shift 2026-12-26's planned read of the rejections found none
        print("split: verdicts", json.dumps(verdicts(log))[:4000])
        closed = close_achieved(wt, achieved, decide_fn or gate_fn_achieved(calls))
        log.append({"goals_closed": closed})
        # a goal judged not achieved (or not judged) waits for new evidence like any other: no re-ask every run
        # (fresh_outcome() re-opens it when a sub-item finishes) (review 2026-12-16)
        mark_tried(wt, tried | {g["id"] for g, _, _ in achieved if g["id"] not in closed})
        if not subs:
            print("split: nothing passed the script check;", json.dumps(log)[:4000])
            return 0
        pairs = [(CONTROL_GOOD, *CONTROL_PARENT), (CONTROL_BAD, *CONTROL_PARENT)]
        roots = [k for k, (_, s) in enumerate(subs) if not s.get("requires")]
        pairs += [(f"{s['title']} (files: {', '.join(s['files'])})", p["title"], p.get("next", ""))
                  for k in roots for p, s in [subs[k]]]
        ps, err = (decide_fn or gate_fn(calls))(pairs)
        outcomes = G.gate_outcomes(ps, len(roots))
        made, runs = [], {}
        proposed = False
        for _ in range(Q.TRIES):
            Q.sync(wt)
            q = Q.load(wt)
            n = max([int(m.group(1)) for i in q["items"] for m in [re.fullmatch(r"K(\d+)", str(i["id"]))] if m] or [0]) + 1
            made, runs, local_ids = [], {}, {}
            for p, s in subs:
                kid = f"K{n}"; n += 1
                made.append(kid)
                if "key" in s:
                    local_ids[(p["id"], s["key"])] = kid
                if s.get("experiment"):
                    runs[kid] = f"K{n}"; n += 1
            for (p, s), kid in zip(subs, made):
                required = [local_ids[(p["id"], key)] for key in s.get("requires", [])]
                q["items"].append({"id": kid, "title": s["title"], "kind": "fix", "status": "proposed", "origin": "generated",
                                   "split_from": p["id"], "generated_at": Q.iso(Q.now()),
                                   "code": {"files": s["files"], "test": s["test"], "context": s["context"], "new": s["new"], "lane": s["lane"],
                                            **({"experiment": s["experiment"]} if s.get("experiment") else {}),
                                            **({"required_context": s["required_context"]} if s.get("required_context") else {})},   # code_job.dry_run: its run starts when this lands
                                   "touches": list(s["files"]) + [s["test"]],
                                   "next": s["next"], "refs": [f"queue {p['id']}", "worker/split.py"], "severity": "minor",
                                   "needs": "free", "cost": 0, "value": p.get("value", "medium"), "blocked_by": required,
                                   **({"requires_success": required} if required else {}),
                                   "batch": p.get("batch", "B3")})
                if s.get("experiment"):   # the run itself: waits for the code item, then the dispatcher starts it
                    rid = runs[kid]
                    q["items"].append({"id": rid, "title": f"Run experiment {s['experiment']} ({p['id']})", "kind": "test",
                                       "status": "proposed", "origin": "generated", "split_from": p["id"], "generated_at": Q.iso(Q.now()),
                                       "experiment": {"name": s["experiment"]}, "touches": [G.run_touches(s["experiment"])], "next": f"Runs experiments/{s['experiment']}.py "
                                       f"once {kid} lands; its own rule decides.", "refs": [f"queue {kid}", "experiments/README.md"],
                                       "severity": "minor", "needs": "free", "cost": 0, "value": p.get("value", "medium"),
                                       "blocked_by": [kid], "batch": p.get("batch", "B3")})
            Q.save(wt, q)
            if Q.commit_push(wt, f"splitter: {', '.join(made)} proposed from {', '.join(sorted({p['id'] for p, _ in subs}))}"):
                proposed = True
                break
        if not proposed:  # the last failed snapshot's IDs may belong to another writer
            made, runs = [], {}
        if proposed and outcomes:
            moved = G.move_all(wt, [made[k] for k in roots], outcomes, ps,
                               precondition=lambda q, i: {} if gate_context(q, i) == {} else None)
            moved += G.move_derived(wt, [runs[k] for k in made if k in runs], paired_gate)
        else:
            moved = []
        log.append({"gate": {"p": ps, "error": err, "controls_ok": outcomes is not None}, "made": made, "moved": moved})
        print(f"split: proposed {made}; gate {'ran' if outcomes else 'withheld'} p={ps}; moved {moved}")
        return 0
    finally:
        json.dump(log, open(os.path.join(out, "split.json"), "w"), indent=1)
        with open(os.path.join(out, "calls.jsonl"), "w") as f:
            for c in calls:
                f.write(json.dumps(c) + "\n")


if __name__ == "__main__":
    sys.exit(run(sys.argv[1], sys.argv[2], sys.argv[3]))
