"""Queue P27, kind 1: when no worker item is ready, file research questions for open items that cite no outside evidence.

python3 -I worker/generate.py QUEUE_WT OUT_DIR   (needs OPENROUTER_API_KEY; writes OUT_DIR/calls.jsonl for the ledger)

Data that opened the gate (P27's own rule: 2 days with idle hours while budget remained and no item was ready):
2026-11-19, 2 runs found no item; 2026-11-20, 6 runs found no item (07:30-10:22Z), every research item done or held.

Pipeline (worker/transitions.py): a generated item is born "proposed", which the worker never claims. A gate then moves
it: "accept" -> open, "reject" -> parked. Steps:
1. pick (script): open build/test/fix items with no research field, not used as a source before, highest value first.
2. draft (free model, PROPOSER): one research question and 3-5 search queries per source item, as JSON.
3. check (script): shape, length, no URLs, not a near-duplicate of any existing research question.
4. gate (decision model, another family, DECIDER): "would published research answering this inform the item's next
   step?", with two known-answer controls in the same request (one useful pair from the record, one off-topic pair).
   If either control comes out wrong, nothing is accepted: the drafts stay "proposed" for the Claude shift.
Caps: MAX_PER_DAY generated items per UTC day. Nothing here runs model text; the queue changes go through
queue_ops' compare-and-push and render.py's transition check.
"""
import datetime as dt, hashlib, json, os, re, sys, time, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
import importlib.util
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "router"))
import queue_ops as Q
import transitions as T
_WI_SPEC = importlib.util.spec_from_file_location("_worker_indicators", os.path.join(HERE, "indicators.py"))
_WI = importlib.util.module_from_spec(_WI_SPEC)
_WI_SPEC.loader.exec_module(_WI)
CORE_PREFIXES = tuple(_WI.GROUPS["core"])


def area_rank(item):
    """0 when any touched path is under GROUPS['core'], else 1 (prioritizes core AI items while preserving non-core id order)."""
    touches = item.get("touches") or []
    return 0 if any(any(str(t).startswith(p) for p in CORE_PREFIXES) for t in touches) else 1

PROPOSER = "nvidia/nemotron-3.5-super-vl:free"  # P31: 5/5 controls, 29/30 twice on the known-answer grading set.
# Was particle-ai/particle-1:free (P31: 30/30 twice) until OpenRouter delisted its free variant: facts check run
# 46831224781 (2026-12-02); every draft from ~04:00Z failed and was logged as "not the asked shape" (run 46842016962).
DECIDER = "perplexity/pplx-decider-v1.3:free"  # P31: checker trial 6/6 twice; another family than the proposer
MAX_PER_DAY = 10   # 2026-11-22 data: research items land 18 of 25 (72%; splitter code items 6 of 51); 68 open items qualify;
                   # 7 more a day is about 14 NVIDIA + 28 OpenRouter calls against 675 and 419 left of the daily caps (2026-11-21)
MAX_TRIES = 2      # draft calls a run may make (it tried every candidate until one passed): + regate + gate = openrouter:4
KINDS = ("build", "test", "fix")
# Known-answer controls, frozen text (first live gate, 2026-11-20 10:52Z: a control built from live queue text scored
# 0.42 because P5's next step had moved on since R5 was filed; the drafts scored 0.96-0.99, the off-topic pair 0.005)
CONTROL_ITEM = ("Rank model families on tabular data by accuracy and cost",
                "Compare tuned gradient-boosted trees with small MLPs on tabular benchmarks before adding new families.")
CONTROL_GOOD_Q = "How accurate are tuned gradient-boosted decision trees compared with small MLPs on tabular benchmarks?"
CONTROL_BAD_Q = "What is the history of bagpipe making in the Scottish Highlands?"

DRAFT = """You write one research question for a literature search. The search reads paper abstracts, Wikipedia, Stack
Exchange, Hacker News, Reddit and GitHub. The question must be answerable from published work and must inform the
item's next step below. Do not ask about this project itself.

ITEM {id}: {title}
NEXT STEP: {next}

Reply with JSON only: {{"question": "...?", "queries": ["3 to 5 short search queries"], "why": "one sentence"}}"""


CALL_ERROR = "_call_error"   # draft_fn's marker for a failed model call


def words(s):
    return set(re.findall(r"[a-z0-9]+", s.lower())) - {"the", "a", "of", "and", "or", "to", "in", "for", "how", "what", "is", "are", "do", "does", "which", "on", "with"}


def near_dup(q, others, limit=0.6):
    a = words(q)
    return any(len(a & words(o)) / max(1, len(a | words(o))) >= limit for o in others)


def check(d):
    """Script check of a draft. Returns the cleaned draft or a reason."""
    if not isinstance(d, dict) or not isinstance(d.get("question"), str) or not isinstance(d.get("queries"), list):
        return None, "not the asked shape"
    q = " ".join(d["question"].split())
    qs = [" ".join(str(x).split()) for x in d["queries"] if isinstance(x, str)]
    if not (20 <= len(q) <= 300 and q.endswith("?")):
        return None, "question length or form"
    if not 3 <= len(qs) <= 5 or any(not 3 <= len(x) <= 80 for x in qs):
        return None, "queries count or length"
    if re.search(r"https?://|www\.", q + " ".join(qs)):
        return None, "contains a URL"
    if re.search(r"\b(exagium|forge|this project|our (queue|worker|repo))\b", q, re.I):
        return None, "asks about the project itself"
    return {"question": q, "queries": qs, "why": str(d.get("why", ""))[:200]}, None


def candidates(q):
    by = {i["id"]: i for i in q["items"]}
    used = {i.get("generated_from") for i in q["items"] if i.get("generated_from")}
    out = [i for i in q["items"] if i.get("status") == "open" and i.get("kind") in KINDS and not i.get("research")
           and i["id"] not in used and i.get("needs") != "the owner" and not recently_tried(i)
           and all(by.get(b, {}).get("status") == "done" for b in i.get("blocked_by", []))]
    return sorted(out, key=lambda i: ({"high": 0, "medium": 1, "low": 2}.get(i.get("value"), 3), area_rank(i), i["id"]))


def is_literature(i):
    """An item whose whole job is reading published work (worker/classify.py's top type is literature). Its question is
    attached to the item itself, so the card the worker writes finishes the backlog item (P38, 2026-11-25: R items made
    from such items landed while the item stayed open; Q73 given a job by hand was done in 3 minutes)."""
    wt = i.get("work_types") or {}
    return bool(wt) and max(wt, key=wt.get) == "literature" and wt["literature"] >= 0.5


def recently_tried(i, days=7):
    t = i.get("research_tried")
    return bool(t) and dt.datetime.now(dt.timezone.utc) - dt.datetime.fromisoformat(t.replace("Z", "+00:00")) < dt.timedelta(days=days)


def today_count(q, day):
    """Research items this generator made today. It counted every generated item, the splitter's code sub-items too: on
    2026-11-21 the splitter made 25, so the research cap was spent before the generator ran (owner 2026-11-22: break the
    open items down, on free compute, following the data)."""
    return sum(1 for i in q["items"] if (i.get("origin") == "generated" and i.get("research")
                                          and str(i.get("generated_at", "")).startswith(day))
               or str(i.get("research_attached_at", "")).startswith(day))


def next_rid(q):
    n = [int(m.group(1)) for i in q["items"] for m in [re.fullmatch(r"R(\d+)", str(i["id"]))] if m]
    return max(n, default=0) + 1


def spec_card(spec):
    """K592: the checker's view of a tool spec (the shape worker/tool_gap.py, #927, defines; it is not on main yet,
    so the checker lives here until that lands)."""
    return {"name": str(spec.get("name", "")), "known_answers": list(spec.get("known_answers") or [])}


def check_tool(tool, spec):
    """K592 checker: run the reference tool on the spec's known answers. Returns {"failures": [...]}."""
    answers = spec.get("known_answers") or []
    if not answers:
        return {"failures": ["spec has no known answers"]}
    bad = [f"{k['args']}: expected {k['out']}, got {out}"
           for k in answers if (out := tool(*k["args"])) != k["out"]]
    return {"failures": bad}


def file_gap(wt, gap):
    """K592: an unmet capability from the scan is filed as a research item only when the checker passes on the gap's
    reference tool. A failing checker leaves the gap unfiled; the reason is the checker's first failure."""
    spec = spec_card(gap["spec"])
    result = check_tool(gap["reference_tool"], spec)
    if result["failures"]:
        return None, result["failures"][0]
    for _ in range(Q.TRIES):
        Q.sync(wt)
        q = Q.load(wt)
        rid = f"R{next_rid(q)}"
        q["items"].append({"id": rid, "title": str(gap.get("title", rid))[:160], "kind": "test", "status": "proposed",
                           "origin": "generated", "generated_from": gap.get("id", ""), "generated_at": Q.iso(Q.now()),
                           "research": {"question": gap["question"], "queries": gap.get("queries", [])},
                           "touches": [f"research/cards/{rid}.md"], "refs": [f"queue {gap.get('id', '')}", "queue K592"],
                           "next": f"Worker job (research): literature card for capability gap {gap.get('id', '')}. Why: {gap.get('why', '')}",
                           "severity": "minor", "needs": "free", "cost": 0, "value": gap.get("value", "medium"),
                           "blocked_by": [], "batch": gap.get("batch", "B3")})
        Q.save(wt, q)
        if Q.commit_push(wt, f"generator: {rid} proposed from capability gap {gap.get('id', '')} (K592)"):
            return rid, None
    return None, "could not push"


ASK_RESEARCH = ("Pair {k}: would published research that answers its QUESTION directly inform or change its ITEM's NEXT STEP? "
                "Off-topic, too vague to search, or about something the item does not need: no.")


def decide(pairs, calls, ask=ASK_RESEARCH, label="QUESTION", next_len=600):
    """One Decisions API request: one yes/no question per (candidate, item title, item next) pair. Returns p per pair."""
    state = "\n\n".join(f"PAIR {k}:\n{label}: {qq}\nITEM: {t}\nNEXT STEP: {nx[:next_len]}" for k, (qq, t, nx) in enumerate(pairs))
    body = {"model": DECIDER, "state": state,
            "questions": {f"p{k}": {"type": "noul", "instructions": ask.format(k=k)} for k in range(len(pairs))}}
    req = urllib.request.Request("https://openrouter.ai/api/alpha/decisions", data=json.dumps(body).encode(), method="POST",
                                 headers={"Authorization": "Bearer " + os.environ["OPENROUTER_API_KEY"], "Content-Type": "application/json"})
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            resp, st = json.loads(r.read()), r.status
    except Exception as e:
        resp, st = {"error": str(e)[:200]}, getattr(e, "code", 0)
    calls.append({"t": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "engine": "openrouter", "model": DECIDER,
                  "ok": st == 200, "status": st, "latency_s": round(time.time() - t0, 2), "usage": resp.get("usage") or {}})
    ps = [((resp.get("answers") or {}).get(f"p{k}") or {}).get("noul") for k in range(len(pairs))] if st == 200 else []
    if st != 200 or any(not isinstance(p, (int, float)) for p in ps):
        return None, f"status {st}: {str(resp.get('error', 'missing answers'))[:150]}"
    return ps, None


def controls():
    return [(CONTROL_GOOD_Q, *CONTROL_ITEM), (CONTROL_BAD_Q, *CONTROL_ITEM)]


def regate(wt, decide_fn, calls, room=MAX_PER_DAY):
    """Items still 'proposed' (a withheld gate) get the gate again, before any new draft: at most today's room (review
    2026-11-22: re-gated items keep their old date, so a batch of MAX_PER_DAY passed on top of the day's own)."""
    Q.sync(wt)
    q = Q.load(wt)
    by = {i["id"]: i for i in q["items"]}
    pend = [i for i in q["items"] if i.get("status") == "proposed" and i.get("generated_from") in by][:max(0, room)]
    if not pend:
        return []
    pairs = controls() + [(i["research"]["question"], by[i["generated_from"]]["title"], by[i["generated_from"]].get("next", ""))
                          for i in pend]
    ps, err = decide_fn(pairs)
    outcomes = gate_outcomes(ps, len(pairs) - 2)
    print(f"regate: {[i['id'] for i in pend]} p={ps} err={err}")
    return move_all(wt, [i["id"] for i in pend], outcomes, ps) if outcomes else []


def run_touches(name):
    """What an experiment run item writes: the record job saves its result on router-runs (experiments/README.md)."""
    return f"router-runs:experiments/{name}/"


def _actor():
    return f"generator-run{os.environ.get('GITHUB_RUN_ID', 'local')}"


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


def move_derived(wt, ids, derive):
    """Trusted caller supplies a pure relation (q, item) -> (outcome, reason, refs) or None.
    Re-evaluate after every sync; an unresolved source or ambiguous target cannot advance.
    This is a queue decision operation, not authority to execute submitted code."""
    def decision(q, i, _k):
        candidate = derive(q, i)
        if not isinstance(candidate, (list, tuple)) or len(candidate) != 3:
            return None
        outcome, reason, refs = candidate
        if (outcome not in ("accept", "reject") or not isinstance(reason, str) or not reason.strip()
                or not isinstance(refs, (list, tuple)) or not refs):
            return None
        if any(resolve_event(q, ref) is None or ref["item"] == i["id"] for ref in refs):
            return None
        if len({(ref["item"], ref["ordinal"]) for ref in refs}) != len(refs):
            return None
        return outcome, "derived decision: " + reason, {"derived_from": list(refs)}
    return _move_decisions(wt, ids, decision)


def move_all(wt, ids, outcomes, ps):
    def decision(_q, _i, k):
        return outcomes[k], f"decision model p={ps[k + 2]:.3f}; controls {ps[0]:.3f}/{ps[1]:.3f}", {}
    return _move_decisions(wt, ids, decision)


def _move_decisions(wt, ids, decision):
    moved = []
    for k, rid in enumerate(ids):
        for _ in range(Q.TRIES):
            Q.sync(wt)
            q = Q.load(wt)
            matches = [x for x in q["items"] if x.get("id") == rid]
            if len(matches) != 1 or matches[0]["status"] != "proposed":
                break
            i = matches[0]
            verdict = decision(q, i, k)
            if verdict is None:
                break
            outcome, reason, extra = verdict
            old = i["status"]
            new = T.next_status(old, outcome)
            i["status"] = new
            if i.get("experiment") and not i.get("touches"):   # K71: render.py refused opening run items with no touches
                i["touches"] = [run_touches(i["experiment"]["name"])]
            Q.event(i, _actor(), outcome, old, new, reason, **extra)
            Q.save(wt, q)
            if Q.commit_push(wt, f"generator gate: {rid} {outcome} -> {i['status']}"):
                moved.append((rid, outcome))
                break
    return moved


def attach_jobs(wt, attach, outcomes, ps):
    """Literature items: an accepted question becomes the item's own research job, with its touches narrowed to its card
    (a research job writes only that file; bare-directory touches overlapped every live research claim, so ready()
    skipped the item). The old touches are kept as the item's scope. A rejected question, or a withheld gate, changes
    nothing but a note and research_tried, so the item is not drafted again for 7 days. No status changes here."""
    done = []
    for _ in range(Q.TRIES):
        Q.sync(wt)
        q = Q.load(wt)
        by = {i["id"]: i for i in q["items"]}
        done = []
        for k, src, d in attach:
            i = by.get(src["id"])
            if not i or i.get("status") != "open" or i.get("research"):
                continue
            o = outcomes[k] if outcomes is not None else None
            note = (f"decision model p={ps[k + 2]:.3f}; controls {ps[0]:.3f}/{ps[1]:.3f}" if o else "gate withheld (controls)")
            i["research_tried"] = Q.iso(Q.now())
            if o == "accept":
                card = f"research/cards/{i['id']}.md"
                i["scope"] = i.get("scope") or [t for t in i.get("touches", []) if t != card]
                i["touches"] = [card]
                i["research"] = {"question": d["question"], "queries": d["queries"]}
                i["research_attached_at"] = Q.iso(Q.now())
            Q.event(i, _actor(), None, i["status"], i["status"],
                    f"research job attached ({note})" if o == "accept" else
                    f"research question not attached: {o or 'no decision'} ({note})")
            done.append((i["id"], o or "withheld"))
        if not done:
            return []
        Q.save(wt, q)
        if Q.commit_push(wt, f"generator: research jobs on literature items {', '.join(f'{a}:{b}' for a, b in done)} (P38)"):
            return done
    return []


def gate_outcomes(ps, n):
    """Controls first: the useful pair must pass and the off-topic pair must fail, or nothing is decided (None)."""
    if ps is None or len(ps) != n + 2 or not (ps[0] >= 0.5 and ps[1] < 0.5):
        return None
    return ["accept" if p >= 0.5 else "reject" for p in ps[2:]]


def run(wt, out, draft_fn=None, decide_fn=None):
    """Every exit writes the calls made, so the ledger records them (GLM F021: a push failure or crash skipped it)."""
    os.makedirs(out, exist_ok=True)
    calls = []
    try:
        return _run(wt, out, calls, draft_fn, decide_fn)
    finally:
        _write_calls(out, calls)


def _run(wt, out, calls, draft_fn=None, decide_fn=None):
    log = []
    Q.sync(wt)
    q = Q.load(wt)
    day = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d")
    room = MAX_PER_DAY - today_count(q, day)   # a capped day spends nothing, the regate call included (review 2026-11-22)
    regated = regate(wt, decide_fn or (lambda p: decide(p, calls)), calls, room) if room > 0 else []
    if regated:
        print(f"generate: regated {regated}")
    q = Q.load(wt)
    room = MAX_PER_DAY - today_count(q, day) - len(regated)   # re-gated items keep their old date: count them here
    if room <= 0:
        print(f"generate: cap reached ({MAX_PER_DAY} today)")
        _write_calls(out, calls)
        json.dump({"regated": regated}, open(os.path.join(out, "generate.json"), "w"))
        return 0
    if draft_fn is None:
        import engines
        engines.TIMEOUT = 300

        def draft_fn(prompt):
            r = engines.call("openrouter", PROPOSER, prompt, max_tokens=1500)
            calls.append({k: r.get(k) for k in ("t", "engine", "model", "ok", "status", "latency_s", "usage", "error")})
            if not r.get("ok"):   # a failed call is not a badly shaped draft: say so, so the log shows the cause
                return {CALL_ERROR: f"status {r.get('status')}: {str(r.get('error'))[:150]}"}
            m = re.search(r"\{.*\}", r.get("text") or "", re.S)
            try:
                return json.loads(m.group(0)) if m else None
            except json.JSONDecodeError:
                return None
    existing = [i["research"]["question"] for i in q["items"] if i.get("research")]
    drafts = []
    for k, src in enumerate(candidates(q)):
        if len(drafts) >= room or k >= MAX_TRIES:
            break
        raw = draft_fn(DRAFT.format(id=src["id"], title=src["title"], next=src.get("next", "")[:1500]))
        if isinstance(raw, dict) and CALL_ERROR in raw:
            log.append({"source": src["id"], "ok": False, "why": "draft call failed: " + raw[CALL_ERROR], "draft": None})
            break   # the next source would fail the same way; spend no more calls this run
        d, why = check(raw)
        if d and near_dup(d["question"], existing + [x[1]["question"] for x in drafts]):
            d, why = None, "near-duplicate of an existing research question"
        log.append({"source": src["id"], "ok": d is not None, "why": why, "draft": d})
        if d:
            drafts.append((src, d))
    if not drafts:
        json.dump({"log": log}, open(os.path.join(out, "generate.json"), "w"), indent=1)
        _write_calls(out, calls)
        print("generate: no draft passed the script check")
        return 0
    pairs = controls() + [(d["question"], s["title"], s.get("next", "")) for s, d in drafts]
    ps, err = (decide_fn or (lambda p: decide(p, calls)))(pairs)
    outcomes = gate_outcomes(ps, len(drafts))
    controls_ok = outcomes is not None
    gate = {"controls_ok": controls_ok, "p": ps, "error": err}
    attach = [(k, s, d) for k, (s, d) in enumerate(drafts) if is_literature(s)]
    attached = attach_jobs(wt, attach, outcomes, ps) if attach else []
    keep = [k for k in range(len(drafts)) if k not in {a[0] for a in attach}]
    drafts = [drafts[k] for k in keep]
    if outcomes is not None:
        outcomes = [outcomes[k] for k in keep]
        ps = ps[:2] + [ps[k + 2] for k in keep]
    if not drafts:
        json.dump({"log": log, "gate": gate, "attached": attached}, open(os.path.join(out, "generate.json"), "w"), indent=1)
        print(f"generate: attached {attached}; gate {'ran' if controls_ok else 'withheld'}")
        return 0
    # write: born proposed, then moved by the gate through the transition table (two commits keep render's check exact)
    for _ in range(Q.TRIES):
        Q.sync(wt)
        q = Q.load(wt)
        if today_count(q, day) + len(drafts) > MAX_PER_DAY:
            break
        n, made = next_rid(q), []
        for s, d in drafts:
            rid = f"R{n}"; n += 1
            q["items"].append({"id": rid, "title": d["question"][:160], "kind": "test", "status": "proposed",
                               "origin": "generated", "generated_from": s["id"], "generated_at": Q.iso(Q.now()),
                               "research": {"question": d["question"], "queries": d["queries"]},
                               "touches": [f"research/cards/{rid}.md"], "refs": [f"queue {s['id']}", "queue P27 (generator)"],
                               "next": f"Worker job (research): literature card for {s['id']}. Why: {d['why']}",
                               "severity": "minor", "needs": "free", "cost": 0, "value": s.get("value", "medium"),
                               "blocked_by": [], "batch": s.get("batch", "B3")})
            made.append(rid)
        Q.save(wt, q)
        if Q.commit_push(wt, f"generator: {', '.join(made)} proposed (P27)"):
            break
    else:
        print("generate: could not push"); return 1
    moved = move_all(wt, made, outcomes, ps) if controls_ok else []
    json.dump({"log": log, "gate": gate, "made": made, "moved": moved, "attached": attached}, open(os.path.join(out, "generate.json"), "w"), indent=1)
    _write_calls(out, calls)
    print(f"generate: proposed {made}; gate {'ran' if controls_ok else 'withheld (controls: ' + str(ps) + ', ' + str(err) + ')'}; moved {moved}")
    return 0


def _write_calls(out, calls):
    with open(os.path.join(out, "calls.jsonl"), "w") as f:
        for c in calls:
            f.write(json.dumps(c) + "\n")


if __name__ == "__main__":
    sys.exit(run(sys.argv[1], sys.argv[2]))
