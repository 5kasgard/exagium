"""Proposal-local successful-closure prerequisites for the existing blocker medium.

Not a scheduler or universal relation language. Cycles are unsatisfiable for these
particular before/after blockers, not forbidden in other computational media.
Only explicit relationships offered by a native planner are compiled.
"""
import re
import transitions as T

KEY = re.compile(r"[A-Za-z0-9._-]+")


def compile_plan(raw, check, limit):
    """Legacy independent items retain individual checks. A linked plan is atomic:
    validate the finite local graph, then check nodes with prerequisite-produced
    read-only context. Return (checked nodes, reasons in original order)."""
    linked = any(isinstance(x, dict) and ("key" in x or "requires" in x) for x in raw)
    if not linked:
        results = [check(x, ()) for x in raw[:limit]]
        return [x for x, _ in results], [why for _, why in results]
    def reject(why):
        return [None] * min(len(raw), limit), [why] * min(len(raw), limit)
    if len(raw) > limit:
        return reject("linked plan exceeds existing splitter item limit")
    nodes = {}
    for x in raw:
        if not isinstance(x, dict) or not isinstance(x.get("key"), str) or not KEY.fullmatch(x["key"]):
            return reject("linked plan needs a unique local key for each node")
        if x["key"] in nodes:
            return reject("duplicate local key")
        deps = x.get("requires", [])
        if not isinstance(deps, list) or any(not isinstance(k, str) or not KEY.fullmatch(k) for k in deps):
            return reject("requires must list local keys")
        if len(set(deps)) != len(deps) or x["key"] in deps:
            return reject("duplicate or self prerequisite")
        nodes[x["key"]] = x
    if any(k not in nodes for x in raw for k in x.get("requires", [])):
        return reject("unknown local prerequisite")
    built, paths, producers = {}, {}, {}
    while len(built) < len(nodes):
        ready = [k for k, x in nodes.items() if k not in built and all(d in built for d in x.get("requires", []))]
        if not ready:
            return reject("cycle in success-before blocker relationships")
        for k in ready:
            x = nodes[k]
            deps = x.get("requires", [])
            supplied = {p for d in deps for p in paths[d]}
            for field in ("files", "new", "context"):
                value = x.get(field)
                if value is not None and (not isinstance(value, list) or any(not isinstance(p, str) for p in value)):
                    return reject(f"linked node {k}: {field} must list paths")
            if not isinstance(x.get("test"), str):
                return reject(f"linked node {k}: test must name a path")
            checked, why = check(x, supplied)
            if checked is None:
                return reject(f"linked node {k}: {why}")
            for path in checked.get("new", []):
                if path in producers:
                    return reject(f"two linked nodes create {path}")
                producers[path] = k
            checked["key"], checked["requires"] = k, list(deps)
            # Only paths actually retained as read-only context become required;
            # reject missing/truncated declared future context instead of losing it.
            ctx = x.get("context") or []
            if not isinstance(ctx, list):
                return reject(f"linked node {k}: context must be a list")
            required = [p for p in ctx if isinstance(p, str) and p in supplied]
            if any(p not in checked["context"] for p in required):
                return reject(f"linked node {k}: required producer context not retained")
            if required:
                checked["required_context"] = list(dict.fromkeys(required))
            built[k] = checked
            paths[k] = supplied | set(checked.get("new", []))
    return [built[x["key"]] for x in raw], [None] * len(raw)


def closure(item):
    """Witness a technical closure through a coherent structured transition chain.
    Null/manual/ambiguous closure or mere done is not a positive prerequisite.
    This does not establish artifact existence."""
    status, runs = item.get("status"), item.get("runs") or []
    if status not in ("done", "parked") or not isinstance(runs, list):
        return "waiting", None
    state, last, admin = "proposed", None, None
    for n, ev in enumerate(runs):
        if not isinstance(ev, dict):
            return "waiting", None
        f, t, o = ev.get("from"), ev.get("to"), ev.get("outcome")
        if o is not None and not isinstance(o, str):
            return "waiting", None
        known = any(o == action for _, action in T.TABLE)
        if f is None and t is None and not known:
            continue
        if f != state or t not in T.STATES:
            return "waiting", None
        if f == t and (not known or ev.get("lost_lease") is True):
            continue
        if ev.get("lost_lease"):
            return "waiting", None
        expected = T.TABLE.get((f, o))
        if expected != t and not (expected == "open" and t == "escalated" and o in ("failed", "lease_expired", "lost")):
            return "waiting", None
        if f != t:
            last, admin = (n, ev), None
        elif o == "decide_done":
            admin = (n, ev)
        state = t
    if state != status or last is None:
        return "waiting", None
    # A later administrative decide_done on an already closed item (done -> done)
    # may record an explicit rule failure, but a plain settlement must not erase an
    # earlier success witness; only a reopening transition can.
    outcome = _witness(item, runs, status, *last)
    if admin is None:
        return outcome
    later = _witness(item, runs, status, *admin)
    if later[0] == "failed" or outcome[0] not in ("success", "failed"):
        return later
    return outcome


def _witness(item, runs, status, n, ev):
    o, actor = ev.get("outcome"), ev.get("worker")
    if not isinstance(actor, str) or not actor:
        return "waiting", None
    if "refused" in ev:
        return "waiting", None
    result = str(ev.get("result", ""))
    if status == "done" and o == "merged":
        return "success", n
    # A confirm can mean unchanged was correct. Match the native tier merge
    # prefix and the authoritative earlier PR, never the model-comment tail.
    prior = dict(item, status=ev.get("from"), runs=runs[:n])
    if status == "done" and o == "confirm" and actor.startswith("tier-"):
        match = re.match(r"^tier \([^)]+\): PR #(\d+) merged; model:", result)
        if match:
            import pr_sync as PS
            if PS.pr_number(prior) == int(match[1]):
                return "success", n
    # Owner-keyed changes are normally closed by this native writer after its
    # exact PR is observed merged to main. Reuse its rule against the prior
    # item and the recorded observation; do not make a new network request.
    if re.fullmatch(r"pr-sync(?:-run\d+)?", actor):
        import pr_sync as PS
        merged = re.fullmatch(r"PR #(\d+) merged to main as ([0-9a-f]{7}) \(found by pr-sync\)", result)
        closed = re.fullmatch(r"PR #(\d+) closed without merging \(found by pr-sync\); the PR holds the reason", result)
        if status == "done" and o == "decide_done" and merged:
            pr = {"number": int(merged[1]), "merged": True, "base": "main", "sha": merged[2]}
            if PS.decide(prior, pr) == (o, result):
                return "success", n
        if status == "parked" and o == "park" and closed:
            pr = {"number": int(closed[1]), "state": "closed", "merged": False}
            if PS.decide(prior, pr) == (o, result):
                return "failed", n
    if status == "parked" and (o == "resplit" or o == "reject" and actor.startswith("generator-run")):
        return "failed", n
    if status == "done" and o == "decide_done" and actor.startswith("drain-script") and str(ev.get("result", "")).startswith("closed by rule:"):
        return "failed", n
    # Any other coherent closure to done (manual decide_done, solved, achieved, or a
    # confirm without the tier merge witness) ends this plan's wait but cannot
    # establish that the producer succeeded. Ambiguous sync/drain evidence still waits.
    if status == "done" and not actor.startswith(("pr-sync", "drain-script")):
        return "settled", n
    return "waiting", None


def state(q, item):
    """(ready|failed|settled|waiting|invalid, exact source records as (item, ordinal)).
    No declaration preserves existing closure-only semantics. Explicit links may
    only restrict admission; they name actual generated code siblings."""
    if "requires_success" not in item:
        return "ready", []
    deps, blockers = item.get("requires_success"), item.get("blocked_by")
    if (not isinstance(deps, list) or not deps or any(not isinstance(k, str) or not k for k in deps)
            or len(set(deps)) != len(deps) or not isinstance(blockers, list)
            or any(k not in blockers or k == item.get("id") for k in deps)
            or item.get("origin") != "generated" or not item.get("split_from")):
        return "invalid", []
    successes, failures, settled, waiting = [], [], [], False
    for k in deps:
        sources = [x for x in q["items"] if x.get("id") == k]
        if len(sources) != 1:
            return "invalid", []
        source = sources[0]
        if source.get("origin") != "generated" or source.get("split_from") != item["split_from"] or not source.get("code"):
            return "invalid", []
        outcome, n = closure(source)
        if outcome == "success":
            successes.append((source, n))
        elif outcome == "failed":
            failures.append((source, n))
        elif outcome == "settled":
            settled.append((source, n))
        else:
            waiting = True
    if failures:
        return "failed", failures
    if settled and not waiting:
        return "settled", settled + successes
    return ("waiting", []) if waiting else ("ready", successes)
