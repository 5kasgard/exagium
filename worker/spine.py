"""Cross-stage connective-tissue checker across queue, classifier, splitter, tier, slots, and store."""
import argparse
from collections import Counter, defaultdict
import datetime as dt
import json
import os
import sqlite3
import subprocess
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from router import slots  # noqa: E402
from worker import backlog, classify, flowmap, ledger, provenance, split, tier, transitions, workflow_guard  # noqa: E402

_ACTIVE_STATUSES = frozenset({"open", "in progress", "proposed", "escalated"})
PROVENANCE_CUTOVER = "2026-12-16T04:18:07Z"
MIGRATED_AUTOMATED_PREFIXES = ("worker-", "generator", "drain-script", "pr-sync")
PENDING_OWNER_GUARD_PREFIXES = ("tier-", "experiment")


def _event_actor_tier(worker):
    w = str(worker or "")
    if w.startswith(MIGRATED_AUTOMATED_PREFIXES):
        return "migrated_automated"
    if w.startswith(PENDING_OWNER_GUARD_PREFIXES):
        return "pending_owner_guard"
    return "interactive_or_shift"


def _parse_ts(t):
    if not t:
        return 0.0
    s = str(t).strip()
    if len(s) == 10 and s[4] == "-" and s[7] == "-":
        s = s + "T00:00:00+00:00"
    elif s.endswith("Z"):
        s = s[:-1] + "+00:00"
    try:
        return dt.datetime.fromisoformat(s).timestamp()
    except ValueError:
        return 0.0


def _git_show_first(repo, refs, rel_path):
    if not repo:
        return None
    for ref in refs:
        try:
            r = subprocess.run(["git", "-C", repo, "show", f"{ref}:{rel_path}"],
                               check=False, capture_output=True, text=True)
            if r.returncode == 0:
                return r.stdout
        except OSError:
            return None
    return None


def load_queue(repo):
    """Load queue JSON from pilot ref (or working tree fallback), returning {'items': []} if unavailable."""
    raw = _git_show_first(
        repo,
        ("pilot/lgn-20261115", "refs/remotes/origin/pilot/lgn-20261115", "origin/pilot/lgn-20261115"),
        "audit/2026-11-17/queue.json",
    )
    if raw:
        try:
            data = json.loads(raw)
            if isinstance(data, dict):
                return data
        except ValueError:
            pass
    if repo:
        p = os.path.join(repo, "audit/2026-11-17/queue.json")
        if os.path.isfile(p):
            try:
                with open(p, encoding="utf-8") as fh:
                    data = json.load(fh)
                if isinstance(data, dict):
                    return data
            except (OSError, ValueError):
                pass
    return {"items": []}


def load_calls(repo):
    """Load ledger/calls.jsonl from worker-runs ref, returning [] if unavailable."""
    raw = _git_show_first(
        repo,
        ("worker-runs", "refs/remotes/origin/worker-runs", "origin/worker-runs"),
        "ledger/calls.jsonl",
    )
    if not raw:
        return []
    out = []
    for line in raw.splitlines():
        if line.strip():
            try:
                out.append(json.loads(line))
            except ValueError:
                pass
    return out


def _query_store(db):
    if db is None:
        return {"available": False, "loops": [], "actors_72h": 0}
    own = False
    con = db
    if isinstance(db, str):
        if not os.path.isfile(db):
            return {"available": False, "loops": [], "actors_72h": 0}
        con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
        own = True
    try:
        loops = [{"loop": r[0], "status": r[1], "value": r[2]}
                 for r in con.execute("select loop, status, value from loop_health order by loop").fetchall()]
        actors_72h = con.execute("select count(*) from actor_measure where window='72h'").fetchone()[0]
        return {"available": True, "loops": loops, "actors_72h": actors_72h}
    except sqlite3.Error:
        return {"available": False, "loops": [], "actors_72h": 0}
    finally:
        if own:
            con.close()


def audit(queue, calls, repo=None, db=None, now=None, recent_since=None, slots_map=None, caps_map=None, provenance_cutover=None):
    """Run deterministic cross-stage invariant checks over queue, calls, routing slots, and store."""
    items = (queue or {}).get("items") or []
    calls = calls or []
    q_obj = {"items": items}

    # 1. split <-> tier alignment (S1-F001 / S1-02)
    prompt_has_guidance = "merge without a person" in split.PROMPT.lower()
    active_code = 0
    missing_lane, lane_mismatch, owner_only_in_auto = [], [], []
    for it in items:
        if it.get("status") not in _ACTIVE_STATUSES:
            continue
        code = it.get("code")
        if not isinstance(code, dict):
            continue
        active_code += 1
        paths = list(code.get("files") or []) + ([code["test"]] if code.get("test") else [])
        want = "auto" if (paths and all(tier.merge_allowed(p) for p in paths)) else "owner"
        lane = code.get("lane")
        if lane is None:
            missing_lane.append(it["id"])
        elif lane != want:
            lane_mismatch.append({"id": it["id"], "got": lane, "want": want})
        if lane == "auto" and any(workflow_guard.needs_owner(p) for p in paths):
            owner_only_in_auto.append(it["id"])
    split_tier = {
        "ok": bool(prompt_has_guidance and not lane_mismatch and not owner_only_in_auto),
        "prompt_has_guidance": prompt_has_guidance,
        "active_code_items": active_code,
        "missing_lane": missing_lane,
        "lane_mismatch": lane_mismatch,
        "owner_only_in_auto": owner_only_in_auto,
    }

    # 2. classify <-> backlog alignment (S1-F003 / S1-F004)
    L = backlog.lanes(q_obj, now=now)
    schema_aligned = set(split.SPLITTABLE) <= set(classify.TYPES) and set(split.NOT_NOW) <= set(classify.TYPES)
    unknown_work_types, not_now_in_splitter, owner_wait_orphans = [], [], []
    untyped_open = 0
    for it in items:
        iid = it["id"]
        st = it.get("status")
        wt = it.get("work_types") if it.get("work_types") is not None else it.get("work_type")
        if st == "open":
            if not wt:
                untyped_open += 1
            elif isinstance(wt, dict):
                for k in sorted(wt):
                    if k not in classify.TYPES:
                        unknown_work_types.append([iid, k])
                top = split.top_type(dict(it, work_types=wt))   # an unbacked NOT_NOW label is set aside, as the splitter does (#1037)
                if top in split.NOT_NOW and L.get(iid, {}).get("lane") == "splitter":
                    not_now_in_splitter.append(iid)
        if st == "waiting on the owner" and L.get(iid, {}).get("lane") == "orphan":
            owner_wait_orphans.append(iid)
    cb_contradictions = (
        [{"kind": "unknown_work_type", "id": iid, "type": k} for iid, k in unknown_work_types]
        + [{"kind": "not_now_in_splitter", "id": iid} for iid in not_now_in_splitter]
        + [{"kind": "owner_wait_orphan", "id": iid} for iid in owner_wait_orphans]
    )
    lane_counts = dict(sorted(Counter(v.get("lane") for v in L.values()).items()))
    classify_backlog = {
        "ok": bool(schema_aligned and not cb_contradictions),
        "schema_aligned": schema_aligned,
        "unknown_work_types": unknown_work_types,
        "not_now_in_splitter": not_now_in_splitter,
        "owner_wait_orphans": owner_wait_orphans,
        "contradictions": cb_contradictions,
        "orphans_total": sum(1 for v in L.values() if v.get("lane") == "orphan"),
        "stale_total": sum(1 for v in L.values() if v.get("stale")),
        "untyped_open": untyped_open,
        "lane_counts": lane_counts,
    }

    # 3. co-writing touch piles (S1-F013)
    active_by = {it["id"]: it for it in items if it.get("status") in ("open", "in progress")}
    by_touch = defaultdict(list)
    for iid, it in active_by.items():
        seen_t = set()
        for t in it.get("touches") or []:
            ts = str(t)
            if ts not in seen_t:
                seen_t.add(ts)
                by_touch[ts].append(iid)
    unblocked_piles, concurrent_ip = [], []
    for path, ids in by_touch.items():
        if len(ids) >= 2:
            has_unblocked = False
            for a in range(len(ids)):
                for b in range(a + 1, len(ids)):
                    ia, ib = active_by[ids[a]], active_by[ids[b]]
                    if ids[a] not in (ib.get("blocked_by") or []) and ids[b] not in (ia.get("blocked_by") or []):
                        has_unblocked = True
                        break
                if has_unblocked:
                    break
            if has_unblocked:
                unblocked_piles.append((path, len(ids), sorted(ids)[:5]))
        in_prog = [iid for iid in ids if active_by[iid].get("status") == "in progress"]
        if len(in_prog) >= 2:
            concurrent_ip.append({"path": path, "items": sorted(in_prog)})
    unblocked_piles.sort(key=lambda x: (-x[1], x[0]))
    touch_piles = {
        "ok": not concurrent_ip,
        "pile_count": len(unblocked_piles),
        "max_pile_size": max((n for _, n, _ in unblocked_piles), default=0),
        "top_piles": [[p, n, s] for p, n, s in unblocked_piles[:5]],
        "concurrent_in_progress": concurrent_ip,
    }

    # 4. slots <-> ledger CAPS agreement
    s_map = slots.SLOTS if slots_map is None else slots_map
    c_map = ledger.CAPS if caps_map is None else caps_map
    slot_pools = {p for lst in s_map.values() for p, _ in lst}
    missing_caps = sorted(slot_pools - set(c_map))
    empty_slots = sorted(s for s, v in s_map.items() if not v)
    slots_ledger = {
        "ok": bool(not missing_caps and not empty_slots),
        "missing_caps": missing_caps,
        "empty_slots": empty_slots,
        "slot_count": len(s_map),
        "pool_count": len(slot_pools),
    }

    # 5. event spine completeness (S1-05 + post-cutover automated provenance gate)
    valid_states = set(transitions.STATES)
    ev_timestamps = [_parse_ts(ev.get("at")) for it in items for ev in (it.get("runs") or []) if ev.get("at")]
    max_ev_ts = max(ev_timestamps, default=0.0)
    rec_cut = _parse_ts(recent_since) if recent_since else (max_ev_ts - 7.0 * 86400.0 if max_ev_ts > 0 else 0.0)
    cut_label = provenance_cutover or PROVENANCE_CUTOVER
    cut_ts = _parse_ts(cut_label)
    total_events = missing_ft = missing_rid = recent_events = rec_missing_ft = rec_missing_rid = 0
    post_cutover_events = post_cutover_missing_ft = post_cutover_guard_pending_ft = 0
    post_cutover_migrated_missing_rid = post_cutover_guard_pending_rid = 0
    rec_missing_by_tier = defaultdict(lambda: {"events": 0, "missing_from_to": 0, "missing_run_id": 0})
    invalid_states = []
    for it in items:
        for ev in it.get("runs") or []:
            total_events += 1
            w = str(ev.get("worker") or "")
            tier_cls = _event_actor_tier(w)
            has_ft = ("from" in ev and "to" in ev)
            if not has_ft:
                missing_ft += 1
            rid = flowmap.event_run_id(w)
            if not rid:
                missing_rid += 1
            for side in ("from", "to"):
                if side in ev and ev[side] is not None and ev[side] not in valid_states:
                    invalid_states.append({"id": it["id"], "field": side, "value": ev[side]})
            ev_ts = _parse_ts(ev.get("at"))
            if rec_cut > 0 and ev_ts >= rec_cut:
                recent_events += 1
                rec_missing_by_tier[tier_cls]["events"] += 1
                if not has_ft:
                    rec_missing_ft += 1
                    rec_missing_by_tier[tier_cls]["missing_from_to"] += 1
                if not rid:
                    rec_missing_rid += 1
                    rec_missing_by_tier[tier_cls]["missing_run_id"] += 1
            if cut_ts > 0 and ev_ts >= cut_ts:
                post_cutover_events += 1
                if not has_ft:
                    if w.startswith("tier-"):
                        post_cutover_guard_pending_ft += 1
                    else:
                        post_cutover_missing_ft += 1
                if not rid:
                    if tier_cls == "migrated_automated":
                        post_cutover_migrated_missing_rid += 1
                    elif tier_cls == "pending_owner_guard":
                        post_cutover_guard_pending_rid += 1
    event_spine = {
        "ok": bool(not invalid_states and post_cutover_missing_ft == 0 and post_cutover_migrated_missing_rid == 0),
        "provenance_cutover": cut_label,
        "total_events": total_events,
        "missing_from_to": missing_ft,
        "missing_run_id": missing_rid,
        "invalid_states": invalid_states,
        "recent_events": recent_events,
        "recent_missing_from_to": rec_missing_ft,
        "recent_missing_run_id": rec_missing_rid,
        "recent_missing_by_tier": {k: dict(v) for k, v in sorted(rec_missing_by_tier.items())},
        "post_cutover_events": post_cutover_events,
        "post_cutover_missing_from_to": post_cutover_missing_ft,
        "post_cutover_migrated_missing_run_id": post_cutover_migrated_missing_rid,
        "post_cutover_guard_pending_from_to": post_cutover_guard_pending_ft,
        "post_cutover_guard_pending_run_id": post_cutover_guard_pending_rid,
    }

    # 6. live 72h pool health + failed->failed loop triage
    max_call_ts = max((_parse_ts(c.get("t")) for c in calls if c.get("t")), default=0.0)
    cut_72h = max_call_ts - 72.0 * 3600.0
    since_72h = dt.datetime.fromtimestamp(cut_72h, tz=dt.timezone.utc).strftime("%Y-%m-%d") if max_call_ts > 0 else None
    calls_72h = [c for c in calls if _parse_ts(c.get("t")) >= cut_72h] if max_call_ts > 0 else []
    pool_stats = defaultdict(lambda: [0, 0])
    for c in calls_72h:
        p = str(c.get("engine") or "")
        if p:
            pool_stats[p][0] += 1
            if c.get("ok"):
                pool_stats[p][1] += 1
    degraded_pools = []
    for p, (n, ok_n) in sorted(pool_stats.items()):
        if n >= 5 and (ok_n / n) < 0.50:
            degraded_pools.append({"pool": p, "calls": n, "ok": ok_n, "ok_rate": round(ok_n / n, 3)})
    tg_all = provenance.triage_loops(q_obj, calls)
    tg_72 = provenance.triage_loops(q_obj, calls, since=since_72h) if since_72h else tg_all
    pool_health = {
        "ok": bool(not degraded_pools and tg_72["total_pairs"] == 0),
        "calls_total": len(calls),
        "calls_72h": len(calls_72h),
        "failed_to_failed_all": tg_all["total_pairs"],
        "failed_to_failed_72h": tg_72["total_pairs"],
        "degraded_pools": degraded_pools,
    }
    if db is not None:
        st_info = _query_store(db)
        pool_health["store_loops"] = st_info["loops"]
        pool_health["store_actors_72h"] = st_info["actors_72h"]

    contradictions_total = (
        len(lane_mismatch)
        + len(owner_only_in_auto)
        + (0 if prompt_has_guidance else 1)
        + len(cb_contradictions)
        + (0 if schema_aligned else 1)
        + len(concurrent_ip)
        + len(missing_caps)
        + len(empty_slots)
        + len(invalid_states)
        + post_cutover_missing_ft
        + post_cutover_migrated_missing_rid
    )
    status = "contradiction" if contradictions_total > 0 else ("degraded" if not pool_health["ok"] else "ok")
    return {
        "status": status,
        "contradictions_total": contradictions_total,
        "checks": {
            "split_tier": split_tier,
            "classify_backlog": classify_backlog,
            "touch_piles": touch_piles,
            "slots_ledger": slots_ledger,
            "event_spine": event_spine,
            "pool_health": pool_health,
        },
    }


def planted_contradiction_check():
    """Verify audit() catches 4 synthetic cross-stage contradictions with zero global monkeypatching."""
    cases = []

    q1 = {"items": [{
        "id": "C1", "status": "open", "kind": "fix",
        "code": {"files": ["worker/tier.py"], "test": "worker/test_worker.py", "lane": "auto"},
    }]}
    r1 = audit(q1, [])
    ok1 = (not r1["checks"]["split_tier"]["ok"]) and ("C1" in r1["checks"]["split_tier"]["owner_only_in_auto"])
    cases.append({"case": "split_tier_mismatch", "caught": ok1, "contradictions": r1["contradictions_total"]})

    q2 = {"items": [
        {"id": "C2", "status": "open", "work_types": {"bogus_type": 0.95}},
        {"id": "C3", "status": "waiting on the owner", "next": "still ambiguous"},
    ]}
    r2 = audit(q2, [])
    cb2 = r2["checks"]["classify_backlog"]
    ok2 = (not cb2["ok"]) and (["C2", "bogus_type"] in cb2["unknown_work_types"]) and ("C3" in cb2["owner_wait_orphans"])
    cases.append({"case": "classify_backlog_contradiction", "caught": ok2, "contradictions": r2["contradictions_total"]})

    r3 = audit({"items": []}, [], slots_map={"coder": [("ghost_pool", "m1")]}, caps_map={"openrouter": 100})
    sl3 = r3["checks"]["slots_ledger"]
    ok3 = (not sl3["ok"]) and ("ghost_pool" in sl3["missing_caps"])
    cases.append({"case": "slots_ledger_missing_cap", "caught": ok3, "contradictions": r3["contradictions_total"]})

    q4 = {"items": [{"id": "C4", "status": "done", "runs": [
        {"at": "2099-01-01T00:00:00Z", "worker": "drain-script", "outcome": "decide_done", "result": "closed"},
    ]}]}
    r4 = audit(q4, [])
    es4 = r4["checks"]["event_spine"]
    ok4 = (not es4["ok"]) and es4["post_cutover_missing_from_to"] == 1 and es4["post_cutover_migrated_missing_run_id"] == 1
    cases.append({"case": "event_spine_provenance_gap", "caught": ok4, "contradictions": r4["contradictions_total"]})

    caught = sum(1 for c in cases if c["caught"])
    return {"caught": caught, "total": len(cases), "passed": caught == len(cases), "cases": cases}


def format_one_liner(report):
    """Single compact line (<= 180 UTF-8 bytes) for shift_brief.py."""
    c = report["checks"]
    tp, ph = c["touch_piles"], c["pool_health"]
    deg = ",".join(d["pool"] for d in ph["degraded_pools"])
    s = (f"Spine: {report['status']} contra={report['contradictions_total']} "
         f"piles={tp['pile_count']}(max {tp['max_pile_size']}) "
         f"f2f72h={ph['failed_to_failed_72h']} calls72h={ph['calls_72h']}")
    if deg and len((s + " deg=" + deg).encode("utf-8")) <= 180:
        s += " deg=" + deg
    b = s.encode("utf-8")
    if len(b) <= 180:
        return s
    return b[:177].decode("utf-8", errors="ignore") + "..."


def format_brief(report, max_bytes=2048):
    """Compact multi-line summary (<= max_bytes UTF-8) for graph_q.py spine."""
    c = report["checks"]
    st, cb, tp, sl, es, ph = (
        c["split_tier"], c["classify_backlog"], c["touch_piles"],
        c["slots_ledger"], c["event_spine"], c["pool_health"],
    )
    lines = [
        f"Spine status: {report['status']} (contradictions={report['contradictions_total']})",
        f"- split_tier: ok={st['ok']} prompt={st['prompt_has_guidance']} code={st['active_code_items']} "
        f"missing_lane={len(st['missing_lane'])} mismatch={len(st['lane_mismatch'])} auto_owner={len(st['owner_only_in_auto'])}",
        f"- classify_backlog: ok={cb['ok']} aligned={cb['schema_aligned']} contra={len(cb['contradictions'])} "
        f"orphans={cb['orphans_total']} stale={cb['stale_total']} untyped_open={cb['untyped_open']}",
        f"- touch_piles: ok={tp['ok']} unblocked_piles={tp['pile_count']} max={tp['max_pile_size']} "
        f"concurrent_ip={len(tp['concurrent_in_progress'])}",
        f"- slots_ledger: ok={sl['ok']} slots={sl['slot_count']} pools={sl['pool_count']} "
        f"missing_caps={sl['missing_caps']} empty_slots={sl['empty_slots']}",
        f"- event_spine: ok={es['ok']} events={es['total_events']} missing_ft={es['missing_from_to']} "
        f"missing_rid={es['missing_run_id']} post_ft={es['post_cutover_missing_from_to']} post_rid={es['post_cutover_migrated_missing_run_id']}",
        f"- pool_health: ok={ph['ok']} calls={ph['calls_total']} calls_72h={ph['calls_72h']} "
        f"f2f_all={ph['failed_to_failed_all']} f2f_72h={ph['failed_to_failed_72h']} "
        f"degraded={[d['pool'] for d in ph['degraded_pools']]}",
    ]
    if tp["top_piles"]:
        p0, n0, s0 = tp["top_piles"][0]
        lines.append(f"Top touch pile: {p0} ({n0} items: {', '.join(s0)})")
    if cb["contradictions"]:
        lines.append(f"Classify contradictions sample: {cb['contradictions'][:3]}")
    out = []
    for ln in lines:
        cand = "\n".join(out + [ln])
        if len(cand.encode("utf-8")) <= max_bytes:
            out.append(ln)
    if not out:
        return lines[0].encode("utf-8")[:max_bytes].decode("utf-8", errors="ignore")
    return "\n".join(out)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Cross-stage spine checker")
    ap.add_argument("--repo", default=_ROOT)
    ap.add_argument("--queue")
    ap.add_argument("--calls")
    ap.add_argument("--db")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--self-test", action="store_true")
    a = ap.parse_args(argv)
    if a.self_test:
        res = planted_contradiction_check()
        print(json.dumps(res, indent=1))
        return 0 if res["passed"] else 1
    if a.queue:
        with open(a.queue, encoding="utf-8") as fq:
            q = json.load(fq)
    else:
        q = load_queue(a.repo)
    if a.calls:
        calls = []
        with open(a.calls, encoding="utf-8") as fc:
            for line in fc:
                if line.strip():
                    try:
                        calls.append(json.loads(line))
                    except ValueError:
                        pass
    else:
        calls = load_calls(a.repo)
    rep = audit(q, calls, repo=a.repo, db=a.db)
    print(json.dumps(rep, indent=1) if a.json else format_brief(rep))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
