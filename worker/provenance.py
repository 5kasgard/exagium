"""Causal provenance, failed->failed loop triage, and live selector outcome builder (S1-06 / S1-10)."""
import argparse
from collections import Counter, defaultdict
import datetime as dt
import json
import os
import re
import sqlite3
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
for _p in (_ROOT, _HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import flowmap  # noqa: E402
from router import selector, slots  # noqa: E402

_PR_RE = re.compile(r"#(\d+)\b")
_SHA_RE = re.compile(r"\bas ([0-9a-f]{7,40})\b")
_PASS_OUTCOMES = frozenset({"pr", "merged", "done"})


def classify_call(call):
    """Classify a calls.jsonl record by transport/HTTP outcome."""
    if call.get("ok"):
        return "ok"
    st = call.get("status")
    if st == 403:
        return "http_403"
    if st == 429:
        return "rate_limit_429"
    if st == 0:
        return "timeout_status_0"
    if isinstance(st, int) and 500 <= st < 600:
        return "http_5xx"
    return "other_error"


def infer_slot(call, run_calls, item_id=""):
    """Infer slots.SLOTS role for a ledger call using run context and item prefix."""
    pm = (call.get("engine"), call.get("model"))
    if pm[1] == "perplexity/pplx-decider-v1.3:free":
        return "decider"
    if pm[1] == "nvidia/nemotron-3.5-super-vl:free":
        return "reviewer"
    reader_set = set(slots.SLOTS["reader"])
    coder_set = set(slots.SLOTS["coder"])
    crev_set = set(slots.SLOTS["code_reviewer"])
    drafter_set = set(slots.SLOTS["drafter"])
    rev_set = set(slots.SLOTS["reviewer"])
    has_decider = any(c.get("model") == "perplexity/pplx-decider-v1.3:free" for c in run_calls)
    if has_decider or str(item_id or "").startswith("R"):
        if pm in reader_set:
            return "reader"
    has_coder = any((c.get("engine"), c.get("model")) in coder_set for c in run_calls)
    has_crev = any((c.get("engine"), c.get("model")) in crev_set for c in run_calls)
    if has_coder or (pm in coder_set and not any((c.get("engine"), c.get("model")) in drafter_set - coder_set for c in run_calls)):
        if pm in coder_set:
            return "coder"
        if pm in crev_set:
            return "code_reviewer"
    if has_crev and pm in crev_set:
        return "code_reviewer"
    for name, sset in (("drafter", drafter_set), ("reviewer", rev_set), ("reader", reader_set),
                       ("coder", coder_set), ("code_reviewer", crev_set)):
        if pm in sset:
            return name
    return "unknown"


def _parse_ts(t):
    if not t:
        return 0.0
    s = str(t).strip()
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    try:
        return dt.datetime.fromisoformat(s).timestamp()
    except ValueError:
        return 0.0


def _by_run_id(calls):
    by_rid = defaultdict(list)
    for row in calls or []:
        rid = flowmap.call_run_id(row.get("run"))
        if rid:
            by_rid[rid].append(row)
    return by_rid


def _store_links(db, item_id, prs, touches):
    if db is None:
        return {"available": False, "edges": [], "contributions": [], "experiments": []}
    own = False
    con = db
    if isinstance(db, str):
        if not os.path.isfile(db):
            return {"available": False, "edges": [], "contributions": [], "experiments": []}
        con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
        own = True
    try:
        targets = [f"item:{item_id}", f"queue:{item_id}"] + [f"pr:{p}" for p in prs]
        edges = []
        for t in targets:
            edges.extend(con.execute("select src, rel, dst from edges where dst=? or src=?", (t, t)).fetchall())
        contribs = []
        for pat in [item_id] + [f"pr:{p}" for p in prs] + list(touches or [])[:3]:
            like = f"%{pat}%"
            for row in con.execute("select id, attribution_source, finished_at from contributions where summary like ? or file like ?", (like, like)):
                if row[0] not in {c["id"] for c in contribs}:
                    contribs.append({"id": row[0], "attribution_source": row[1], "finished_at": row[2]})
        exps = []
        try:
            for t in list(touches or [])[:3]:
                for row in con.execute("select name, run_id, verdict from experiments where why like ? or file like ?", (f"%{t}%", f"%{t}%")).fetchall():
                    exps.append({"name": row[0], "run_id": row[1], "verdict": row[2]})
        except sqlite3.Error:
            pass
        return {"available": True, "edges": [list(e) for e in edges[:12]], "contributions": contribs[:8], "experiments": exps[:8]}
    except sqlite3.Error:
        return {"available": False, "edges": [], "contributions": [], "experiments": []}
    finally:
        if own:
            con.close()


def trace_item(item_id, queue, calls, db=None):
    """End-to-end causal trace of one queue item across queue -> worker calls -> PR/merge -> store/."""
    item = next((it for it in (queue or {}).get("items") or [] if it.get("id") == item_id), None)
    if not item:
        return {"item_id": item_id, "found": False, "breaks": ["item_missing"]}
    by_rid = _by_run_id(calls)
    runs_out, prs, shas, breaks = [], [], [], []
    seen_worker_rids = set()
    outs_seq = []
    any_call_missing_meta = False
    unjoined_workers = 0
    for ev in item.get("runs") or []:
        worker = str(ev.get("worker") or "")
        out = ev.get("outcome")
        if out and out not in flowmap.SKIP_OUTCOMES:
            outs_seq.append(out)
        res_txt = str(ev.get("result") or "")
        ev_prs = _PR_RE.findall(res_txt + " " + str(item.get("where") or ""))
        for p in ev_prs:
            if p not in prs:
                prs.append(p)
        for s in _SHA_RE.findall(res_txt + " " + str(item.get("where") or "")):
            if s not in shas:
                shas.append(s)
        rid = flowmap.event_run_id(worker)
        joined = []
        if rid and rid not in seen_worker_rids and out != "claim":
            seen_worker_rids.add(rid)
            cs = by_rid.get(rid, [])
            if worker.startswith("worker-") and not cs:
                unjoined_workers += 1
            for c in cs:
                if "slot" not in c or "pr" not in c:
                    any_call_missing_meta = True
                u = c.get("usage") if isinstance(c.get("usage"), dict) else {}
                joined.append({
                    "slot": infer_slot(c, cs, item_id),
                    "engine": c.get("engine"),
                    "model": c.get("model"),
                    "class": classify_call(c),
                    "status": c.get("status"),
                    "latency_s": c.get("latency_s"),
                    "tokens": flowmap.call_tokens(c),
                    "usd": float(u.get("cost") or 0.0) if u else 0.0,
                })
        runs_out.append({"at": ev.get("at"), "worker": worker, "run_id": rid, "outcome": out,
                         "prs": ev_prs, "calls": joined})
    store_info = _store_links(db, item_id, prs, item.get("touches") or [])
    if item.get("status") == "done" and not item.get("where"):
        breaks.append("missing_where_on_done")
    if unjoined_workers:
        breaks.append("unjoined_worker_runs")
    if any_call_missing_meta:
        breaks.append("missing_slot_or_pr_on_call")
    if any(a == "failed" and b == "failed" for a, b in zip(outs_seq, outs_seq[1:])):
        breaks.append("failed_to_failed_loop")
    if item.get("status") == "done" and store_info["available"] and not (store_info["edges"] or store_info["contributions"]):
        breaks.append("missing_store_lineage_or_contribution")
    return {
        "item_id": item_id,
        "found": True,
        "status": item.get("status"),
        "origin": item.get("origin"),
        "touches": item.get("touches") or [],
        "where": item.get("where"),
        "prs": prs,
        "merge_shas": shas,
        "runs": runs_out,
        "store": store_info,
        "breaks": breaks,
    }


def triage_loops(queue, calls, since=None):
    """Classify all failed->failed pairs by date and joined call root-cause class."""
    by_rid = _by_run_id(calls)
    by_date, by_cause, recent, items = Counter(), Counter(), [], set()
    total = 0
    for it in (queue or {}).get("items") or []:
        runs = [r for r in (it.get("runs") or []) if r.get("outcome") and r.get("outcome") not in flowmap.SKIP_OUTCOMES]
        for a, b in zip(runs, runs[1:]):
            if a.get("outcome") == "failed" and b.get("outcome") == "failed":
                day = str(b.get("at") or "")[:10]
                if since and day < since:
                    continue
                total += 1
                items.add(it["id"])
                by_date[day] += 1
                cs = []
                for ev in (a, b):
                    rid = flowmap.event_run_id(ev.get("worker"))
                    if rid:
                        cs.extend(by_rid.get(rid, []))
                classes = {classify_call(c) for c in cs}
                if not cs:
                    cause = "no_joined_call"
                elif "http_403" in classes:
                    cause = "http_403"
                elif "timeout_status_0" in classes:
                    cause = "timeout_status_0"
                elif "rate_limit_429" in classes:
                    cause = "rate_limit_429"
                elif "http_5xx" in classes or "other_error" in classes:
                    cause = "other_transport_error"
                else:
                    cause = "edit_or_test_fail"
                by_cause[cause] += 1
                recent.append({"day": day, "id": it["id"], "status": it.get("status"), "cause": cause})
    return {
        "since": since,
        "total_pairs": total,
        "unique_items": len(items),
        "by_cause": dict(by_cause.most_common()),
        "by_date": dict(sorted(by_date.items())),
        "recent": sorted(recent, key=lambda x: (x["day"], x["id"]))[-10:],
    }


def selector_outcomes(queue, calls, decay=0.90):
    """Build JSON-serializable outcomes dict per (slot, pool:model) via decayed causal join."""
    rid_info = {}
    for item in (queue or {}).get("items") or []:
        by_ev_rid = defaultdict(list)
        for ev in item.get("runs") or []:
            rid = flowmap.event_run_id(ev.get("worker"))
            if rid:
                by_ev_rid[rid].append(ev)
        for rid, evs in by_ev_rid.items():
            outs = [e.get("outcome") for e in evs if e.get("outcome") and e.get("outcome") != "claim"]
            vpass = any(o in _PASS_OUTCOMES for o in outs)
            if rid not in rid_info or outs:
                rid_info[rid] = {"item_id": str(item.get("id") or ""), "verified_pass": vpass}
    by_run = defaultdict(list)
    for c in calls or []:
        rn = str(c.get("run") or "")
        if rn.startswith("worker-"):
            by_run[rn].append(c)
    raw_out = {}
    for _, cs in sorted(by_run.items(), key=lambda kv: min(_parse_ts(c.get("t")) for c in kv[1])):
        rid = flowmap.call_run_id(cs[0].get("run"))
        info = rid_info.get(rid) if rid else None
        if not info:
            continue
        for c in cs:
            pool, model = c.get("engine"), c.get("model")
            if not (pool and model):
                continue
            slot = infer_slot(c, cs, info["item_id"])
            if slot not in slots.SLOTS:
                continue
            u = c.get("usage") if isinstance(c.get("usage"), dict) else {}
            ok = bool(c.get("ok")) and bool(info["verified_pass"])
            selector.update_outcome(
                raw_out, slot, pool, model, ok, decay=decay,
                latency_s=c.get("latency_s"),
                usd=u.get("cost"),
                neurons=u.get("neurons"),
                tokens=flowmap.call_tokens(c) or None,
            )
    nested = {}
    for (slot, pool, model), rec in sorted(raw_out.items()):
        nested.setdefault(slot, {})[f"{pool}:{model}"] = {
            k: round(v, 6) if isinstance(v, float) else v for k, v in rec.items()
        }
    return nested


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--queue", required=True)
    p.add_argument("--calls", required=True)
    p.add_argument("--item")
    p.add_argument("--triage", action="store_true")
    p.add_argument("--since")
    p.add_argument("--outcomes-out")
    p.add_argument("--db")
    p.add_argument("--decay", type=float, default=0.90)
    a = p.parse_args(argv)
    with open(a.queue, encoding="utf-8") as fq:
        queue = json.load(fq)
    calls = []
    with open(a.calls, encoding="utf-8") as fc:
        for line in fc:
            if line.strip():
                try:
                    calls.append(json.loads(line))
                except ValueError:
                    pass
    out = {}
    if a.item:
        tr = trace_item(a.item, queue, calls, db=a.db)
        tr_compact = dict(tr, runs=[{"at": r["at"], "outcome": r["outcome"],
                                     "calls": [(c["slot"], c["class"]) for c in r["calls"]]} for r in tr.get("runs", [])[-8:]])
        out["trace"] = tr_compact
    if a.triage or not a.item:
        tg = triage_loops(queue, calls, since=a.since)
        tg_compact = dict(tg, by_date=dict(list(tg["by_date"].items())[-8:]), recent=tg["recent"][-5:])
        out["triage"] = tg_compact
    if a.outcomes_out:
        so = selector_outcomes(queue, calls, decay=a.decay)
        os.makedirs(os.path.dirname(os.path.abspath(a.outcomes_out)), exist_ok=True)
        with open(a.outcomes_out, "w", encoding="utf-8") as fo:
            json.dump(so, fo, indent=1)
        out["outcomes_slots"] = {s: len(v) for s, v in so.items()}
    s = json.dumps(out, separators=(",", ":"))
    if len(s.encode("utf-8")) >= 2048 and "triage" in out:
        out["triage"].pop("recent", None)
        out["triage"].pop("by_date", None)
        s = json.dumps(out, separators=(",", ":"))
    print(s)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
