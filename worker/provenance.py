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
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from router import selector, slots  # noqa: E402
from worker import flowmap  # noqa: E402

_PR_RE = re.compile(r"#(\d+)\b")
_SHA_RE = re.compile(r"\bas ([0-9a-f]{7,40})\b")
_SUP_RE = re.compile(r"(?:^|\W)(?:superseded\s+by\b|superseded:)", re.I)
_NULL_RE = re.compile(r"\b(?:null result|recorded null|closed without a card)\b|\bnull:\s", re.I)
_DIRECT_PASS = frozenset({"merged", "done"})
_PR_CONFIRM = frozenset({"confirm", "merged"})
_PR_REJECT = frozenset({"redo", "resplit", "decide_open", "park", "failed", "pr"})
_HELPER_SLOTS = frozenset({"claim_checker", "decider", "relevance"})


def classify_closure(item):
    """Classify a queue item closure: verified | achieved | admin_drained | superseded | null_result | open. 'achieved' is a goal
    closed because its sub-items did the work (worker/split.py): the sub-items carry the verified credit, not the goal."""
    if not item or item.get("status") != "done":
        return "open"
    runs = item.get("runs") or []
    ends = [r for r in runs if r.get("to") == "done" or r.get("outcome") in ("merged", "solved", "confirm", "decide_done", "done", "achieved")]
    last = ends[-1] if ends else (runs[-1] if runs else {})
    if last.get("outcome") == "achieved":
        return "achieved"
    w = str(last.get("worker") or "")
    txt = " ".join(str(x or "") for x in (item.get("where"), last.get("result"), last.get("reason")))
    if w.startswith("drain-script") or "closed by rule:" in txt.lower():
        return "admin_drained"
    if _SUP_RE.search(txt):
        return "superseded"
    if _NULL_RE.search(txt):
        return "null_result"
    return "verified"


def classify_worker_runs(queue):
    """Classify each worker-* run on queue items with technical_output vs strict verified_pass."""
    out = {}
    for item in (queue or {}).get("items") or []:
        iid = str(item.get("id") or "")
        closure_cls = classify_closure(item)
        runs = item.get("runs") or []
        spans = {}
        order = []
        for idx, ev in enumerate(runs):
            w = str(ev.get("worker") or "")
            if not w.startswith("worker-"):
                continue
            rid = flowmap.event_run_id(w)
            if not rid:
                continue
            if rid not in spans:
                spans[rid] = {"first": idx, "last": idx, "evs": [ev]}
                order.append(rid)
            else:
                spans[rid]["last"] = idx
                spans[rid]["evs"].append(ev)
        for rid in order:
            sp = spans[rid]
            evs = sp["evs"]
            outs = [e.get("outcome") for e in evs if e.get("outcome") and e.get("outcome") != "claim"]
            w_out = outs[-1] if outs else "claim_only"
            tech = w_out in ("pr", "merged", "done")
            arm = next((e.get("arm") for e in evs if e.get("arm") is not None), None)
            chosen = next((e.get("chosen") for e in evs if e.get("chosen") is not None), None)
            vpass, vkind = False, w_out
            if w_out in _DIRECT_PASS:
                vpass, vkind = True, w_out
            elif w_out == "pr":
                vpass, vkind = False, "unconfirmed_pr"
                for nxt in runs[sp["last"] + 1:]:
                    o2 = nxt.get("outcome")
                    if o2 in _PR_CONFIRM:
                        vpass, vkind = True, ("confirmed" if o2 == "confirm" else "merged")
                        break
                    if o2 == "decide_done":
                        w2 = str(nxt.get("worker") or "")
                        r2 = str(nxt.get("result") or nxt.get("reason") or "").lower()
                        if w2.startswith("drain-script") or "closed by rule:" in r2:
                            vpass, vkind = False, "admin_drained"
                        else:
                            vpass, vkind = True, "decide_done"
                        break
                    if o2 in _PR_REJECT:
                        vpass, vkind = False, ("superseded_pr" if o2 == "pr" else o2)
                        break
                else:
                    later_pr = any(r.get("outcome") in ("pr", "merged") for r in runs[sp["last"] + 1:])
                    if not later_pr and closure_cls == "verified" and "merged" in str(item.get("where") or "").lower():
                        vpass, vkind = True, "where_merged"
            if rid not in out or w_out != "claim_only":
                out[rid] = {
                    "item_id": iid,
                    "worker_outcome": w_out,
                    "technical_output": tech,
                    "verified_pass": vpass,
                    "verification_kind": vkind,
                    "closure_class": closure_cls,
                    "arm": arm,
                    "chosen": chosen,
                }
    return out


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


def _infer_research_slot(call, run_calls, reader_set):
    ordered = [c for _, c in sorted(enumerate(run_calls), key=lambda ic: (_parse_ts(ic[1].get("t")), ic[0]))]
    cf_ok_idx = next((i for i, c in enumerate(ordered) if c.get("engine") == "cloudflare" and c.get("ok")), None)
    nv_pm = ("nvidia", "nvidia/nemotron-3-ultra-550b-a55b")
    nv_after_cf = [c for c in (ordered[cf_ok_idx + 1:] if cf_ok_idx is not None else [])
                   if (c.get("engine"), c.get("model")) == nv_pm]
    nv_ok_after_cf = sum(1 for c in nv_after_cf if c.get("ok"))
    prior_reader = False
    post_reader_decider = False
    prior_cf_ok = False
    prior_nv_ok = False
    for i, c in enumerate(ordered):
        cur_pm = (c.get("engine"), c.get("model"))
        if c is call or (c.get("t") == call.get("t") and cur_pm == (call.get("engine"), call.get("model")) and i == next((j for j, x in enumerate(ordered) if x == call), -1)):
            if cur_pm == nv_pm:
                if post_reader_decider:
                    return "claim_checker"
                if prior_cf_ok and (prior_nv_ok or nv_ok_after_cf >= 2 or len(nv_after_cf) >= 3):
                    return "claim_checker"
            return "reader"
        if cur_pm[1] == "perplexity/pplx-decider-v1.3:free" and prior_reader:
            post_reader_decider = True
        if cur_pm in reader_set:
            prior_reader = True
            if cur_pm[0] == "cloudflare" and c.get("ok"):
                prior_cf_ok = True
            if cur_pm == nv_pm and c.get("ok"):
                prior_nv_ok = True
    return "reader"


def infer_slot(call, run_calls, item_id=""):
    """Infer slots.SLOTS role (or claim_checker) for a ledger call using explicit slot, run order, and item prefix."""
    if call.get("slot"):
        return str(call["slot"])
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
            return _infer_research_slot(call, run_calls, reader_set)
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


def attribute_run_calls(run_calls, run_info, item_id=""):
    """Assign per-call slot, parse_ok, strict verified credit, and ambiguity across a run's calls."""
    ordered = sorted(range(len(run_calls)), key=lambda idx: (_parse_ts(run_calls[idx].get("t")), idx))
    iid = item_id or (run_info or {}).get("item_id") or ""
    per_idx = {}
    by_slot = defaultdict(list)
    for idx in ordered:
        c = run_calls[idx]
        slot = infer_slot(c, run_calls, iid)
        api_ok = bool(c.get("ok"))
        parse_ok = c.get("parse_ok")
        entry = {"slot": slot, "api_ok": api_ok, "parse_ok": parse_ok, "credit": False, "ambiguous": False}
        per_idx[idx] = entry
        by_slot[slot].append(idx)
    if run_info and run_info.get("verified_pass"):
        arm = run_info.get("arm")
        chosen = run_info.get("chosen")
        for slot, idxs in by_slot.items():
            if slot in _HELPER_SLOTS:
                continue
            usable = [i for i in idxs if per_idx[i]["api_ok"] and per_idx[i]["parse_ok"] is not False]
            if not usable:
                continue
            if slot == "coder":
                if len(usable) == 1:
                    per_idx[usable[0]]["credit"] = True
                elif chosen == "first":
                    per_idx[usable[0]]["credit"] = True
                elif chosen == "second":
                    per_idx[usable[-1]]["credit"] = True
                elif len({(run_calls[i].get("engine"), run_calls[i].get("model")) for i in usable}) == 1 or arm == "one":
                    per_idx[usable[-1]]["credit"] = True
                else:
                    for i in usable:
                        per_idx[i]["ambiguous"] = True
            elif slot == "code_reviewer" and chosen == "first" and len(usable) >= 2:
                per_idx[usable[0]]["credit"] = True
            else:
                per_idx[usable[-1]]["credit"] = True
    return [per_idx[i] for i in range(len(run_calls))]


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
    """Trace recorded queue, ledger, PR/merge and store links; not proof of causality.

    unjoined_worker_runs means no uniquely associated rows, which can include
    shared rows, not necessarily missing calls.
    """
    item = next((it for it in (queue or {}).get("items") or [] if it.get("id") == item_id), None)
    if not item:
        return {"item_id": item_id, "found": False, "breaks": ["item_missing"]}
    run_cls = classify_worker_runs(queue)
    closure_cls = classify_closure(item)
    associated, _ = flowmap.associate(queue, calls)
    by_writer = defaultdict(list)
    for c in associated.get(item_id, []):
        key = (flowmap.call_run_id(c.get("run")), str(c.get("run") or "").split("-", 1)[0])
        by_writer[key].append(c)
    # Prefer outcome events; when only a claim exists, the association is still
    # recorded on that event, not treated as evidence of successful completion.
    outcome_keys = {(flowmap.event_run_id(ev.get("worker")), kind)
                    for ev in item.get("runs") or [] if ev.get("outcome") != "claim"
                    for kind, fits in flowmap.WRITERS.items()
                    if fits(flowmap.actor(ev.get("worker")), item, ev.get("outcome"))}
    runs_out, prs, shas, breaks = [], [], [], []
    seen_writer_keys = set()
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
        # A numeric run may contain several jobs. Worker verification cannot
        # confer credit on a different prefix or a different item.
        rinfo = run_cls.get(rid) if rid and worker.startswith("worker-") else None
        if rinfo and rinfo.get("item_id") != item_id:
            rinfo = None
        for kind, fits in flowmap.WRITERS.items():
            key = (rid, kind)
            if (not rid or key in seen_writer_keys or
                    not fits(flowmap.actor(worker), item, out) or
                    (out == "claim" and key in outcome_keys)):
                continue
            seen_writer_keys.add(key)
            cs = by_writer.get(key, [])
            if kind == "worker" and out != "claim" and not cs:
                unjoined_workers += 1
            attrs = attribute_run_calls(cs, rinfo if kind == "worker" else None, item_id)
            for c, attr in zip(cs, attrs):
                if "slot" not in c or ("pr" not in c and "parse_ok" not in c):
                    any_call_missing_meta = True
                u = c.get("usage") if isinstance(c.get("usage"), dict) else {}
                joined.append({
                    "slot": attr["slot"],
                    "engine": c.get("engine"),
                    "model": c.get("model"),
                    "class": classify_call(c),
                    "parse_ok": attr["parse_ok"],
                    "credit": attr["credit"],
                    "ambiguous": attr["ambiguous"],
                    "status": c.get("status"),
                    "latency_s": c.get("latency_s"),
                    "tokens": flowmap.call_tokens(c),
                    "tokens_known": flowmap.known_tokens(c) is not None,
                    "ledger_prefix": kind,
                    "usd": float(u.get("cost") or 0.0) if u else 0.0,
                })
        runs_out.append({"at": ev.get("at"), "worker": worker, "run_id": rid, "outcome": out,
                         "run_classification": rinfo, "prs": ev_prs, "calls": joined})
    store_info = _store_links(db, item_id, prs, item.get("touches") or [])
    if item.get("status") == "done" and closure_cls not in ("admin_drained", "superseded", "null_result") and not item.get("where"):
        breaks.append("missing_where_on_done")
    if unjoined_workers:
        breaks.append("unjoined_worker_runs")
    if any_call_missing_meta:
        breaks.append("missing_slot_or_pr_on_call")
    if any(a == "failed" and b == "failed" for a, b in zip(outs_seq, outs_seq[1:])):
        breaks.append("failed_to_failed_loop")
    if (item.get("status") == "done" and closure_cls not in ("admin_drained", "superseded", "null_result")
            and store_info["available"] and not (store_info["edges"] or store_info["contributions"])):
        breaks.append("missing_store_lineage_or_contribution")
    return {
        "item_id": item_id,
        "found": True,
        "status": item.get("status"),
        "closure_class": closure_cls,
        "origin": item.get("origin"),
        "touches": item.get("touches") or [],
        "where": item.get("where"),
        "prs": prs,
        "merge_shas": shas,
        "runs": runs_out,
        "call_attribution": flowmap.ATTRIBUTION,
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
    """Build JSON-serializable outcomes dict per (slot, pool:model) from strict verified_pass attribution."""
    rid_info = classify_worker_runs(queue)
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
        attrs = attribute_run_calls(cs, info, info["item_id"])
        for c, attr in zip(cs, attrs):
            pool, model = c.get("engine"), c.get("model")
            if not (pool and model):
                continue
            slot = attr["slot"]
            if slot not in slots.SLOTS or attr["ambiguous"]:
                continue
            u = c.get("usage") if isinstance(c.get("usage"), dict) else {}
            ok = bool(attr["credit"])
            api_ok = bool(attr["api_ok"] and attr["parse_ok"] is not False)
            selector.update_outcome(
                raw_out, slot, pool, model, ok, decay=decay,
                api_ok=api_ok,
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
