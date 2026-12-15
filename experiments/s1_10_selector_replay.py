"""Pre-registered S1-10 replay experiment: Thompson Beta/cap-cost selector vs static SLOTS chains."""
import datetime as dt
import json
import math
import os
import random
import subprocess
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from compose.cascade import pareto_front  # noqa: E402
from router import selector as slot_select  # noqa: E402
from router import slots  # noqa: E402
from router.workers.cards import wilson_interval  # noqa: E402
from worker import flowmap  # noqa: E402

SEEDS = list(range(20))
MIN_TOTAL_CALLS = 1000
MIN_JOINED_RUNS = 100
MIN_CODER_ROUNDS = 100
MIN_READER_ROUNDS = 50
MIN_3WAY_ROUNDS = 10
MAX_COST_RATIO = 0.90

PLAN = (
    "Question (queue S1-10, with live S1-06 flowmap check; zero LLM calls): Does router/selector.py:order(slot, "
    "candidates, outcomes, rng) (cascade + Thompson sampling Beta(1+passes, 1+fails) / daily_cap_share) match or "
    "exceed today's static router/slots.py chain pass rate while lowering cost per passed call when replayed on "
    "recorded origin/worker-runs:ledger/calls.jsonl joined to origin/pilot/lgn-20261115:audit/2026-11-17/queue.json "
    "via worker/flowmap.py? "
    "Data & join: worker-* runs join queue.json events via Actions run id (flowmap.event_run_id == flowmap.call_run_id); "
    "verified_pass = call.ok and any non-claim run event outcome in {'pr', 'merged', 'done'}. Runs are partitioned "
    "into reader (pplx-decider call or R* item), coder (first call in SLOTS['coder']), and drafter. Within each "
    "evaluated slot ('coder' 2-way deepseek vs nemotron, 'reader' 2-way cloudflare vs nemotron, and 'coder_3way' when "
    "glm >= 10 calls), calls are 1-to-1 temporal nearest-neighbor paired without replacement anchored on the smallest "
    "candidate stream (same-run ties first, sorted chronologically; zero recycling). "
    "Protocol: strictly causal partial-feedback cascade over paired rounds across 20 seeds (0..19) vs static SLOTS "
    "order; only invoked candidates update Beta counts and empirical mean cost (defaulting to worker/ledger.py pool "
    "cap shares before first observation). Report verified_pass cascade, api_ok cascade, single-shot first-choice "
    "diagnostics, per-candidate Wilson 95% CIs, and compose.cascade.pareto_front. "
    "Decision rule fixed before run: invalid if data load fails, total_calls < 1000, joined_worker_runs < 100, "
    "flowmap failed_to_failed < 1, or coder < 100 / reader < 50 paired rounds; holds iff on verified_pass both coder "
    "and reader satisfy selector.pass_rate >= static.pass_rate and selector.cap_share_per_pass <= 0.90 * "
    "static.cap_share_per_pass, AND coder satisfies static.usd_per_pass > 0 and selector.usd_per_pass <= 0.90 * "
    "static.usd_per_pass, AND (if coder_3way present) selector.pass_rate >= static.pass_rate and "
    "selector.cap_share_per_pass < static.cap_share_per_pass; fails otherwise."
)


def _ensure_ref(repo, branch):
    for ref in (f"origin/{branch}", branch):
        r = subprocess.run(["git", "-C", repo, "rev-parse", "--verify", "--quiet", ref], capture_output=True, text=True)
        if r.returncode == 0:
            return ref
    f = subprocess.run(["git", "-C", repo, "fetch", "-q", "origin", f"{branch}:refs/remotes/origin/{branch}"],
                       capture_output=True, text=True)
    if f.returncode != 0:
        raise RuntimeError(f"could not fetch origin/{branch}: {f.stderr.strip()}")
    return f"origin/{branch}"


def _load_live(repo=REPO):
    fix = os.environ.get("S1_10_FIXTURE")
    if fix:
        with open(fix, encoding="utf-8") as fh:
            data = json.load(fh)
        return data["queue"], data["calls"]
    pilot_ref = _ensure_ref(repo, "pilot/lgn-20261115")
    wruns_ref = _ensure_ref(repo, "worker-runs")
    q_raw = subprocess.check_output(["git", "-C", repo, "show", f"{pilot_ref}:audit/2026-11-17/queue.json"], text=True)
    c_raw = subprocess.check_output(["git", "-C", repo, "show", f"{wruns_ref}:ledger/calls.jsonl"], text=True)
    calls = []
    for line in c_raw.splitlines():
        s = line.strip()
        if s:
            try:
                calls.append(json.loads(s))
            except ValueError:
                pass
    return json.loads(q_raw), calls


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


def _label(pm):
    return f"{pm[0]}:{pm[1]}"


def _mean_sd(vals):
    valid = [v for v in vals if v is not None]
    if not valid:
        return None, None
    n = len(valid)
    m = sum(valid) / float(n)
    sd = math.sqrt(sum((x - m) ** 2 for x in valid) / float(n - 1)) if n > 1 else 0.0
    return m, sd


def _extract_slot_streams(queue, calls):
    by_run = {}
    for c in calls:
        run_name = str(c.get("run") or "")
        if run_name.startswith("worker-"):
            by_run.setdefault(run_name, []).append(c)

    rid_info = {}
    for item in (queue.get("items") or []):
        by_ev_rid = {}
        for ev in (item.get("runs") or []):
            rid = flowmap.event_run_id(ev.get("worker"))
            if rid:
                by_ev_rid.setdefault(rid, []).append(ev)
        for rid, evs in by_ev_rid.items():
            outs = [e.get("outcome") for e in evs if e.get("outcome") and e.get("outcome") != "claim"]
            vpass = any(o in ("pr", "merged", "done") for o in outs)
            if rid not in rid_info or outs:
                rid_info[rid] = {"item_id": str(item.get("id") or ""), "verified_pass": vpass}

    coder_set = set(slots.SLOTS["coder"])
    crev_set = set(slots.SLOTS["code_reviewer"])
    reader_set = set(slots.SLOTS["reader"])
    drafter_set = set(slots.SLOTS["drafter"])

    streams = {}
    joined_runs = 0
    ordered_runs = sorted(by_run.items(), key=lambda kv: min(_parse_ts(c.get("t")) for c in kv[1]))
    for run_name, cs in ordered_runs:
        rid = flowmap.call_run_id(run_name)
        if not rid or rid not in rid_info:
            continue
        joined_runs += 1
        info = rid_info[rid]
        has_pplx = any(c.get("model") == "perplexity/pplx-decider-v1.3:free" for c in cs)
        first_pm = (cs[0].get("engine"), cs[0].get("model"))
        if has_pplx or info["item_id"].startswith("R"):
            target_pairs = [(("reader", (c.get("engine"), c.get("model"))), c)
                            for c in cs if (c.get("engine"), c.get("model")) in reader_set]
        elif first_pm in coder_set:
            target_pairs = []
            for c in cs:
                pm = (c.get("engine"), c.get("model"))
                if pm in coder_set:
                    target_pairs.append((("coder", pm), c))
                elif pm in crev_set:
                    target_pairs.append((("code_reviewer", pm), c))
        else:
            target_pairs = [(("drafter", (c.get("engine"), c.get("model"))), c)
                            for c in cs if (c.get("engine"), c.get("model")) in drafter_set]

        for (slot_name, pm), c in target_pairs:
            u = c.get("usage") or {}
            usd = float(u.get("cost") or 0.0) if isinstance(u, dict) else 0.0
            neu = float(u.get("neurons") or 0.0) if isinstance(u, dict) else 0.0
            cap_cost = slot_select.candidate_cost(
                pm, {pm: {"usd_per_call": usd, "neurons_per_call": neu}}, slot_name
            )
            api_ok = bool(c.get("ok"))
            streams.setdefault((slot_name, pm), []).append({
                "rid": rid,
                "ts": _parse_ts(c.get("t")),
                "pool": pm[0],
                "model": pm[1],
                "api_ok": api_ok,
                "verified_pass": bool(api_ok and info["verified_pass"]),
                "cap_cost": cap_cost,
                "usd_cost": usd,
                "neurons": neu,
            })
    return joined_runs, streams


def _pair_streams(slot_name, candidates, streams):
    ordered = {c: sorted(streams.get((slot_name, c), []), key=lambda r: r["ts"]) for c in candidates}
    if any(not ordered[c] for c in candidates):
        return []
    anchor = min(candidates, key=lambda c: (len(ordered[c]), candidates.index(c)))
    used = {c: [False] * len(ordered[c]) for c in candidates if c != anchor}
    rounds = []
    for a_rec in ordered[anchor]:
        row = {anchor: a_rec}
        for c in candidates:
            if c == anchor:
                continue
            cand_list, flags = ordered[c], used[c]
            best_i, best_key = None, None
            for idx, rec in enumerate(cand_list):
                if flags[idx]:
                    continue
                k = (0 if rec["rid"] == a_rec["rid"] else 1, abs(rec["ts"] - a_rec["ts"]), idx)
                if best_key is None or k < best_key:
                    best_key, best_i = k, idx
            if best_i is None:
                return rounds
            flags[best_i] = True
            row[c] = cand_list[best_i]
        rounds.append(row)
    return rounds


def _candidate_summaries(candidates, rounds, metric_key):
    out = {}
    n = len(rounds)
    for c in candidates:
        recs = [row[c] for row in rounds]
        passes = sum(1 for r in recs if r[metric_key])
        tot_cap = sum(r["cap_cost"] for r in recs)
        tot_usd = sum(r["usd_cost"] for r in recs)
        lo, hi = wilson_interval(passes, n)
        out[_label(c)] = {
            "n": n,
            "passes": passes,
            "pass_rate": passes / float(n),
            "wilson_ci95": [round(lo, 4), round(hi, 4)],
            "mean_cap_cost": tot_cap / float(n),
            "cap_share_per_pass": (tot_cap / float(passes)) if passes else None,
            "mean_usd_cost": tot_usd / float(n),
            "usd_per_pass": (tot_usd / float(passes)) if passes else None,
        }
    return out


def _eval_cascade(order_slot, candidates, rounds, use_selector, metric_key, seeds):
    runs = []
    for seed in seeds:
        rng = random.Random(seed)
        hist = {c: {"passes": 0, "fails": 0, "cost_sum": 0.0, "n": 0} for c in candidates}
        passes = total_calls = first_passes = 0
        tot_cap = tot_usd = first_cap = 0.0
        first_counts = {_label(c): 0 for c in candidates}
        for row in rounds:
            outcomes = {}
            for c, h in hist.items():
                entry = {"passes": h["passes"], "fails": h["fails"]}
                if h["n"] > 0:
                    entry["cost"] = h["cost_sum"] / float(h["n"])
                outcomes[c] = entry
            seq = slot_select.order(order_slot, candidates, outcomes, rng) if use_selector else list(candidates)
            first_c = seq[0]
            first_counts[_label(first_c)] += 1
            first_cap += row[first_c]["cap_cost"]
            if row[first_c][metric_key]:
                first_passes += 1
            for c in seq:
                rec = row[c]
                total_calls += 1
                tot_cap += rec["cap_cost"]
                tot_usd += rec["usd_cost"]
                ok = bool(rec[metric_key])
                hist[c]["n"] += 1
                hist[c]["cost_sum"] += rec["cap_cost"]
                if ok:
                    hist[c]["passes"] += 1
                    passes += 1
                    break
                hist[c]["fails"] += 1
        n = len(rounds)
        runs.append({
            "passes": passes,
            "pass_rate": passes / float(n),
            "cap_share_per_pass": (tot_cap / float(passes)) if passes else None,
            "usd_per_pass": (tot_usd / float(passes)) if passes else None,
            "mean_calls_per_round": total_calls / float(n),
            "first_choice_pass_rate": first_passes / float(n),
            "first_choice_cap_per_pass": (first_cap / float(first_passes)) if first_passes else None,
            "first_counts": first_counts,
        })
    pr_m, pr_sd = _mean_sd([r["pass_rate"] for r in runs])
    cap_m, cap_sd = _mean_sd([r["cap_share_per_pass"] for r in runs])
    usd_m, usd_sd = _mean_sd([r["usd_per_pass"] for r in runs])
    mc_m, _ = _mean_sd([r["mean_calls_per_round"] for r in runs])
    fc_pr, _ = _mean_sd([r["first_choice_pass_rate"] for r in runs])
    fc_cap, _ = _mean_sd([r["first_choice_cap_per_pass"] for r in runs])
    mean_first = {k: round(sum(r["first_counts"][k] for r in runs) / float(len(runs)), 2) for k in first_counts}
    return {
        "rounds": len(rounds),
        "seeds": len(runs),
        "pass_rate": pr_m,
        "pass_rate_sd": pr_sd,
        "cap_share_per_pass": cap_m,
        "cap_share_per_pass_sd": cap_sd,
        "usd_per_pass": usd_m,
        "usd_per_pass_sd": usd_sd,
        "mean_calls_per_round": mc_m,
        "first_choice_pass_rate": fc_pr,
        "first_choice_cap_per_pass": fc_cap,
        "first_choice_counts": mean_first,
    }


def _eval_slot(order_slot, candidates, rounds):
    out = {"candidates": [list(c) for c in candidates], "paired_rounds": len(rounds)}
    for metric_key in ("verified_pass", "api_ok"):
        cand_stats = _candidate_summaries(candidates, rounds, metric_key)
        st = _eval_cascade(order_slot, candidates, rounds, False, metric_key, [0])
        sel = _eval_cascade(order_slot, candidates, rounds, True, metric_key, SEEDS)
        pts = [{"name": k, "dev_acc": v["pass_rate"], "ir_per_item": v["cap_share_per_pass"]}
               for k, v in cand_stats.items() if v["cap_share_per_pass"] is not None]
        if st["cap_share_per_pass"] is not None:
            pts.append({"name": "static_cascade", "dev_acc": st["pass_rate"], "ir_per_item": st["cap_share_per_pass"]})
        if sel["cap_share_per_pass"] is not None:
            pts.append({"name": "selector_cascade", "dev_acc": sel["pass_rate"], "ir_per_item": sel["cap_share_per_pass"]})
        out[metric_key] = {
            "per_candidate": cand_stats,
            "static": st,
            "selector": sel,
            "pareto_front": [p["name"] for p in pareto_front(pts)],
        }
    return out


def run():
    try:
        queue, calls = _load_live(REPO)
    except Exception as e:
        return {"error": f"could not load live worker-runs/queue data: {e}"}

    fm = flowmap.build(queue, calls)
    fm_sum = flowmap.summary(queue, calls)
    fm_bytes = len(json.dumps(fm_sum, separators=(",", ":")).encode("utf-8"))
    joined_runs, streams = _extract_slot_streams(queue, calls)

    slot_specs = [
        ("coder", "coder", [("openrouter_paid", "deepseek/deepseek-v4.1-flash-1017"),
                            ("nvidia", "nvidia/nemotron-3-ultra-550b-a55b")], MIN_CODER_ROUNDS),
        ("reader", "reader", [("cloudflare", "@cf/openai/gpt-oss-120b"),
                              ("nvidia", "nvidia/nemotron-3-ultra-550b-a55b")], MIN_READER_ROUNDS),
        ("coder_3way", "coder", list(slots.SLOTS["coder"]), MIN_3WAY_ROUNDS),
    ]
    evaluated = {}
    for key, order_slot, cands, min_n in slot_specs:
        rounds = _pair_streams(order_slot, cands, streams)
        if len(rounds) >= min_n:
            evaluated[key] = _eval_slot(order_slot, cands, rounds)

    return {
        "total_calls": len(calls),
        "joined_worker_runs": joined_runs,
        "flowmap": {
            **fm_sum,
            "failed_to_failed": int(fm["transitions"].get(("failed", "failed"), 0)),
            "summary_bytes": fm_bytes,
        },
        "stream_counts": {f"{sl}:{_label(pm)}": len(recs) for (sl, pm), recs in sorted(streams.items())},
        "slots": evaluated,
    }


def rule(result):
    if not isinstance(result, dict) or "error" in result:
        return {"verdict": "invalid", "why": str((result or {}).get("error", "invalid result"))}
    total_calls = int(result.get("total_calls", 0))
    joined = int(result.get("joined_worker_runs", 0))
    f2f = int((result.get("flowmap") or {}).get("failed_to_failed", 0))
    slots_res = result.get("slots") or {}
    coder = slots_res.get("coder") or {}
    reader = slots_res.get("reader") or {}
    if (total_calls < MIN_TOTAL_CALLS or joined < MIN_JOINED_RUNS or f2f < 1
            or int(coder.get("paired_rounds", 0)) < MIN_CODER_ROUNDS
            or int(reader.get("paired_rounds", 0)) < MIN_READER_ROUNDS):
        return {
            "verdict": "invalid",
            "why": (f"insufficient data: calls={total_calls}, joined={joined}, f2f={f2f}, "
                    f"coder_n={coder.get('paired_rounds', 0)}, reader_n={reader.get('paired_rounds', 0)}"),
        }

    checks, notes = [], []
    for name in ("coder", "reader"):
        vp = (slots_res[name] or {}).get("verified_pass") or {}
        st, sel = vp.get("static") or {}, vp.get("selector") or {}
        st_pr, sel_pr = float(st.get("pass_rate", 0.0)), float(sel.get("pass_rate", 0.0))
        st_cap_raw, sel_cap_raw = st.get("cap_share_per_pass"), sel.get("cap_share_per_pass")
        if st_cap_raw is None or sel_cap_raw is None:
            checks.append(False)
            notes.append(f"{name}: missing finite cap/pass (sel={sel_cap_raw}, st={st_cap_raw})")
            continue
        st_cap, sel_cap = float(st_cap_raw), float(sel_cap_raw)
        cap_ok = st_cap > 0 and math.isfinite(sel_cap) and sel_cap <= MAX_COST_RATIO * st_cap
        pr_ok = sel_pr >= st_pr - 1e-9
        checks.append(pr_ok and cap_ok)
        ratio = (sel_cap / st_cap) if st_cap > 0 else float("inf")
        notes.append(f"{name}: pass {sel_pr:.4f} vs {st_pr:.4f}, cap/pass {sel_cap:.5f} vs {st_cap:.5f} ({ratio:.3f}x)")

    c_vp = coder["verified_pass"]
    c_st_raw, c_sel_raw = c_vp["static"].get("usd_per_pass"), c_vp["selector"].get("usd_per_pass")
    if c_st_raw is None or c_sel_raw is None:
        checks.append(False)
        notes.append(f"coder usd/pass missing (sel={c_sel_raw}, st={c_st_raw})")
    else:
        c_st_usd, c_sel_usd = float(c_st_raw), float(c_sel_raw)
        usd_ok = c_st_usd > 0 and math.isfinite(c_sel_usd) and c_sel_usd <= MAX_COST_RATIO * c_st_usd
        checks.append(usd_ok)
        usd_ratio = (c_sel_usd / c_st_usd) if c_st_usd > 0 else float("inf")
        notes.append(f"coder usd/pass {c_sel_usd:.5f} vs {c_st_usd:.5f} ({usd_ratio:.3f}x)")

    if "coder_3way" in slots_res:
        c3_vp = (slots_res["coder_3way"] or {}).get("verified_pass") or {}
        st3, sel3 = c3_vp.get("static") or {}, c3_vp.get("selector") or {}
        st3_cap, sel3_cap = st3.get("cap_share_per_pass"), sel3.get("cap_share_per_pass")
        ok3 = (st3_cap is not None and sel3_cap is not None
               and float(sel3.get("pass_rate", 0.0)) >= float(st3.get("pass_rate", 0.0)) - 1e-9
               and float(sel3_cap) < float(st3_cap))
        checks.append(ok3)
        notes.append(
            f"coder_3way: pass {sel3.get('pass_rate', 0.0):.4f} vs {st3.get('pass_rate', 0.0):.4f}, "
            f"cap/pass {sel3_cap} vs {st3_cap}"
        )

    return {"verdict": "holds" if all(checks) else "fails", "why": "; ".join(notes)}
