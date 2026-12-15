"""Pre-registered replay experiment: decayed multi-factor live slots selector vs stationary & static (S1-10)."""
import datetime as dt
import json
import math
import os
import random
import subprocess
import sys
import tempfile

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from compose.cascade import pareto_front  # noqa: E402
from router import selector, slots  # noqa: E402
from router.workers.cards import wilson_interval  # noqa: E402
from store import build as store_build, query as store_query  # noqa: E402
from worker import flowmap, provenance  # noqa: E402

SEEDS = list(range(20))
MIN_TOTAL_CALLS = 1000
MIN_JOINED_RUNS = 100
MIN_CODER_ROUNDS = 100
MIN_READER_ROUNDS = 50
MIN_DEC13_ROUNDS = 20
MAX_COST_RATIO = 0.90
DECAY = 0.90
DEC13_EPOCH = dt.datetime(2026, 12, 13, tzinfo=dt.timezone.utc).timestamp()

PLAN = (
    "Question (queue S1-10, zero LLM calls): When wired into live router/slots.py:run(), does the non-stationary "
    "decayed multi-factor selector (decay=0.90, DEFAULT_WEIGHTS separating quota scarcity, USD, latency, and tokens) "
    "(1) retain verified_pass rate and >=10% cap/USD cost savings vs static SLOTS on recorded worker-runs telemetry, "
    "matching stationary Beta/cap-share within 1 pp, AND (2) cut wasted primary calls >=30% during a real-magnitude "
    "340s timeout outage while recovering >=25% primary traffic share once healthy? "
    "Protocol: Load origin/worker-runs:ledger/calls.jsonl joined to origin/pilot/lgn-20261115:audit/2026-11-17/queue.json "
    "via flowmap/provenance; pair within slot (coder 2-way, reader 2-way, coder_3way, plus coder_dec13 post-2026-12-13); "
    "evaluate static, stationary_ts (decay=1.0, weights=None), and discounted_multifactor_ts (decay=0.90, DEFAULT_WEIGHTS) "
    "through live router/slots.py:run() over 20 seeds (0..19). Stress test splits coder into [0,T/2) real, [T/2,3T/4) "
    "primary 340s status=0 outage + pre-outage healthy backup, and [3T/4,T) pre-outage healthy primary+backup. Verify "
    "end-to-end closed_loop_ok (provenance.selector_outcomes -> slots.chain -> store/build -> propose.store_context). "
    "Decision rule fixed before run: invalid if data load fails, total_calls < 1000, joined_worker_runs < 100, "
    "coder < 100, reader < 50, coder_dec13 < 20, or not closed_loop_ok; holds iff on live coder & reader "
    "discounted_multifactor_ts matches static.pass_rate (-1e-9) with <=0.90x cap_share_per_pass (and <=0.90x usd_per_pass "
    "and >= stationary_ts.pass_rate - 0.01 on coder) AND on outage_stress outage_wasted_primary_calls <= 0.70 * "
    "stationary_ts.outage_wasted_primary_calls with recovery_primary_share >= 0.25; fails otherwise."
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
    fix = os.environ.get("SELECTOR_NS_FIXTURE")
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
        rn = str(c.get("run") or "")
        if rn.startswith("worker-"):
            by_run.setdefault(rn, []).append(c)

    rid_info = {}
    for item in queue.get("items") or []:
        by_ev = {}
        for ev in item.get("runs") or []:
            rid = flowmap.event_run_id(ev.get("worker"))
            if rid:
                by_ev.setdefault(rid, []).append(ev)
        for rid, evs in by_ev.items():
            outs = [e.get("outcome") for e in evs if e.get("outcome") and e.get("outcome") != "claim"]
            vpass = any(o in ("pr", "merged", "done") for o in outs)
            if rid not in rid_info or outs:
                rid_info[rid] = {"item_id": str(item.get("id") or ""), "verified_pass": vpass}

    coder_set = set(slots.SLOTS["coder"])
    crev_set = set(slots.SLOTS["code_reviewer"])
    reader_set = set(slots.SLOTS["reader"])
    drafter_set = set(slots.SLOTS["drafter"])

    streams, joined_runs = {}, 0
    for rn, cs in sorted(by_run.items(), key=lambda kv: min(_parse_ts(c.get("t")) for c in kv[1])):
        rid = flowmap.call_run_id(rn)
        if not rid or rid not in rid_info:
            continue
        joined_runs += 1
        info = rid_info[rid]
        has_pplx = any(c.get("model") == "perplexity/pplx-decider-v1.3:free" for c in cs)
        first_pm = (cs[0].get("engine"), cs[0].get("model"))
        if has_pplx or info["item_id"].startswith("R"):
            pairs = [(("reader", (c.get("engine"), c.get("model"))), c)
                     for c in cs if (c.get("engine"), c.get("model")) in reader_set]
        elif first_pm in coder_set:
            pairs = []
            for c in cs:
                pm = (c.get("engine"), c.get("model"))
                if pm in coder_set:
                    pairs.append((("coder", pm), c))
                elif pm in crev_set:
                    pairs.append((("code_reviewer", pm), c))
        else:
            pairs = [(("drafter", (c.get("engine"), c.get("model"))), c)
                     for c in cs if (c.get("engine"), c.get("model")) in drafter_set]

        for (slot_name, pm), c in pairs:
            u = c.get("usage") if isinstance(c.get("usage"), dict) else {}
            usd = float(u.get("cost") or 0.0)
            neu = float(u.get("neurons") or 0.0)
            lat = float(c.get("latency_s") or 0.0)
            toks = flowmap.call_tokens(c)
            cap_cost = selector.candidate_cost(
                pm, {pm: {"usd_per_call": usd, "neurons_per_call": neu, "latency_s": lat, "tokens_per_call": toks}}, slot_name
            )
            api_ok = bool(c.get("ok"))
            streams.setdefault((slot_name, pm), []).append({
                "rid": rid, "ts": _parse_ts(c.get("t")), "pool": pm[0], "model": pm[1],
                "status": c.get("status"), "api_ok": api_ok, "verified_pass": bool(api_ok and info["verified_pass"]),
                "cap_cost": cap_cost, "usd_cost": usd, "neurons": neu, "latency_s": lat, "tokens": toks,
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
            best_i = best_key = None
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


def _eval_live_slots(order_slot, candidates, rounds, mode, metric_key, seeds, on_round=None):
    prev_slot = list(slots.SLOTS[order_slot])
    prev_paid = os.environ.get("PAID_FALLBACK")
    slots.SLOTS[order_slot] = list(candidates)
    os.environ["PAID_FALLBACK"] = "1"
    runs = []
    try:
        for seed in seeds:
            rng = random.Random(seed)
            outcomes = None if mode == "static" else {}
            weights = selector.DEFAULT_WEIGHTS if mode == "discounted_multifactor_ts" else None
            decay = 1.0 if mode == "stationary_ts" else (DECAY if mode == "discounted_multifactor_ts" else None)
            passes = total_calls = 0
            tot_cap = tot_usd = tot_lat = tot_tok = 0.0
            first_counts = {_label(c): 0 for c in candidates}
            extra = []
            for r_idx, row in enumerate(rounds):
                invoked = []
                def ask(pool, model, prompt, _row=row, _inv=invoked):
                    rec = _row[(pool, model)]
                    _inv.append((pool, model))
                    ok = bool(rec[metric_key])
                    return {
                        "ok": ok, "status": rec.get("status", 200 if ok else 0),
                        "latency_s": rec.get("latency_s", 0.0),
                        "usage": {"cost": rec.get("usd_cost", 0.0), "neurons": rec.get("neurons", 0.0),
                                  "total_tokens": rec.get("tokens", 0)},
                        "text": "ok" if ok else None,
                    }
                got, _, tries = slots.run(
                    order_slot, "replay", ask, lambda t: t,
                    outcomes=outcomes, rng=rng, weights=weights, decay=decay,
                )
                if tries:
                    first_counts[f"{tries[0]['pool']}:{tries[0]['model']}"] += 1
                for tr in tries:
                    rec = row[(tr["pool"], tr["model"])]
                    total_calls += 1
                    tot_cap += rec["cap_cost"]
                    tot_usd += rec["usd_cost"]
                    tot_lat += rec["latency_s"]
                    tot_tok += rec["tokens"]
                if got is not None:
                    passes += 1
                if on_round is not None:
                    extra.append(on_round(r_idx, row, tries, got is not None))
            n = len(rounds)
            entry = {
                "passes": passes, "pass_rate": passes / float(n),
                "cap_share_per_pass": (tot_cap / float(passes)) if passes else None,
                "usd_per_pass": (tot_usd / float(passes)) if passes else None,
                "mean_latency_s_per_pass": (tot_lat / float(passes)) if passes else None,
                "tokens_per_pass": (tot_tok / float(passes)) if passes else None,
                "mean_calls_per_round": total_calls / float(n),
                "first_counts": first_counts,
            }
            if on_round is not None:
                entry["extra"] = extra
            runs.append(entry)
    finally:
        slots.SLOTS[order_slot] = prev_slot
        if prev_paid is None:
            os.environ.pop("PAID_FALLBACK", None)
        else:
            os.environ["PAID_FALLBACK"] = prev_paid
    pr_m, pr_sd = _mean_sd([r["pass_rate"] for r in runs])
    cap_m, cap_sd = _mean_sd([r["cap_share_per_pass"] for r in runs])
    usd_m, usd_sd = _mean_sd([r["usd_per_pass"] for r in runs])
    lat_m, _ = _mean_sd([r["mean_latency_s_per_pass"] for r in runs])
    tok_m, _ = _mean_sd([r["tokens_per_pass"] for r in runs])
    mc_m, _ = _mean_sd([r["mean_calls_per_round"] for r in runs])
    return {
        "rounds": len(rounds), "seeds": len(runs),
        "pass_rate": pr_m, "pass_rate_sd": pr_sd,
        "cap_share_per_pass": cap_m, "cap_share_per_pass_sd": cap_sd,
        "usd_per_pass": usd_m, "usd_per_pass_sd": usd_sd,
        "mean_latency_s_per_pass": lat_m, "tokens_per_pass": tok_m,
        "mean_calls_per_round": mc_m,
        "first_choice_counts": {k: round(sum(r["first_counts"][k] for r in runs) / float(len(runs)), 2) for k in runs[0]["first_counts"]},
        "runs": runs,
    }


def _summarize_slot(order_slot, candidates, rounds):
    out = {"candidates": [list(c) for c in candidates], "paired_rounds": len(rounds)}
    for mk in ("verified_pass", "api_ok"):
        cand_stats = {}
        n = len(rounds)
        for c in candidates:
            recs = [row[c] for row in rounds]
            passes = sum(1 for r in recs if r[mk])
            lo, hi = wilson_interval(passes, n)
            tot_cap = sum(r["cap_cost"] for r in recs)
            tot_usd = sum(r["usd_cost"] for r in recs)
            cand_stats[_label(c)] = {
                "n": n, "passes": passes, "pass_rate": passes / float(n),
                "wilson_ci95": [round(lo, 4), round(hi, 4)],
                "cap_share_per_pass": (tot_cap / float(passes)) if passes else None,
                "usd_per_pass": (tot_usd / float(passes)) if passes else None,
            }
        modes = {}
        for mode, seeds in (("static", [0]), ("stationary_ts", SEEDS), ("discounted_multifactor_ts", SEEDS)):
            res = _eval_live_slots(order_slot, candidates, rounds, mode, mk, seeds)
            res.pop("runs", None)
            modes[mode] = res
        pts = [{"name": k, "dev_acc": v["pass_rate"], "ir_per_item": v["cap_share_per_pass"]}
               for k, v in cand_stats.items() if v["cap_share_per_pass"] is not None]
        for mname in ("static", "stationary_ts", "discounted_multifactor_ts"):
            if modes[mname]["cap_share_per_pass"] is not None:
                pts.append({"name": mname, "dev_acc": modes[mname]["pass_rate"], "ir_per_item": modes[mname]["cap_share_per_pass"]})
        out[mk] = {**modes, "per_candidate": cand_stats, "pareto_front": [p["name"] for p in pareto_front(pts)]}
    return out


def _eval_outage_stress(coder_rounds):
    p0 = ("nvidia", "nvidia/nemotron-3-ultra-550b-a55b")
    p1 = ("openrouter_paid", "deepseek/deepseek-v4.1-flash-1017")
    t = len(coder_rounds)
    if t < MIN_CODER_ROUNDS:
        return {"error": f"too few coder rounds: {t}"}
    half, three_q = t // 2, (3 * t) // 4
    pre_p0_ok = [r[p0] for r in coder_rounds[:half] if r[p0]["verified_pass"]]
    pre_p1_ok = [r[p1] for r in coder_rounds[:half] if r[p1]["verified_pass"]]
    if not pre_p0_ok or not pre_p1_ok:
        return {"error": "missing healthy pre-outage records"}
    stress_rounds = []
    for i, row in enumerate(coder_rounds):
        if i < half:
            stress_rounds.append(row)
        elif i < three_q:
            r0 = dict(row[p0], status=0, api_ok=False, verified_pass=False, latency_s=340.0, tokens=0)
            r1 = dict(pre_p1_ok[i % len(pre_p1_ok)])
            stress_rounds.append({p0: r0, p1: r1})
        else:
            r0 = dict(pre_p0_ok[i % len(pre_p0_ok)])
            r1 = dict(pre_p1_ok[i % len(pre_p1_ok)])
            stress_rounds.append({p0: r0, p1: r1})
    out = {"rounds": t, "outage_window": [half, three_q], "recovery_window": [three_q, t]}
    for mode in ("stationary_ts", "discounted_multifactor_ts"):
        raw = _eval_live_slots(
            "coder", [p1, p0], stress_rounds, mode, "verified_pass", SEEDS,
            on_round=lambda idx, _row, tries, _ok: (idx, f"{tries[0]['pool']}:{tries[0]['model']}" if tries else ""),
        )
        wasted_list, rec_share_list, lat_list = [], [], []
        out_n = max(1, three_q - half)
        rec_n = max(1, t - three_q)
        for run in raw["runs"]:
            ex = run["extra"]
            wasted = sum(1 for idx, first_pm in ex if half <= idx < three_q and first_pm == _label(p0))
            rec_p0 = sum(1 for idx, first_pm in ex if idx >= three_q and first_pm == _label(p0))
            wasted_list.append(float(wasted))
            rec_share_list.append(rec_p0 / float(rec_n))
            lat_list.append(sum(340.0 if (half <= idx < three_q and first_pm == _label(p0)) else 20.0
                                for idx, first_pm in ex if half <= idx < three_q) / float(out_n))
        w_m, w_sd = _mean_sd(wasted_list)
        rs_m, rs_sd = _mean_sd(rec_share_list)
        ol_m, _ = _mean_sd(lat_list)
        raw.pop("runs", None)
        out[mode] = {
            **raw,
            "outage_wasted_primary_calls": w_m, "outage_wasted_primary_calls_sd": w_sd,
            "outage_mean_latency_s": ol_m,
            "recovery_primary_share": rs_m, "recovery_primary_share_sd": rs_sd,
        }
    return out


def _check_closed_loop(queue, calls, repo=REPO):
    from runner.proposals import propose
    so = provenance.selector_outcomes(queue, calls, decay=DECAY)
    with tempfile.TemporaryDirectory() as td:
        op = os.path.join(td, "outcomes.json")
        with open(op, "w", encoding="utf-8") as fh:
            json.dump(so, fh)
        prev_env = os.environ.get("ROUTER_OUTCOMES_JSON")
        os.environ["ROUTER_OUTCOMES_JSON"] = op
        try:
            ranked_coder = slots.chain("coder", rng=random.Random(0))
        finally:
            if prev_env is None:
                os.environ.pop("ROUTER_OUTCOMES_JSON", None)
            else:
                os.environ["ROUTER_OUTCOMES_JSON"] = prev_env
        db_path = os.path.join(td, "forge.db")
        rr_ref = store_build._resolve_ref(repo, None)
        db = store_build.build(repo, db_path, ref="nonexistent", router_runs_ref=rr_ref)
        try:
            exp_cnt = store_query.experiments(db)["count"]
            lin_cnt = len(store_query.lineage(db))
        finally:
            db.close()
        ctx = propose.store_context("text")
        ok = (
            bool(so.get("coder"))
            and len(ranked_coder) >= 1
            and lin_cnt >= 6
            and "label-kn --distilled_into--> label-kn-lut" in ctx
            and "test" not in ctx.lower()
        )
        return {"closed_loop_ok": bool(ok), "outcomes_slots": sorted(so),
                "ranked_coder_top": f"{ranked_coder[0][0]}:{ranked_coder[0][1]}" if ranked_coder else None,
                "store_experiments": exp_cnt, "store_lineage_edges": lin_cnt}


def run():
    try:
        queue, calls = _load_live(REPO)
    except Exception as e:
        return {"error": f"could not load live worker-runs/queue data: {e}"}

    triage = provenance.triage_loops(queue, calls, since="2026-12-12")
    joined_runs, streams = _extract_slot_streams(queue, calls)
    p_coder = [("openrouter_paid", "deepseek/deepseek-v4.1-flash-1017"), ("nvidia", "nvidia/nemotron-3-ultra-550b-a55b")]
    p_reader = [("cloudflare", "@cf/openai/gpt-oss-120b"), ("nvidia", "nvidia/nemotron-3-ultra-550b-a55b")]

    evaluated = {}
    coder_rounds = _pair_streams("coder", p_coder, streams)
    if len(coder_rounds) >= MIN_CODER_ROUNDS:
        evaluated["coder"] = _summarize_slot("coder", p_coder, coder_rounds)
        dec13 = [r for r in coder_rounds if max(x["ts"] for x in r.values()) >= DEC13_EPOCH]
        if len(dec13) >= MIN_DEC13_ROUNDS:
            evaluated["coder_dec13"] = _summarize_slot("coder", p_coder, dec13)
    reader_rounds = _pair_streams("reader", p_reader, streams)
    if len(reader_rounds) >= MIN_READER_ROUNDS:
        evaluated["reader"] = _summarize_slot("reader", p_reader, reader_rounds)
    c3_rounds = _pair_streams("coder", list(slots.SLOTS["coder"]), streams)
    if len(c3_rounds) >= 10:
        evaluated["coder_3way"] = _summarize_slot("coder", list(slots.SLOTS["coder"]), c3_rounds)

    stress = _eval_outage_stress(coder_rounds)
    loop_chk = _check_closed_loop(queue, calls, REPO)
    return {
        "total_calls": len(calls),
        "joined_worker_runs": joined_runs,
        "triage_since_dec12": triage,
        "slots": evaluated,
        "outage_stress": stress,
        **loop_chk,
    }


def rule(result):
    if not isinstance(result, dict) or "error" in result:
        return {"verdict": "invalid", "why": str((result or {}).get("error", "invalid result"))}
    total_calls = int(result.get("total_calls", 0))
    joined = int(result.get("joined_worker_runs", 0))
    slots_res = result.get("slots") or {}
    coder = slots_res.get("coder") or {}
    reader = slots_res.get("reader") or {}
    dec13 = slots_res.get("coder_dec13") or {}
    stress = result.get("outage_stress") or {}
    if (total_calls < MIN_TOTAL_CALLS or joined < MIN_JOINED_RUNS
            or int(coder.get("paired_rounds", 0)) < MIN_CODER_ROUNDS
            or int(reader.get("paired_rounds", 0)) < MIN_READER_ROUNDS
            or int(dec13.get("paired_rounds", 0)) < MIN_DEC13_ROUNDS
            or not result.get("closed_loop_ok")
            or "error" in stress):
        return {
            "verdict": "invalid",
            "why": (f"insufficient data or loop check failed: calls={total_calls}, joined={joined}, "
                    f"coder={coder.get('paired_rounds', 0)}, reader={reader.get('paired_rounds', 0)}, "
                    f"dec13={dec13.get('paired_rounds', 0)}, closed_loop_ok={result.get('closed_loop_ok')}"),
        }

    checks, notes = [], []
    for name in ("coder", "reader"):
        vp = (slots_res[name] or {}).get("verified_pass") or {}
        st = vp.get("static") or {}
        stat_ts = vp.get("stationary_ts") or {}
        dmf = vp.get("discounted_multifactor_ts") or {}
        st_pr, dmf_pr = float(st.get("pass_rate", 0.0)), float(dmf.get("pass_rate", 0.0))
        st_cap, dmf_cap = st.get("cap_share_per_pass"), dmf.get("cap_share_per_pass")
        if st_cap is None or dmf_cap is None:
            checks.append(False); notes.append(f"{name}: missing cap/pass")
            continue
        ok = dmf_pr >= st_pr - 1e-9 and float(dmf_cap) <= MAX_COST_RATIO * float(st_cap)
        if name == "coder":
            st_usd, dmf_usd = st.get("usd_per_pass"), dmf.get("usd_per_pass")
            stat_pr = float(stat_ts.get("pass_rate", 0.0))
            ok = (ok and st_usd is not None and dmf_usd is not None and float(st_usd) > 0
                  and float(dmf_usd) <= MAX_COST_RATIO * float(st_usd) and dmf_pr >= stat_pr - 0.01)
            notes.append(f"coder: pass {dmf_pr:.4f} vs st={st_pr:.4f}/stat={stat_pr:.4f}, cap {dmf_cap:.5f}/{st_cap:.5f}, usd {dmf_usd:.5f}/{st_usd:.5f}")
        else:
            notes.append(f"reader: pass {dmf_pr:.4f} vs st={st_pr:.4f}, cap {dmf_cap:.5f}/{st_cap:.5f}")
        checks.append(ok)

    s_stat = stress.get("stationary_ts") or {}
    s_dmf = stress.get("discounted_multifactor_ts") or {}
    w_stat, w_dmf = s_stat.get("outage_wasted_primary_calls"), s_dmf.get("outage_wasted_primary_calls")
    rec_dmf = s_dmf.get("recovery_primary_share")
    if w_stat is None or w_dmf is None or rec_dmf is None or float(w_stat) <= 0:
        checks.append(False); notes.append("stress: missing stats")
    else:
        s_ok = float(w_dmf) <= 0.70 * float(w_stat) and float(rec_dmf) >= 0.25
        checks.append(s_ok)
        notes.append(f"outage_stress: wasted {w_dmf:.2f} vs stat={w_stat:.2f} ({float(w_dmf)/float(w_stat):.3f}x), recovery={rec_dmf:.3f}")
    return {"verdict": "holds" if all(checks) else "fails", "why": "; ".join(notes)}
