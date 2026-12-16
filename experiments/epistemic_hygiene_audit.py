"""Pre-registered audit of epistemological hygiene, outcome taxonomy, attribution, and post-cutover spine."""
from collections import Counter, defaultdict
import json
import os
import random
import subprocess
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from audit.periodic import indicators  # noqa: E402
from router import selector  # noqa: E402
from worker import flowmap, provenance, spine  # noqa: E402

DECAY = 0.80
SEEDS = list(range(20))
DEEPSEEK = ("openrouter_paid", "deepseek/deepseek-v4.1-flash-1017")
NVIDIA = ("nvidia", "nvidia/nemotron-3-ultra-550b-a55b")
DEC13_PREFIX = "2026-12-13"
RECOVERY_WARMUP = 60
RECOVERY_TAIL = 60

PLAN = (
    "Question (epistemological hygiene & closed-loop attribution audit; zero LLM calls): Across live queue.json and "
    "worker-runs:ledger/calls.jsonl, do our updated provenance and factorized non-stationary selector modules eliminate "
    "the measured measurement distortions without breaking main? Specifically: (1) closure taxonomy partitions all done "
    "items across verified/null_result/admin_drained/superseded, classifies K228 as admin_drained with 0 verified passes, "
    "and separates admin_drained from flowmap.summary finished_items and indicators.progress 7d closures; (2) strict "
    "per-call attribution separates claim_checker (>= 50 calls, 0 pass credit) from reader, counts only downstream "
    "confirmed/merged/done outcomes as verified_pass (< technical_output), enforces <= 1 credit per (run, slot), and "
    "gives 0 credit to ambiguous dual-ok arm=='two' runs lacking chosen; (3) reporting unconditional arm=='one' coder "
    "first-choice attempts (>= 100) separately from conditional fallbacks, factorized availability x conditional-quality "
    "discounted Thompson sampling (P(api_ok) * P(verified_pass | api_ok)) keeps paid deepseek primary share < 0.25 over "
    "the post-2026-12-13 outage tail while recovering >= 0.25 over a 60-step post-outage recovery tail (after a 60-step "
    "passive decay window) once deepseek succeeds; and (4) worker/spine.py catches 4/4 planted contradictions and passes "
    "live event_spine['ok'] with 0 contradictions. "
    "Decision rule fixed before run: invalid if any load fails or total_calls < 1000 or queue_items < 100 or "
    "live_outage_runs < 6 or arm_one_attempts < 100 or claim_checker_calls < 50; holds iff all four gates pass "
    "(taxonomy_ok, attribution_ok, dts_deepseek_outage_tail_share < 0.25, dts_post_outage_recovery_tail_share >= 0.25, "
    "planted 4/4 passed, and live_spine event_spine['ok'] with contradictions_total == 0); fails otherwise."
)


def _ensure_ref(repo, branch):
    for ref in (f"origin/{branch}", f"refs/remotes/origin/{branch}", branch):
        r = subprocess.run(["git", "-C", repo, "rev-parse", "--verify", "--quiet", f"{ref}^{{commit}}"],
                           capture_output=True, text=True)
        if r.returncode == 0:
            return ref
    f = subprocess.run(["git", "-C", repo, "fetch", "-q", "origin", f"{branch}:refs/remotes/origin/{branch}"],
                       capture_output=True, text=True)
    if f.returncode != 0:
        raise RuntimeError(f"could not fetch origin/{branch}: {f.stderr.strip()}")
    return f"origin/{branch}"


def _load_inputs():
    fx = os.environ.get("EPISTEMIC_AUDIT_FIXTURE")
    if fx:
        with open(fx, encoding="utf-8") as fh:
            data = json.load(fh)
        return data["queue"], data["calls"]
    pilot_ref = _ensure_ref(REPO, "pilot/lgn-20261115")
    wr_ref = _ensure_ref(REPO, "worker-runs")
    q_raw = subprocess.check_output(["git", "-C", REPO, "show", f"{pilot_ref}:audit/2026-11-17/queue.json"], text=True)
    c_raw = subprocess.check_output(["git", "-C", REPO, "show", f"{wr_ref}:ledger/calls.jsonl"], text=True)
    return json.loads(q_raw), [json.loads(ln) for ln in c_raw.splitlines() if ln.strip()]


def _mean(xs):
    return round(sum(xs) / float(len(xs)), 4) if xs else 0.0


def _obs_from_call(c, attr):
    u = c.get("usage") if isinstance(c.get("usage"), dict) else {}
    return {
        "credit": bool(attr["credit"]),
        "api_ok": bool(attr["api_ok"] and attr["parse_ok"] is not False),
        "latency_s": c.get("latency_s"),
        "usd": u.get("cost"),
        "tokens": flowmap.call_tokens(c) or None,
    }


def _replay_coder_outage_and_recovery(coder_runs):
    cands = [DEEPSEEK, NVIDIA]
    outage_indices = [idx for idx, r in enumerate(coder_runs) if r["ts_str"] >= DEC13_PREFIX]
    outage_half = outage_indices[len(outage_indices) // 2:]
    outage_tail_set = set(outage_half)
    outage_shares = []
    outage_tail_shares = []
    rec_tail_shares = []
    outage_total = len(outage_indices)
    ds_outage_passes = sum(1 for idx in outage_indices if coder_runs[idx]["obs"].get(DEEPSEEK, {}).get("credit"))

    for seed in SEEDS:
        rng = random.Random(seed)
        outcomes = {}
        ds_out = ds_out_tail = 0
        for idx, run in enumerate(coder_runs):
            obs = run["obs"]
            ranked = selector.order("coder", cands, outcomes, rng, weights=selector.DEFAULT_WEIGHTS, decay=DECAY)
            if idx in outage_indices and ranked[0] == DEEPSEEK:
                ds_out += 1
            if idx in outage_tail_set and ranked[0] == DEEPSEEK:
                ds_out_tail += 1
            for arm in ranked:
                if arm not in obs:
                    continue
                rec = obs[arm]
                selector.update_outcome(
                    outcomes, "coder", arm[0], arm[1], rec["credit"], decay=DECAY,
                    api_ok=rec["api_ok"], latency_s=rec["latency_s"], usd=rec["usd"], tokens=rec["tokens"],
                )
                if rec["credit"]:
                    break

        ds_rec_tail = 0
        total_rec = RECOVERY_WARMUP + RECOVERY_TAIL
        for step in range(total_rec):
            ranked = selector.order("coder", cands, outcomes, rng, weights=selector.DEFAULT_WEIGHTS, decay=DECAY)
            if step >= RECOVERY_WARMUP and ranked[0] == DEEPSEEK:
                ds_rec_tail += 1
            for arm in ranked:
                if arm == DEEPSEEK:
                    ok = True
                    selector.update_outcome(
                        outcomes, "coder", arm[0], arm[1], ok, decay=DECAY,
                        api_ok=True, latency_s=20.0, usd=0.005, tokens=12000,
                    )
                else:
                    ok = (step % 50 == 49)
                    selector.update_outcome(
                        outcomes, "coder", arm[0], arm[1], ok, decay=DECAY,
                        api_ok=True, latency_s=80.0, tokens=12800,
                    )
                if ok:
                    break
        outage_shares.append(ds_out / float(max(1, outage_total)))
        outage_tail_shares.append(ds_out_tail / float(max(1, len(outage_half))))
        rec_tail_shares.append(ds_rec_tail / float(RECOVERY_TAIL))

    return {
        "seeds": len(SEEDS),
        "live_outage_runs": outage_total,
        "live_outage_tail_runs": len(outage_half),
        "deepseek_outage_passes": ds_outage_passes,
        "static_paid_primary_share": 1.0,
        "dts_deepseek_outage_share": _mean(outage_shares),
        "dts_deepseek_outage_tail_share": _mean(outage_tail_shares),
        "recovery_warmup_steps": RECOVERY_WARMUP,
        "recovery_tail_steps": RECOVERY_TAIL,
        "dts_post_outage_recovery_tail_share": _mean(rec_tail_shares),
    }


def run():
    try:
        queue, calls = _load_inputs()
    except Exception as exc:
        return {"error": f"could not load inputs: {exc}"}

    items = queue.get("items") or []

    # 1. Closure & progress taxonomy
    closures = Counter(provenance.classify_closure(it) for it in items)
    raw_done = sum(1 for it in items if it.get("status") == "done")
    sum_cls = closures["verified"] + closures["null_result"] + closures["admin_drained"] + closures["superseded"]
    k228_item = next((it for it in items if it.get("id") == "K228"), None)
    if k228_item is not None:
        tr_k228 = provenance.trace_item("K228", queue, calls)
        k228_vpass = sum(1 for v in provenance.classify_worker_runs({"items": [k228_item]}).values() if v["verified_pass"])
        k228_ok = tr_k228.get("closure_class") == "admin_drained" and k228_vpass == 0
    else:
        k228_ok = closures["admin_drained"] > 0
    fm = flowmap.summary(queue, calls)
    flowmap_ok = (
        fm["finished_items"] + fm["drained_items"] == fm["raw_done_items"] == raw_done
        and fm["drained_items"] == closures["admin_drained"]
    )
    max_at = max((provenance._parse_ts(ev.get("at")) for it in items for ev in (it.get("runs") or []) if ev.get("at")), default=0.0)
    pr = indicators.progress(queue, days=7, now=max_at or None)
    progress_ok = (pr["closed"] + pr["admin_drained"] + pr["superseded"] == pr["raw_done"])
    taxonomy_ok = bool(sum_cls == raw_done and closures["admin_drained"] > 0 and k228_ok and flowmap_ok and progress_ok)
    taxonomy = {
        "ok": taxonomy_ok,
        "closures": dict(closures),
        "raw_done": raw_done,
        "k228_ok": k228_ok,
        "flowmap_finished": fm["finished_items"],
        "flowmap_drained": fm["drained_items"],
        "progress_7d": pr,
    }

    # 2. Slot separation & strict call attribution + unconditional arm=='one' stats
    rcls = provenance.classify_worker_runs(queue)
    bad_vpass = sum(1 for v in rcls.values() if v["verified_pass"] and not v["technical_output"])
    tech_runs = sum(1 for v in rcls.values() if v["technical_output"])
    vpass_runs = sum(1 for v in rcls.values() if v["verified_pass"])

    by_run = defaultdict(list)
    for c in calls:
        rn = str(c.get("run") or "")
        if rn.startswith("worker-"):
            by_run[rn].append(c)

    claim_checker_calls = claim_checker_credited = multi_credited = ambiguous_credited = ambiguous_runs = 0
    arm_one_attempts = 0
    uncond_stats = defaultdict(lambda: {"attempts": 0, "api_ok": 0, "tech_output": 0, "strict_vpass": 0})
    cond_stats = defaultdict(lambda: {"attempts": 0, "api_ok": 0, "strict_vpass": 0})
    coder_runs = []

    ordered_runs = sorted(by_run.items(), key=lambda kv: min(provenance._parse_ts(c.get("t")) for c in kv[1]))
    for rn, cs in ordered_runs:
        rid = flowmap.call_run_id(rn)
        info = rcls.get(rid) if rid else None
        if not info:
            continue
        ordered_cs = [c for _, c in sorted(enumerate(cs), key=lambda ic: (provenance._parse_ts(ic[1].get("t")), ic[0]))]
        attrs = provenance.attribute_run_calls(ordered_cs, info, info["item_id"])
        per_slot_credits = Counter()
        for attr in attrs:
            if attr["slot"] == "claim_checker":
                claim_checker_calls += 1
                if attr["credit"]:
                    claim_checker_credited += 1
            if attr["credit"]:
                per_slot_credits[attr["slot"]] += 1
            if attr["ambiguous"] and attr["credit"]:
                ambiguous_credited += 1
        multi_credited += sum(1 for n in per_slot_credits.values() if n > 1)

        coder_pairs = [(c, a) for c, a in zip(ordered_cs, attrs) if a["slot"] == "coder"]
        if not coder_pairs:
            continue
        if any(a["ambiguous"] for _, a in coder_pairs):
            ambiguous_runs += 1
            continue
        arm_one_attempts += 1
        c0, a0 = coder_pairs[0]
        lbl0 = f"{c0.get('engine')}:{c0.get('model')}"
        uncond_stats[lbl0]["attempts"] += 1
        if a0["api_ok"]:
            uncond_stats[lbl0]["api_ok"] += 1
        if info["technical_output"]:
            uncond_stats[lbl0]["tech_output"] += 1
        if a0["credit"]:
            uncond_stats[lbl0]["strict_vpass"] += 1
        for c_sub, a_sub in coder_pairs[1:]:
            lbl_s = f"{c_sub.get('engine')}:{c_sub.get('model')}"
            cond_stats[lbl_s]["attempts"] += 1
            if a_sub["api_ok"]:
                cond_stats[lbl_s]["api_ok"] += 1
            if a_sub["credit"]:
                cond_stats[lbl_s]["strict_vpass"] += 1
        obs = {}
        for c, a in coder_pairs:
            pm = (c.get("engine"), c.get("model"))
            if pm in (DEEPSEEK, NVIDIA):
                rec = _obs_from_call(c, a)
                if pm not in obs or rec["credit"]:
                    obs[pm] = rec
        if obs:
            coder_runs.append({"ts_str": str(ordered_cs[0].get("t") or ""), "obs": obs})

    attribution_ok = bool(
        bad_vpass == 0
        and vpass_runs < tech_runs
        and claim_checker_calls >= 50
        and claim_checker_credited == 0
        and multi_credited == 0
        and ambiguous_credited == 0
    )
    attribution = {
        "ok": attribution_ok,
        "verified_pass_without_technical": bad_vpass,
        "technical_output_runs": tech_runs,
        "verified_pass_runs": vpass_runs,
        "claim_checker_calls": claim_checker_calls,
        "claim_checker_credited": claim_checker_credited,
        "multi_credited_run_slots": multi_credited,
        "ambiguous_dual_coder_runs": ambiguous_runs,
        "ambiguous_dual_coder_credited": ambiguous_credited,
    }

    # 3. Unconditional arm=='one' stats & strict outage/recovery replay
    replay = _replay_coder_outage_and_recovery(coder_runs)
    selector_audit = {
        "arm_one_attempts": arm_one_attempts,
        "unconditional_first_calls": {k: dict(v) for k, v in sorted(uncond_stats.items())},
        "conditional_followup_calls": {k: dict(v) for k, v in sorted(cond_stats.items())},
        **replay,
    }

    # 4. Hardened spine & planted 4/4 check
    planted = spine.planted_contradiction_check()
    live_spine = spine.audit(queue, calls, repo=REPO)
    spine_gate = {
        "planted": planted,
        "event_spine": live_spine["checks"]["event_spine"],
        "contradictions_total": live_spine["contradictions_total"],
        "status": live_spine["status"],
    }

    return {
        "inputs": {"total_calls": len(calls), "queue_items": len(items)},
        "taxonomy": taxonomy,
        "attribution": attribution,
        "selector_audit": selector_audit,
        "spine_gate": spine_gate,
    }


def rule(r):
    if not isinstance(r, dict) or r.get("error"):
        return {"verdict": "invalid", "why": f"experiment error: {r.get('error') if isinstance(r, dict) else r}"}
    inp = r.get("inputs") or {}
    att = r.get("attribution") or {}
    sa = r.get("selector_audit") or {}
    if (
        inp.get("total_calls", 0) < 1000
        or inp.get("queue_items", 0) < 100
        or sa.get("live_outage_runs", 0) < 6
        or sa.get("arm_one_attempts", 0) < 100
        or att.get("claim_checker_calls", 0) < 50
    ):
        return {"verdict": "invalid", "why": f"insufficient live sample: inputs={inp} outage={sa.get('live_outage_runs')} arm_one={sa.get('arm_one_attempts')} checker={att.get('claim_checker_calls')}"}

    tax = r.get("taxonomy") or {}
    sg = r.get("spine_gate") or {}
    pl = sg.get("planted") or {}
    es = sg.get("event_spine") or {}

    failures = []
    if not tax.get("ok"):
        failures.append("taxonomy gate failed")
    if not att.get("ok"):
        failures.append("attribution gate failed")
    if sa.get("dts_deepseek_outage_tail_share", 1.0) >= 0.25:
        failures.append(f"dts outage tail share {sa.get('dts_deepseek_outage_tail_share')} >= 0.25")
    if sa.get("dts_post_outage_recovery_tail_share", 0.0) < 0.25:
        failures.append(f"dts recovery tail share {sa.get('dts_post_outage_recovery_tail_share')} < 0.25")
    if not (pl.get("passed") and pl.get("caught") == 4):
        failures.append(f"planted {pl.get('caught')}/{pl.get('total')}")
    if not es.get("ok") or sg.get("contradictions_total", 1) != 0:
        failures.append(f"spine event_ok={es.get('ok')} contradictions={sg.get('contradictions_total')}")

    summary = (
        f"vpass={att.get('verified_pass_runs')}/{att.get('technical_output_runs')}, "
        f"checker={att.get('claim_checker_calls')}, "
        f"outage_tail={sa.get('dts_deepseek_outage_tail_share')}, "
        f"recovery_tail={sa.get('dts_post_outage_recovery_tail_share')}, "
        f"planted={pl.get('caught')}/{pl.get('total')}, "
        f"contra={sg.get('contradictions_total')}"
    )
    if failures:
        return {"verdict": "fails", "why": f"{'; '.join(failures)} ({summary})"}
    return {"verdict": "holds", "why": f"all 4 epistemic hygiene gates passed ({summary})"}
