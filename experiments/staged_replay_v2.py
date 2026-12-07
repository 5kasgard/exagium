"""P5e v2 experiment: variance-stabilized two-lane martingale replay on origin/proposals."""
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
if HERE not in sys.path:
    sys.path.insert(0, HERE)
if os.path.join(REPO, "runner", "proposals") not in sys.path:
    sys.path.insert(0, os.path.join(REPO, "runner", "proposals"))

import staged_replay as SR  # noqa: E402
from staged import DEFAULT_C, staged_select  # noqa: E402

LAM = 0.5
CUT = 0.1
C_SCALE = DEFAULT_C
BATCH_SIZE = 16
MIN_PROPOSALS = 100
MAX_COST_RATIO = 0.60
MIN_BEATS_LINEAR_RECALL = 0.90

PLAN = (
    "P5e v2 replay after run 47704846855 exposed two defects in fixed lam=0.5 single-baseline selection: "
    "(1) fixed lam=0.5 Kelly-overbet on adult where disagreement rate (~0.08) exceeded 2*(p_+ - p_-)/lam (0/43 recalled), "
    "and (2) gating candidates strictly cheaper in whole-run Ir/item than label-linear against label-linear rejected valid "
    "accuracy-cost Pareto proposals. Replay every proposal on origin/proposals with peritem.json and result.json through "
    "runner/proposals/staged.py staged_select(adaptive=True, lam=0.5, c_scale=sqrt(1/3), cut=0.1) using two deterministic "
    "lanes: candidates with whole-run Ir/item < label-linear compare against majority floor, while others compare against "
    "label-linear. Protocols: batch_martingale (batches of 16, keep=0.5) and online_martingale (keep=1.0). Decision rule, "
    "fixed before the run: invalid if data cannot be read or total_proposals < 100; holds iff at least one protocol reaches "
    "cost_ratio <= 0.60, front_recall == 1.0, and beats_linear_recall >= 0.90; fails otherwise."
)


def _load_baselines_live(repo=REPO):
    lin_cost = {}
    maj_scores = {}
    for task in SR.TASKS:
        path = os.path.join(repo, "runner", "results", "2026-11-20-p5a", f"dev-{task}.json")
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
        cands = data["candidates"]
        n = len(cands["label-linear"]["items"])
        lin_cost[task] = float(cands["label-linear"]["ir_n"]) / n
        maj_key = "majority" if "majority" in cands else "label-majority"
        maj_scores[task] = [int(it["score"]) for it in cands[maj_key]["items"]]
    return lin_cost, maj_scores


def _load_fixture_v2(path):
    src, linear, records, skipped = SR._load_fixture(path)
    with open(path, encoding="utf-8") as fh:
        raw = json.load(fh)
    lin_cost = {}
    maj_scores = {}
    for task, lin in linear.items():
        raw_cost = (raw.get("linear_cost") or {}).get(task)
        lin_cost[task] = float(raw_cost) if raw_cost is not None else float("inf")
        raw_maj = (raw.get("majority") or {}).get(task)
        maj_scores[task] = [int(x) for x in raw_maj] if raw_maj is not None else [0] * len(lin)
    return src, linear, records, skipped, lin_cost, maj_scores


def _eval_protocol_v2(by_task, linear, maj_scores, lin_cost, front, proto):
    per_task = {}
    tot_props = 0
    tot_full = 0
    tot_scored = 0
    tot_bl = 0
    tot_bl_kept = 0
    tot_front = 0
    tot_front_kept = 0

    for task, recs in sorted(by_task.items()):
        n = len(linear[task])
        folds = SR._folds(n)
        t_lin = linear[task]
        t_maj = maj_scores[task]
        t_lin_cost = lin_cost[task]
        diffs = {}
        low_cost_count = 0
        for r in recs:
            c_cost = r.get("ir_per_item_with_startup")
            if c_cost is None:
                c_cost = r.get("ir_per_item")
            use_maj = c_cost is not None and float(c_cost) < t_lin_cost
            if use_maj:
                low_cost_count += 1
            ref = t_maj if use_maj else t_lin
            diffs[r["name"]] = [float(c - b) for c, b in zip(r["scores"], ref)]

        kept = set()
        scored = 0
        if proto == "batch_martingale":
            for start in range(0, len(recs), BATCH_SIZE):
                batch = recs[start:start + BATCH_SIZE]
                sub = {r["name"]: diffs[r["name"]] for r in batch}
                res = staged_select(sub, folds, lam=LAM, cut=CUT, keep=0.5, adaptive=True, c_scale=C_SCALE)
                kept.update(res["survivors"])
                scored += res["scored_items"]
        elif proto == "online_martingale":
            for r in recs:
                res = staged_select({r["name"]: diffs[r["name"]]}, folds, lam=LAM, cut=CUT, keep=1.0,
                                    adaptive=True, c_scale=C_SCALE)
                kept.update(res["survivors"])
                scored += res["scored_items"]
        else:
            raise ValueError(proto)

        full = len(recs) * n
        bl_names = {r["name"] for r in recs if r["beats_linear"]}
        fr_names = {r["name"] for r in recs if r["name"] in front}
        bl_kept = len(bl_names & kept)
        fr_kept = len(fr_names & kept)
        per_task[task] = {
            "proposals": len(recs),
            "low_cost_lane": low_cost_count,
            "kept": len(kept),
            "full_items": full,
            "scored_items": scored,
            "cost_ratio": round(scored / full, 6) if full else 0.0,
            "beats_linear_total": len(bl_names),
            "beats_linear_kept": bl_kept,
            "beats_linear_recall": round(bl_kept / len(bl_names), 6) if bl_names else 1.0,
            "front_total": len(fr_names),
            "front_kept": fr_kept,
            "front_recall": round(fr_kept / len(fr_names), 6) if fr_names else 1.0,
        }
        tot_props += len(recs)
        tot_full += full
        tot_scored += scored
        tot_bl += len(bl_names)
        tot_bl_kept += bl_kept
        tot_front += len(fr_names)
        tot_front_kept += fr_kept

    return {
        "total_proposals": tot_props,
        "full_items": tot_full,
        "scored_items": tot_scored,
        "cost_ratio": round(tot_scored / tot_full, 6) if tot_full else 0.0,
        "beats_linear_total": tot_bl,
        "beats_linear_kept": tot_bl_kept,
        "beats_linear_recall": round(tot_bl_kept / tot_bl, 6) if tot_bl else 1.0,
        "front_total": tot_front,
        "front_kept": tot_front_kept,
        "front_recall": round(tot_front_kept / tot_front, 6) if tot_front else 1.0,
        "by_task": per_task,
    }


def run():
    fixture = os.environ.get("EXAGIUM_STAGED_FIXTURE")
    try:
        if fixture:
            src, linear, records, skipped, lin_cost, maj_scores = _load_fixture_v2(fixture)
        else:
            src, linear, records, skipped = SR._load_live(REPO)
            lin_cost, maj_scores = _load_baselines_live(REPO)
    except Exception as e:
        return {"status": "error", "error": f"{type(e).__name__}: {e}"}

    if len(records) < MIN_PROPOSALS:
        return {
            "status": "invalid",
            "source": src,
            "total_proposals": len(records),
            "skipped": skipped,
            "error": f"total_proposals={len(records)} < {MIN_PROPOSALS}",
        }

    by_task = {}
    for r in records:
        by_task.setdefault(r["task"], []).append(r)
    front = SR._front_names(records)
    protocols = {
        proto: _eval_protocol_v2(by_task, linear, maj_scores, lin_cost, front, proto)
        for proto in ("batch_martingale", "online_martingale")
    }
    return {
        "status": "ok",
        "source": src,
        "lam": LAM,
        "cut": CUT,
        "c_scale": round(C_SCALE, 6),
        "total_proposals": len(records),
        "skipped": skipped,
        "front_names": sorted(front),
        "linear_ir_with_startup": {k: round(v, 2) for k, v in sorted(lin_cost.items())},
        "protocols": protocols,
    }


def rule(result):
    if result.get("status") != "ok":
        return {"verdict": "invalid", "why": result.get("error") or "data unavailable or too small"}
    total = int(result.get("total_proposals", 0))
    if total < MIN_PROPOSALS:
        return {"verdict": "invalid", "why": f"only {total} proposals (< {MIN_PROPOSALS})"}
    protos = result.get("protocols") or {}
    winners = []
    parts = []
    for name in ("batch_martingale", "online_martingale"):
        p = protos.get(name)
        if not p:
            continue
        cr = float(p["cost_ratio"])
        fr = float(p["front_recall"])
        br = float(p["beats_linear_recall"])
        parts.append(
            f"{name}: cost_ratio={cr:.4f}, front_recall={fr:.4f} ({p['front_kept']}/{p['front_total']}), "
            f"beats_linear_recall={br:.4f} ({p['beats_linear_kept']}/{p['beats_linear_total']})"
        )
        if cr <= MAX_COST_RATIO and fr == 1.0 and br >= MIN_BEATS_LINEAR_RECALL:
            winners.append(name)
    summary = "; ".join(parts)
    if winners:
        return {"verdict": "holds", "why": f"{', '.join(winners)} met all thresholds (n={total}): {summary}"}
    return {
        "verdict": "fails",
        "why": (
            f"no protocol met cost_ratio <= {MAX_COST_RATIO}, front_recall == 1.0, "
            f"beats_linear_recall >= {MIN_BEATS_LINEAR_RECALL} (n={total}): {summary}"
        ),
    }
