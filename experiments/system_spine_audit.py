"""Pre-registered live end-to-end audit of system connective tissue (S1-01/02/05/11 + spine + views)."""
import json
import os
import subprocess
import sys
import tempfile

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from fabric.dash import snapshot  # noqa: E402
from store import build as store_build, query as store_query  # noqa: E402
from worker import flowmap, generate, graph_q, shift_brief, spine, split  # noqa: E402

PLAN = (
    "Question (connective-tissue end-to-end audit; zero LLM calls): Does the unified system spine hold across live "
    "stage boundaries (proposals rolling governor S1-01, splitter->tier lane tagging S1-02, generator event spine "
    "S1-05, store actor_measure/loop_health ingestion S1-11, cross-stage contract checks in worker/spine.py, and "
    "all 3 views graph_q/shift_brief/snapshot <= 2048 B) over live origin/pilot/lgn-20261115, origin/worker-runs, "
    "origin/proposals, and origin/router-runs, while planted_contradiction_check() catches 3/3 planted faults? "
    "Protocol: read-only fetch/show across remote branches, build store/ in a temporary directory cleaned up after "
    "measurement, evaluate planted contradictions + live spine checks + 3 views + stage-joint smoke checks. "
    "Decision rule fixed before run: invalid if any load fails or total_calls < 1000 or queue_items < 100 or "
    "proposer_total < 1000; holds iff planted catches 3/3, worker_runs_skipped == 0 with >= 5 all / >= 1 72h "
    "actor_measure rows and both loop:proposer & loop:worker in loop_health, graph_q & shift_brief fit <= 2048 B "
    "with spine summaries and snapshot.spine available, S1-01/02/05 smoke checks pass, and live_spine shows "
    "split_tier ok, slots_ledger ok, classify_backlog schema_aligned with 0 not_now_in_splitter, touch_piles ok, "
    "and event_spine ok; fails otherwise."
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


def _stage_joint_checks(proposer_detail):
    s1_01_eval = int((proposer_detail or {}).get("evaluated") or 0)
    s1_01_verdict = (proposer_detail or {}).get("verdict")
    sub_auto = {
        "title": "Calibrate threshold boundary in audit probe module",
        "files": ["experiments/exp_probe.py"],
        "test": "experiments/test_experiments.py",
        "context": "Ensure auto-merge lane alignment.",
        "new": False,
        "next": "Update experiments/exp_probe.py and verify with experiments/test_experiments.py.",
    }
    sub_owner = {
        "title": "Tighten worker helper gate check in spine audit",
        "files": ["worker/helper_x.py"],
        "test": "worker/test_worker.py",
        "context": "Ensure owner lane alignment.",
        "new": False,
        "next": "Update worker/helper_x.py and verify with worker/test_worker.py.",
    }
    ok_auto, _ = split.check(sub_auto, {"experiments/exp_probe.py": 40}, ["experiments/test_experiments.py"])
    ok_owner, _ = split.check(sub_owner, {"worker/helper_x.py": 40}, ["worker/test_worker.py"])
    s1_02_ok = bool(
        ok_auto and ok_auto.get("lane") == "auto"
        and ok_owner and ok_owner.get("lane") == "owner"
        and "merge without a person" in split.PROMPT.lower()
    )
    old_rid = os.environ.get("GITHUB_RUN_ID")
    try:
        os.environ["GITHUB_RUN_ID"] = "99999"
        actor = generate._actor()
        s1_05_ok = (flowmap.event_run_id(actor) == "99999")
    finally:
        if old_rid is None:
            os.environ.pop("GITHUB_RUN_ID", None)
        else:
            os.environ["GITHUB_RUN_ID"] = old_rid
    return {
        "s1_01_evaluated": s1_01_eval,
        "s1_01_verdict": s1_01_verdict,
        "s1_02_ok": s1_02_ok,
        "s1_05_ok": s1_05_ok,
    }


def run():
    pilot_ref = _ensure_ref(REPO, "pilot/lgn-20261115")
    wr_ref = _ensure_ref(REPO, "worker-runs")
    prop_ref = _ensure_ref(REPO, "proposals")
    rr_ref = _ensure_ref(REPO, "router-runs")

    q_raw = subprocess.check_output(["git", "-C", REPO, "show", f"{pilot_ref}:audit/2026-11-17/queue.json"], text=True)
    queue = json.loads(q_raw)
    c_raw = subprocess.check_output(["git", "-C", REPO, "show", f"{wr_ref}:ledger/calls.jsonl"], text=True)
    calls = [json.loads(line) for line in c_raw.splitlines() if line.strip()]

    with tempfile.TemporaryDirectory() as tmp:
        db_path = os.path.join(tmp, "audit_forge.db")
        db = store_build.build(
            REPO, db_path, ref=prop_ref, router_runs_ref=rr_ref,
            worker_runs_ref=wr_ref, pilot_ref=pilot_ref,
        )
        try:
            actors_rows = store_query.actors(db)
            loops_rows = store_query.loops(db)
            exp_summary = store_query.experiments(db)
            wr_skipped = db.execute("select count(*) from skipped where path like '%worker-runs%'").fetchone()[0]
            live_spine = spine.audit(queue, calls, repo=REPO, db=db)
        finally:
            db.close()

    lp_map = {lp["loop"]: lp for lp in loops_rows}
    # S1-01 tests the historical board rule, not current scoped allocation.
    proposer_det = (lp_map.get("loop:proposer:historical_board") or lp_map.get("loop:proposer") or {}).get("detail") or {}
    worker_lp = lp_map.get("loop:worker") or {}
    planted = spine.planted_contradiction_check()

    gq_text = graph_q.cap(graph_q.Record(queue, []).spine(repo=REPO), 2048)
    sb_text = shift_brief.render_brief(REPO, queue=queue, prs=[], max_bytes=2048)
    snap = snapshot.spine_part(queue, calls=calls, repo=REPO)

    return {
        "inputs": {
            "total_calls": len(calls),
            "queue_items": len(queue.get("items") or []),
            "proposer_total": int(proposer_det.get("total") or 0),
        },
        "planted": planted,
        "store": {
            "worker_runs_skipped": int(wr_skipped),
            "actor_measure_all": sum(1 for a in actors_rows if a.get("window") == "all"),
            "actor_measure_72h": sum(1 for a in actors_rows if a.get("window") == "72h"),
            "loops_present": sorted(lp_map),
            "loops": {k: {"status": v.get("status"), "value": v.get("value")} for k, v in lp_map.items()},
            "proposer_detail": proposer_det,
            "worker_detail": worker_lp.get("detail") or {},
            "experiments_count": exp_summary.get("count", 0),
        },
        "views": {
            "graph_q_bytes": len(gq_text.encode("utf-8")),
            "graph_q_ok": "Spine status:" in gq_text,
            "shift_brief_bytes": len(sb_text.encode("utf-8")),
            "shift_brief_ok": "Spine:" in sb_text,
            "snapshot_ok": bool(snap.get("available")) and ("checks_ok" in snap),
            "snapshot": snap,
        },
        "joints": _stage_joint_checks(proposer_det),
        "live_spine": live_spine,
    }


def rule(r):
    if not isinstance(r, dict) or r.get("error"):
        return {"verdict": "invalid", "why": f"experiment error: {r.get('error') if isinstance(r, dict) else r}"}
    inp = r.get("inputs") or {}
    if inp.get("total_calls", 0) < 1000 or inp.get("queue_items", 0) < 100 or inp.get("proposer_total", 0) < 1000:
        return {"verdict": "invalid", "why": f"insufficient live inputs: {inp}"}

    planted = r.get("planted") or {}
    st = r.get("store") or {}
    vw = r.get("views") or {}
    jt = r.get("joints") or {}
    sp = r.get("live_spine") or {}
    ch = sp.get("checks") or {}
    cb = ch.get("classify_backlog") or {}

    failures = []
    if not planted.get("passed"):
        failures.append(f"planted {planted.get('caught')}/{planted.get('total')}")
    if st.get("worker_runs_skipped", -1) != 0:
        failures.append(f"worker_runs_skipped={st.get('worker_runs_skipped')}")
    if st.get("actor_measure_all", 0) < 5 or st.get("actor_measure_72h", 0) < 1:
        failures.append(f"actor_measure all={st.get('actor_measure_all')} 72h={st.get('actor_measure_72h')}")
    if not ({"loop:proposer", "loop:worker"} <= set(st.get("loops_present") or [])):
        failures.append(f"loops_present={st.get('loops_present')}")
    if not (vw.get("graph_q_ok") and vw.get("graph_q_bytes", 9999) <= 2048):
        failures.append(f"graph_q ok={vw.get('graph_q_ok')} bytes={vw.get('graph_q_bytes')}")
    if not (vw.get("shift_brief_ok") and vw.get("shift_brief_bytes", 9999) <= 2048):
        failures.append(f"shift_brief ok={vw.get('shift_brief_ok')} bytes={vw.get('shift_brief_bytes')}")
    if not vw.get("snapshot_ok"):
        failures.append("snapshot_ok=False")
    if not (jt.get("s1_01_evaluated") == 1000 and jt.get("s1_02_ok") and jt.get("s1_05_ok")):
        failures.append(f"joints={jt}")
    if not (ch.get("split_tier") or {}).get("ok"):
        failures.append("split_tier not ok")
    if not (ch.get("slots_ledger") or {}).get("ok"):
        failures.append("slots_ledger not ok")
    if not cb.get("schema_aligned") or cb.get("not_now_in_splitter"):
        failures.append(f"classify_backlog aligned={cb.get('schema_aligned')} not_now={cb.get('not_now_in_splitter')}")
    if not (ch.get("touch_piles") or {}).get("ok"):
        failures.append("touch_piles not ok")
    if not (ch.get("event_spine") or {}).get("ok"):
        failures.append("event_spine not ok")

    loop_status = st.get("loops") or {}
    p_verdict = (loop_status.get("loop:proposer:historical_board") or loop_status.get("loop:proposer") or {}).get("status")
    allocation = (loop_status.get("loop:proposer") or {}).get("status")
    w_status = ((st.get("loops") or {}).get("loop:worker") or {}).get("status")
    tp_cnt = (ch.get("touch_piles") or {}).get("pile_count")
    summary = (f"contradictions={sp.get('contradictions_total')} touch_piles={tp_cnt} "
               f"historical_proposer={p_verdict} allocation={allocation} worker={w_status}")
    if failures:
        return {"verdict": "fails", "why": f"{'; '.join(failures)} ({summary})"}
    return {"verdict": "holds", "why": f"all connective-tissue gates passed; {summary}"}
