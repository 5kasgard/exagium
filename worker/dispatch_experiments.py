#!/usr/bin/env python3
"""Start the experiments that open queue items name (experiments/README.md), by script; no model.
    python3 -I worker/dispatch_experiments.py QUEUE_WORKTREE REPO [MAX]
An item carries {"experiment": {"name": NAME}}; when experiments/NAME.py exists on main and the item is open, it moves
open -> scheduled (outcome dispatch) and experiment.yml starts with the item; that run's record job moves it on."""
import json, os, re, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import queue_ops as Q  # noqa: E402


def _actor():
    rid = os.environ.get("GITHUB_RUN_ID", "").strip()
    return f"experiment-dispatch-run{rid}" if rid.isdigit() else "experiment-dispatch"


CLOSED = ("done", "parked")

GPU_LADDER = ['kaggle_t4', 'modal_t4', 'modal_l4', 'modal_a10', 'modal_a100']
# USD per billed second: modal.com/pricing fetched 2026-12-10 (queue Q101); Kaggle is $0 within its weekly GPU quota.
GPU_RATES = {'kaggle_t4': 0, 'modal_t4': 0.000150, 'modal_l4': 0.000206,
             'modal_a10': 0.000275, 'modal_a100': 0.000608}


def next_gpu(current):
    """The next rung up the GPU ladder, or None at the top."""
    try:
        return GPU_LADDER[GPU_LADDER.index(current) + 1]
    except (ValueError, IndexError):
        return None


def gpu_cost_record(gpu, startup_s, run_s):
    """One run's GPU cost: billed seconds (startup plus run) at the ladder rate."""
    billed = startup_s + run_s
    return {"gpu_type": gpu, "billed_seconds": billed,
            "usd": round(billed * GPU_RATES[gpu], 6)}


def moot(q, i):
    """The parent this experiment was split from is already closed: its run has nothing left to decide. K120 ran 4 minutes
    after its parent K101 was decided by exact computation and went invalid on a stub (run 46845766478, 2026-12-02).
    A parent parked for a smaller split (split.failed_leaf) is not closed: the splitter re-cuts it, and its experiment
    is the evidence the next cut needs. Counting it closed deadlocked K260/K377 (2026-12-19..22): the dispatcher skipped
    K377 as moot, and the splitter held K260 busy while K377 stayed open, so orphans K261/K265 never moved."""
    p = next((x for x in q["items"] if x["id"] == i.get("split_from")), None)
    if p is None or p.get("status") not in CLOSED:
        return False
    import split as SP   # lazy: split imports the model layer, which ready() needs only for a parked parent
    return not SP.failed_leaf(p)


def gpu_qualifies(cpu_minutes, run_cap_minutes, numeric_share):
    """K212: the GPU trigger rule, pure. A run belongs on a GPU only when it is long enough to amortise the
    transfer (over 20 minutes, or it has hit its own run cap) AND the machine profile says at least 70% of
    its time is batchable numeric code (both thresholds fixed in queue Q101's rule, 2026-12-11; hypotheses, not
    measured). Returns (True, reason) or (False, the failing condition)."""
    if numeric_share is None:
        return False, "no machine profile (numeric share missing)"
    if cpu_minutes <= 20 and (run_cap_minutes is None or cpu_minutes < run_cap_minutes):
        return False, "CPU run is under 20 minutes and under its cap"
    if numeric_share < 0.70:
        return False, f"numeric share {numeric_share:.2f} is below 0.70"
    return True, "long run with at least 70% batchable numeric time"


def ready(q, repo):
    out = []
    for i in q["items"]:
        n = (i.get("experiment") or {}).get("name", "")
        if i.get("status") == "open" and re.fullmatch(r"[a-z0-9_]+", n or "") and os.path.isfile(os.path.join(repo, "experiments", n + ".py")) \
                and all(next((x for x in q["items"] if x["id"] == b), {}).get("status") == "done" for b in i.get("blocked_by", [])):
            if moot(q, i):
                print(f"{i['id']}: not started, parent {i['split_from']} is closed (for the Claude tier to close or redirect)")
                continue
            out.append((i["id"], n))
    return out


def main(wt, repo, n=3, start=None):
    Q.sync(wt)
    todo = ready(Q.load(wt), repo)[:n]
    start = start or (lambda name, item: subprocess.run(["gh", "workflow", "run", "experiment.yml", "-R", os.environ.get("GITHUB_REPOSITORY", ""),
                                                          "--ref", "main", "-f", f"name={name}", "-f", f"item={item}"]).returncode)
    started = []
    for item, name in todo:
        if Q.move(wt, _actor(), item, "dispatch", f"experiment {name} started") != 0:
            continue
        if start(name, item) == 0:
            started.append(item)
        else:   # the move happened but the run did not start: the record of a lost run puts it back
            Q.move(wt, _actor(), item, "lost", f"experiment {name} could not be started", allow_failed=True)
    print(f"experiments started: {started}")
    return 0


if __name__ == "__main__":
    a = sys.argv[1:]
    sys.exit(main(a[0], a[1], int(a[2]) if len(a) > 2 else 3))
