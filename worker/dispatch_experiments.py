#!/usr/bin/env python3
"""Start the experiments that open queue items name (experiments/README.md), by script; no model.
    python3 -I worker/dispatch_experiments.py QUEUE_WORKTREE REPO [MAX]
An item carries {"experiment": {"name": NAME}}; when experiments/NAME.py exists on main and the item is open, it moves
open -> scheduled (outcome dispatch) and experiment.yml starts with the item; that run's record job moves it on."""
import json, os, re, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import queue_ops as Q  # noqa: E402


CLOSED = ("done", "parked")


def moot(q, i):
    """The parent this experiment was split from is already closed: its run has nothing left to decide. K120 ran 4 minutes
    after its parent K101 was decided by exact computation and went invalid on a stub (run 46845766478, 2026-12-02)."""
    p = next((x for x in q["items"] if x["id"] == i.get("split_from")), None)
    return p is not None and p.get("status") in CLOSED


def _gpu_ready(i):
    """K214: an experiment item the GPU rules can judge: CPU minutes, run cap, numeric share."""
    e = i.get("experiment") or {}

    def pick(k):
        v = i.get(k)
        return e.get(k) if v is None else v

    share = pick("share")
    return (pick("cpu_minutes") is not None and pick("run_cap") is not None
            and isinstance(share, (int, float)) and not isinstance(share, bool))


def report_gpu(q, todo):
    """K214: print each ready item the GPU rules qualify, without launching any run."""
    by_id = {i["id"]: i for i in q.get("items", [])}
    for item_id, _name in todo:
        i = by_id.get(item_id)
        if not i or not _gpu_ready(i):
            continue
        verdict = Q.gpu_qualifies(i)
        if isinstance(verdict, tuple) and len(verdict) == 2:
            ok, reason = verdict
        else:
            ok, reason = bool(verdict), ""
        if ok:
            rung = Q.GPU_LADDER[0] if Q.GPU_LADDER else ""
            print(f"{item_id}: GPU qualifying ({reason}); first ladder rung: {rung}")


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
    q = Q.load(wt)
    todo = ready(q, repo)[:n]
    report_gpu(q, todo)
    start = start or (lambda name, item: subprocess.run(["gh", "workflow", "run", "experiment.yml", "-R", os.environ.get("GITHUB_REPOSITORY", ""),
                                                          "--ref", "main", "-f", f"name={name}", "-f", f"item={item}"]).returncode)
    started = []
    for item, name in todo:
        if Q.move(wt, "experiment-dispatch", item, "dispatch", f"experiment {name} started") != 0:
            continue
        if start(name, item) == 0:
            started.append(item)
        else:   # the move happened but the run did not start: the record of a lost run puts it back
            Q.move(wt, "experiment-dispatch", item, "lost", f"experiment {name} could not be started", allow_failed=True)
    print(f"experiments started: {started}")
    return 0


if __name__ == "__main__":
    a = sys.argv[1:]
    sys.exit(main(a[0], a[1], int(a[2]) if len(a) > 2 else 3))
