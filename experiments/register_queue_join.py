"""P35 Q103 step 1: experiment skeleton. Inputs are read from git at a fixed pilot commit and checked by blob prefix.
The Scope A/B counting is not written yet, so rule() is an invalid stub."""
import os, subprocess
import graph_truth as G

COMMIT = "aeb7af1049e80e0502136eda77f78de36c7c1782"
REG_PATH = "audit/findings/register.jsonl"
QUEUE_PATH = "audit/2026-11-17/queue.json"
REG_BLOB = "6efb1bdf5a90"
QUEUE_BLOB = "6bc7dedbee90"
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

PLAN = ("Q103 join of audit/findings/register.jsonl with audit/2026-11-17/queue.json at pilot commit "
        "aeb7af1049e8, read with git. If either file is unreadable or its blob differs from the pinned prefix, the run is "
        "missing. Scope A and Scope B measures and the 'holds' counts: NOT PROVIDED in the item's NEXT STEP as received, "
        "so not written here; the rule stays invalid until they are supplied.")


def _blob(path):
    try:
        return subprocess.run(["git", "rev-parse", f"{COMMIT}:{path}"], capture_output=True, text=True,
                              cwd=ROOT, check=True).stdout.strip()
    except subprocess.CalledProcessError:
        return None


def run():
    b_reg, b_queue = _blob(REG_PATH), _blob(QUEUE_PATH)
    if b_reg is None or b_queue is None or not b_reg.startswith(REG_BLOB) or not b_queue.startswith(QUEUE_BLOB):
        return {"missing": True}
    try:
        q, reg, _sha = G.load(COMMIT)
    except subprocess.CalledProcessError:
        return {"missing": True}
    return {"missing": False, "register": reg, "queue": q["items"]}


def rule(r):
    return {"verdict": "invalid", "why": "counts not yet computed"}
