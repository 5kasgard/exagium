"""Measure store/build.py skipped inputs by source (queue K393): how many records the build skipped, per source."""
import importlib.util, inspect, os, tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

PLAN = ("Question: how many inputs does store/build.py skip on the repo's current ledger and results, and from which "
        "sources? Method: call the skipped-by-source reporting that K187 added in store/build.py, in process (the module "
        "is loaded from its file, no subprocess), pointing it at a temporary directory if it takes one. Record by_source "
        "with the largest source first, the total skipped and the number of sources. Rule, fixed before the run: holds if "
        "by_source is a non-empty dict of non-negative integers whose sum equals total_skipped; invalid if the function "
        "is not found, raised, or by_source is empty; fails otherwise. store/build.py is not edited here: ingesting the "
        "skipped per-item proposals is left to the owner.")


def run():
    spec = importlib.util.spec_from_file_location("store_build", os.path.join(ROOT, "store", "build.py"))
    B = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(B)
    fns = [f for n, f in vars(B).items() if callable(f) and "skipped" in n and "source" in n]
    if len(fns) != 1:
        return {"error": f"expected one skipped-by-source function in store/build.py, found {len(fns)}"}
    fn = fns[0]
    with tempfile.TemporaryDirectory(prefix="skipped-") as tmp:
        counts = fn(tmp) if inspect.signature(fn).parameters else fn()
    pairs = [(str(k), int(v)) for k, v in dict(counts).items()]
    by_source = dict(sorted(pairs, key=lambda kv: (-kv[1], kv[0])))
    return {"by_source": by_source, "total_skipped": sum(by_source.values()), "sources": len(by_source)}


def rule(result):
    bs = result.get("by_source") if isinstance(result, dict) else None
    if not isinstance(bs, dict) or not bs:
        return {"verdict": "invalid", "why": "no skipped-by-source counts"}
    if not all(isinstance(v, int) and not isinstance(v, bool) and v >= 0 for v in bs.values()):
        return {"verdict": "fails", "why": "by_source has a count that is not a non-negative integer"}
    total = result.get("total_skipped")
    if sum(bs.values()) != total:
        return {"verdict": "fails", "why": f"by_source sums to {sum(bs.values())}, total_skipped is {total}"}
    top = max(bs, key=lambda k: (bs[k], k))
    return {"verdict": "holds", "why": f"largest source {top} with {bs[top]} skipped of {total}"}
