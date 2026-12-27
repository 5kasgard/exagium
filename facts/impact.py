"""Reconcile recorded fact observations into scoped, advisory review intents.

The fact checker reports newly checked changes. This read-only projection instead
describes the *last recorded* observation relative to the current register, even
between probes. It never changes a fact, declares an artifact invalid, runs a
probe, or authorizes an action. Provenance links (including historical citations)
are possible review targets, not proof of live dependency.

python3 -I facts/impact.py REPO_ROOT STATUS_JSON --as-of ISO_TIME
"""
import argparse
import datetime as dt
import json
import math
from pathlib import Path
import sys

if __package__:
    from .provenance import ProvenanceGraph
else:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from provenance import ProvenanceGraph


def timestamp(raw):
    if not isinstance(raw, str):
        return None
    try:
        t = dt.datetime.fromisoformat(raw.replace("Z", "+00:00"))
    except ValueError:
        return None
    return t if t.tzinfo is not None else None


def observation(fact, record, now):
    """Separate last successful observation, current comparison and uncertainty.

    'same' belongs to the register used by check.py at the time of its
    observation. Do not use it to compare with a possibly changed register.
    A later error leaves the previous observation in place, not a new value.
    """
    if not isinstance(record, dict):
        return {"state": "unknown", "reason": "missing_or_malformed_observation"}
    at = timestamp(record.get("at"))
    if at is None or at > now or "value" not in record or type(record.get("same")) is not bool:
        return {"state": "unknown", "reason": "missing_malformed_or_future_success"}
    interval = fact.get("recheck_days", 1)  # existing check.py default
    if (type(interval) not in (int, float) or interval <= 0
            or (type(interval) is float and not math.isfinite(interval))):
        return {"state": "unknown", "reason": "invalid_recheck_interval"}
    # Match check.py's equality semantics; its recorded 'same' may belong to an old register.
    matches = record["value"] == fact["value"]
    reasons = ["probe_identity_unverified"]
    if (now - at).total_seconds() / 86400 >= interval:
        reasons.append("due_for_recheck")
    if "error" in record or "error_at" in record:
        error_at = timestamp(record.get("error_at"))
        if error_at is None or error_at > now or error_at == at:
            reasons.append("uncertain_error_time")
        elif error_at > at:
            reasons.append("later_probe_failed")
    if record["same"] != matches:
        reasons.append("register_comparison_changed")
    # The record does not bind the probe definition to a revision: even a
    # matching recent observation is not independent verification of a new probe.
    return {"state": "observed_match" if matches else "observed_mismatch",
            "observed_at": at.isoformat(), "uncertainty": reasons}


def reconcile(register, status, graph, now):
    """Full recomputation: no retained cache, no side effects, no model or network."""
    if not isinstance(now, dt.datetime) or now.tzinfo is None:
        raise ValueError("as-of time must be timezone-aware")
    if not isinstance(status, dict) or not isinstance(register, dict):
        raise ValueError("register and status must be objects")
    records, changes, targets = {}, {}, set()
    for fact in sorted(register["facts"], key=lambda f: f["id"]):
        fid = fact["id"]
        if not isinstance(fid, str) or not fid or fid in records:
            raise ValueError("missing or duplicate registered fact id")
        rec = observation(fact, status.get(fid), now)
        records[fid] = rec
        if rec["state"] != "observed_mismatch":
            continue
        seed = f"fact:{fid}"
        if seed not in graph.nodes:
            raise ValueError(f"provenance graph missing registered root {seed}")
        cascade = graph.invalidate_cascade(seed)
        targets.update(cascade["affected"])
        changes[fid] = {
            "registered_references": fact.get("cited_by", []),
            "review_targets": cascade["affected"],
            "paths": cascade["paths"],
        }
    return {"as_of": now.isoformat(), "graph": graph.summary(), "observations": records,
            "review_intents": changes, "distinct_review_targets": sorted(targets),
            "unregistered_status_ids": sorted(set(status) - set(records))}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("status", type=Path)
    parser.add_argument("--as-of", required=True)
    args = parser.parse_args(argv)
    now = timestamp(args.as_of)
    if now is None:
        parser.error("--as-of must be a timezone-aware ISO timestamp")
    register = json.loads((args.root / "facts/register.json").read_text(encoding="utf-8"))
    status = json.loads(args.status.read_text(encoding="utf-8"))
    graph = ProvenanceGraph.from_repo(args.root)
    print(json.dumps(reconcile(register, status, graph, now), sort_keys=True, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
