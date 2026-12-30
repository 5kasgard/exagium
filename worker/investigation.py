"""Optional evidence-conditioned question, procedure selection and result retention.

Questions are supplied by trusted interpretation callables, not by a mandatory
workflow or by text in an observation. This small pure-data adapter is not a
universal objective system; neither a question nor a retained record grants
execution authority or changes parent completion.
"""
from dataclasses import dataclass
import base64
import json

if __package__:
    from . import process_formulation as pf
else:
    import process_formulation as pf


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True,
                      allow_nan=False).encode()


def identity(value):
    return pf.digest(canonical(value))


@dataclass(frozen=True)
class Interpretation:
    name: str
    revision: str
    propose: object   # (observation, context) -> finite question specs, or no questions
    prepare: object   # (question, observation, context) -> roots, ops, verifier, rank
    followups: object # (question, independently verified output bytes) -> data questions
    project: object = None # optional data view; opaque bytes remain recoverable


def questions(observation, context, interpretations):
    """Materialise competing question specifications from trusted interpretations."""
    seen, result = set(), []
    for adapter in interpretations:
        if not adapter.name or not adapter.revision or (adapter.name, adapter.revision) in seen:
            raise ValueError("ambiguous interpretation")
        seen.add((adapter.name, adapter.revision))
        for spec in adapter.propose(observation, context):
            if not isinstance(spec, dict) or not isinstance(spec.get("purpose"), str) or not spec["purpose"]:
                raise ValueError("invalid question specification")
            # Copy data rather than allow a callback or a mutable identity into a record.
            question = json.loads(canonical({"interpretation": adapter.name,
                                             "revision": adapter.revision, "spec": spec}))
            question["id"] = identity(question)
            result.append((question, adapter))
    return result


def valid_record(record):
    try:
        return isinstance(record, dict) and record.get("record_sha256") == identity({
            k: v for k, v in record.items() if k != "record_sha256"})
    except (AttributeError, TypeError, ValueError, RecursionError):
        return False


def catalogue_identity(operators):
    return identity([{"name": op.name, "revision": op.revision, "arity": op.arity}
                     for op in pf.catalogue(operators).values()])


def compatible(question, record):
    try:
        other = record["question"]
        return (valid_record(record) and record.get("status") == "verified"
                and other["interpretation"] == question["interpretation"]
                and other["revision"] == question["revision"]
                and other["spec"]["purpose"] == question["spec"]["purpose"]
                and isinstance(record.get("recipe"), dict))
    except (AttributeError, KeyError, TypeError, ValueError, RecursionError):
        return False


def seal(record):
    record = json.loads(canonical(record))
    return dict(record, record_sha256=identity(record))


def investigate(question, adapter, observation, context, previous, *, limits):
    """Try a compatible retained procedure, otherwise formulate using current inputs.

    The current independent verifier is prepared afresh; a previous answer or
    record hash is not a correctness or authority grant. Selection within this
    optional mechanism uses caller-provided ranking and the supplied catalogue.
    """
    if question.get("id") != identity({k: v for k, v in question.items() if k != "id"}):
        raise ValueError("question identity mismatch")
    if (question, adapter) not in questions(observation, context, (adapter,)):
        raise ValueError("question no longer derived from available evidence")
    roots, ops, verify, rank = adapter.prepare(question, observation, context)
    retention = {k: limits[k] for k in ("max_bytes", "max_states", "max_events")}
    attempts, search, result, recipe, method = [], None, None, None, None
    # Retention records may be stale or incomplete. Resolve against exact current
    # identities and restrict actual execution to authorised operations.
    candidates = []
    available = pf.catalogue(ops)
    for old in previous:
        try:
            if not compatible(question, old):
                continue
            candidate = old["recipe"]
            if any(s["operator"] not in available or
                   available[s["operator"]].revision != s["revision"] for s in candidate["steps"]):
                attempts.append({"record": old["record_sha256"], "outcome": "operator_changed"})
                continue
            candidates.append((rank(candidate), old["record_sha256"], candidate))
        except (AttributeError, KeyError, TypeError, ValueError, RecursionError):
            continue
    # A retained recipe is only an opportunity. Bound the number of replayed
    # attempts by the same caller-provided operation-probe allowance.
    remaining = limits["max_probes"]
    replay_operations = 0
    for _, record_id, candidate in sorted(candidates, key=lambda row: (row[0], row[1])):
        # A zero-step recipe still consumes an attempt (root capture and verifier).
        steps = len(candidate["steps"])
        cost = max(1, steps)
        if cost > remaining:
            attempts.append({"record": record_id, "outcome": "probe_budget"})
            continue
        remaining -= cost
        try:
            result = pf.replay(candidate, roots, ops, verify, exact=False, **retention)
        except (ValueError, KeyError, TypeError, IndexError):
            attempts.append({"record": record_id, "outcome": "replay_not_verified",
                             "reserved_replay_allowance": cost})
            continue
        # Bind the reused structure to the actual new inputs/output for exact replay.
        recipe = dict(candidate, roots=[pf.digest(x) for x in roots], sha256=pf.digest(result))
        attempts.append({"record": record_id, "outcome": "verified", "reserved_replay_allowance": cost})
        replay_operations = steps
        method = "reuse"
        break
    if recipe is None:
        search = pf.formulate(roots, ops, verify, rank, **dict(limits, max_probes=remaining))
        if search["recipes"]:
            candidate = search["recipes"][0]
            # Reserve exact replay from remaining probe allowance. A bounded
            # search can find a candidate but lack capacity to materialise it.
            if max(1, len(candidate["steps"])) <= remaining - search["probes"]:
                recipe = candidate
                result = pf.replay(recipe, roots, ops, verify, **retention)
                replay_operations = len(recipe["steps"])
                method = "formulate"
            else:
                attempts.append({"outcome": "insufficient_replay_budget"})
    record = {"question": question, "inputs": [pf.digest(x) for x in roots],
              "limits": limits, "catalogue_sha256": catalogue_identity(ops),
              "attempts": attempts, "verified_replay_operations": replay_operations,
              "search": None if search is None else {k: v for k, v in search.items() if k != "recipes"},
              "status": "verified" if recipe is not None else "unresolved", "method": method}
    if recipe is not None:
        record.update(recipe=recipe, output_sha256=pf.digest(result),
                      output_b64=base64.b64encode(result).decode("ascii"),
                      followup_questions=adapter.followups(question, result))
        if adapter.project is not None:
            record["output"] = adapter.project(result)
    return seal(record)
