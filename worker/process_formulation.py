"""Bounded formulation of finite pure-data procedures from caller-authorised operations.

Not a universal process model: this search only composes deterministic, effect-free
byte transformations. No executable code is obtained from a recipe. Payload
deduplication deliberately discards alternate intermediate lineages; neither an
optimality nor completeness claim over all possible procedures follows.
"""
from dataclasses import dataclass
from itertools import product
import hashlib

try:
    from .state_session import Session
except ImportError:
    from state_session import Session


@dataclass(frozen=True)
class Operator:
    name: str
    revision: str
    arity: int
    accepts: object
    run: object


def digest(data):
    return hashlib.sha256(data).hexdigest()


def catalogue(operators):
    result = {}
    for op in operators:
        if (not isinstance(op, Operator) or not isinstance(op.name, str)
                or not op.name or not isinstance(op.revision, str) or not op.revision
                or type(op.arity) is not int or op.arity < 0
                or not callable(op.accepts) or not callable(op.run)
                or op.name in result):
            raise ValueError("invalid or ambiguous operator identity")
        result[op.name] = op
    return result


def select_operators(operators, specification):
    """Resolve an ordered data specification against the existing trusted catalogue.

    This changes availability/order without loading code or granting capabilities.
    Revisions are assertions of the trusted catalogue, not runtime attestation.
    """
    available = catalogue(operators)
    selected = []
    for item in specification:
        op = available.get(item["operator"])
        if op is None or op.revision != item["revision"]:
            raise ValueError("specified operator unavailable or changed")
        selected.append(op)
    return tuple(catalogue(selected).values())


def _recipe(roots, output, producers):
    slots = {r.ordinal: i for i, r in enumerate(roots)}
    steps = []
    # Ordinals are monotonically increasing. Walk the ancestry iteratively so
    # long finite procedures do not depend on Python's recursion limit.
    needed, pending = set(), [output.ordinal]
    while pending:
        n = pending.pop()
        if n in slots or n in needed:
            continue
        needed.add(n)
        pending.extend(producers[n][1])
    for n in sorted(needed):
        op, inputs = producers[n]
        slots[n] = len(roots) + len(steps)
        steps.append({"operator": op.name, "revision": op.revision,
                      "inputs": [slots[i] for i in inputs]})
    return {"roots": [r.sha256 for r in roots], "steps": steps,
            "output": slots[output.ordinal], "sha256": output.sha256}


def _apply(session, op, refs):
    return session.apply(refs, op.name, lambda data: (op.run(data),))[0]


def formulate(roots, operators, verify, rank, *, max_probes, max_bytes, max_states, max_events):
    """Explore applicable compositions and rank independently accepted materialised recipes.

    Probe budget counts rejected applicability checks too. Search uses a growing
    frontier and ordered input tuples. Rank and verifier are supplied by the caller,
    not by the candidates. All callbacks must be trusted, deterministic and pure.
    Bounds cover retained session state and probe count, not physical resources.
    """
    if type(max_probes) is not int or max_probes < 0:
        raise ValueError("invalid probe budget")
    ops = catalogue(operators)
    session = Session(max_bytes=max_bytes, max_states=max_states, max_events=max_events)
    refs = tuple(session.capture(data) for data in roots)
    frontier, seen = [], set()
    producers, accepted, tried = {}, [], set()
    probes = calls = retention_rejections = 0

    def consider(ref):
        if verify(session.read(ref)) is True:
            recipe = _recipe(refs, ref, producers)
            accepted.append((rank(recipe), recipe))

    for ref in refs:
        consider(ref)
        if ref.sha256 not in seen:
            seen.add(ref.sha256)
            frontier.append(ref)
    status = "saturated"
    while True:
        before = len(frontier)
        candidates = tuple(frontier)
        stop = False
        for op in ops.values():
            for inputs in product(candidates, repeat=op.arity):
                key = (op.name, tuple(ref.ordinal for ref in inputs))
                if key in tried:
                    continue
                if probes >= max_probes:
                    status, stop = "probe_budget", True
                    break
                tried.add(key)
                probes += 1
                payloads = tuple(session.read(ref) for ref in inputs)
                if op.accepts(payloads) is not True:
                    continue
                if session.state_count >= max_states or len(session.events) >= max_events:
                    status, stop = "retention_budget", True
                    break
                calls += 1
                # Compute outside the retention-specific exception handler so a
                # failing operator cannot masquerade as a retention limit.
                output = op.run(payloads)
                try:
                    ref = session.apply(inputs, op.name, lambda _: (output,))[0]
                except ValueError as exc:
                    # Session checks retention after the callable runs. Do not
                    # disguise an operator failure as a valid candidate.
                    if str(exc) not in ("caller retained-byte budget exceeded",):
                        raise
                    # One oversized output need not exclude a feasible sibling.
                    # The rejected candidate consumes a probe/call, but no retained
                    # event or state. Do not claim saturation after such exclusion.
                    retention_rejections += 1
                    status = "retention_budget"
                    continue
                producers[ref.ordinal] = (op, key[1])
                consider(ref)
                if ref.sha256 not in seen:
                    seen.add(ref.sha256)
                    frontier.append(ref)
            if stop:
                break
        if stop or len(frontier) == before:
            break
    accepted.sort(key=lambda pair: pair[0])
    return {"status": status, "probes": probes, "calls": calls,
            "retention_rejections": retention_rejections, "states": session.state_count, "retained_bytes": session.retained_bytes,
            "recipes": [recipe for _, recipe in accepted]}


def replay(recipe, roots, operators, verify, *, max_bytes, max_states, max_events,
           exact=True):
    """Reapply data-only recipe in its authorised catalogue; independently check output.

    Exact replay binds the input and output digests. For changed inputs, opt out
    explicitly and provide a verifier appropriate to the new input.
    """
    ops = catalogue(operators)
    session = Session(max_bytes=max_bytes, max_states=max_states, max_events=max_events)
    refs = [session.capture(data) for data in roots]
    if len(refs) != len(recipe["roots"]) or (exact and [r.sha256 for r in refs] != recipe["roots"]):
        raise ValueError("recipe input scope differs")
    for step in recipe["steps"]:
        op = ops.get(step["operator"])
        if op is None or op.revision != step["revision"]:
            raise ValueError("recipe operator unavailable or changed")
        indexes = step["inputs"]
        if len(indexes) != op.arity or any(type(i) is not int or not 0 <= i < len(refs) for i in indexes):
            raise ValueError("invalid recipe input slots")
        parents = tuple(refs[i] for i in indexes)
        if op.accepts(tuple(session.read(r) for r in parents)) is not True:
            raise ValueError("recipe operator not applicable")
        refs.append(_apply(session, op, parents))
    i = recipe["output"]
    if type(i) is not int or not 0 <= i < len(refs):
        raise ValueError("invalid recipe output slot")
    result = session.read(refs[i])
    if (exact and digest(result) != recipe["sha256"]) or verify(result) is not True:
        raise ValueError("recipe output failed independent verification")
    return result
