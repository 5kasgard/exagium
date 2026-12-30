"""Small scratch session for trusted computations over materialisable states.

Not a storage service, interpreter, execution jail, permission grant or state
ontology. Callables are already authorised by the caller's existing execution
path. References are session-local and payload identity is not state identity.
Retention budgets are caller-supplied; they do not measure peak memory,
physical resources, time or side effects of a callable. Single-thread use.
"""
from dataclasses import dataclass
import hashlib


@dataclass(frozen=True, eq=False)
class StateRef:
    ordinal: int
    sha256: str
    nbytes: int
    event: int


@dataclass(frozen=True)
class Event:
    label: str
    inputs: tuple
    outputs: tuple


class Session:
    """Capture, copy, read and apply caller-chosen transformations to state snapshots with ordered lineage."""

    def __init__(self, *, max_bytes, max_states, max_events):
        if any(type(n) is not int or n < 0 for n in (max_bytes, max_states, max_events)):
            raise ValueError("retention budgets must be nonnegative integers")
        self._limits = max_bytes, max_states, max_events
        self._payloads, self._refs, self._events = {}, [], []
        self._bytes, self._busy = 0, False

    @property
    def events(self):
        return tuple(self._events)

    @property
    def retained_bytes(self):
        return self._bytes

    @property
    def state_count(self):
        return len(self._refs)

    def read(self, ref):
        if (type(ref) is not StateRef or type(ref.ordinal) is not int
                or not 0 <= ref.ordinal < len(self._refs) or self._refs[ref.ordinal] is not ref):
            raise ValueError("unknown or foreign state handle")
        return self._payloads[ref.sha256]

    def capture(self, payload, label="capture"):
        return self.apply((), label, lambda _: (payload,))[0]

    def copy(self, ref, label="copy"):
        return self.apply((ref,), label, lambda data: data)[0]

    def apply(self, inputs, label, operation):
        """Apply one trusted callable to ordered immutable bytes; retain finite tuple/list outputs.

        Labels and input/output relations are caller assertions, not authenticated
        implementation identity. Identical payloads retain distinct state handles.
        A rejected retention does not append session records; this cannot undo the
        computation's effects outside the session.
        """
        if self._busy:
            raise ValueError("reentrant session write")
        if type(inputs) not in (list, tuple) or not callable(operation) or type(label) is not str or not label:
            raise ValueError("expected finite input handle sequence, label and callable")
        max_bytes, max_states, max_events = self._limits
        if len(self._events) >= max_events:
            raise ValueError("caller event budget exceeded")
        parents = tuple(inputs)
        data = tuple(self.read(ref) for ref in parents)
        self._busy = True
        try:
            result = operation(data)
        finally:
            self._busy = False
        if type(result) not in (list, tuple):
            raise ValueError("operation must return a built-in list or tuple of immutable byte payloads")
        result = tuple(result)
        if any(type(x) is not bytes for x in result):
            raise ValueError("operation must return immutable byte payloads")
        if len(self._refs) + len(result) > max_states:
            raise ValueError("caller state budget exceeded")
        new, refs = {}, []
        for payload in result:
            digest = hashlib.sha256(payload).hexdigest()
            prior = self._payloads.get(digest, new.get(digest))
            if prior is not None and prior != payload:
                raise ValueError("content digest collision")
            if prior is None:
                new[digest] = payload
            refs.append(StateRef(len(self._refs) + len(refs), digest, len(payload), len(self._events)))
        added = sum(map(len, new.values()))
        if self._bytes + added > max_bytes:
            raise ValueError("caller retained-byte budget exceeded")
        self._payloads.update(new)
        self._bytes += added
        self._refs.extend(refs)
        self._events.append(Event(label, tuple(r.ordinal for r in parents), tuple(r.ordinal for r in refs)))
        return tuple(refs)
