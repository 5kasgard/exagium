"""Retrospective decision boundary substitution over existing measurements.
No production selection, executable launch, policy change or autonomous discovery.
Run from repository root: python -m experiments.revisable_evaluation.replay
"""
from hashlib import sha256
import json
from pathlib import Path

from worker.state_session import Session

ROOT = Path(__file__).resolve().parents[1] / "exact_representation"
NAMES = ("measured", "materialized", "batch")
BLOBS = ("09deecbe4f32964a35c1a505e4ac96477deec714",
         "1bebbf663632e66ab679ed389ce990a57974a3c3",
         "bee98bdd475773cf67f7e3b71f83ed48c0ac61fa")
TASKS = ("adult", "optdigits", "text", "anomaly")
VARIANTS = ("original", "shared", "materialized")


def encode(value):
    return json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(payload):
    return sha256(payload).hexdigest()


def repetitions(counts):
    require(len(counts) == 2 and all(type(c["Ir"]) is int and c["Ir"] >= 0 for c in counts)
            and counts[0]["Ir"] == counts[1]["Ir"], "instruction repetitions differ")
    return counts[0]["Ir"]


def evidence(payloads):
    m, e, b = map(json.loads, payloads)
    require(e["prior_measured_sha256"] == b["measured_sha256"] == digest(payloads[0])
            and b["materialized_sha256"] == digest(payloads[1]), "record link mismatch")
    require(b["N"] == 32768 and all(set(d["tasks"]) == set(TASKS) for d in (m, e, b)),
            "workload or task scope mismatch")
    result = {}
    for task in TASKS:
        a, x, y = m["tasks"][task], e["tasks"][task]["uniform"], b["tasks"][task]
        require(a["dev_in_sha256"] == y["source_dev_sha256"], "source dev mismatch")
        rows = a["rows"]["uniform"]
        candidates = (rows["original"], rows["shared_dictionary"], x)
        binary = (candidates[0]["binary_sha256"], candidates[1]["binary_sha256"], e["binary_sha256"])
        require(a["n"] > 0 and len({r["pred_sha256"] for r in candidates}) == 1,
                "dev prediction mismatch")
        require(x["weights_sha256"] == candidates[1]["weights_sha256"]
                and x["weights_bytes"] == candidates[1]["weights_bytes"], "materialized artifact mismatch")
        result[task] = {}
        for name, r, exe in zip(VARIANTS, candidates, binary):
            batch = y["rows"][name]
            require(batch["binary_sha256"] == exe and batch["weights_sha256"] == r["weights_sha256"]
                    and batch["pred_sha256"] == y["pred_sha256"], "batch identity/prediction mismatch")
            counts = r["counts"]
            require(len(counts) == 2, "dev measurement scope mismatch")
            recurrent = (repetitions(counts[1]) - repetitions(counts[0])) / a["n"]
            total = repetitions(batch["counts"])
            require(recurrent >= 0 and recurrent == r["ir_per_item"]
                    and total == batch["total_Ir"] and type(r["weights_bytes"]) is int
                    and r["weights_bytes"] > 0, "recorded metric mismatch")
            result[task][name] = r["weights_bytes"], recurrent, total
    return result


# These are three experimental specifications and caller-provided computations,
# not a closed registry or a language for every future specification.
RECURRENT = {"scope": "uniform dev, nonempty minus empty run / N", "minimize": "Ir/item"}
ARTIFACT = {"scope": "uniform frozen weight artifact at rest", "minimize": "payload bytes"}
BATCH = {"scope": "uniform cyclic 32768 records, full measured run", "minimize": "total Ir"}


def pick(spec, rows):
    best = min(rows.values())
    return {"spec": spec, "scores": rows, "optima": sorted(k for k, v in rows.items() if v == best)}


def recurrent(data):
    sources, spec = data[:-1], json.loads(data[-1])
    require(spec == RECURRENT, "recurrent specification mismatch")
    return (encode({task: pick(spec, {k: r[1] for k, r in rows.items()})
                    for task, rows in evidence(sources).items()}),)


def artifact(data):
    sources, spec = data[:-1], json.loads(data[-1])
    require(spec == ARTIFACT, "artifact specification mismatch")
    return (encode({task: pick(spec, {k: r[0] for k, r in rows.items()})
                    for task, rows in evidence(sources).items()}),)


def batch_total(data):
    sources, spec = data[:-1], json.loads(data[-1])
    require(spec == BATCH, "batch specification mismatch")
    return (encode({task: pick(spec, {k: r[2] for k, r in rows.items()})
                    for task, rows in evidence(sources).items()}),)


def replay(payloads):
    # One capture per source and spec, one output per operation: nine states/events.
    # Retention allowance is twice these inputs' recorded byte count, solely for
    # this small scratch replay, not a policy for any real execution.
    specs = [(RECURRENT, recurrent), (ARTIFACT, artifact), (BATCH, batch_total)]
    session = Session(max_bytes=2 * sum(map(len, payloads + tuple(encode(s) for s, _ in specs))),
                      max_states=9, max_events=9)
    source_refs = tuple(session.capture(p, n) for p, n in zip(payloads, NAMES))
    decisions = {}
    snapshots = []
    for spec, operation in specs:
        ref = session.capture(encode(spec), "spec:" + spec["minimize"])
        (out,) = session.apply(source_refs + (ref,), operation.__name__, operation)
        decisions[spec["minimize"]] = json.loads(session.read(out))
        snapshots.append((out, session.read(out)))
        require(session.events[out.event].inputs == tuple(r.ordinal for r in source_refs + (ref,)),
                "lineage mismatch")
    require(all(session.read(ref) == payload for ref, payload in snapshots), "prior decision changed")
    contrasts = {}
    for old, prior in decisions.items():
        for new, revised in decisions.items():
            if old == new:
                continue
            rows = {}
            for task, r in revised.items():
                old_optima = prior[task]["optima"]
                optimum = min(r["scores"].values())
                rows[task] = {
                    "disjoint_optima": not set(old_optima).intersection(r["optima"]),
                    "stale_regret": {k: r["scores"][k] - optimum for k in old_optima},
                }
            contrasts[old + " -> " + new] = rows
    return {"decisions": decisions, "contrasts": contrasts,
            "lineage": [dict(label=e.label, inputs=e.inputs, outputs=e.outputs) for e in session.events]}


def load():
    from hashlib import sha1
    payloads = tuple((ROOT / (n + ".json")).read_bytes() for n in NAMES)
    actual = tuple(sha1(b"blob " + str(len(p)).encode() + b"\0" + p).hexdigest() for p in payloads)
    require(actual == BLOBS, "source Git blobs differ from declared inputs")
    return payloads


if __name__ == "__main__":
    print(json.dumps(replay(load()), indent=2, sort_keys=True))
