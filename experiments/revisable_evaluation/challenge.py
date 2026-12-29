"""Retrospective challenge of two cost specifications for a changed workload.

Run from root: python -m experiments.revisable_evaluation.challenge
Only prior observations inform either rational forecast. The known batch
outcomes are used afterward for comparison, never fit or model selection.
"""
from fractions import Fraction
from hashlib import sha1
import json

from . import replay as r

N = 32768  # experiments/exact_representation/BATCH_RULE.md, not a runtime cap
MODELS = {"recurrence": "N*s", "affine": "Ir_empty+N*s"}


def pinned(index):
    data = (r.ROOT / (r.NAMES[index] + ".json")).read_bytes()
    blob = sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()
    r.require(blob == r.BLOBS[index], "source Git blob mismatch")
    return data


def forecast(sources, workload):
    """No batch input or file access. Return immutable forecast bytes."""
    r.require(type(workload) is int and workload > 0, "invalid workload")
    m, e = map(json.loads, sources)
    r.require(e["prior_measured_sha256"] == r.digest(sources[0]), "prior evidence link mismatch")
    r.require(set(m["tasks"]) == set(e["tasks"]) == set(r.TASKS), "task scope mismatch")
    predictions = {key: {} for key in MODELS}
    for task in r.TASKS:
        a, expanded = m["tasks"][task], e["tasks"][task]["uniform"]
        original = a["rows"]["uniform"]["original"]
        shared = a["rows"]["uniform"]["shared_dictionary"]
        candidates = (original, shared, expanded)
        r.require(len({v["pred_sha256"] for v in candidates}) == 1 and a["n"] > 0
                  and expanded["weights_sha256"] == shared["weights_sha256"],
                  "prior equivalence mismatch")
        costs = {key: {} for key in MODELS}
        for name, row in zip(r.VARIANTS, candidates):
            empty, nonempty = map(r.repetitions, row["counts"])
            slope = Fraction(nonempty - empty, a["n"])
            r.require(slope >= 0 and float(slope) == row["ir_per_item"], "prior slope mismatch")
            costs["recurrence"][name] = workload * slope
            costs["affine"][name] = empty + workload * slope
        for key, values in costs.items():
            optima = sorted(k for k, v in values.items() if v == min(values.values()))
            predictions[key][task] = {"Ir": {k: str(v) for k, v in values.items()}, "optima": optima}
    return r.encode({"source_sha256": list(map(r.digest, sources)), "N": workload,
                     "specifications": MODELS, "forecasts": predictions})


def assess(forecast_bytes, sources, outcome):
    before = json.loads(forecast_bytes)
    measured_rows = r.evidence(sources + (outcome,))
    b = json.loads(outcome)
    r.require(before["N"] == b["N"], "forecast workload does not match outcome")
    r.require(forecast_bytes == forecast(sources, before["N"]), "forecast specification or source mismatch")
    models = {}
    for key in MODELS:
        rows = {}
        for task, decision in before["forecasts"][key].items():
            actual = {k: v[2] for k, v in measured_rows[task].items()}
            minimum = min(actual.values())
            residuals = {k: Fraction(decision["Ir"][k]) - actual[k] for k in actual}
            rows[task] = {
                "actual_Ir": actual,
                "actual_optima": sorted(k for k, v in actual.items() if v == minimum),
                "signed_forecast_minus_actual": {k: str(v) for k, v in residuals.items()},
                "absolute_error": {k: str(abs(v)) for k, v in residuals.items()},
                "worst_regret": max(actual[k] - minimum for k in decision["optima"]),
                "exact_forecast": all(v == 0 for v in residuals.values()),
            }
        models[key] = rows
    old, new = models["recurrence"], models["affine"]
    regrets = [(old[t]["worst_regret"], new[t]["worst_regret"]) for t in r.TASKS]
    errors = [(Fraction(old[t]["absolute_error"][k]), Fraction(new[t]["absolute_error"][k]))
              for t in r.TASKS for k in r.VARIANTS]
    dominates = lambda pairs: all(b <= a for a, b in pairs) and any(b < a for a, b in pairs)
    return {"forecast": before, "forecast_sha256": r.digest(forecast_bytes),
            "outcome_sha256": r.digest(outcome),
            "forecast_minima_disagree": {
                t: before["forecasts"]["recurrence"][t]["optima"] != before["forecasts"]["affine"][t]["optima"]
                for t in r.TASKS},
            "comparisons": models, "affine_selection_hypothesis_supported": dominates(regrets) and dominates(errors)}


def run():
    # No batch record is read until the forecast has been materialised.
    sources = (pinned(0), pinned(1))
    prior = forecast(sources, N)
    return assess(prior, sources, pinned(2))


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, sort_keys=True))
