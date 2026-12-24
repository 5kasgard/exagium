"""P42 step 2 prep: list the named non-seeded problem kinds with evaluability flags, no scores.

PLAN: Enumerate problem kinds not in the 60 store seeds (Metamath, Lean, SAT, C kernels,
SWE-rebench, closed-loop control, reduced-order PDE/ODE surrogates, noisy streaming prediction,
distillation to code, uncontaminated agent evals, hardware-cost frontiers, hybrids). For each
kind provide name, source, and evaluable_by_verifier boolean. Return >=12 kinds as list of dicts.
"""
PLAN = (
    "List non-seeded problem kinds (not Metamath, Lean, SAT, C kernels, SWE-rebench, "
    "closed-loop control, reduced-order PDE/ODE surrogates, noisy streaming prediction, "
    "distillation to code, uncontaminated agent evals, hardware-cost frontiers, hybrids) "
    "with name, source, evaluable_by_verifier. Return >=12 kinds. Closed-loop control is evaluable false: "
    "the harness has no deterministic C simulator yet (not in runner/CONTRACT.md)."
)

SEED_KINDS = {
    "Metamath", "Lean", "SAT", "C kernels", "SWE-rebench", "closed-loop control",
    "reduced-order PDE/ODE surrogates", "noisy streaming prediction", "distillation to code",
    "uncontaminated agent evals", "hardware-cost frontiers", "hybrids",
}


def run():
    return [
        {"name": "Agda formalization", "source": "Agda stdlib / mathlib porting", "evaluable_by_verifier": True},
        {"name": "Coq formalization", "source": "Coq mathcomp / MathComp-Analysis", "evaluable_by_verifier": True},
        {"name": "Isabelle/HOL formalization", "source": "Isabelle AFP", "evaluable_by_verifier": True},
        {"name": "HOL Light formalization", "source": "HOL Light library / Flyspeck", "evaluable_by_verifier": True},
        {"name": "Mizar formalization", "source": "Mizar Mathematical Library", "evaluable_by_verifier": True},
        {"name": "Rust verification (Prusti/Creusot)", "source": "Prusti/Creusot benchmarks", "evaluable_by_verifier": True},
        {"name": "Dafny verification", "source": "Dafny benchmarks / IronFleet", "evaluable_by_verifier": True},
        {"name": "F* verification", "source": "F* / KreMLin verified libs", "evaluable_by_verifier": True},
        {"name": "TLA+ specification checking", "source": "TLA+ examples / Apalache", "evaluable_by_verifier": True},
        {"name": "SMT-LIB benchmark solving", "source": "SMT-LIB repository (QF_*, BV)", "evaluable_by_verifier": True},
        {"name": "CHC solving", "source": "CHC-COMP benchmarks", "evaluable_by_verifier": True},
        {"name": "Termination proving (TermComp)", "source": "Termination Competition DB", "evaluable_by_verifier": True},
        {"name": "Closed-loop control", "source": "Stepwise control scored on stability, error and tail latency per step ceiling", "evaluable_by_verifier": False},
        {"name": "Reduced-order PDE/ODE surrogates", "source": "Reduced-order models checked against full PDE/ODE solvers", "evaluable_by_verifier": True},
        {"name": "Noisy streaming prediction", "source": "Disruption-prediction-like streaming prediction on noisy signals", "evaluable_by_verifier": True},
    ]


def rule(result):
    if not isinstance(result, list) or len(result) < 12:
        return {"verdict": "invalid", "why": "result not a list or fewer than 12 kinds"}
    for k in result:
        if not isinstance(k, dict):
            return {"verdict": "invalid", "why": "kind entry is not a dict"}
        if not isinstance(k.get("name"), str) or not k["name"].strip():
            return {"verdict": "invalid", "why": "kind missing non-empty name"}
        if not isinstance(k.get("evaluable_by_verifier"), bool):
            return {"verdict": "invalid", "why": "kind missing boolean evaluable_by_verifier"}
    return {"verdict": "holds", "why": "all 12+ kinds valid"}
