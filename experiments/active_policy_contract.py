"""P42/P2: finite contingent computation through the existing record format.

No production runner/scorer, untrusted process, provider or physical simulator.
The policy bytes are data interpreted by a trusted finite-state checker.
"""
from fractions import Fraction
from itertools import product
from pathlib import Path
import hashlib
import json
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from runner import records  # noqa: E402

PLAN = (
    "Follow experiments/active_policy_contract/PLAN.md, precommitted 5fb137e52dff4b4b0b6e6781d17ec0cb17b49bd7. "
    "H=4, capacity=4, actions 0/1/2, independent equiprobable arrivals 0/2. "
    "Lexicographically minimize expected lost units, requested effort, terminal occupancy. "
    "All 80 synthetic episodes: prove action-dependent next state, exact agreement of compiled table and "
    "uncached recursive causal policy traces and optimum, a same-initial-state contingent action witness, "
    "exact record framing and known-answer controls; report exhaustive open-loop optimum, operations and "
    "artifact sizes separately. Holds only if all controls and exact equivalence pass; no guarded scorer."
)
H, CAP = 4, 4
ACTIONS, DIST = (0, 1, 2), (0, 2)
STATES = tuple(range(CAP + 1))
TABLE_BYTES = H * len(STATES)
SCENARIOS = tuple(product(DIST, repeat=H))
EPISODES = tuple((x, arrivals) for x in STATES for arrivals in SCENARIOS)


def transition(x, action, arrival):
    raw = max(0, x - action) + arrival
    return min(CAP, raw), max(0, raw - CAP)


def plus(a, b):
    return tuple(x + y for x, y in zip(a, b))


def expectation(rows):
    return tuple(Fraction(sum(row[j] for row in rows), len(rows)) for j in range(3))


def recursive(t, x, counter):
    """No retained state/weights or cache; dynamic recursive computation."""
    if t == H:
        return (0, 0, x), None
    options = []
    for a in ACTIONS:
        costs = []
        for d in DIST:
            nx, lost = transition(x, a, d)
            counter[0] += 1
            value, _ = recursive(t + 1, nx, counter)
            costs.append(plus((lost, a, 0), value))
        options.append((expectation(costs), a))
    return min(options)


def compile_table():
    """Backward DP, independent traversal order, compact contingent policy."""
    values = {(H, x): (0, 0, x) for x in STATES}
    table = bytearray(TABLE_BYTES)
    count = 0
    for t in reversed(range(H)):
        for x in STATES:
            choices = []
            for a in ACTIONS:
                totals = [Fraction(0), Fraction(0), Fraction(0)]
                for d in DIST:
                    nx, lost = transition(x, a, d)
                    count += 1
                    future = values[t + 1, nx]
                    for j, v in enumerate((lost, a, 0)):
                        totals[j] += (v + future[j]) / Fraction(len(DIST))
                choices.append((tuple(totals), a))
            values[t, x], chosen = min(choices)
            table[t * len(STATES) + x] = chosen
    return bytes(table), values, count


def simulate(policy, initial, arrivals):
    """Trusted experiment's direct causal evaluation; policy receives only t,x."""
    x = initial
    trace = []
    lost_total = effort = 0
    for t, d in enumerate(arrivals):
        a = policy(t, x)
        if a not in ACTIONS:
            raise ValueError("action outside public action set")
        nx, lost = transition(x, a, d)
        trace.append((x, a, d, nx, lost))
        lost_total += lost
        effort += a
        x = nx
    return tuple(trace), (lost_total, effort, x)


def interpret(table, initial, arrivals):
    """Independent checker-side equations: table is constrained data only."""
    if len(table) != TABLE_BYTES or any(a not in ACTIONS for a in table):
        raise ValueError("invalid policy table")
    if initial not in STATES or len(arrivals) != H or any(d not in DIST for d in arrivals):
        raise ValueError("invalid initial state or arrival record")
    x, effort, lost_sum = initial, 0, 0
    trace = []
    for t, d in enumerate(arrivals):
        a = table[t * len(STATES) + x]
        served = min(a, x)
        nx = x - served + d
        lost = nx - CAP if nx > CAP else 0
        nx -= lost
        trace.append((x, a, d, nx, lost))
        effort += a
        lost_sum += lost
        x = nx
    return tuple(trace), (lost_sum, effort, x)


def check_records(input_bytes, key_bytes, output_bytes, expected):
    """Existing length-prefix semantics + checker-known count and bounds."""
    ins = records.unpack(input_bytes, max_len=1, count=expected)
    keys = records.unpack(key_bytes, max_len=H, count=expected)
    outs = records.unpack(output_bytes, max_len=TABLE_BYTES, count=expected)
    if any(len(r) != 1 for r in ins):
        raise ValueError("input record must be exactly one state byte")
    return [interpret(out, i[0], tuple(k)) for i, k, out in zip(ins, keys, outs)]


def optimal_open_loop(x):
    """Enumerate every fixed schedule; no observation-dependent actions."""
    best = None
    for seq in product(ACTIONS, repeat=H):
        costs = [simulate(lambda t, _x: seq[t], x, d)[1] for d in SCENARIOS]
        candidate = (expectation(costs), seq)
        if best is None or candidate < best:
            best = candidate
    return best


def rejected(fn):
    try:
        fn()
    except ValueError:
        return True
    return False


def ratio_strings(vector):
    return [str(Fraction(v)) for v in vector]


def run():
    table, values, compile_steps = compile_table()
    ib = records.pack(bytes([x]) for x, _ in EPISODES)
    kb = records.pack(bytes(d) for _, d in EPISODES)
    ob = records.pack(table for _ in EPISODES)
    checked = check_records(ib, kb, ob, len(EPISODES))
    dynamic_count = [0]
    direct = [
        simulate(lambda t, x: recursive(t, x, dynamic_count)[1], initial, d)
        for initial, d in EPISODES
    ]
    agreement = sum(a == b for a, b in zip(checked, direct))
    by_initial = {}
    reference_count = [0]
    for x in STATES:
        local = [value[1] for (initial, _), value in zip(EPISODES, checked) if initial == x]
        optimum, _ = recursive(0, x, reference_count)
        fixed, seq = optimal_open_loop(x)
        achieved = expectation(local)
        by_initial[str(x)] = {
            "table_objective": ratio_strings(achieved),
            "recursive_optimum": ratio_strings(optimum),
            "compiled_value": ratio_strings(values[0, x]),
            "open_loop_optimum": ratio_strings(fixed),
            "open_loop_actions": list(seq),
            "exact_optimum_agreement": achieved == optimum == values[0, x],
        }
    witness = None
    for i, ((x, d1), a) in enumerate(zip(EPISODES, checked)):
        for (y, d2), b in zip(EPISODES[i + 1:], checked[i + 1:]):
            if x != y:
                continue
            for t, (s1, s2) in enumerate(zip(a[0], b[0])):
                if s1[1] != s2[1] and d1[:t] != d2[:t]:
                    witness = {"initial": x, "time": t, "arrivals_a": d1, "arrivals_b": d2,
                               "observation_a": s1[0], "observation_b": s2[0],
                               "action_a": s1[1], "action_b": s2[1]}
                    break
            if witness:
                break
        if witness:
            break
    one_i = records.pack([bytes([EPISODES[0][0]])])
    one_k = records.pack([bytes(EPISODES[0][1])])
    one_o = records.pack([table])
    changed = bytearray(table)
    first = EPISODES[0][0]
    changed[first] = (changed[first] + 1) % len(ACTIONS)
    incorrect = check_records(one_i, one_k, records.pack([changed]), 1)[0]
    invalid_action = bytearray(table)
    invalid_action[0] = max(ACTIONS) + 1
    controls = {
        "honest_scores_one": all(a == b for a, b in zip(checked, direct)),
        "changed_valid_policy_scores_zero": incorrect != direct[0],
        "truncated_frame": rejected(lambda: check_records(one_i, one_k, one_o[:-1], 1)),
        "wrong_count": rejected(lambda: check_records(one_i, one_k, b"", 1)),
        "short_table": rejected(lambda: check_records(one_i, one_k, records.pack([table[:-1]]), 1)),
        "out_of_range_action": rejected(lambda: check_records(one_i, one_k, records.pack([invalid_action]), 1)),
        "invalid_initial": rejected(lambda: check_records(records.pack([bytes([CAP + 1])]), one_k, one_o, 1)),
        "invalid_arrival": rejected(lambda: check_records(one_i, records.pack([bytes([1] * H)]), one_o, 1)),
    }
    causal_witness = {"initial": 2, "arrival": 0, "a0_next": transition(2, 0, 0)[0],
                      "a1_next": transition(2, 1, 0)[0]}
    trace_digest = hashlib.sha256(json.dumps(checked, separators=(",", ":")).encode()).hexdigest()
    return {
        "scope": "synthetic finite resource buffer; all enumerated episodes, not sealed data or a physical benchmark",
        "episodes": len(EPISODES),
        "exact_trace_agreement": agreement,
        "trace_sha256": trace_digest,
        "causal_intervention": causal_witness,
        "contingent_action": witness,
        "controls": controls,
        "objectives": by_initial,
        "meters": {
            "policy_payload_bytes": len(table),
            "one_policy_record_bytes": len(one_o),
            "all_output_bytes": len(ob),
            "offline_compile_transition_evaluations": compile_steps,
            "recursive_online_transition_evaluations": dynamic_count[0],
            "recursive_reference_transition_evaluations": reference_count[0],
            "fixed_schedule_candidates_per_initial": len(ACTIONS) ** H,
            "table_online_action_lookups": len(EPISODES) * H,
            "environment_steps_per_form": len(EPISODES) * H,
        },
    }


def validate_evidence(result):
    """Require the recorded numeric evidence, not merely asserted success flags.

    This is a schema/consistency check, not independent authentication of a
    result. The separate replay/review establishes the finite claim.
    """
    digest = result["trace_sha256"]
    if not isinstance(digest, str) or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
        raise ValueError("invalid trace digest")
    for x, row in result["objectives"].items():
        vectors = {}
        for key in ("table_objective", "recursive_optimum", "compiled_value", "open_loop_optimum"):
            v = row[key]
            if not isinstance(v, list) or len(v) != 3 or any(not isinstance(q, str) for q in v):
                raise ValueError("invalid objective vector")
            vectors[key] = tuple(Fraction(q) for q in v)
            if any(q < 0 or q > bound for q, bound in zip(vectors[key], (H*max(DIST), H*max(ACTIONS), CAP))):
                raise ValueError("objective outside finite bounds")
        same = vectors["table_objective"] == vectors["recursive_optimum"] == vectors["compiled_value"]
        if row["exact_optimum_agreement"] is not same:
            raise ValueError("objective agreement flag conflicts with values")
        seq = row["open_loop_actions"]
        if len(seq) != H or any(type(a) is not int or a not in ACTIONS for a in seq):
            raise ValueError("invalid fixed schedule")
        actual = expectation([simulate(lambda t, _: seq[t], int(x), d)[1] for d in SCENARIOS])
        if actual != vectors["open_loop_optimum"]:
            raise ValueError("fixed schedule objective conflicts with values")
    c = result["causal_intervention"]
    if c != {"initial": 2, "arrival": 0, "a0_next": transition(2, 0, 0)[0],
             "a1_next": transition(2, 1, 0)[0]}:
        raise ValueError("invalid causal witness")
    w = result["contingent_action"]
    if w is not None:
        table, _, _ = compile_table()
        t = w["time"]
        if type(t) is not int or not 0 <= t < H:
            raise ValueError("invalid witness time")
        a, b = tuple(w["arrivals_a"]), tuple(w["arrivals_b"])
        first, second = (interpret(table, w["initial"], d)[0][t] for d in (a, b))
        if (a[:t] == b[:t] or first[1] == second[1]
                or (first[0], first[1], second[0], second[1]) !=
                (w["observation_a"], w["action_a"], w["observation_b"], w["action_b"])):
            raise ValueError("invalid contingent action witness")
    meters = result["meters"]
    names = ("policy_payload_bytes", "one_policy_record_bytes", "all_output_bytes",
             "offline_compile_transition_evaluations", "recursive_online_transition_evaluations",
             "recursive_reference_transition_evaluations", "fixed_schedule_candidates_per_initial",
             "table_online_action_lookups", "environment_steps_per_form")
    if set(meters) != set(names) or any(type(v) is not int or v <= 0 for v in meters.values()):
        raise ValueError("missing or invalid meters")
    if (meters["one_policy_record_bytes"] != len(records.pack([bytes(TABLE_BYTES)]))
            or meters["all_output_bytes"] != meters["one_policy_record_bytes"] * len(EPISODES)
            or meters["table_online_action_lookups"] != len(EPISODES) * H
            or meters["environment_steps_per_form"] != len(EPISODES) * H):
        raise ValueError("inconsistent framing or episode meters")
    if type(result["exact_trace_agreement"]) is not int or not 0 <= result["exact_trace_agreement"] <= len(EPISODES):
        raise ValueError("invalid trace count")


def rule(result):
    try:
        if result["episodes"] != len(EPISODES):
            return {"verdict": "invalid", "why": "wrong episode count"}
        if set(result["objectives"]) != {str(x) for x in STATES}:
            return {"verdict": "invalid", "why": "missing initial states"}
        controls = result["controls"]
        required = {"honest_scores_one", "changed_valid_policy_scores_zero", "truncated_frame",
                    "wrong_count", "short_table", "out_of_range_action", "invalid_initial", "invalid_arrival"}
        if set(controls) != required:
            return {"verdict": "invalid", "why": "incomplete controls"}
        validate_evidence(result)
        c = result["causal_intervention"]
        holds = (
            c["a0_next"] != c["a1_next"]
            and result["exact_trace_agreement"] == len(EPISODES)
            and all(r["exact_optimum_agreement"] is True for r in result["objectives"].values())
            and result["contingent_action"] is not None
            and all(v is True for v in controls.values())
            and result["meters"]["policy_payload_bytes"] == TABLE_BYTES
        )
    except (KeyError, TypeError, AttributeError, ValueError, ZeroDivisionError, IndexError):
        return {"verdict": "invalid", "why": "malformed measurement"}
    return {"verdict": "holds" if holds else "fails",
            "why": "all declared finite record-contract criteria hold" if holds else "at least one declared criterion fails"}
