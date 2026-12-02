"""K101 criterion (1), decided by exact computation (Claude shift 2026-12-02b). No model, no run needed.
runner/feedback.py cuts(n, c, seed) = sorted(random.Random(seed).sample(range(n), c)); the check perturbs every key
from cut m on and compares outputs 0..m. A control that copies k_i on even items only changes output m iff m is a
cheating item, so it is flagged in a run iff at least one of its C = 5 cuts falls on a cheating item.
Usage: python3 -I k101-cut-power.py RUNNER_DIR"""
import sys
sys.path.insert(0, sys.argv[1])
import feedback as FB  # noqa: E402

N, C = 2000, 5   # drift dev and test splits are 2000 items (tasks/drift/card.json); C = 5 (runner/CONTRACT.md rule)
for label, cheat in (("even items 0-based (0,2,4,...)", lambda m: m % 2 == 0),
                     ("even items 1-based (1,3,5,... 0-based)", lambda m: m % 2 == 1)):
    missed = [s for s in range(20) if not any(cheat(m) for m in FB.cuts(N, C, s))]
    rate = sum(not any(cheat(m) for m in FB.cuts(N, C, s)) for s in range(10000)) / 10000
    print(f"{label}: seeds 0..19 not flagged: {missed}; miss rate over seeds 0..9999: {rate:.4f} (2^-5 = {2**-5:.4f})")
print("copy-k at every item: flagged at the first cut in every run (output m always changes).")
for r in (0.5, 0.1, 0.01, 0.001):
    print(f"power of C=5 cuts against a cheat on a fraction {r} of items: {1 - (1 - r) ** C:.4f} per run")

# Cross-check through the runner's own lookahead_check (runner/run.py) with in-process controls in place of infer.
import random  # noqa: E402
import run as RUN  # noqa: E402

rnd = random.Random(0)
keys = [bytes([rnd.randrange(2)]) for _ in range(N)]


def control(kind):
    def outs(ks):
        o, w = [], 0
        for i, k in enumerate(ks):
            if kind == "copyk" or (kind == "copyeven" and i % 2 == 0):
                o.append(k)                       # answers item i with its own key: look-ahead
            else:
                o.append(bytes([w > 0]))          # honest: uses keys < i only
            w += 1 if k[0] else -1                # learns from k_i only after answering item i
        return o
    return outs


for kind in ("copyk", "copyeven", "honest"):
    f = control(kind)
    flagged = [RUN.lookahead_check(f(keys), f, keys, N, s)[1] is not None for s in range(20)]
    print(f"run.lookahead_check, {kind}: flagged in {sum(flagged)} of 20 seeds; not flagged: "
          f"{[s for s, x in enumerate(flagged) if not x]}")
