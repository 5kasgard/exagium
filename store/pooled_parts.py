"""P44: every part with per-item scores together, recovered ones marked, with a held-out check.

    python3 -I store/pooled_parts.py [DB]      prints JSON, per task and split

Kept apart from store/query.py, which the proposer's keyed job imports: nothing that holds a key runs this file."""
import json
import os
import random
from fractions import Fraction
import sqlite3
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import query  # noqa: E402


def pooled(db, k=5, seeds=10, draws=3):
    """P44: what every part with per-item scores says together, proposals and recovered ones included. wins looks at
    one run's candidates only (the newest), so the ~400 proposals per task that kept or regained per-item scores
    never entered an answer (2027-01-01: text dev oracle 0.645 in wins, 0.957 over all parts).

    Per task and split, among parts scored on the split's full item set (each part's newest run, so runs of
    different dates mix, unlike wins): best single part, oracle, and a greedy set of k parts that each add the most
    items the set misses. Then a held-out check: pick on a random half of the items, score on the other half, over
    `seeds` halves, for the best single part alone, the set from all parts and the set without the recovered parts.
    held_out_cost_of_dropping gives, per half, what the set loses without the recovered parts, beside what it loses
    without as many randomly drawn other proposals (`draws` draws per half; baselines stay in), as mean, sd and the
    sd of the per-half means (mostly split variability, though it still holds draw noise, and with few other proposals
    the draws can repeat one deletion), and the paired difference per half
    (recovered cost minus the mean control cost on that half) with how many halves are above zero. The halves reuse items, so the spread
    is descriptive, not a test: where the effect is small, read it as no clear effect, not as equivalence. Items only
    recovered parts get right are oracle minus oracle_without_recovered. A split with fewer than 2 items gets no held-out figures. The split's items are the
    union over its parts; parts not scored on all of them are counted (left_out) and the first 20 named with how many
    items each misses (left_out_parts, left_out_parts_shown), beside the split's item sets (item_sets). A split where fewer than 2 parts, or fewer parts than are left out, have every item is reported as
    unresolved, with no figures: a minority of parts must not decide which items count.

    Limits. The set's cover is an upper bound: it counts an item when any part in the set gets it right, so using it
    needs a per-item chooser, which nothing here supplies (a cross-fitted vote lost to the best single part, K121, and
    so did choosing a part per item by its input, K122).
    The halves are both dev items that proposers were steered by: this is within-dev cover of a set picked from the
    existing pool, not a deployable accuracy and not proof that the parts generalise. Only eligible parts (the item table) count; below-floor proposals
    (ineligible_item) are left out, because they are not parts to compose under the current objective: on adult
    one of them plus majority covers every item. A score counts as right at 1 (every score is 0 or 1 today).
    Recovered means the split's rows came from the replay (recovery table, proposal's own run id), not from an
    older confirm run of the same part."""
    recovered = {r[0] for r in db.execute("select part from recovery")}
    newest, out = {}, {}
    for task, split, part, run in db.execute("select distinct task, split, part, run from item order by 1, 2, 3, 4"):
        key = (task, split, part)
        if key not in newest or query.run_order(run) > query.run_order(newest[key]):
            newest[key] = run
    byts = {}
    for (task, split, part), run in newest.items():
        byts.setdefault((task, split), []).append((part, run))
    for (task, split), prs in sorted(byts.items()):
        vec = {}
        for part, run in prs:
            vec[part] = dict(db.execute("select idx, score from item where task=? and split=? and part=? and run=?",
                                        (task, split, part, run)))
        # the split's items are the union over its parts; a part counts only when it was scored on all of them. When
        # the full set is held by fewer parts than are left out, a minority decided it (short copies outnumbering full
        # parts, GPT #386, or a few parts with stray extra ids): reported as conflicting, with no figures
        items = frozenset().union(*vec.values())
        right = {p: frozenset(i for i, x in v.items() if x >= 1) for p, v in vec.items() if frozenset(v) == items}
        odd = sorted(p for p in vec if p not in right)
        sets = {}
        for v in vec.values():
            sets[frozenset(v)] = sets.get(frozenset(v), 0) + 1
        where = {"left_out": len(odd),
                 "left_out_parts": [{"part": p, "missing": len(items - frozenset(vec[p]))} for p in odd[:20]],
                 "left_out_parts_shown": min(len(odd), 20),
                 "item_sets": sorted(({"items": len(s_), "parts": c_} for s_, c_ in sets.items()),
                                     key=lambda d: (-d["parts"], -d["items"]))}
        if len(right) < 2 or len(right) < len(odd):
            if vec:
                out[f"{task} {split}"] = dict(where, unresolved=f"{len(right)} of {len(vec)} parts scored on all "
                                                                f"{len(items)} items of the split")
            continue
        left_out = len(odd)
        rec = {p for p, run in prs if p in recovered and p in right and run.startswith("prop-")}
        n, idx = len(items), sorted(items)

        def greedy(pool, among, size=k):
            best = max(sorted(pool), key=lambda q: len(right[q] & among))
            got, chosen = set(right[best] & among), [best]
            for _ in range(size - 1):
                q = max(sorted(pool), key=lambda q: len((right[q] & among) - got))
                if not (right[q] & among) - got:
                    break
                got |= right[q] & among
                chosen.append(q)
            return chosen

        allp = sorted(right)
        old = [q for q in allp if q not in rec]
        chain, got = [], set()
        for q in greedy(allp, items):
            got |= right[q]
            chain.append({"part": q, "recovered": q in rec, "covers": len(got) / n})
        held = {"best_single": [], "all": [], "without_recovered": []}
        cost = {"recovered": [], "other_proposals": [], "recovered_minus_other_proposals": []}
        half_means = []
        others = [q for q, run in sorted(prs) if q in right and q not in rec and run.startswith("prop-")]
        for seed in range(seeds if n >= 2 else 0):   # both halves need an item
            r = random.Random(seed)
            sh = idx[:]
            r.shuffle(sh)
            a, b = frozenset(sh[:n // 2]), frozenset(sh[n // 2:])
            # costs are kept as exact fractions of hit counts, so a tie is a tie (GPT #390: float rounding counted
            # an exact tie as a positive half)
            hits = lambda pool, size=k: len(set().union(*(right[q] & b for q in greedy(pool, a, size))))
            nb, full = len(b), hits(allp)
            held["best_single"].append(Fraction(hits(allp, 1), nb))
            held["all"].append(Fraction(full, nb))
            if rec and old:
                without = hits(old)
                held["without_recovered"].append(Fraction(without, nb))
                cost["recovered"].append(Fraction(full - without, nb))
                if len(others) >= len(rec):   # the control drops other proposals only, never the baselines
                    here = []
                    for _ in range(draws):
                        drop = set(r.sample(others, len(rec)))
                        here.append(Fraction(full - hits([q for q in allp if q not in drop]), nb))
                    cost["other_proposals"] += here
                    half_means.append(sum(here) / len(here))
                    cost["recovered_minus_other_proposals"].append(cost["recovered"][-1] - half_means[-1])

        def spread(xs):
            if not xs:
                return None
            m = sum(xs) / len(xs)
            return {"mean": float(m),
                    "sd": float(sum((x - m) ** 2 for x in xs) / (len(xs) - 1)) ** 0.5 if len(xs) > 1 else None,
                    "n": len(xs), "above_zero": sum(x > 0 for x in xs), "below_zero": sum(x < 0 for x in xs)}
        held_out = ({h: float(sum(v) / len(v)) for h, v in held.items() if v} if n >= 2
                    else {"insufficient": f"{n} item: no half to pick on and another to score on"})
        drop_cost = {h: spread(v) for h, v in cost.items()}
        if drop_cost["other_proposals"]:
            drop_cost["other_proposals"]["sd_of_half_means"] = (spread(half_means) or {}).get("sd")
        out[f"{task} {split}"] = {
            "parts": len(right), "recovered": len(rec), "items": n,
            "best_single": {"part": chain[0]["part"], "mean": len(right[chain[0]["part"]]) / n},
            "oracle": len(set().union(*right.values())) / n,
            "oracle_without_recovered": len(set().union(*(right[q] for q in old))) / n if old else None,
            "greedy": chain,
            **where, "held_out_cover": held_out,
            "held_out_cost_of_dropping": drop_cost if rec else None}
    return out


if __name__ == "__main__":
    print(json.dumps(pooled(sqlite3.connect(sys.argv[1] if len(sys.argv) > 1 else "store/forge.db")), indent=1))
