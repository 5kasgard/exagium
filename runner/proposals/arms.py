"""Which task the proposer works on next, chosen from its own measured results: the proposer's feedback loop.

Until 2026-12-16 propose.yml rotated over optdigits, text and adult whatever the results said. Replaying the proposals
branch (5,661 proposals; reward as defined below) showed every task's gains early and then none: optdigits 20/3/3/1
hits by quarter of its history, text 11/4/0/0, adult 7/1/2/0. The rotation kept spending about a third of the calls on
each, and a global rolling rule then stopped the proposer outright (SWITCH, 12-16 01:11Z) with nothing in its place.

Here the results decide instead:
- arms: every task whose card the one-call proposer's contract fits (a label checker, a one-byte output, no feedback
  stream), found from tasks/*/card.json, not from a list;
- reward of a scored proposal: 1 if, when it was scored, it extended its current data/checker cohort's known accuracy-cost frontier: valid,
  and not beaten (judge._beaten: someone at least as accurate within its SE and cheaper) by any family measured on that
  task (runner/results/**/dev-<task>.txt, judge.BAR) or by any earlier valid proposal; else 0. A task with no measured
  family table is judged against the proposals alone, and the decision says so;
- window W = 2 x the longest run of misses between hits seen on any arm (floor 200), so an arm is not dropped for a gap
  the record shows is normal; an arm is retired when it has W proposals and no hit in its last W;
- choice: decayed Thompson sampling over the active arms through router/selector.order (the router's own mechanism):
  an untried arm starts at Beta(1, 1), so new tasks get tried and then earn their share or lose it;
- verdict: CONTINUE while any arm is active; STOP (with the reason) when every arm is retired: new arms are needed
  (another task, model or harness), which is a finding to act on, not a quiet halt; WAIT when the newest two batches
  got no reply from the provider (judge.no_reply): the next batch starts after wait_minutes instead of at once.
- a proposal with no model reply is not a scored proposal: it is in no history, window or retirement (judge.load_result).
  Counting them stopped the proposer on 2026-12-21: 2,029 provider errors in a row had retired all four arms, among them
  anomaly, whose last gain was 12 replies before the outage began. The same record without them has 4 arms active.

Unverified legacy results are preserved but excluded from allocation, not silently counted as failures.
A new dataset starts a new history. This can cold-start older records without proven scoring provenance.
Writes the decision with its evidence, so every choice can be checked against the results it came from.

    python3 runner/proposals/arms.py decide PROPOSALS_DIR N SEED OUT.json   # prints tasks=a,b,c, verdict=..., wait_minutes=
    python3 runner/proposals/arms.py check TASK                             # exit 0 if TASK is an arm
"""
import glob, json, os, random, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
import judge  # noqa: E402
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
from router import selector  # noqa: E402

SLOT, POOL, FLOOR_W = "propose", "task", 200


def tasks(root=ROOT):
    out = []
    for path in sorted(glob.glob(os.path.join(root, "tasks", "*", "card.json"))):
        try:
            c = json.load(open(path))
        except (OSError, ValueError):
            continue
        o = c.get("output")
        if c.get("checker") == "label" and not c.get("feedback") and isinstance(o, dict) and o.get("max_len") == 1:
            out.append(c.get("task") or os.path.basename(os.path.dirname(path)))
    return out


def table(task, root=ROOT):
    return sorted(glob.glob(os.path.join(root, "runner", "results", "**", f"dev-{task}.txt"), recursive=True))


def families(root=ROOT):
    """Label families a task with no committed table is measured against: every runner/candidates/label-* with code."""
    return [os.path.basename(d) for d in sorted(glob.glob(os.path.join(root, "runner", "candidates", "label-*")))
            if os.path.isfile(os.path.join(d, "train.py")) and os.path.isfile(os.path.join(d, "infer.c"))]


CARD_KEY = re.compile(r"""card\[["'](\w+)["']\]""")


def fits(family, task, root=ROOT):
    """A family can run on a task if every card field its train.py reads is on the task's card (label-kn reads
    class_chars, which only text has: on anomaly it raised KeyError and failed the whole evaluation)."""
    card = json.load(open(os.path.join(root, "tasks", task, "card.json")))
    code = open(os.path.join(root, "runner", "candidates", family, "train.py")).read()
    return set(CARD_KEY.findall(code)) <= set(card)


def compatible_tables(task, root=ROOT):
    """A text table is evidence for the current dataset only when its sibling
    runner JSON carries matching train/dev and checker digests."""
    want = judge.scope_id(judge.card_scope(task, root))
    if not want:
        return []
    out = []
    for path in table(task, root):
        try:
            with open(os.path.splitext(path)[0] + ".json") as f:
                dev = json.load(f)
        except (OSError, ValueError):
            continue
        if judge.scope_id(judge.dev_provenance(dev).get("score_scope")) == want:
            out.append((path, dev))
    return out


def refs_cands(task, root=ROOT):
    """Score the known bar and any missing families if there is no compatible table."""
    out = [judge.BAR[task][0]] if task in judge.BAR and fits(judge.BAR[task][0], task, root) else []
    if not compatible_tables(task, root):
        measured = {r["name"] for r in refs(task, root)}
        out += [f for f in families(root) if f not in out and f not in measured and f != "label-linear" and fits(f, task, root)]
    return out


# P5d's actual dev run, not the sealed-test result. The JSON contains the
# data and checker digests; don't apply its measurements to a new dataset.
BAR_DEV_JSON = {"text": "runner/results/2026-12-02-p5d/dryrun-dev-text.json"}
# This guarded current-dev trial contains direct family reference scores.
# Its search-* outputs are measured alternatives, not automatically admitted
# proposer families: the trial's cross-task adoption rule is still separate.
FAMILY_DEV_JSON = {"anomaly": "runner/results/2026-12-24-no-model-search/dev.json"}


def refs(task, root=ROOT, results=()):
    """Current-cohort references only. Keep old records, but never treat a name
    or rounded score as proof of the same dataset. Use marginal Ir/item."""
    want = judge.scope_id(judge.card_scope(task, root))
    if want is None:
        return []
    out = {}

    def add(k, x, source):
        if k != "majority" and isinstance(x, dict) and x.get("ir_per_item") and "mean" in x and "se" in x:
            out[k] = dict(name=k, task=task, mean=x["mean"], se=x["se"], _c=x["ir_per_item"], source=source)

    for path, dev in compatible_tables(task, root):
        # The JSON, not a rounded text row, carries the observed measurements.
        for k, x in dev.get("candidates", {}).items():
            add(k, x, os.path.relpath(os.path.splitext(path)[0] + ".json", root))
    if task in BAR_DEV_JSON:
        path = BAR_DEV_JSON[task]
        try:
            with open(os.path.join(root, path)) as f:
                dev = json.load(f)
            if judge.scope_id(judge.dev_provenance(dev).get("score_scope")) == want:
                k = judge.BAR[task][0]
                add(k, dev.get("candidates", {}).get(k), path)
        except (OSError, ValueError):
            pass
    if task in FAMILY_DEV_JSON:
        path = FAMILY_DEV_JSON[task]
        try:
            with open(os.path.join(root, path)) as f:
                dev = json.load(f)
            if judge.scope_id(judge.dev_provenance(dev).get("score_scope")) == want:
                for k, x in dev.get("candidates", {}).items():
                    if k.startswith("label-"):
                        add(k, x, path)
        except (OSError, ValueError):
            pass
    # New co-measured families not in compatible tables are still evidence.
    # The earliest compatible measurement defines their reference.
    for r in sorted((r for r in results if r.get("task") == task and r.get("refs")
                     and judge.record_scope(r) == want and r.get("extract") != "not scored"),
                    key=judge._proposal_sort_key):
        for k, x in r["refs"].items():
            if k not in out:
                add(k, x, r["name"])
    return list(out.values())


def _cost(r):
    return r.get("ir_per_item")   # marginal, comparable with the family tables


def _covered(p, b):
    """judge._beaten with cost ties counted: something already measured at least as accurate (within p's SE) and no
    dearer. A copy of a reference family is not a gain (the CI dry run of 2026-12-17, run 49889019184: the example
    candidate re-submitted scored label-linear's exact accuracy and Ir/item, and the strict test called it a gain)."""
    return b is not p and b["task"] == p["task"] and b["mean"] >= p["mean"] - p["se"] and b["_c"] <= p["_c"]


def histories(results, arms, root=ROOT):
    """Current-cohort reward history. A legacy or foreign result is never a miss or a hit."""
    scopes = {t: judge.scope_id(judge.card_scope(t, root)) for t in arms}
    rs = sorted((r for r in results if r.get("extract") != "not scored" and r.get("task") in scopes
                 and scopes[r["task"]] is not None and judge.record_scope(r, attempts=True) == scopes[r["task"]]),
                key=judge._proposal_sort_key)
    base = {t: refs(t, root, rs) for t in arms}
    seen = {t: list(base[t]) for t in arms}
    basis = {t: ("families " + ", ".join(sorted(x["name"] for x in base[t]))) if base[t] else "none measured yet: no proposal scored on this task"
             for t in arms}
    hist = {t: [] for t in arms}
    for r in rs:
        t, hit = r["task"], 0
        if r.get("valid") and _cost(r) and "mean" in r and "se" in r:
            p = dict(r, _c=_cost(r))
            # no measured family on the task: nothing to beat is not a gain (an empty front is extended by anything)
            hit = int(bool(base[t]) and not any(_covered(p, b) for b in seen[t]))
            seen[t].append(p)
        hist[t].append(hit)
    return hist, basis


def window(hist):
    gaps = []
    for h in hist.values():
        last = -1
        for i, x in enumerate(h):
            if x:
                gaps.append(i - last - 1)
                last = i
    return max(FLOOR_W, 2 * max(gaps)) if gaps else FLOOR_W


# Two whole batches (propose.yml sends 3 calls each) without one reply are an outage. Outside the 12-19..21 outage 76 of
# 2,180 batches got no reply at all (dead calls cluster; proposals branch, 2026-12-22), 38 of them the second in a row: so
# about one false wait a day at 62 batches a day, 30 minutes long. The wait doubles per further dead batch and stays under
# keeper.yml's one-job sleep (20,400 s). Replayed on the 40 h outage: 12 batches instead of 677. At the longest wait
# propose.yml ends red, so notify.yml tells the owner: a revoked key or a retired model never comes back by itself.
BATCH, OUTAGE, WAIT_MIN, WAIT_MAX = 3, 6, 30, 300


def dead_streak(results):
    """How many of the newest proposals in a row got no model reply."""
    n = 0
    for r in sorted(results, key=judge._proposal_sort_key, reverse=True):
        if not str(r.get("not_scored_why") or "").startswith("no model reply"):
            break
        n += 1
    return n


def decide(results, n, seed, root=ROOT):
    arms = tasks(root)
    scopes = {t: judge.scope_id(judge.card_scope(t, root)) for t in arms}
    if any(v is None for v in scopes.values()):
        raise ValueError("cannot allocate with missing current task scope: " + ", ".join(t for t in arms if scopes[t] is None))
    hist, basis = histories(results, arms, root)
    w = window(hist)
    stats, active = {}, []
    for t in arms:
        h = hist[t]
        live = len(h) < w or any(h[-w:])
        relevant = [r for r in results if r.get("task") == t and r.get("extract") != "not scored"]
        excluded = [judge.record_scope(r, attempts=True) for r in relevant]
        stats[t] = {"score_scope_id": scopes[t], "unverified_excluded": sum(x is None for x in excluded),
                    "other_scope_excluded": sum(x is not None and x != scopes[t] for x in excluded),
                    "proposals": len(h), "hits": sum(h), "hits_last_window": sum(h[-w:]),
                    "last_hit": max((i for i, x in enumerate(h) if x), default=None), "active": live, "reference": basis[t]}
        if live:
            active.append(t)
    cold = [t for t, v in stats.items() if v["proposals"] == 0 and v["unverified_excluded"] > 0]
    rng = random.Random(seed)
    outcomes = {(SLOT, POOL, t): {"history": [bool(x) for x in hist[t]]} for t in arms}
    chosen = [selector.order(SLOT, [{"pool": POOL, "model": t} for t in active], outcomes, rng, window=w)[0]["model"]
              for _ in range(n)] if active else []
    verdict = "CONTINUE" if active else "STOP"
    why = (f"{len(active)} of {len(arms)} arms active (window {w})" if active else
           f"every arm has {w}+ proposals and no hit in its last {w}: new arms are needed (task, model or harness)")
    dead, wait = dead_streak(results), 0
    if active and dead >= OUTAGE:
        wait = min(WAIT_MAX, WAIT_MIN * 2 ** min(10, (dead - OUTAGE) // BATCH))
        verdict = "WAIT"
        last = max(results, key=judge._proposal_sort_key)["not_scored_why"]
        why = f"the newest {dead} proposals got no model reply (last: {last.split(': ', 1)[-1][:120]}): next batch in {wait} min; {why}"
    if cold:
        why += "; unverified archive would cold-start: " + ", ".join(cold)
    return {"verdict": verdict, "why": why, "tasks": chosen, "window": w, "seed": seed, "arms": stats,
            "legacy_cold_start_arms": cold,
            "no_reply": sum(str(r.get("not_scored_why") or "").startswith("no model reply") for r in results),
            "wait_minutes": wait,
            "rule": "runner/proposals/arms.py (reward: extends the current verified data/checker cohort frontier when scored)"}


def load(d):
    out = []
    for p in sorted(glob.glob(os.path.join(d, "*", "result.json"))):
        try:
            r = judge.load_result(p)
        except (OSError, ValueError):
            continue
        r.setdefault("name", os.path.basename(os.path.dirname(p)))
        out.append(r)
    return out


def main(argv=None):
    a = sys.argv[1:] if argv is None else argv
    if a[:1] == ["check"] and len(a) == 2:
        return 0 if a[1] in tasks() else 1
    if a == ["tasks"]:
        print(" ".join(tasks()))
        return 0
    if a[:1] == ["refs-cands"] and len(a) == 2:
        print(" ".join(refs_cands(a[1])))
        return 0
    if a[:1] == ["decide"] and len(a) == 5:
        d = decide(load(a[1]), int(a[2]), a[3])
        json.dump(d, open(a[4], "w"), indent=1)
        print("tasks=" + ",".join(d["tasks"]))
        print("verdict=" + d["verdict"])
        print("why=" + d["why"])
        print(f"wait_minutes={d['wait_minutes']}")
        return 0
    print(__doc__, file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())
