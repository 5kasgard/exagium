"""Questions asked of the store (queue P11). Each is one query over store/forge.db, no hand-picked files.

    python3 -I store/query.py [DB]      prints JSON: wins per task, coverage, debt

pooled: every part with per-item scores together, recovered ones marked, with a held-out check (P44).
wins: for each task and split, the latest run that kept per-item scores; per part its mean, cost
(Ir/item) and how many items only it got right; the best single part; and the oracle (an item counts if any
part got it right; with scores between 0 and 1, the mean of each item's best score). Only parts with per-item
scores take part, and only runs where every part has the same number of items. A gap between oracle and best single says parts fail on different items: that difference
is the signal P11 exists to keep (owner, 2026-11-19), not proof that a combination would reach the oracle.
ledger: entries by kind, plan -> verdict linkage and forecast vs actual. cards: research cards ingested, judged, claims.
edges: typed triples counted by relation. coverage: outside problem kinds with and without a Forge task. debt: records the store did not ingest, by reason.
"""
import json
import sqlite3
import sys

RUNS = """
create temp table it as
  select i.task, i.split, i.idx, i.part, i.score from item i join runs r using (run, task, split);
create index temp.it_k on it(task, split, idx);
create temp table best as select task, split, idx, max(score) top from it group by 1,2,3;
create temp table solo as
  select it.task, it.split, it.part from it join best b using (task, split, idx)
  where it.score = b.top and b.top > 0 group by it.task, it.split, it.idx having count(*) = 1;
create temp table counts as select task, split, part, count(*) n from it group by 1,2,3;
"""
WINS = """
select r.task, r.split, r.run, m.part, m.mean, m.se, m.ir_per_item,
       (select count(*) from solo s where s.task=r.task and s.split=r.split and s.part=m.part) only_it,
       (select avg(top) from best b where b.task=r.task and b.split=r.split) oracle
from runs r
join measure m on m.run=r.run and m.task=r.task and m.split=r.split
join counts c on c.task=m.task and c.split=m.split and c.part=m.part
where (select min(n) = max(n) from counts k where k.task=r.task and k.split=r.split)
order by r.task, r.split, m.mean desc, m.ir_per_item is null, m.ir_per_item  -- ties: the cheaper part leads
"""


def best_without_items(db):
    """Best mean per task and split among parts with no per-item scores (proposals): shown beside the wins, since
    the best single part of the wins query is only the best of the parts that kept per-item scores."""
    return {f"{t} {s}": {"part": p, "mean": m} for t, s, p, m in db.execute(
        "select task, split, part, max(mean) from measure m where not exists (select 1 from item i"
        " where i.run=m.run and i.part=m.part) group by 1,2")}


def pooled(db, k=5, seeds=10, draws=3):
    """P44: what every part with per-item scores says together, proposals and recovered ones included. wins looks at
    one run's candidates only (the newest), so the ~400 proposals per task that kept or regained per-item scores
    never entered an answer (2027-01-01: text dev oracle 0.645 in wins, 0.957 over all parts).

    Per task and split, among parts scored on the split's full item set (each part's newest run, so runs of
    different dates mix, unlike wins): best single part, oracle, and a greedy set of k parts that each add the most
    items the set misses. Then a held-out check: pick on a random half of the items, score on the other half, over
    `seeds` halves, for the best single part alone, the set from all parts, the set without the recovered parts, and
    the set without as many randomly drawn other proposals, `draws` draws per half (a size control: dropping any
    parts can cost cover; the draw leaves the baselines in, as the recovered parts are proposals too).

    Limits. The set's cover is an upper bound: it counts an item when any part in the set gets it right, so using it
    needs a per-item chooser, which nothing here supplies (a cross-fitted vote lost to the best single part, K121, and
    so did choosing a part per item by its input, K122).
    The halves are both dev items that proposers were steered by, so this checks that the pick does not overfit,
    not that the parts generalise. Only eligible parts (the item table) count; below-floor proposals
    (ineligible_item) are left out, because they are not parts to compose under the current objective: on adult
    one of them plus majority covers every item. A score counts as right at 1 (every score is 0 or 1 today).
    Recovered means the split's rows came from the replay (recovery table, proposal's own run id), not from an
    older confirm run of the same part."""
    import random
    recovered = {r[0] for r in db.execute("select part from recovery")}
    newest, out = {}, {}
    for task, split, part, run in db.execute("select distinct task, split, part, run from item order by 1, 2, 3, 4"):
        key = (task, split, part)
        if key not in newest or run_order(run) > run_order(newest[key]):
            newest[key] = run
    byts = {}
    for (task, split, part), run in newest.items():
        byts.setdefault((task, split), []).append((part, run))
    for (task, split), prs in sorted(byts.items()):
        vec = {}
        for part, run in prs:
            vec[part] = dict(db.execute("select idx, score from item where task=? and split=? and part=? and run=?",
                                        (task, split, part, run)))
        sizes = {}
        for v in vec.values():
            sizes[frozenset(v)] = sizes.get(frozenset(v), 0) + 1
        items = max(sorted(sizes, key=sorted), key=sizes.get)   # ties: the lowest item ids, not query order
        right = {p: frozenset(i for i, x in v.items() if x >= 1) for p, v in vec.items() if frozenset(v) == items}
        if len(right) < 2:
            continue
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
        held = {"best_single": [], "all": [], "without_recovered": [], "without_as_many_other_proposals": []}
        for seed in range(seeds):
            r = random.Random(seed)
            sh = idx[:]
            r.shuffle(sh)
            a, b = frozenset(sh[:n // 2]), frozenset(sh[n // 2:])
            cover = lambda pool, size=k: len(set().union(*(right[q] & b for q in greedy(pool, a, size)))) / len(b)
            held["best_single"].append(cover(allp, 1))
            held["all"].append(cover(allp))
            if rec and old:
                held["without_recovered"].append(cover(old))
                others = [q for q, run in sorted(prs) if q in right and q not in rec and run.startswith("prop-")]
                if len(others) >= len(rec):   # the control drops other proposals only, never the baselines
                    for _ in range(draws):
                        drop = set(r.sample(others, len(rec)))
                        held["without_as_many_other_proposals"].append(cover([q for q in allp if q not in drop]))
        out[f"{task} {split}"] = {
            "parts": len(right), "recovered": len(rec), "items": n,
            "best_single": {"part": chain[0]["part"], "mean": len(right[chain[0]["part"]]) / n},
            "oracle": len(set().union(*right.values())) / n,
            "oracle_without_recovered": len(set().union(*(right[q] for q in old))) / n if old else None,
            "greedy": chain,
            "held_out_cover": {h: sum(v) / len(v) for h, v in held.items() if v}}
    return out


def run_order(run):
    """Newest first: numeric run ids (GitHub run ids grow) before any path used as an id, then by value."""
    return (run.isdigit(), len(run), run)


def wins(db):
    out = {}
    db.executescript("drop table if exists temp.runs; drop table if exists temp.it; drop table if exists temp.best;"
                     " drop table if exists temp.solo; drop table if exists temp.counts;"
                     " create temp table runs(task text, split text, run text);")
    newest = {}
    for task, split, run in db.execute("select distinct task, split, run from item"):
        newest.setdefault((task, split), []).append(run)
    db.executemany("insert into temp.runs values (?,?,?)",
                   ((t, s, max(runs, key=run_order)) for (t, s), runs in newest.items()))
    db.executescript(RUNS)
    for task, split, run, part, mean, se, ir, only, oracle in db.execute(WINS):
        t = out.setdefault(f"{task} {split}", {"run": run, "oracle": oracle, "parts": []})
        t["parts"].append({"part": part, "mean": mean, "se": se, "ir_per_item": ir, "only_it_right": only})
    for t in out.values():
        t["best_single"] = t["parts"][0]["part"]
        t["oracle_gap"] = t["oracle"] - t["parts"][0]["mean"]
    return out


def coverage(db):
    rows = db.execute("select n.id, n.status, (select group_concat(e.src) from edge e where e.dst=n.id"
                      " and e.rel='instance_of') from node n where n.axis='problem' order by n.id").fetchall()
    return {"problem_kinds": len(rows), "with_forge_task": sum(1 for r in rows if r[2]),
            "tasks_with_no_outside_kind": [r[0] for r in db.execute(
                "select id from node where axis='task' and id not in"
                " (select src from edge where rel='instance_of')")],
            "covered": {r[0]: r[2] for r in rows if r[2]}}


def debt(db):
    return dict(db.execute("select reason, count(*) from skipped group by 1 order by 2 desc").fetchall())


def outcomes(db, top=8):
    """What became of every proposal, per task: counts by result, and the commonest reasons why one was not valid (2026-12-22:
    2,385 of them were in the store only as "skipped", without the reason)."""
    out = {}
    for task, result, reason, n in db.execute(
            "select coalesce(task, 'unknown'), result, reason, count(*) from outcome group by 1, 2, 3 order by 4 desc, 3"):
        t = out.setdefault(task, {"results": {}, "not_valid_because": {}})
        t["results"][result] = t["results"].get(result, 0) + n
        if result == "not valid" and len(t["not_valid_because"]) < top:
            t["not_valid_because"][reason] = n
    return out


def ledger(db):
    """Entries by kind, plans with their verdict (None while ungraded), and forecasts beside what happened."""
    return {"entries": dict(db.execute("select kind, count(*) from ledger_entries group by 1 order by 1")),
            "plans": [{"plan": s, "verdict": v, "outcome": o, "due": d} for s, v, o, d in db.execute(
                "select p.seq, v.seq, v.outcome, p.verdict_due from ledger_entries p"
                " left join ledger_entries v on v.plan_seq=p.seq where p.kind='plan' order by p.seq")],
            "forecasts": [{"plan": p, "forecast": val, "predicted_outcome": po, "verdict_outcome": vo,
                           "actual": a, "abs_error": e} for p, val, po, vo, a, e in db.execute(
                "select plan_seq, value, predicted_outcome, verdict_outcome, actual, abs_error"
                " from forecasts order by plan_seq")]}


def cards(db):
    n, judged, claims, urls = db.execute("select count(*), coalesce(sum(judged_by_claude),0), coalesce(sum(claims),0),"
                                         " coalesce(sum(urls),0) from research_cards").fetchone()
    return {"cards": n, "judged_by_claude": judged, "claims": claims, "source_urls": urls,
            "naming_a_queue_item": db.execute("select count(*) from research_cards where items is not null").fetchone()[0]}


def edge_counts(db):
    return dict(db.execute("select rel, count(*) from edges group by 1 order by 2 desc, 1"))


def authors(db):
    n_cards = db.execute("select count(*) from author_cards").fetchone()[0]
    n_logs = db.execute("select count(*) from contributions").fetchone()[0]
    sessions = db.execute(
        "select count(distinct session_ref) from contributions where session_ref is not null"
    ).fetchone()[0]
    by_via = dict(db.execute(
        "select coalesce(via_account, 'unspecified'), count(*) from contributions group by 1 order by 2 desc, 1"
    ).fetchall())
    by_attr = dict(db.execute(
        "select coalesce(attribution_source, 'unspecified'), count(*) from contributions group by 1 order by 2 desc, 1"
    ).fetchall())
    rows = db.execute(
        "select a.id, a.name, a.model, a.provider, a.kind,"
        " sum(case when e.rel='authored' then 1 else 0 end),"
        " sum(case when e.rel='verified' then 1 else 0 end),"
        " sum(case when e.rel='integrated' then 1 else 0 end)"
        " from author_cards a left join edges e on e.src=a.id"
        " group by a.id"
        " order by (sum(case when e.rel in ('authored','verified','integrated') then 1 else 0 end)) desc, a.id"
    ).fetchall()
    return {
        "cards": n_cards,
        "contributions": n_logs,
        "sessions": sessions,
        "by_via_account": by_via,
        "by_attribution_source": by_attr,
        "by_author": [
            {"id": i, "name": n, "model": m, "provider": p, "kind": k,
             "authored": a or 0, "verified": v or 0, "integrated": g or 0}
            for i, n, m, p, k, a, v, g in rows
        ],
    }


def experiments(db):
    rows = db.execute(
        "select name, run_id, verdict, finished from experiments order by coalesce(finished, '') desc, run_id desc"
    ).fetchall()
    by_v = {}
    for _, _, v, _ in rows:
        by_v[v] = by_v.get(v, 0) + 1
    return {
        "count": len(rows),
        "by_verdict": by_v,
        "latest": [{"name": n, "run_id": r, "verdict": v, "finished": f} for n, r, v, f in rows[:5]],
    }


def lineage(db):
    rows = db.execute(
        "select src, rel, dst, source from edges where rel in ('distilled_into', 'composed_of') order by rel, src, dst"
    ).fetchall()
    return [{"src": s, "rel": r, "dst": d, "source": src} for s, r, d, src in rows]


def actors(db):
    rows = db.execute(
        "select actor, slot, pool, model, window, calls, ok_calls, verified_passes, pass_rate,"
        " usd_total, usd_per_pass, tokens_total, latency_mean, last_at, source"
        " from actor_measure order by window, slot, verified_passes desc, coalesce(usd_per_pass, 1e9) asc, actor asc"
    ).fetchall()
    keys = ("actor", "slot", "pool", "model", "window", "calls", "ok_calls", "verified_passes",
            "pass_rate", "usd_total", "usd_per_pass", "tokens_total", "latency_mean", "last_at", "source")
    return [dict(zip(keys, r)) for r in rows]


def loops(db):
    rows = db.execute(
        "select loop, metric, value, window, status, detail, source from loop_health order by loop"
    ).fetchall()
    out = []
    for lp, metric, val, win, st, det, src in rows:
        try:
            parsed = json.loads(det)
        except (TypeError, ValueError):
            parsed = det
        out.append({"loop": lp, "metric": metric, "value": val, "window": win,
                    "status": st, "detail": parsed, "source": src})
    return out


if __name__ == "__main__":
    db = sqlite3.connect(sys.argv[1] if len(sys.argv) > 1 else "store/forge.db")
    print(json.dumps({"wins": wins(db), "pooled": pooled(db), "best_without_items": best_without_items(db), "coverage": coverage(db),
                      "ledger": ledger(db), "cards": cards(db), "authors": authors(db),
                      "experiments": experiments(db), "lineage": lineage(db),
                      "actors": actors(db), "loops": loops(db),
                      "edges": edge_counts(db), "proposal_outcomes": outcomes(db), "debt": debt(db)}, indent=1))
