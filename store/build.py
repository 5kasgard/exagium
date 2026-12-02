"""Build the knowledge store (queue P11, smallest version) from the repo's own records. Never hand-edited.

    python3 -I store/build.py REPO [--proposals-ref REF] [--out store/forge.db]

Reads, never writes, the sources of truth: task cards (tasks/*/card.json), hand-built candidates
(runner/candidates/*), runner results with per-item scores (runner/results/**/*.json), the free proposer's
result.json files (on the proposals branch, read with git), and store/seeds.json (outside taxonomies).
Writes one SQLite file, rebuilt from scratch each time: delete it and nothing is lost.

Tables
  node(id, axis, kind, lane, status, source)    axis: problem | task | part | measure
  edge(src, rel, dst, source)                   typed triples: instance_of, scored_on, derived_from ...
  measure(run, part, task, split, n, mean, se, ir_per_item, ns_per_item, lane, file)
  item(run, part, task, split, idx, score)      per-item detail; averages alone hide which items differ
  skipped(path, reason)                         records not ingested: the debt the auditor counts
Status is derived, never set by hand: seeded (outside source only), stubbed (exists, never scored),
evaluated (has a measure). Grow and prune rules come later, from measured spread (forge-library doc).
"""
import argparse
import base64
import glob
import json
import os
import sqlite3
import subprocess

LANE = "pure"  # every record so far: numpy train, C infer, counted instructions (runner/CONTRACT.md)

# Which outside kind each Forge task is an instance of. A mapping, not a measurement (Claude, 2026-12-02);
# a task with no outside kind (sat) shows a gap in the outside lists, not in the Forge.
INSTANCE_OF = {
    "optdigits": ["hf:image-classification", "openml:1"],
    "adult": ["hf:tabular-classification", "openml:1"],
    "text": ["hf:text-classification", "openml:1"],
    "drift": ["openml:4"],
}

SCHEMA = """
create table node(id text primary key, axis text, kind text, lane text, status text, source text);
create table edge(src text, rel text, dst text, source text);
create table measure(run text, part text, task text, split text, n int, mean real, se real,
                     ir_per_item real, ns_per_item real, lane text, file text);
create table item(run text, part text, task text, split text, idx int, score real);
create table skipped(path text, reason text);
create index item_run on item(run, task, split, idx);
"""


def git(repo, *a, data=None):
    """Run git in REPO; DATA, if given, goes to stdin (cat-file --batch reads paths there)."""
    return subprocess.run(["git", "-C", repo, *a], input=data and data.encode(), check=True,
                          capture_output=True).stdout


def load(path):
    with open(path) as f:
        return json.load(f)


def kind_of(part):
    return "proposal" if part.startswith("prop-") else "hand-built"


def node(db, id, axis, kind=None, lane=None, source=None):
    db.execute("insert or ignore into node values (?,?,?,?,?,?)", (id, axis, kind, lane, None, source))


def ingest_seeds(db, repo):
    path = os.path.join(repo, "store/seeds.json")
    for p in load(path)["problems"]:
        node(db, p["id"], "problem", p["name"], None, p["source"])


def ingest_tasks(db, repo):
    for card in sorted(glob.glob(os.path.join(repo, "tasks/*/card.json"))):
        name = os.path.basename(os.path.dirname(card))
        c = load(card)
        src = os.path.relpath(card, repo)
        node(db, "task:" + name, "task", c.get("kind"), LANE, src)
        for k in INSTANCE_OF.get(name, []):
            db.execute("insert into edge values (?,?,?,?)", ("task:" + name, "instance_of", k, "store/build.py"))
        for b in c.get("baselines", []):
            db.execute("insert into edge values (?,?,?,?)", ("part:" + b, "baseline_of", "task:" + name, src))
        checker = c.get("checker")
        node(db, "measure:" + checker, "measure", "checker", None, src)
        db.execute("insert into edge values (?,?,?,?)", ("task:" + name, "checked_by", "measure:" + checker, src))


def ingest_candidates(db, repo):
    for d in sorted(glob.glob(os.path.join(repo, "runner/candidates/*/"))):
        name = os.path.basename(d.rstrip("/"))
        node(db, "part:" + name, "part", "hand-built", LANE, os.path.relpath(d, repo))


def ingest_results(db, repo):
    for f in sorted(glob.glob(os.path.join(repo, "runner/results/**/*.json"), recursive=True)):
        rel = os.path.relpath(f, repo)
        try:
            r = load(f)
        except ValueError:
            db.execute("insert into skipped values (?,?)", (rel, "not JSON")); continue
        if not (isinstance(r, dict) and isinstance(r.get("candidates"), dict) and "task" in r):
            db.execute("insert into skipped values (?,?)", (rel, "no per-candidate results")); continue
        run, task, split = str(r.get("run_id") or rel), r["task"], r.get("split")
        if task.endswith("-confirm"):
            # P5b and P5c: each a held-out 20% of the base task's train split, cut with its own seed (their READMEs),
            # so different items under the same index: the split is named by the results folder, never merged
            task, split = task[:-len("-confirm")], "confirm:" + os.path.basename(os.path.dirname(f))
        for part, c in r["candidates"].items():
            if not isinstance(c, dict) or "mean" not in c:
                db.execute("insert into skipped values (?,?)", (rel + "#" + part, "no mean")); continue
            node(db, "part:" + part, "part", kind_of(part), LANE, rel)
            db.execute("insert into measure values (?,?,?,?,?,?,?,?,?,?,?)",
                       (run, "part:" + part, "task:" + task, split, len(c.get("items") or []), c["mean"],
                        c.get("se"), c.get("ir_per_item"), c.get("ns_per_item"), LANE, rel))
            db.executemany("insert into item values (?,?,?,?,?,?)",
                           ((run, "part:" + part, "task:" + task, split, i, it.get("score"))
                            for i, it in enumerate(c.get("items") or [])))


def ingest_proposals(db, repo, ref):
    try:
        names = git(repo, "ls-tree", "-r", "--name-only", ref, "proposals/").decode().split()
    except subprocess.CalledProcessError:
        db.execute("insert into skipped values (?,?)", (ref, "proposals ref not found")); return
    results = [n for n in names if n.endswith("/result.json")]
    blobs = git(repo, "cat-file", "--batch", data=input_lines(ref, results)) if results else b""
    per = [n for n in names if n.endswith("/peritem.json")]   # K125: kept by propose.yml from 2026-12-02 on
    per_blobs = git(repo, "cat-file", "--batch", data=input_lines(ref, per)) if per else b""
    peritem = {path.split("/")[1]: r for path, r in zip(per, split_batch(per_blobs))}
    for path, r in zip(results, split_batch(blobs)):
        name = path.split("/")[1]
        node(db, "part:" + name, "part", kind_of(name), LANE, ref + ":" + path)
        if r.get("extract") == "not scored":  # LEADERBOARD.md: scoring job failed, pending a rescore, not counted
            db.execute("insert into skipped values (?,?)", (ref + ":" + path, "proposal not scored")); continue
        if not r.get("valid"):
            db.execute("insert into skipped values (?,?)", (ref + ":" + path, "proposal not valid")); continue
        db.execute("insert into measure values (?,?,?,?,?,?,?,?,?,?,?)",
                   (name, "part:" + name, "task:" + r["task"], "dev", None, r["mean"], r.get("se"),
                    r.get("ir_per_item"), r.get("ns_per_item"), LANE, ref + ":" + path))
        items = unpack_peritem(peritem.get(name))
        if not items:   # scored before K125 kept per-item outputs: counted as debt, not invented
            db.execute("insert into skipped values (?,?)", (ref + ":" + path, "no per-item scores")); continue
        # the run is the proposal's own scoring run; every proposal of a task is scored on the same dev split, so
        # proposals compare item by item with each other (baselines come from the runner results' own runs)
        db.executemany("insert into item values (?,?,?,?,?,?)",
                       ((name, "part:" + name, "task:" + r["task"], "dev", i, sc) for i, sc in enumerate(items)))


def unpack_peritem(p):
    """Scores from runner/proposals/peritem.py's packed form (bits for 0/1 scores, a list otherwise)."""
    if not p or "n" not in p:
        return None
    if "score_bits" in p:
        bits = base64.b64decode(p["score_bits"])
        return [(bits[i // 8] >> (i % 8)) & 1 for i in range(p["n"])]
    return p.get("scores")


def input_lines(ref, paths):
    return "".join(f"{ref}:{p}\n" for p in paths)


def split_batch(raw):
    i = 0
    while i < len(raw):
        nl = raw.index(b"\n", i)
        size = int(raw[i:nl].split()[2])
        body = raw[nl + 1:nl + 1 + size]
        i = nl + 1 + size + 1
        try:
            yield json.loads(body)
        except ValueError:
            yield {}


def derive_status(db):
    db.execute("update node set status='evaluated' where id in (select part from measure)"
               " or id in (select task from measure)")
    db.execute("update node set status='seeded' where status is null and axis='problem'"
               " and id not in (select dst from edge where rel='instance_of')")
    db.execute("update node set status='stubbed' where status is null")


def build(repo, out, ref="proposals"):
    if os.path.exists(out):
        os.remove(out)
    db = sqlite3.connect(out)
    db.executescript(SCHEMA)
    ingest_seeds(db, repo)
    ingest_tasks(db, repo)
    ingest_candidates(db, repo)
    ingest_results(db, repo)
    ingest_proposals(db, repo, ref)
    derive_status(db)
    db.commit()
    return db


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("repo")
    p.add_argument("--proposals-ref", default="proposals")
    p.add_argument("--out", default="store/forge.db")
    a = p.parse_args()
    db = build(a.repo, a.out, a.proposals_ref)
    for t in ("node", "edge", "measure", "item", "skipped"):
        print(t, db.execute(f"select count(*) from {t}").fetchone()[0])
