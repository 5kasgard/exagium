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
  ledger_entries(seq, kind, written_at, by, plan_seq, outcome, verdict_due, claim, file)
                                                every committed ledger/entries/*.json; verdicts carry plan_seq
  forecasts(plan_seq, text, value, predicted_outcome, verdict_seq, verdict_outcome, actual, abs_error)
                                                forecast sentences found in plan text (no structured field exists),
                                                joined to the plan's verdict where one exists
  research_cards(id, title, made_by, judged_by_claude, claims, claims_dropped, sources_read, urls, items, file)
  author_cards(id, name, model, provider, kind, harnesses, roles, first_seen, source, file)
  contributions(id, started_at, finished_at, harness, session_ref, context_segment, via_account, attribution_source, summary, participants, commits, files, file)
  experiments(name, run_id, verdict, why, started, finished, file_commit, content_sha256, file)
                                                pre-registered verdict.json records from router-runs
  actor_measure(actor, slot, pool, model, window, calls, ok_calls, verified_passes, pass_rate, usd_total, usd_per_pass, tokens_total, latency_mean, last_at, source)
                                                all-time and trailing-72h per-(actor, slot) metrics joined to queue
  loop_health(loop, metric, value, window, status, detail, source)
                                                proposer rolling-1000 and worker loop health indicators
  edges(src, rel, dst, source, recorded_at)     all typed triples: every `edge` row plus ledger, card, author, and actor links
                                                (part evaluates task, verdict grades plan, card informs item, actor fills slot ...)
Status is derived, never set by hand: seeded (outside source only), stubbed (exists, never tested, or its record is
unreadable), evaluated (has a measure, experiment verdict, actor measurement, below-floor scores in outcome or
ineligible_item, or for author nodes has a contribution link), failed (a proposal judged not valid without any score).
outcome(part, task, result, reason, mean, se, ir_per_item, file, eligible, objective)
                                                every proposal: valid, not valid, not scored, no reply or unreadable
ineligible_item(run, part, task, split, idx, score)
                                                per-item scores of proposals not eligible under outcome.objective Grow and prune rules come later, from measured spread (forge-library doc).
"""
import argparse
import base64
from collections import defaultdict
import datetime as dt
import glob
import importlib.util
import json
import math
import os
import re
import sqlite3
import subprocess
import sys

CODE_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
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
create table score_scope(run text, part text, task text, split text, scope_id text, scope_json text,
                         card_sha256 text, score_run_id text, source text, primary key(run,part,task,split));
create table skipped(path text, reason text);
create table outcome(part text primary key, task text, result text, reason text, mean real, se real, ir_per_item real, file text,
                     eligible int, objective text);
create table ineligible_item(run text, part text, task text, split text, idx int, score real);
create table ledger_entries(seq int primary key, kind text, written_at text, by text, plan_seq int, outcome text,
                            verdict_due text, claim text, file text);
create table forecasts(plan_seq int, text text, value real, predicted_outcome int, verdict_seq int,
                       verdict_outcome text, actual real, abs_error real);
create table research_cards(id text primary key, title text, made_by text, judged_by_claude int, claims int,
                            claims_dropped int, sources_read int, urls int, items text, file text);
create table author_cards(id text primary key, name text, model text, provider text, kind text,
                          harnesses text, roles text, first_seen text, source text, file text);
create table contributions(id text primary key, started_at text, finished_at text, harness text,
                           session_ref text, context_segment text, via_account text, attribution_source text,
                           summary text, participants int, commits int, files int, file text);
create table experiments(name text, run_id text, verdict text, why text, started text, finished text,
                         file_commit text, content_sha256 text, file text, primary key (name, run_id));
create table edges(src text, rel text, dst text, source text, recorded_at text);
create table actor_measure(actor text not null, slot text not null, pool text not null, model text not null,
  window text not null, calls int not null, ok_calls int not null, verified_passes int not null,
  pass_rate real, usd_total real not null, usd_per_pass real, tokens_total int not null,
  latency_mean real, last_at text, source text not null, primary key(actor, slot, window));
create table loop_health(loop text primary key, metric text not null, value real, window text not null,
  status text not null, detail text not null, source text not null);
create index edges_k on edges(rel, src, dst);
create index item_run on item(run, task, split, idx);
create index actor_measure_slot on actor_measure(slot, window);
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


def record_score_scope(db, run, part, task, split, provenance, judge, source):
    """Keep measured provenance alongside a score, with NULL for unknown.
    Duplicate rows under one run/part key cannot certify that key, even if
    the scope agrees: the item rows do not distinguish their sources."""
    scope = provenance.get("score_scope")
    sid = judge.scope_id(scope) if isinstance(scope, dict) and "task:" + str(scope.get("task")) == task else None
    if split != "dev":
        sid = None
    db.execute("""insert into score_scope values (?,?,?,?,?,?,?,?,?)
        on conflict(run,part,task,split) do update set
        scope_id=null, scope_json=null, card_sha256=null, score_run_id=null,
        source=score_scope.source || ' ; duplicate: ' || excluded.source
        """, (str(run), part, task, split, sid, json.dumps(scope, sort_keys=True) if sid else None,
              provenance.get("score_card_sha256") if sid else None,
              str(provenance.get("score_run_id")) if sid and provenance.get("score_run_id") is not None else None, source))


def result_items(c, r, provenance, judge):
    """Read runner item rows or the compact guarded dev score_bits format.
    The latter must declare current-format data provenance, n and mean."""
    if isinstance(c.get("items"), list):
        if judge.scope_id(provenance.get("score_scope")):
            scores = [it.get("score") if isinstance(it, dict) else None for it in c["items"]]
            if (not scores or len(scores) != r.get("n") or not judge.score_fingerprint(scores)
                    or not _number(c.get("mean")) or abs(sum(scores)/len(scores)-c["mean"]) > 1e-12):
                return []
        return c["items"]
    if ("score_bits" in c and r.get("split") == "dev"
            and judge.scope_id(provenance.get("score_scope"))):
        scores, error = read_peritem({"task": r.get("task"), "split": "dev", "n": r.get("n"),
                                      "score_bits": c["score_bits"]}, r.get("task"))
        if not error and scores and _number(c.get("mean")) and abs(sum(scores)/len(scores)-c["mean"]) <= 1e-12:
            return [{"score": sc} for sc in scores]
    return []


def ingest_results(db, repo):
    judge = _load_judge()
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
        provenance = judge.dev_provenance(r)
        for part, c in r["candidates"].items():
            if not isinstance(c, dict) or "mean" not in c:
                db.execute("insert into skipped values (?,?)", (rel + "#" + part, "no mean")); continue
            node(db, "part:" + part, "part", kind_of(part), LANE, rel)
            items = result_items(c, r, provenance, judge)
            if ("score_bits" in c or c.get("items")) and not items:
                db.execute("insert into skipped values (?,?)", (rel + "#" + part, "unverified or damaged dev scores"))
            db.execute("insert into measure values (?,?,?,?,?,?,?,?,?,?,?)",
                       (run, "part:" + part, "task:" + task, split, len(items), c["mean"],
                        c.get("se"), c.get("ir_per_item"), c.get("ns_per_item"), LANE, rel))
            record_score_scope(db, run, "part:" + part, "task:" + task, split, provenance, judge, rel)
            db.executemany("insert into item values (?,?,?,?,?,?)",
                           ((run, "part:" + part, "task:" + task, split, i, it.get("score"))
                            for i, it in enumerate(items)))


CRASH = re.compile(r"^((?:\w+\.)*\w*(?:Error|Exception))\b", re.M)


def proposal_outcome(r, log=""):
    """(result, reason) of one proposal record: "valid", "not valid", "not scored" or "no reply". A proposal that failed is a
    result, with a reason, not a gap in the store. r is judge.load_result's reading; log is its reproduce.txt."""
    if r.get("extract") == "not scored":
        why = str(r.get("not_scored_why") or "the scoring job failed")
        return ("no reply" if why.startswith("no model reply") else "not scored"), why[:160]
    if r.get("valid"):
        return "valid", None
    if r.get("extracted") is False:
        return "not valid", str(r.get("extract"))[:160]
    if r.get("mean") is not None:
        return "not valid", "ran, but not above the floor by 3 standard errors"
    first = next((x for x in [str(r.get("failed_why") or ""), *log.splitlines()] if x.startswith("FAILED: ")), "")
    m = re.match(r"FAILED: \S+(?: on \w+)?: ([^\n]*)", first)
    what = m.group(1).strip(" :") if m else str(r.get("judge_error") or
                                                ("did not reproduce" if r.get("reproduced") is False else "no reason recorded"))
    errs = CRASH.findall(log) if what.startswith("train.py exited") else []
    return "not valid", (f"train.py crashed: {errs[-1]}" if errs else what)[:160]


# What decides eligibility today (runner/proposals/judge.py one(): valid = mean over the floor by 3 standard errors > 0). An
# ineligible proposal keeps its measurements: under another objective, task or constraint it may be the part that helps
# (owner, 2026-12-23), so eligibility is a column, not a deletion.
OBJECTIVE = "dev mean above the majority floor by 3 standard errors (runner/proposals/judge.py)"


def _load_judge():
    """runner/proposals/judge.py, which decides what a proposal record means. Fails closed: without it an unanswered call
    would be read as a failed idea (2,708 of them on 2026-12-22), so the build stops instead of guessing."""
    full = os.path.join(CODE_ROOT, "runner", "proposals", "judge.py")
    try:
        spec = importlib.util.spec_from_file_location("_store_judge", full)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    except Exception as exc:
        raise RuntimeError(f"cannot load {full} to classify proposals; refusing to build: {exc!r}") from exc
    missing = [a for a in ("unanswered", "with_reply", "fronts", "rolling_verdict", "scope_id", "dev_provenance", "record_scope", "score_fingerprint") if not callable(getattr(mod, a, None))]
    if missing:
        raise RuntimeError(f"{full} lacks {', '.join(missing)}; refusing to classify proposals without them")
    return mod


def read_record(body):
    """(record, None) for a result.json that is a non-empty JSON object, else (None, why not). Unreadable evidence is not
    a failed proposal (2026-12-23 review of #697: a corrupt file used to come out as "not valid")."""
    try:
        r = json.loads(body)
    except ValueError:
        return None, "result.json is not valid JSON"
    if not isinstance(r, dict) or not r:
        return None, "result.json is not a JSON object with fields"
    if not isinstance(r.get("valid"), bool) or ("extracted" in r and not isinstance(r["extracted"], bool)):
        return None, "result.json lacks a true/false valid or extracted"   # judge.board() would stop on it too
    if r.get("task") is not None and not isinstance(r["task"], str):
        return None, "result.json has a task that is not text"
    for k in NUMBERS:
        if r.get(k) is not None and not _number(r[k]):
            return None, f"result.json has a {k} that is not a finite number"
    if r["valid"] and not (r.get("task") and _number(r.get("mean")) and _number(r.get("se"))):
        return None, "result.json says valid but lacks its task, mean or se"   # a measure row and judge.fronts() need all three
    return r, None


NUMBERS = ("mean", "se", "ir_per_item", "ir_per_item_with_startup", "ns_per_item")


def _number(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def read_peritem(p, task, result=None, judge=None):
    """(scores, None) from a proposal's peritem.json for its dev split of task, or (None, why not). A damaged or
    inconsistent file, or one that names another task or split, is not read as scores (2026-12-23 review of ace311c: it
    crashed the build, or was stored under the record's task and dev split whatever it said)."""
    if p is None:
        return None, None
    if not isinstance(p, dict) or not p:
        return None, "damaged per-item scores"
    if not p.get("task") or not p.get("split"):   # every real file names both (1,734 on 2026-12-22)
        return None, "per-item scores without their task or split"
    if (task and p["task"] != task) or p["split"] != "dev":
        return None, "per-item scores for another task or split"
    # Legacy pairs are retained as unverified evidence. Once either file
    # claims provenance, require both to identify the same scored artifact.
    if result is not None and (p.get("score_scope") is not None or result.get("score_scope") is not None):
        a, b = judge.record_scope(result), judge.record_scope(p)
        if (not a or a != b or p.get("score_scope") != result.get("score_scope") or p.get("candidate") != result.get("name")
                or p.get("score_card_sha256") != result.get("score_card_sha256")
                or p.get("score_run_id") != result.get("score_run_id")
                or p.get("run_id") != p.get("score_run_id")):
            return None, "per-item scores for another or unverified scoring scope"
    n = p.get("n")
    try:
        if not isinstance(n, int) or isinstance(n, bool) or n < 0:
            raise ValueError("n")
        if "score_bits" in p:
            bits = base64.b64decode(p["score_bits"], validate=True)
            if len(bits) != (n + 7) // 8:
                raise ValueError("score_bits length")
            scores = [(bits[i // 8] >> (i % 8)) & 1 for i in range(n)]
        else:
            scores = p.get("scores")
            if not isinstance(scores, list) or len(scores) != n or not all(_number(x) for x in scores):
                raise ValueError("scores")
    except (ValueError, TypeError):   # binascii.Error is a ValueError
        return None, "damaged per-item scores"
    if result is not None and result.get("score_scope") is not None:
        digest = judge.score_fingerprint(scores)
        if (not digest or digest != result.get("score_vector_sha256") or digest != p.get("score_vector_sha256")
                or len(scores) != result.get("score_n") or len(scores) != p.get("score_n")):
            return None, "per-item vector differs from the scored summary"
    return scores, None


def ingest_proposals(db, repo, ref):
    try:
        names = git(repo, "ls-tree", "-r", "--name-only", ref, "proposals/").decode().split()
    except subprocess.CalledProcessError:
        db.execute("insert into skipped values (?,?)", (ref, "proposals ref not found")); return
    have = set(names)
    results = [n for n in names if n.endswith("/result.json")]
    if not results:
        return
    judge = _load_judge()
    blobs = git(repo, "cat-file", "--batch", data=input_lines(ref, results))
    per = [n for n in names if n.endswith("/peritem.json")]   # K125: kept by propose.yml from 2026-12-02 on
    per_blobs = git(repo, "cat-file", "--batch", data=input_lines(ref, per)) if per else b""
    peritem = {}
    for path, body in zip(per, split_raw(per_blobs)):
        try:
            pj = json.loads(body)
        except ValueError:
            pj = {}
        peritem[path.split("/")[1]] = pj if pj is not None else {}   # damaged: read_peritem says so, not "no per-item scores"
    recs, unreadable = {}, {}
    for path, body in zip(results, split_raw(blobs)):
        r, why = read_record(body)
        if r is None:
            unreadable[path.split("/")[1]] = why
        else:
            recs[path.split("/")[1]] = r

    def beside(f, want):   # {proposal: the text of its file f} for the records that need it
        paths = [f"proposals/{n}/{f}" for n in want if f"proposals/{n}/{f}" in have]
        raw = git(repo, "cat-file", "--batch", data=input_lines(ref, paths)) if paths else b""
        return {p.split("/")[1]: t.decode("utf-8", "replace") for p, t in zip(paths, split_raw(raw))}

    # a record made before 2026-12-22 says "missing block(s)" where the provider gave no answer: judge.py decides, the same
    # way for the store as for the leaderboard
    need = [n for n, r in recs.items() if judge.unanswered(r)]
    replies = beside("reply.md", need)
    for n in need:
        recs[n] = judge.with_reply(recs[n], replies.get(n))
    logs = beside("reproduce.txt", [n for n, r in recs.items() if r.get("extracted") and not r.get("valid") and r.get("mean") is None])
    scored_rs = []
    for res in results:
        name = res.split("/")[1]
        path = f"{ref}:{res}"
        if name in unreadable:   # the evidence is damaged: neither a valid nor a failed proposal, and counted as debt
            db.execute("insert into outcome values (?,?,?,?,?,?,?,?,?,?)",
                       ("part:" + name, None, "unreadable", unreadable[name], None, None, None, path, None, None))
            node(db, "part:" + name, "part", kind_of(name), LANE, path)
            db.execute("insert into skipped values (?,?)", (path, "unreadable result.json")); continue
        r = recs[name]
        result, reason = proposal_outcome(r, logs.get(name, ""))
        eligible = {"valid": 1, "not valid": 0}.get(result)
        task = "task:" + r["task"] if r.get("task") else None
        # with its scores where it has any: a proposal measured below the floor is no part to compose with under today's
        # objective (so no measure or item row), but its numbers are kept, marked ineligible
        db.execute("insert into outcome values (?,?,?,?,?,?,?,?,?,?)",
                   ("part:" + name, task, result, reason, r.get("mean"), r.get("se"), r.get("ir_per_item"), path,
                    eligible, OBJECTIVE if eligible is not None else None))
        if result == "no reply":   # nobody proposed anything: neither a part nor a result
            continue
        node(db, "part:" + name, "part", kind_of(name), LANE, path)
        if result == "not scored":  # LEADERBOARD.md: scoring job failed, pending a rescore, not counted
            db.execute("insert into skipped values (?,?)", (path, "proposal not scored")); continue
        scored_rs.append({**r, "name": r.get("name") or name})
        items, bad = read_peritem(peritem.get(name), r.get("task"), r, judge)
        if bad:   # present but not usable as this proposal's dev scores: debt with its reason, never guessed at
            db.execute("insert into skipped values (?,?)", (f"{ref}:proposals/{name}/peritem.json", bad))
        if result != "valid":
            if items:   # kept apart from item, which wins() and the other queries read
                pt = peritem[name].get("task")
                it = task or ("task:" + pt if isinstance(pt, str) and pt else None)   # an old record without its task
                db.executemany("insert into ineligible_item values (?,?,?,?,?,?)",
                               ((name, "part:" + name, it, "dev", i, sc) for i, sc in enumerate(items)))
            elif r.get("mean") is not None and not bad:   # measured, but from before K125: its per-item scores are debt too
                db.execute("insert into skipped values (?,?)", (path, "no per-item scores (below the floor)"))
            continue
        db.execute("insert into measure values (?,?,?,?,?,?,?,?,?,?,?)",
                   (name, "part:" + name, "task:" + r["task"], "dev", None, r["mean"], r.get("se"),
                    r.get("ir_per_item"), r.get("ns_per_item"), LANE, path))
        record_score_scope(db, name, "part:" + name, "task:" + r["task"], "dev", r, judge, path)
        if not items:   # scored before K125 kept per-item outputs: counted as debt, not invented
            if not bad:
                db.execute("insert into skipped values (?,?)", (path, "no per-item scores"))
            continue
        # Keep the proposal key and exact scope separately. A task name or
        # equal item count is not proof of identical train/dev inputs.
        db.executemany("insert into item values (?,?,?,?,?,?)",
                       ((name, "part:" + name, "task:" + r["task"], "dev", i, sc) for i, sc in enumerate(items)))
    _ingest_proposer_loop(db, ref, scored_rs, judge, repo,
                          [dict(r, name=r.get("name") or n) for n, r in recs.items()])


def unpack_peritem(p):
    """Scores from runner/proposals/peritem.py's packed form (bits for 0/1 scores, a list otherwise)."""
    if not p or "n" not in p:
        return None
    if "score_bits" in p:
        bits = base64.b64decode(p["score_bits"])
        return [(bits[i // 8] >> (i % 8)) & 1 for i in range(p["n"])]
    return p.get("scores")


def peritem_rows(path):
    """runner/proposals/peritem.py output (one JSON object per line) -> (item rows, skipped path/reason pairs).
    A row has the item table's columns: (run, part, task, split, idx, score)."""
    rows, skipped = [], []
    with open(path) as f:
        for lineno, line in enumerate(f, 1):
            if not line.strip():
                continue
            where = f"{path}:{lineno}"
            try:
                p = json.loads(line)
                name, task, split, n = p["candidate"], p["task"], p["split"], p["n"]
                run = str(p.get("run_id") or name)
                scores = unpack_peritem(p)
            except (TypeError, KeyError, ValueError):
                skipped.append((where, "malformed per-item line")); continue
            if not isinstance(scores, list) or len(scores) != n:
                skipped.append((where, "malformed per-item line")); continue
            rows.extend((run, "part:" + name, "task:" + task, split, i, score)
                        for i, score in enumerate(scores))
    return rows, skipped


def input_lines(ref, paths):
    return "".join(f"{ref}:{p}\n" for p in paths)


def split_raw(raw):
    """The bodies of a `git cat-file --batch` reply, in order."""
    i = 0
    while i < len(raw):
        nl = raw.index(b"\n", i)
        size = int(raw[i:nl].split()[2])
        yield raw[nl + 1:nl + 1 + size]
        i = nl + 1 + size + 1


def split_batch(raw):
    for body in split_raw(raw):
        try:
            yield json.loads(body)
        except ValueError:
            yield {}


KINDS = ("plan", "verdict", "orphan")
FORECAST = re.compile(r"forecasts?\b[^;]*?\bm near (\d+(?:\.\d+)?)(?:[^;]{0,80}?outcome (\d+))?")
ACTUAL = re.compile(r"\bm=(\d+(?:\.\d+)?)")
URL = re.compile(r"https?://[^\s;\])>]+")


def ingest_ledger(db, repo):
    """ledger/entries/*.json: plans, verdicts, orphans. Reads structured forecast/actual fields or prose fallback."""
    entries = {}
    for f in sorted(glob.glob(os.path.join(repo, "ledger/entries/*.json"))):
        rel = os.path.relpath(f, repo)
        try:
            e = load(f)
            body, seq = e["body"], int(e["seq"])
            kind, at = e["kind"], e["written_at"]
            assert isinstance(body, dict)
        except (ValueError, KeyError, TypeError, AssertionError):
            db.execute("insert into skipped values (?,?)", (rel, "malformed ledger entry")); continue
        if kind not in KINDS:
            db.execute("insert into skipped values (?,?)", (rel, "unknown ledger kind")); continue
        if seq in entries:
            db.execute("insert into skipped values (?,?)", (rel, "duplicate ledger seq")); continue
        entries[seq] = (kind, at, body, rel)
    bad = set()  # verdicts that name no ingested plan: skipped, and kept out of every join below
    for seq, (kind, at, body, rel) in sorted(entries.items()):
        plan = body.get("plan")
        pseq = plan.get("seq") if kind == "verdict" and isinstance(plan, dict) else None
        if kind == "verdict" and (not isinstance(pseq, int) or pseq not in entries or entries[pseq][0] != "plan"):
            bad.add(seq)
            db.execute("insert into skipped values (?,?)", (rel, "verdict names no ingested plan")); continue
        db.execute("insert into ledger_entries values (?,?,?,?,?,?,?,?,?)",
                   (seq, kind, at, body.get("by"), pseq, body.get("outcome"), body.get("verdict_due"),
                    body.get("claim"), rel))
        if kind == "verdict":
            db.execute("insert into edges values (?,?,?,?,?)", (f"verdict:{seq}", "grades", f"plan:{pseq}", rel, at))
            db.execute("insert into edges values (?,?,?,?,?)", (f"plan:{pseq}", "graded_by", f"verdict:{seq}", rel, at))
        elif kind == "orphan":
            m = re.search(r"attested entry (\d+)", str(body.get("reason")))
            if m and entries.get(int(m.group(1)), (None,))[0] == "plan":
                db.execute("insert into edges values (?,?,?,?,?)", (f"orphan:{seq}", "attests", f"plan:{m.group(1)}", rel, at))
    verdicts = {v[2]["plan"]["seq"]: (s, v) for s, v in entries.items() if v[0] == "verdict" and s not in bad}
    for seq, (kind, at, body, rel) in sorted(entries.items()):
        if kind != "plan":
            continue
        vs, v = verdicts.get(seq, (None, None))
        fc = body.get("forecast")
        val = po = ftxt = None
        if isinstance(fc, dict) and isinstance(fc.get("value"), (int, float)) and not isinstance(fc.get("value"), bool):
            val = float(fc["value"])
            po_raw = fc.get("predicted_outcome")
            po = int(po_raw) if isinstance(po_raw, int) and not isinstance(po_raw, bool) else None
            ftxt = str(fc.get("text") or f"{fc.get('metric', 'forecast')}={val}")
        else:
            for field in sorted(body):
                m = FORECAST.search(str(body[field]))
                if m:
                    ftxt = m.group(0).strip()
                    val = float(m.group(1))
                    po = int(m.group(2)) if m.group(2) else None
                    break
        if val is None:
            continue
        actual = None
        if v:
            vbody = v[2]
            v_act = vbody.get("actual")
            if isinstance(v_act, dict):
                v_act = v_act.get("value")
            if isinstance(v_act, (int, float)) and not isinstance(v_act, bool):
                actual = float(v_act)
            else:
                a = ACTUAL.search(str(vbody.get("notes")))
                actual = float(a.group(1)) if a else None
        db.execute("insert into forecasts values (?,?,?,?,?,?,?,?)",
                   (seq, ftxt, val, po, vs, v[2].get("outcome") if v else None,
                    actual, None if actual is None else abs(actual - val)))


CARD_HEAD = re.compile(r"# Literature card ([A-Za-z]+\d+): (.+)")
QITEM = re.compile(r"\bP\d+[a-z]?\b")


def ingest_cards(db, repo):
    for f in sorted(glob.glob(os.path.join(repo, "research/cards/*.md"))):
        rel = os.path.relpath(f, repo)
        with open(f, encoding="utf-8") as fh:
            text = fh.read()
        m = CARD_HEAD.match(text)
        if not m:
            db.execute("insert into skipped values (?,?)", (rel, "research card has no header")); continue
        cid, title = m.group(1), m.group(2).strip()
        if cid != os.path.basename(f)[:-3]:
            db.execute("insert into skipped values (?,?)", (rel, "research card id differs from file name")); continue
        made = re.search(r"Made by ([^.]+(?:\([^)]*\))?)", text)
        claims = sum(int(n) for h, n in re.findall(r"^## (.+?) \((\d+)\)\s*$", text, re.M)
                     if not h.startswith("Open questions"))
        read = re.search(r"Sources read: (\d+)", text)
        drop = re.search(r"Claims dropped by the script check: (\d+); by the second model: (\d+)", text)
        # queue items named in the card, apart from the standard \"Made by the queue worker (P7 in P8)\" line
        items = sorted(set(QITEM.findall(re.sub(r"Made by[^\n]*", "", text))), key=lambda x: (len(x), x))
        db.execute("insert into research_cards values (?,?,?,?,?,?,?,?,?,?)",
                   (cid, title, made.group(1).strip() if made else None,
                    0 if "Not yet judged by Claude" in text else 1, claims,
                    sum(int(x) for x in drop.groups()) if drop else None,
                    int(read.group(1)) if read else None, len(set(URL.findall(text))), ",".join(items) or None, rel))
        db.execute("insert into edges values (?,?,?,?,?)", (f"card:{cid}", "informs", f"queue:{cid}", rel, None))
        for i in items:
            db.execute("insert into edges values (?,?,?,?,?)", (f"card:{cid}", "informs", f"item:{i}", rel, None))


ROLE_REL = {"author": "authored", "verifier": "verified", "integrator": "integrated"}
ATTRIBUTION_SOURCES = {"runtime-api", "owner-declared", "unexposed-harness"}


def _nonempty_str(x):
    return isinstance(x, str) and bool(x.strip())


def _str_list(x, nonempty=True):
    return isinstance(x, list) and (not nonempty or len(x) > 0) and all(_nonempty_str(v) for v in x)


def ingest_authors(db, repo):
    known = set()
    for f in sorted(glob.glob(os.path.join(repo, "authors/cards/*.json"))):
        rel = os.path.relpath(f, repo)
        stem = os.path.basename(f)[:-5]
        try:
            c = load(f)
        except ValueError:
            db.execute("insert into skipped values (?,?)", (rel, "malformed author card")); continue
        if not isinstance(c, dict) or not _nonempty_str(c.get("id")):
            db.execute("insert into skipped values (?,?)", (rel, "malformed author card")); continue
        cid = c["id"]
        if cid != f"author:{stem}":
            db.execute("insert into skipped values (?,?)", (rel, "author card id differs from file name")); continue
        if not (all(_nonempty_str(c.get(k)) for k in ("name", "provider", "kind", "first_seen", "source"))
                and "model" in c and (c["model"] is None or _nonempty_str(c["model"]))
                and _str_list(c.get("harnesses")) and _str_list(c.get("roles"))):
            db.execute("insert into skipped values (?,?)", (rel, "malformed author card")); continue
        known.add(cid)
        node(db, cid, "author", c["kind"], None, rel)
        db.execute("insert into author_cards values (?,?,?,?,?,?,?,?,?,?)",
                   (cid, c["name"], c["model"], c["provider"], c["kind"],
                    ",".join(c["harnesses"]), ",".join(c["roles"]), c["first_seen"], c["source"], rel))

    for f in sorted(glob.glob(os.path.join(repo, "authors/log/*.json"))):
        rel = os.path.relpath(f, repo)
        stem = os.path.basename(f)[:-5]
        try:
            log = load(f)
        except ValueError:
            db.execute("insert into skipped values (?,?)", (rel, "malformed contribution log")); continue
        if not isinstance(log, dict) or not _nonempty_str(log.get("id")):
            db.execute("insert into skipped values (?,?)", (rel, "malformed contribution log")); continue
        lid = log["id"]
        if lid != stem:
            db.execute("insert into skipped values (?,?)", (rel, "contribution log id differs from file name")); continue
        commits = [] if log.get("commits") is None else log.get("commits")
        files = [] if log.get("files") is None else log.get("files")
        sref = log.get("session_ref")
        cseg = log.get("context_segment")
        via = log.get("via_account")
        asrc = log.get("attribution_source")
        parts = log.get("participants")
        if not (all(_nonempty_str(log.get(k)) for k in ("started_at", "finished_at", "harness", "summary"))
                and (sref is None or _nonempty_str(sref))
                and (cseg is None or _nonempty_str(cseg))
                and (via is None or _nonempty_str(via))
                and _str_list(commits, nonempty=False) and _str_list(files, nonempty=False)
                and isinstance(parts, list) and len(parts) > 0):
            db.execute("insert into skipped values (?,?)", (rel, "malformed contribution log")); continue
        if asrc is not None and (not isinstance(asrc, str) or asrc not in ATTRIBUTION_SOURCES):
            db.execute("insert into skipped values (?,?)", (rel, "contribution log has unknown attribution_source")); continue
        bad_shape = False
        unknown_author = False
        for p in parts:
            if not (isinstance(p, dict) and _nonempty_str(p.get("author"))
                    and p.get("role") in ROLE_REL and _str_list(p.get("targets"))):
                bad_shape = True
                break
            if p["author"] not in known:
                unknown_author = True
                break
        if bad_shape:
            db.execute("insert into skipped values (?,?)", (rel, "malformed contribution log")); continue
        if unknown_author:
            db.execute("insert into skipped values (?,?)", (rel, "contribution log names unknown author")); continue
        db.execute("insert into contributions values (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                   (lid, log["started_at"], log["finished_at"], log["harness"], sref,
                    cseg, via, asrc, log["summary"], len(parts), len(commits), len(files), rel))
        for p in parts:
            e_rel = ROLE_REL[p["role"]]
            for tgt in p["targets"]:
                db.execute("insert into edges values (?,?,?,?,?)",
                           (p["author"], e_rel, tgt, rel, log["finished_at"]))


def ingest_lineage(db, repo):
    patterns = (os.path.join(repo, "distill", "*", "lineage.json"),
                os.path.join(repo, "runner", "candidates", "*", "lineage.json"))
    for pat in patterns:
        for f in sorted(glob.glob(pat)):
            rel = os.path.relpath(f, repo)
            try:
                c = load(f)
            except ValueError:
                db.execute("insert into skipped values (?,?)", (rel, "malformed lineage record")); continue
            if not isinstance(c, dict):
                db.execute("insert into skipped values (?,?)", (rel, "malformed lineage record")); continue
            teacher = c.get("teacher")
            student = c.get("student")
            link_rel = c.get("rel")
            rec_at = c.get("recorded_at")
            if not (_nonempty_str(teacher) and _nonempty_str(student)
                    and link_rel in ("distilled_into", "derived_from")
                    and (rec_at is None or _nonempty_str(rec_at))):
                db.execute("insert into skipped values (?,?)", (rel, "malformed lineage record")); continue
            node(db, student, "part", "distilled", LANE, rel)
            if link_rel == "distilled_into":
                db.execute("insert into edges values (?,?,?,?,?)", (teacher, "distilled_into", student, rel, rec_at))
                db.execute("insert into edges values (?,?,?,?,?)", (student, "derived_from", teacher, rel, rec_at))
            else:
                db.execute("insert into edges values (?,?,?,?,?)", (student, "derived_from", teacher, rel, rec_at))


def ingest_compositions(db, repo):
    for f in sorted(glob.glob(os.path.join(repo, "compose", "*", "lineage.json"))):
        rel = os.path.relpath(f, repo)
        try:
            c = load(f)
        except ValueError:
            db.execute("insert into skipped values (?,?)", (rel, "malformed composition record")); continue
        if not isinstance(c, dict):
            db.execute("insert into skipped values (?,?)", (rel, "malformed composition record")); continue
        part = c.get("part")
        stages = c.get("stages")
        link_rel = c.get("rel")
        rec_at = c.get("recorded_at")
        if not (_nonempty_str(part)
                and isinstance(stages, list) and len(stages) >= 1 and all(_nonempty_str(s) for s in stages)
                and link_rel == "composed_of"
                and (rec_at is None or _nonempty_str(rec_at))):
            db.execute("insert into skipped values (?,?)", (rel, "malformed composition record")); continue
        node(db, part, "part", "composed", LANE, rel)
        for st in stages:
            db.execute("insert into edges values (?,?,?,?,?)", (part, "composed_of", st, rel, rec_at))
            db.execute("insert into edges values (?,?,?,?,?)", (st, "composed_into", part, rel, rec_at))


def _resolve_ref(repo, ref):
    if ref is not None:
        r = subprocess.run(["git", "-C", repo, "rev-parse", "--verify", "--quiet", ref], capture_output=True)
        return ref if r.returncode == 0 else None
    for cand in ("origin/router-runs", "router-runs"):
        r = subprocess.run(["git", "-C", repo, "rev-parse", "--verify", "--quiet", cand], capture_output=True)
        if r.returncode == 0:
            return cand
    return None


def ingest_experiments(db, repo, ref=None):
    resolved = _resolve_ref(repo, ref)
    if resolved is None:
        if ref is not None:
            db.execute("insert into skipped values (?,?)", (ref, "router-runs ref not found"))
        return
    try:
        names = git(repo, "ls-tree", "-r", "--name-only", resolved, "experiments/").decode().split()
    except subprocess.CalledProcessError:
        return
    vpaths = [n for n in sorted(names) if n.endswith("/verdict.json")]
    if not vpaths:
        return
    blobs = git(repo, "cat-file", "--batch", data=input_lines(resolved, vpaths))
    for path, raw in zip(vpaths, split_batch(blobs)):
        rel = f"{resolved}:{path}"
        parts = path.split("/")
        if len(parts) < 4 or not isinstance(raw, dict) or not raw:
            db.execute("insert into skipped values (?,?)", (rel, "malformed experiment verdict")); continue
        name = raw.get("name") or parts[1]
        run_id = parts[2]
        v_obj = raw.get("verdict")
        v_str = v_obj.get("verdict") if isinstance(v_obj, dict) else v_obj
        why = v_obj.get("why") if isinstance(v_obj, dict) else None
        if not (_nonempty_str(name) and _nonempty_str(run_id) and _nonempty_str(v_str)):
            db.execute("insert into skipped values (?,?)", (rel, "malformed experiment verdict")); continue
        node(db, f"exp:{name}", "experiment", "pre-registered", None, rel)
        db.execute("insert or replace into experiments values (?,?,?,?,?,?,?,?,?)",
                   (name, run_id, v_str, why, raw.get("started"), raw.get("finished"),
                    raw.get("file_commit"), raw.get("content_sha256"), rel))
        db.execute("insert into edges values (?,?,?,?,?)",
                   (f"exp:{name}", "measured_in", f"run:{run_id}", rel, raw.get("finished")))


def _resolve_branch(repo, *candidates):
    for ref in candidates:
        if not ref:
            continue
        try:
            r = subprocess.run(["git", "-C", repo, "rev-parse", "--verify", "--quiet", f"{ref}^{{commit}}"],
                               check=False, capture_output=True)
            if r.returncode == 0:
                return ref
        except OSError:
            return None
    return None


def _show_branch_text(repo, ref, rel_path):
    try:
        r = subprocess.run(["git", "-C", repo, "show", f"{ref}:{rel_path}"],
                           check=False, capture_output=True, text=True)
        return r.stdout if r.returncode == 0 else None
    except OSError:
        return None


def _parse_iso_ts(t):
    if not t:
        return 0.0
    s = str(t).strip()
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    try:
        return dt.datetime.fromisoformat(s).timestamp()
    except ValueError:
        return 0.0


def _load_code_module(rel_path, mod_name):
    full = os.path.join(CODE_ROOT, rel_path)
    if not os.path.isfile(full):
        return None
    try:
        spec = importlib.util.spec_from_file_location(mod_name, full)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod
    except Exception:
        return None


def _load_worker_spine_mods():
    if not os.path.isfile(os.path.join(CODE_ROOT, "worker", "provenance.py")):
        return None, None
    if CODE_ROOT not in sys.path:
        sys.path.insert(0, CODE_ROOT)
    try:
        from worker import flowmap, provenance
        return flowmap, provenance
    except Exception:
        return None, None


def _ingest_proposer_loop(db, ref, scored_rs, judge, repo, all_rs):
    """Separate the historical board rule from the actual current allocator's
    read-only replay. The store must not report the former as live allocation."""
    if not all_rs:
        return
    src = f"{ref}:LEADERBOARD.md"
    if scored_rs:
        rv = judge.rolling_verdict(scored_rs, judge.fronts(scored_rs)[0])
        old = "loop:proposer:historical_board"
        node(db, old, "loop", "historical_board", None, src)
        db.execute("insert or replace into loop_health values (?,?,?,?,?,?,?)",
                   (old, "rolling_front_hits_1000", float(rv["front_hits"]),
                    f"last_{rv['window']}", rv["verdict"], json.dumps(dict(rv, policy="historical_board_not_allocation")), src))
    live = "loop:proposer"
    node(db, live, "loop", "proposer", None, src)
    try:
        proposal_dir = os.path.join(CODE_ROOT, "runner", "proposals")
        if proposal_dir not in sys.path:
            sys.path.insert(0, proposal_dir)
        import arms
        if not arms.tasks(repo):
            raise ValueError("no eligible task cards in this snapshot")
        dec = arms.decide(all_rs, 0, "store-read-only", repo)
        active = sum(a["active"] for a in dec["arms"].values())
        status = dec["verdict"]
        detail = dict(dec, policy="current_allocator_replay_not_live_dispatch")
    except (OSError, ValueError, ImportError) as exc:
        active, status, detail = None, "UNVERIFIED", {"reason": str(exc), "policy": "current_allocator_replay"}
    db.execute("insert or replace into loop_health values (?,?,?,?,?,?,?)",
               (live, "active_verified_scope_arms", active, "archive_snapshot", status, json.dumps(detail), src))


def ingest_actors(db, repo, worker_runs_ref=None, pilot_ref=None):
    wr = worker_runs_ref if worker_runs_ref is not None else _resolve_branch(
        repo, "worker-runs", "refs/remotes/origin/worker-runs", "origin/worker-runs"
    )
    if not wr:
        return
    calls_text = _show_branch_text(repo, wr, "ledger/calls.jsonl")
    if calls_text is None:
        return
    src = f"{wr}:ledger/calls.jsonl"
    calls = []
    for lineno, line in enumerate(calls_text.splitlines(), 1):
        if not line.strip():
            continue
        try:
            calls.append(json.loads(line))
        except ValueError:
            db.execute("insert into skipped values (?,?)", (f"{src}#line{lineno}", "malformed call record"))

    pr = pilot_ref if pilot_ref is not None else _resolve_branch(
        repo, "pilot/lgn-20261115", "refs/remotes/origin/pilot/lgn-20261115", "origin/pilot/lgn-20261115"
    )
    queue = {"items": []}
    if pr:
        qt = _show_branch_text(repo, pr, "audit/2026-11-17/queue.json")
        if qt:
            try:
                queue = json.loads(qt)
            except ValueError:
                queue = {"items": []}
    elif os.path.isfile(os.path.join(repo, "audit/2026-11-17/queue.json")):
        try:
            queue = load(os.path.join(repo, "audit/2026-11-17/queue.json"))
        except ValueError:
            queue = {"items": []}

    flowmap, provenance = _load_worker_spine_mods()
    if flowmap is None or provenance is None:
        return

    rid_info = provenance.classify_worker_runs(queue)
    by_run = defaultdict(list)
    for c in calls:
        rn = str(c.get("run") or "")
        if rn:
            by_run[rn].append(c)
    attr_by_id = {}
    for rn, cs in by_run.items():
        rid = flowmap.call_run_id(rn)
        info = rid_info.get(rid) if rid else None
        iid = info["item_id"] if info else ""
        for c, attr in zip(cs, provenance.attribute_run_calls(cs, info, iid)):
            attr_by_id[id(c)] = attr

    max_ts = max((_parse_iso_ts(c.get("t")) for c in calls if c.get("t")), default=0.0)
    cutoff_72h = max_ts - 72.0 * 3600.0
    since_72h_day = dt.datetime.fromtimestamp(cutoff_72h, tz=dt.timezone.utc).strftime("%Y-%m-%d") if max_ts > 0 else None

    for window in ("all", "72h"):
        if window == "all":
            wcalls = calls
        elif max_ts > 0:
            wcalls = [c for c in calls if _parse_iso_ts(c.get("t")) >= cutoff_72h]
        else:
            wcalls = []
        agg = {}
        for c in wcalls:
            pool, model = str(c.get("engine") or ""), str(c.get("model") or "")
            if not (pool and model):
                continue
            actor_id = f"actor:{pool}:{model}"
            attr = attr_by_id.get(id(c))
            if attr is None:
                rid = flowmap.call_run_id(c.get("run"))
                info = rid_info.get(rid) if rid else None
                cs = by_run.get(str(c.get("run") or ""), [c])
                slot = provenance.infer_slot(c, cs, info["item_id"] if info else "")
                credit = False
            else:
                slot, credit = attr["slot"], bool(attr["credit"])
            key = (actor_id, slot, pool, model)
            rec = agg.get(key)
            if rec is None:
                rec = {"calls": 0, "ok": 0, "vp": 0, "usd": 0.0, "tok": 0, "lats": [], "last_at": ""}
                agg[key] = rec
            rec["calls"] += 1
            if c.get("ok"):
                rec["ok"] += 1
            if credit:
                rec["vp"] += 1
            u = c.get("usage") if isinstance(c.get("usage"), dict) else {}
            rec["usd"] += float(u.get("cost") or 0.0)
            rec["tok"] += flowmap.call_tokens(c)
            lat = c.get("latency_s")
            if isinstance(lat, (int, float)) and not isinstance(lat, bool):
                rec["lats"].append(float(lat))
            t = str(c.get("t") or "")
            if t > rec["last_at"]:
                rec["last_at"] = t
        for (actor_id, slot, pool, model), rec in agg.items():
            n = rec["calls"]
            vp = rec["vp"]
            usd = round(rec["usd"], 6)
            lat_mean = round(sum(rec["lats"]) / len(rec["lats"]), 3) if rec["lats"] else None
            last_at = rec["last_at"] or None
            db.execute(
                "insert or replace into actor_measure values (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (actor_id, slot, pool, model, window, n, rec["ok"], vp,
                 round(vp / n, 6) if n else None, usd, round(usd / vp, 6) if vp else None,
                 rec["tok"], lat_mean, last_at, src),
            )
            if window == "all":
                node(db, actor_id, "actor", pool, None, src)
                node(db, f"slot:{slot}", "slot", "routing", None, src)
                db.execute("insert into edges values (?,?,?,?,?)",
                           (actor_id, "fills", f"slot:{slot}", src, last_at))

    fm = flowmap.summary(queue, calls)
    tg_all = provenance.triage_loops(queue, calls)
    tg_72 = provenance.triage_loops(queue, calls, since=since_72h_day)
    lw_status = "degraded" if tg_72["total_pairs"] > 0 else "ok"
    lw_detail = {
        "calls_total": len(calls),
        "joined_calls": fm["joined_calls"],   # attributed only; with shared and unmatched it sums to calls_total
        "shared_calls": fm["shared_calls"],
        "unmatched_calls": fm["unmatched_calls"],
        "usage_unknown_calls": fm["usage_unknown_calls"],
        "attribution": fm["attribution"],   # the value counts associated ledger rows per finished item: not ownership, not a cost bound
        "unmatched_by_reason": fm["unmatched_by_reason"],
        "duplicate_rows": fm["duplicate_rows"],
        "finished_items": fm["finished_items"],
        "drained_items": fm["drained_items"],
        "raw_done_items": fm["raw_done_items"],
        "loop_count": fm["loop_count"],
        "failed_to_failed_all": tg_all["total_pairs"],
        "failed_to_failed_72h": tg_72["total_pairs"],
        "by_cause": tg_all["by_cause"],
    }
    node(db, "loop:worker", "loop", "worker", None, src)
    db.execute("insert or replace into loop_health values (?,?,?,?,?,?,?)",
               ("loop:worker", "calls_per_finished_item", fm["calls_per_finished_item"],
                "all", lw_status, json.dumps(lw_detail), src))


def derive_edges(db):
    db.execute("insert into edges select src, rel, dst, source, null from edge")
    db.execute("insert into edges select distinct part, 'evaluates', task, file, null from measure")


def derive_status(db):
    db.execute("update node set status='evaluated' where id in (select part from measure)"
               " or id in (select task from measure)"
               " or (axis='experiment' and id in (select 'exp:' || name from experiments))"
               " or (axis='actor' and id in (select actor from actor_measure))"
               " or (axis='loop' and id in (select loop from loop_health))")
    # a proposal that ran and was measured below the floor is evaluated (its scores are in outcome or ineligible_item); one
    # judged not valid without a score (crashed, did not reproduce, no program in the reply) failed: both were tested,
    # neither is a stub
    db.execute("update node set status='evaluated' where status is null and axis='part' and"
               " (id in (select part from outcome where result='not valid' and mean is not null)"
               " or id in (select part from ineligible_item))")
    db.execute("update node set status='failed' where status is null and axis='part' and id in"
               " (select part from outcome where result='not valid')")
    db.execute("update node set status='evaluated' where axis='author' and id in"
               " (select src from edges where rel in ('authored', 'verified', 'integrated'))")
    db.execute("update node set status='seeded' where status is null and axis='problem'"
               " and id not in (select dst from edge where rel='instance_of')")
    db.execute("update node set status='stubbed' where status is null")


def skipped_source(path, reason=""):
    """The input a skipped row belongs to: a results folder, or the proposals ref with the reason (one line per
    proposal file printed 3,784 lines on 2026-12-09, hiding which source is largest; P44 needs the 80-20)."""
    path = path.split("#", 1)[0]
    if path.startswith("runner/results/"):
        # runner/results/<folder>/<file>.json -> runner/results/<folder>
        parts = path.split("/")
        return "/".join(parts[:3]) if len(parts) >= 3 else path
    if ":experiments/" in path:
        return f"router-runs ({reason})" if reason else "router-runs"
    if ":ledger/" in path:
        return f"worker-runs ({reason})" if reason else "worker-runs"
    if ":" in path:
        # <ref>:<proposal file> -> proposals (<reason>)
        return f"proposals ({reason})" if reason else "proposals"
    return path


def skipped_report(db):
    """Skipped-input counts by source, largest first, then a total; one line per source as build prints it."""
    counts = {}
    for path, reason in db.execute("select path, reason from skipped"):
        source = skipped_source(path, reason)
        counts[source] = counts.get(source, 0) + 1
    lines = [f"skipped {source}: {n}" for source, n in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))]
    return lines + [f"skipped total: {sum(counts.values())}"]


def build(repo, out, ref="proposals", router_runs_ref=None, worker_runs_ref=None, pilot_ref=None):
    """Build into a file beside OUT and put it in OUT's place only when the whole build succeeded, so a build that stops
    (as it must when judge.py cannot be loaded) leaves the previous store as it was (2026-12-23 review of ace311c)."""
    if out == ":memory:":
        raise ValueError("build() writes a file; give it a path")
    tmp = f"{out}.building-{os.getpid()}"
    leftovers = [tmp + x for x in ("", "-journal", "-wal", "-shm")]
    for f in leftovers:
        if os.path.exists(f):
            os.remove(f)
    db = sqlite3.connect(tmp)
    try:
        _build_into(db, repo, ref, router_runs_ref, worker_runs_ref, pilot_ref)
        db.close()
        os.replace(tmp, out)
    except BaseException:
        db.close()
        for f in leftovers:
            if os.path.exists(f):
                os.remove(f)
        raise
    return sqlite3.connect(out)


def _build_into(db, repo, ref, router_runs_ref, worker_runs_ref, pilot_ref):
    db.executescript(SCHEMA)
    ingest_seeds(db, repo)
    ingest_tasks(db, repo)
    ingest_candidates(db, repo)
    ingest_results(db, repo)
    ingest_proposals(db, repo, ref)
    ingest_ledger(db, repo)
    ingest_cards(db, repo)
    ingest_authors(db, repo)
    ingest_lineage(db, repo)
    ingest_compositions(db, repo)
    ingest_experiments(db, repo, router_runs_ref)
    ingest_actors(db, repo, worker_runs_ref, pilot_ref)
    derive_edges(db)
    derive_status(db)
    db.commit()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("repo")
    p.add_argument("--proposals-ref", default="proposals")
    p.add_argument("--router-runs-ref", default=None)
    p.add_argument("--worker-runs-ref", default=None)
    p.add_argument("--pilot-ref", default=None)
    p.add_argument("--out", default="store/forge.db")
    a = p.parse_args()
    db = build(a.repo, a.out, a.proposals_ref, a.router_runs_ref, a.worker_runs_ref, a.pilot_ref)
    for t in ("node", "edge", "measure", "item", "outcome", "ineligible_item", "skipped", "ledger_entries", "forecasts",
              "research_cards", "author_cards", "contributions", "experiments",
              "actor_measure", "loop_health", "edges"):
        print(t, db.execute(f"select count(*) from {t}").fetchone()[0])
    for line in skipped_report(db):
        print(line)
