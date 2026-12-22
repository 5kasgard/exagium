"""P44 measurement: exercise the existing store builder, not a guessed helper.

First version (ChatGPT, PR #693): build the real store at pinned refs and count its skipped rows by source.
Amended 2026-12-23 after Claude's and GPT's reviews, once #697 had changed the builder: every skipped reason the builder
can write is classed as presumed recoverable, damaged or mislabelled evidence, not a result, or missing input; measured
negative results are counted from the store's outcome table, with unknown causes apart; the files the builder actually
read on each source ref are traced and the rest counted as unread; the four source refs must be four different commits;
and the verdict claims nothing about completeness. This is accounting: it improves nothing in the store by itself."""
import importlib.util
from contextlib import closing
from pathlib import Path
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
PLAN = ("At the checked-out main revision and pinned proposals/router-runs/worker-runs/pilot refs (four different "
        "commits), build a fresh temporary store, tracing which files it reads on each ref. Count its skipped rows by "
        "source and by class (presumed recoverable by a rerun or rescore; damaged or mislabelled evidence; not a result; "
        "missing input), its proposal outcomes (measured negative results are results, not debt; unknown causes are "
        "counted apart), and the files on each source ref that the builder did not read. Holds iff the counts are "
        "nonempty, nonnegative integers, every skipped reason is a known one, and the per-source and per-class counts "
        "sum to the report's own total (a parser check, not independent evidence); invalid on missing or identical "
        "refs, dirty inputs, a build error, a missing-input reason or empty counts; otherwise fails. It measures the debt "
        "the builder reports and the files it leaves unread, not the completeness of the corpus.")

REFS = {
    "proposals": ("proposals", "proposals"),
    "router_runs": ("router-runs", "experiments"),
    "worker_runs": ("worker-runs", "ledger/calls.jsonl"),
    "pilot": ("pilot/lgn-20261115", "audit/2026-11-17/queue.json"),
}

# Every reason store/build.py writes into skipped (experiments/test_experiments.py checks the list against build.py), by
# what it would take to remove it. An unknown reason fails the measurement, so a new one cannot drift in unclassed.
RECOVERABLE = {   # presumed recoverable by a rerun or rescore (CPU only, no model calls) until the recovery pilot shows it
    "no per-item scores", "no per-item scores (below the floor)", "proposal not scored"}
INTEGRITY = {     # present but damaged or mislabelled: to repair or explain, never to count as a result
    "unreadable result.json", "damaged per-item scores", "per-item scores for another task or split",
    "per-item scores without their task or split", "not JSON", "no mean", "malformed experiment verdict",
    "malformed call record", "malformed ledger entry", "unknown ledger kind", "duplicate ledger seq",
    "verdict names no ingested plan", "research card has no header", "research card id differs from file name",
    "malformed author card", "author card id differs from file name", "malformed contribution log",
    "contribution log id differs from file name", "contribution log has unknown attribution_source",
    "contribution log names unknown author", "malformed lineage record", "malformed composition record"}
NOT_A_RESULT = {  # runner/results files that hold no candidate results (baselines, reproduce lists, jail configs)
    "no per-candidate results"}
MISSING = {       # an input ref the builder could not find: the measurement is invalid
    "proposals ref not found", "router-runs ref not found"}
CLASSES = ("recoverable", "integrity", "not_a_result", "missing")
# The pilot ref is a whole pilot workspace; the builder uses one file of it by design (call attribution).
WORKSPACE_REFS = {"pilot": "audit/2026-11-17/queue.json"}


def kind(reason):
    for k, reasons in zip(CLASSES, (RECOVERABLE, INTEGRITY, NOT_A_RESULT, MISSING)):
        if reason in reasons:
            return k
    return "unknown"


def git(repo, *args):
    return subprocess.check_output(["git", "-C", str(repo), *args],
                                   stderr=subprocess.PIPE, text=True).strip()


def resolve(repo, branch, path):
    for ref in ("refs/remotes/origin/" + branch, "refs/heads/" + branch):
        try:
            sha = git(repo, "rev-parse", "--verify", ref + "^{commit}")
        except subprocess.CalledProcessError:
            continue
        try:
            git(repo, "cat-file", "-e", sha + ":" + path)
        except subprocess.CalledProcessError as exc:
            raise ValueError(f"{branch} at {sha} lacks {path}") from exc
        return sha
    raise ValueError(f"missing branch {branch}")


def coverage(repo, refs, read):
    """Per source ref: its files, the ones the builder read (traced, not assumed), and the unread ones by top folder."""
    out = {}
    for key in REFS:
        names = git(repo, "ls-tree", "-r", "--name-only", refs[key]).splitlines()
        unread = {}
        for n in names:
            if f"{refs[key]}:{n}" not in read:
                parts = n.split("/")
                if key == "proposals" and len(parts) > 2:   # by file kind: prompt.md, task, dev.txt, records ...
                    top = "proposals/*/" + parts[2]
                else:
                    top = parts[0] if len(parts) > 1 else "(top level)"
                unread[top] = unread.get(top, 0) + 1
        out[key] = {"files": len(names), "read": len(names) - sum(unread.values()), "unread": sum(unread.values()),
                    "unread_by_folder": dict(sorted(unread.items(), key=lambda kv: (-kv[1], kv[0])))}
        if key in WORKSPACE_REFS:
            out[key]["workspace"] = f"only {WORKSPACE_REFS[key]} is an input; the rest is the pilot's own workspace"
    return out


def traced(builder):
    """Wrap the builder's two ways of reading a file from a ref; returns the set of "sha:path" it read."""
    read, git_, show = set(), builder.git, builder._show_branch_text

    def git_traced(repo, *a, data=None):
        if a[:1] == ("cat-file",) and data:
            read.update(line for line in data.splitlines() if line)
        return git_(repo, *a, data=data)

    def show_traced(repo, ref, rel_path):
        text = show(repo, ref, rel_path)
        if text is not None:
            read.add(f"{ref}:{rel_path}")
        return text

    builder.git, builder._show_branch_text = git_traced, show_traced
    return read


def load_builder():
    spec = importlib.util.spec_from_file_location("p44_store_build", ROOT / "store/build.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def report(builder, db):
    lines = builder.skipped_report(db)
    counts = {}
    for line in lines[:-1]:
        source, sep, n = line.removeprefix("skipped ").rpartition(": ")
        if not line.startswith("skipped ") or not source or not sep or source in counts:
            raise ValueError("malformed or duplicate source in skipped_report")
        counts[source] = int(n)
    if not lines or not lines[-1].startswith("skipped total: "):
        raise ValueError("missing report total")
    by_kind, recoverable, other = dict.fromkeys(CLASSES, 0), {}, {}
    for path, reason in db.execute("select path, reason from skipped"):
        k = kind(reason)
        if k == "unknown":
            other[reason] = other.get(reason, 0) + 1
            continue
        by_kind[k] += 1
        if k == "recoverable":
            src = builder.skipped_source(path, reason)
            recoverable[src] = recoverable.get(src, 0) + 1
    outcomes = dict(db.execute("select result, count(*) from outcome group by 1"))
    not_valid = dict(db.execute(
        "select case when mean is not null and reason like 'ran, but not above the floor%' then 'measured below the floor'"
        " when reason = 'no reason recorded'"
        " then 'unknown cause' else 'failed with a recorded cause' end, count(*) from outcome"
        " where result = 'not valid' group by 1"))
    return {"by_source": counts, "sources": len(counts),
            "total_skipped": int(lines[-1].removeprefix("skipped total: ")),
            "by_kind": by_kind, "unknown_reasons": other, "recoverable_by_source": recoverable,
            "outcomes": outcomes, "not_valid": not_valid}


def run(repo=ROOT):
    refs = {}
    try:
        refs["head"] = git(repo, "rev-parse", "--verify", "HEAD")
        if git(repo, "status", "--porcelain", "--untracked-files=no"):
            raise ValueError("tracked checkout has uncommitted changes")
        # run_one creates its output folder before calling run(); check only untracked build inputs.
        if git(repo, "status", "--porcelain", "--untracked-files=normal", "--",
               "store", "tasks", "runner", "ledger", "research", "authors", "distill", "compose", "worker", "router"):
            raise ValueError("checkout has untracked build inputs")
        for key, source in REFS.items():
            refs[key] = resolve(repo, *source)
        sources = [refs[k] for k in REFS]
        if len(set(sources)) != len(sources):   # one commit standing in for two sources hides which feeds what
            raise ValueError("two source refs resolve to the same commit")
        builder = load_builder()
        read = traced(builder)
        with tempfile.TemporaryDirectory(prefix="p44-store-") as tmp:
            with closing(builder.build(str(repo), str(Path(tmp) / "forge.db"), refs["proposals"],
                                       refs["router_runs"], refs["worker_runs"], refs["pilot"])) as db:
                result = report(builder, db)
        return {"refs": refs, **result, "coverage": coverage(repo, refs, read)}
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as exc:
        return {"refs": refs, "error": str(exc)}


def rule(r):
    bs = r.get("by_source") if isinstance(r, dict) else None
    if not isinstance(bs, dict) or not bs or not isinstance(r.get("outcomes"), dict) or not r["outcomes"]:
        return {"verdict": "invalid", "why": str(r.get("error", "no source or outcome counts") if isinstance(r, dict) else "no result")}
    kinds, cov = r.get("by_kind") or {}, r.get("coverage") or {}
    rec, nv, unknown = r.get("recoverable_by_source") or {}, r.get("not_valid") or {}, r.get("unknown_reasons")
    if kinds.get("missing"):
        return {"verdict": "invalid", "why": f"{kinds['missing']} skipped rows say an input ref was not found"}
    vals = [*bs.values(), *kinds.values(), *rec.values(), *r["outcomes"].values(), *nv.values(), r.get("sources"),
            r.get("total_skipped"), *(c.get("unread") for c in cov.values() if isinstance(c, dict))]
    if (unknown or unknown is None or not all(type(v) is int and v >= 0 for v in vals) or set(kinds) != set(CLASSES)
            or set(cov) != set(REFS) or not all(isinstance(c, dict) for c in cov.values())
            or r["sources"] != len(bs) or sum(bs.values()) != r["total_skipped"]
            or sum(kinds.values()) != r["total_skipped"] or sum(rec.values()) != kinds["recoverable"]
            or sum(nv.values()) != r["outcomes"].get("not valid", 0)):
        return {"verdict": "fails", "why": f"unknown skipped reasons {unknown}, or source, class, outcome or report totals "
                                           "disagree, or coverage is missing"}
    top = (f"largest presumed-recoverable source {max(rec, key=lambda k: (rec[k], k))}: {max(rec.values())} of "
           f"{kinds['recoverable']}" if rec else "no presumed-recoverable debt reported")
    o = r["outcomes"]
    unread = ", ".join(f"{k} {c['unread']} of {c['files']}" for k, c in cov.items() if k not in WORKSPACE_REFS)
    return {"verdict": "holds", "why": (
        f"{top}; {kinds['integrity']} damaged or mislabelled, {kinds['not_a_result']} not results "
        f"({r['total_skipped']} skipped). Outcomes: {o.get('valid', 0)} valid, {o.get('not valid', 0)} not valid "
        f"({nv.get('measured below the floor', 0)} measured below the floor, {nv.get('unknown cause', 0)} unknown cause, "
        f"{nv.get('failed with a recorded cause', 0)} failed with a recorded cause), {o.get('no reply', 0)} no reply, "
        f"{o.get('not scored', 0)} not scored, {o.get('unreadable', 0)} unreadable. Files on the source refs the builder "
        f"did not read: {unread}. Reported debt only, not completeness.")}
