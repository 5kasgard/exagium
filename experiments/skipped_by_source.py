"""P44 measurement: exercise the existing store builder, not a guessed helper.

First version (ChatGPT, PR #693): build the real store at pinned refs and count its skipped rows by source.
Amended 2026-12-23 after Claude's and GPT's reviews, once #697 had changed the builder: every skipped reason the builder
can write is classed as presumed recoverable, damaged or mislabelled evidence, not a result, or missing input; measured
negative results are counted from the store's outcome table, with unknown causes apart; the files the builder actually
read on each source ref are traced and the rest counted as unread; the four source refs must be four different commits;
and the verdict claims nothing about completeness. This is accounting: it improves nothing in the store by itself.
Amended 2026-12-25 after a separate agent's review on that day's refs: runner/results files the builder cannot read are
debt unless their path names a known non-result (about 20 of the 103 then called "not results" held scores or counts);
presumed-recoverable proposals need their rerun inputs (reply.md and task) on the ref, else they are lost; the source
refs must each be read, and a source the builder drops without a skipped row (unparseable pilot queue, worker modules
that do not load) makes the result invalid; only build inputs need a clean checkout, so a --draft run can measure.
Amended 2026-12-26 after GPT's review (Forge Mail #257): the store is built from a pristine checkout of HEAD, so an
ignored file cannot change the count, and non-results must match an exact structural schema, not only required keys."""
import fnmatch
import importlib.util
import json
from contextlib import closing
from pathlib import Path
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
PLAN = ("At the checked-out main revision and pinned proposals/router-runs/worker-runs/pilot refs (four different "
        "commits), build a fresh temporary store, tracing which files it reads on each ref. Count its skipped rows by "
        "source and by class (presumed recoverable by a rerun or rescore; damaged or mislabelled evidence; not a result; "
        "missing input; files the builder cannot read count as debt unless named as non-results; recoverable needs rerun "
        "inputs on the ref), its proposal outcomes (measured negative results are results, not debt; unknown causes are "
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
    "per-item scores for another or unverified scoring scope", "per-item vector differs from the scored summary",
    "unverified or damaged dev scores",
    "per-item scores without their task or split", "not JSON", "no mean", "malformed experiment verdict",
    "malformed call record", "malformed ledger entry", "unknown ledger kind", "duplicate ledger seq",
    "verdict names no ingested plan", "research card has no header", "research card id differs from file name",
    "malformed author card", "author card id differs from file name", "malformed contribution log",
    "contribution log id differs from file name", "contribution log has unknown attribution_source",
    "contribution log names unknown author", "malformed lineage record", "malformed composition record"}
UNREAD_FORMAT = {  # runner/results files without the shape ingest_results reads: debt unless NON_RESULTS names them
    "no per-candidate results"}
# runner/results files that hold no score, recognised by file name AND an exact structural schema (taken from every
# such file on main on 2026-12-25): no key outside the schema, so a score, metric or nested result cannot hide behind a
# name. jail configs, reproduce checks (per candidate, were two runs byte-identical), per-CPU weight hashes, and the
# recipe inputs of a search. Anything else the builder cannot read counts as unread debt: on 2026-12-25 that was
# exagium-count records, overlap-*.json, new_windows.json, chosen.json, frozen.json and the run/island/pick traces.
def _hex64(v):
    return isinstance(v, str) and len(v) == 64 and all(c in "0123456789abcdef" for c in v)


def _record(o, fields, required):
    """o is a dict with every required key, no other key than fields, and each value passing its field's check."""
    return (isinstance(o, dict) and set(required) <= set(o) <= set(fields)
            and all(fields[k](v) for k, v in o.items()))


def _is(*types):
    return lambda v: type(v) in types


_LIMITS = {k: _is(int) for k in ("as_bytes", "fsize", "nofile")}
_JAIL = {"mode": _is(str), "limits": lambda v: _record(v, _LIMITS, _LIMITS), "seccomp_on_candidates": _is(bool),
         "counter_filtered": _is(bool), "disable_userns": _is(bool, type(None)), "tmpfs_size": _is(int, type(None)),
         "compile_jailed": _is(bool)}
_REPRODUCE = {"candidate": _is(str), "task": _is(str), "identical": _is(bool),
              "sha256": lambda v: isinstance(v, list) and all(map(_hex64, v)),
              "jail": lambda v: type(v) is str or _record(v, _JAIL, ("mode", "limits"))}
_Q55 = {**{k: _is(str) for k in ("blas", "cpu", "numpy", "python", "run_id", "task")},
        "weights": lambda v: isinstance(v, dict) and all(type(k) is str and _hex64(x) for k, x in v.items())}
_RECIPE = {"loads": lambda v: isinstance(v, list) and all(type(x) is int for x in v),
           "steps": lambda v: isinstance(v, list) and all(
               isinstance(st, list) and all(type(x) in (int, str) for x in st) for st in v)}


def _records(fields, required):
    return lambda o: isinstance(o, list) and bool(o) and all(_record(x, fields, required) for x in o)


NON_RESULTS = {
    "jail-*.json": lambda o: _record(o, _JAIL, ("mode", "limits")),
    "reproduce-*.json": _records(_REPRODUCE, ("candidate", "identical")),
    "q55-*.json": lambda o: _record(o, _Q55, ("weights",)),
    "recipes_*.json": _records(_RECIPE, ("loads", "steps")),
}


def non_result(root, path):
    name = path.rpartition("/")[2]
    for pattern, shape in NON_RESULTS.items():
        if fnmatch.fnmatchcase(name, pattern):
            try:
                return shape(json.loads((Path(root) / path).read_text()))
            except (OSError, ValueError):
                return False
    return False


RERUN_INPUTS = ("reply.md", "task")   # what a CPU rerun of a proposal needs on the proposals ref
MISSING = {       # an input ref the builder could not find: the measurement is invalid
    "proposals ref not found", "router-runs ref not found"}
CLASSES = ("recoverable", "unread_format", "integrity", "not_a_result", "no_inputs", "missing")
# The pilot ref is a whole pilot workspace; the builder uses one file of it by design (call attribution).
WORKSPACE_REFS = {"pilot": "audit/2026-11-17/queue.json"}


BUILD_INPUTS = ("store", "tasks", "runner", "ledger", "research", "authors", "distill", "compose", "worker", "router")


def kind(reason, path="", files=None, root=ROOT):
    """The class of one skipped row. files, when given, is the set of "sha:path" on the proposals ref: a presumed
    recoverable proposal without its rerun inputs there is no_inputs, a genuine exclusion. root is the checkout whose
    runner/results the builder read."""
    if reason in RECOVERABLE:
        if files is not None and path.endswith("/result.json"):
            folder = path[:-len("result.json")]
            if not all(folder + f in files for f in RERUN_INPUTS):
                return "no_inputs"
        return "recoverable"
    if reason in UNREAD_FORMAT:
        return "not_a_result" if non_result(root, path) else "unread_format"
    for k, reasons in (("integrity", INTEGRITY), ("missing", MISSING)):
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
            head = set(git(repo, "ls-tree", "-r", "--name-only", "HEAD").splitlines())
            out[key]["workspace"] = f"only {WORKSPACE_REFS[key]} is an input; the rest is the pilot's own workspace"
            out[key]["not_on_head"] = sum(1 for n in names if n not in head)   # work that exists only on the pilot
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


def report(builder, db, files=None, root=ROOT):
    lines = builder.skipped_report(db)
    counts = {}
    for line in lines[:-1]:
        source, sep, n = line.removeprefix("skipped ").rpartition(": ")
        if not line.startswith("skipped ") or not source or not sep or source in counts:
            raise ValueError("malformed or duplicate source in skipped_report")
        counts[source] = int(n)
    if not lines or not lines[-1].startswith("skipped total: "):
        raise ValueError("missing report total")
    by_kind, recoverable, other, unread_format = dict.fromkeys(CLASSES, 0), {}, {}, {}
    malformed_verdicts = 0
    for path, reason in db.execute("select path, reason from skipped"):
        k = kind(reason, path, files, root)
        if k == "unknown":
            other[reason] = other.get(reason, 0) + 1
            continue
        by_kind[k] += 1
        if k == "recoverable":
            src = builder.skipped_source(path, reason)
            recoverable[src] = recoverable.get(src, 0) + 1
        if reason == "malformed experiment verdict":
            malformed_verdicts += 1
        elif k == "unread_format":
            src = builder.skipped_source(path, reason)
            unread_format[src] = unread_format.get(src, 0) + 1
    tables = {t: db.execute(f"select count(*) from {t}").fetchone()[0] for t in ("experiments", "actor_measure")
              if db.execute("select 1 from sqlite_master where type='table' and name=?", (t,)).fetchone()}
    outcomes = dict(db.execute("select result, count(*) from outcome group by 1"))
    not_valid = dict(db.execute(
        "select case when mean is not null and reason like 'ran, but not above the floor%' then 'measured below the floor'"
        " when reason = 'no reason recorded'"
        " then 'unknown cause' else 'failed with a recorded cause' end, count(*) from outcome"
        " where result = 'not valid' group by 1"))
    return {"by_source": counts, "sources": len(counts),
            "total_skipped": int(lines[-1].removeprefix("skipped total: ")),
            "by_kind": by_kind, "unknown_reasons": other, "recoverable_by_source": recoverable,
            "unread_format_by_source": unread_format, "tables": tables, "malformed_verdicts": malformed_verdicts,
            "outcomes": outcomes, "not_valid": not_valid}


def run(repo=ROOT):
    refs = {}
    try:
        refs["head"] = git(repo, "rev-parse", "--verify", "HEAD")
        # only build inputs must be clean: run_one makes its output folder first, and a --draft run (worker/code_job.py)
        # has this experiment file itself uncommitted
        if git(repo, "status", "--porcelain", "--untracked-files=no", "--", *BUILD_INPUTS):
            raise ValueError("tracked build inputs have uncommitted changes")
        if git(repo, "status", "--porcelain", "--untracked-files=normal", "--", *BUILD_INPUTS):
            raise ValueError("checkout has untracked build inputs")
        # The data is read from a pristine checkout of HEAD (below), but the builder's code (store/build.py, judge,
        # worker and router modules) is imported from this one: an ignored .py there could shadow a tracked module
        ignored = git(repo, "ls-files", "--others", "--ignored", "--exclude-standard", "--", *BUILD_INPUTS).splitlines()
        if any(n.endswith(".py") for n in ignored):
            raise ValueError("ignored Python files in the build inputs could shadow the builder's code")
        for key, source in REFS.items():
            refs[key] = resolve(repo, *source)
        sources = [refs[k] for k in REFS]
        if len(set(sources)) != len(sources):   # one commit standing in for two sources hides which feeds what
            raise ValueError("two source refs resolve to the same commit")
        try:   # the builder treats an unparseable queue as empty, with no skipped row
            queue = json.loads(git(repo, "show", f"{refs['pilot']}:{REFS['pilot'][1]}"))
        except ValueError as exc:
            raise ValueError("pilot queue.json is not JSON: the builder would drop it silently") from exc
        if not (isinstance(queue, dict) and isinstance(queue.get("items"), list)):
            raise ValueError("pilot queue.json has no items list: the builder would drop it silently")
        calls = sum(1 for line in git(repo, "show", f"{refs['worker_runs']}:{REFS['worker_runs'][1]}").splitlines()
                    if line.strip())
        builder = load_builder()
        if None in builder._load_worker_spine_mods():   # likewise: no call attribution at all, and no skipped row
            raise ValueError("worker/flowmap.py or worker/provenance.py does not load: actor rows would drop silently")
        read = traced(builder)
        with tempfile.TemporaryDirectory(prefix="p44-store-") as tmp:
            # The builder globs the filesystem (runner/results, cards, ledger ...), so an ignored file would change the
            # count at the same HEAD and refs: build from a pristine checkout of HEAD instead (GPT, Forge Mail #257).
            tree = str(Path(tmp) / "head")
            git(repo, "-c", "core.hooksPath=/dev/null", "worktree", "add", "-q", "--detach", tree, refs["head"])
            try:
                with closing(builder.build(tree, str(Path(tmp) / "forge.db"), refs["proposals"],
                                           refs["router_runs"], refs["worker_runs"], refs["pilot"])) as db:
                    files = {f"{refs['proposals']}:{n}" for n in
                             git(repo, "ls-tree", "-r", "--name-only", refs["proposals"], "proposals/").splitlines()}
                    result = report(builder, db, files, tree)
            finally:
                git(repo, "worktree", "remove", "--force", tree)
            result["verdicts_read"] = sum(1 for x in read if x.startswith(refs["router_runs"] + ":")
                                          and x.endswith("/verdict.json"))
        # runner/results files the builder's *.json glob never sees: not counted in skipped at all
        other_files = git(repo, "ls-files", "--", "runner/results").splitlines()
        result["runner_results_not_json"] = sum(1 for n in other_files if not n.endswith(".json"))
        return {"refs": refs, **result, "calls": calls, "coverage": coverage(repo, refs, read)}
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as exc:
        return {"refs": refs, "error": str(exc)}


def rule(r):
    bs = r.get("by_source") if isinstance(r, dict) else None
    if not isinstance(bs, dict) or not bs or not isinstance(r.get("outcomes"), dict) or not r["outcomes"]:
        return {"verdict": "invalid", "why": str(r.get("error", "no source or outcome counts") if isinstance(r, dict) else "no result")}
    kinds, cov = r.get("by_kind") or {}, r.get("coverage") or {}
    rec, nv, unknown = r.get("recoverable_by_source") or {}, r.get("not_valid") or {}, r.get("unknown_reasons")
    uf = r.get("unread_format_by_source") or {}
    if kinds.get("missing"):
        return {"verdict": "invalid", "why": f"{kinds['missing']} skipped rows say an input ref was not found"}
    unread_refs = [k for k, c in cov.items() if isinstance(c, dict) and c.get("read") == 0]
    if unread_refs:
        return {"verdict": "invalid", "why": f"the builder read nothing on {', '.join(unread_refs)}"}
    tables = r.get("tables") or {}
    if "verdicts_read" in r and tables.get("experiments", 0) + r.get("malformed_verdicts", 0) != r["verdicts_read"]:
        return {"verdict": "invalid", "why": f"{r['verdicts_read']} experiment verdicts read, but "
                f"{tables.get('experiments', 0)} stored and {r.get('malformed_verdicts', 0)} skipped as malformed"}
    if r.get("calls") and not tables.get("actor_measure"):
        return {"verdict": "invalid", "why": f"{r['calls']} worker calls read, but no actor rows and no skipped row"}
    vals = [*bs.values(), *kinds.values(), *rec.values(), *uf.values(), *r["outcomes"].values(), *nv.values(), r.get("sources"),
            r.get("total_skipped"), *(c.get("unread") for c in cov.values() if isinstance(c, dict))]
    if (unknown or unknown is None or not all(type(v) is int and v >= 0 for v in vals) or set(kinds) != set(CLASSES)
            or set(cov) != set(REFS) or not all(isinstance(c, dict) for c in cov.values())
            or r["sources"] != len(bs) or sum(bs.values()) != r["total_skipped"]
            or sum(kinds.values()) != r["total_skipped"] or sum(rec.values()) != kinds["recoverable"] or sum(uf.values()) != kinds["unread_format"]
            or sum(nv.values()) != r["outcomes"].get("not valid", 0)):
        return {"verdict": "fails", "why": f"unknown skipped reasons {unknown}, or source, class, outcome or report totals "
                                           "disagree, or coverage is missing"}
    top = (f"largest presumed-recoverable source {max(rec, key=lambda k: (rec[k], k))}: {max(rec.values())} of "
           f"{kinds['recoverable']}" if rec else "no presumed-recoverable debt reported")
    o = r["outcomes"]
    unread = ", ".join(f"{k} {c['unread']} of {c['files']}" for k, c in cov.items() if k not in WORKSPACE_REFS)
    loose = (f"; {r['runner_results_not_json']} non-JSON runner/results files the builder never looks at"
             if r.get("runner_results_not_json") else "")
    ws = "; ".join(f"{k} workspace: {c.get('not_on_head', 0)} of {c['files']} files are not on main"
                   for k, c in cov.items() if k in WORKSPACE_REFS)
    return {"verdict": "holds", "why": (
        f"{top}; {kinds['unread_format']} files in a shape the builder does not read (an adapter, not a rerun), "
        f"{kinds['no_inputs']} without rerun inputs, {kinds['integrity']} damaged or mislabelled, "
        f"{kinds['not_a_result']} not results ({r['total_skipped']} skipped). Outcomes: {o.get('valid', 0)} valid, {o.get('not valid', 0)} not valid "
        f"({nv.get('measured below the floor', 0)} measured below the floor, {nv.get('unknown cause', 0)} unknown cause, "
        f"{nv.get('failed with a recorded cause', 0)} failed with a recorded cause), {o.get('no reply', 0)} no reply, "
        f"{o.get('not scored', 0)} not scored, {o.get('unreadable', 0)} unreadable. Files on the source refs the builder "
        f"did not read: {unread}; {ws}{loose}. Reported debt only, not completeness.")}
