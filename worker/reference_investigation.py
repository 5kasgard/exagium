"""One replaceable interpretation of a recorded lexical gap claim, not coverage.

Trusted native AST readers only. Source scope is explicitly bounded and bound to
the historical experiment commit; no checkout, import or source execution.
"""
import ast
import base64
import hashlib
import json
import os
import re
import subprocess

if __package__:
    from . import investigation as inv, repo_index as ri, process_formulation as pf
else:
    import investigation as inv
    import repo_index as ri
    import process_formulation as pf

PATH = re.compile(r"worker/[A-Za-z_][A-Za-z0-9_]*\.py")
COMMIT = re.compile(r"[0-9a-f]{40}")


def blob(raw):
    return hashlib.sha1(b"blob " + str(len(raw)).encode() + b"\0" + raw).hexdigest()


def claim_paths(observation):
    """Only interpret the known recorded measurement contract; other data abstains."""
    if (observation.get("status") != "recorded" or observation.get("name") != "tool_gap_scan"
            or observation.get("reported_source", {}).get("file") != "experiments/tool_gap_scan.py"):
        return ()
    data = observation.get("data")
    sha = observation.get("reported_source", {}).get("file_commit")
    if (not isinstance(sha, str) or not COMMIT.fullmatch(sha) or not isinstance(data, dict)
            or not isinstance(data.get("untested"), list) or type(data.get("files")) is not int):
        return ()
    paths = data["untested"]
    if (not paths or len(paths) > data["files"] or any(not isinstance(p, str) or not PATH.fullmatch(p)
            or os.path.basename(p).startswith("test_") for p in paths) or len(set(paths)) != len(paths)):
        return ()
    return tuple(sorted(paths))


def test_paths(modules, observation):
    """Use extant lexical candidates as a relevance hint, not historical evidence."""
    claims = set(claim_paths(observation))
    return sorted({test for m in modules if m["path"] in claims for test in m.get("tested_by", [])
                   if PATH.fullmatch(test) and os.path.basename(test).startswith("test_")})


def pinned_sources(repo, commit, paths, max_bytes):
    """Read only explicitly selected regular tracked blobs at a locally present commit.

    Never fetch a missing commit; never follow a worktree symlink or execute data.
    The total byte bound is supplied from the existing record budget.
    """
    if not COMMIT.fullmatch(commit) or not paths or len(set(paths)) != len(paths):
        return None
    env = dict(os.environ, GIT_NO_LAZY_FETCH="1")
    def git(*args):
        return subprocess.run(["git", "--no-replace-objects", "--literal-pathspecs", "-C", str(repo), *args],
                              env=env, capture_output=True, check=True).stdout
    try:
        raw = git("ls-tree", "-l", "-z", commit, "--", *paths)
        rows = {}
        for entry in raw.split(b"\0"):
            if not entry:
                continue
            meta, filename = entry.split(b"\t", 1)
            mode, kind, oid, size = meta.decode("ascii").split()
            path = filename.decode("utf-8")
            if mode not in ("100644", "100755") or kind != "blob" or path not in paths:
                return None
            rows[path] = (oid, int(size))
        if set(rows) != set(paths) or sum(size for _, size in rows.values()) > max_bytes:
            return None
        sources = {}
        for path, (oid, size) in sorted(rows.items()):
            data = git("cat-file", "blob", oid)
            if len(data) != size or blob(data) != oid:
                return None
            sources[path] = data
        return {"commit": commit, "sources": sources, "blobs": {p: rows[p][0] for p in sorted(rows)}}
    except (OSError, ValueError, UnicodeError, subprocess.CalledProcessError):
        return None


def propose(observation, context):
    paths = claim_paths(observation)
    if not paths or not context or context["commit"] != observation["reported_source"]["file_commit"]:
        return []
    sources = context["sources"]
    tests = sorted(set(sources) - set(paths))
    if (not set(paths) <= sources.keys() or not tests
            or any(not PATH.fullmatch(p) or not os.path.basename(p).startswith("test_") for p in tests)
            or set(context["blobs"]) != set(sources)
            or any(blob(raw) != context["blobs"][p] for p, raw in sources.items())):
        return []
    return [{"purpose": "check-scoped-lexical-reference-claim",
             "evidence": {k: observation[k] for k in ("event", "commit", "result_sha256")},
             "source_commit": context["commit"], "source_blobs": context["blobs"],
             # run_one.file_commit records last edit of the experiment file,
             # not necessarily HEAD of the checkout that supplied its inputs.
             "source_basis": "reported-experiment-file-revision",
             "claims": list(paths), "tests": tests}]


def independent_check(paths, sources):
    """Independent direct qualified/from-member absolute AST check; no repo_index linking."""
    targets = {p[:-3].replace("/", "."): p for p in paths}
    found = {}
    for path, raw in sorted(sources.items()):
        if not os.path.basename(path).startswith("test_"):
            continue
        imported = set()
        for node in ast.walk(ast.parse(raw)):
            if isinstance(node, ast.Import):
                imported.update(a.name for a in node.names)
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                imported.add(node.module)
                imported.update(node.module + "." + a.name for a in node.names)
        for name in targets.keys() & imported:
            found.setdefault(targets[name], []).append(path)
    return {"kind": "contradictions", "paths": found}


def prepare(question, observation, context):
    claims = inv.canonical(observation["data"])
    sources = context["sources"]
    expected = independent_check(question["spec"]["claims"], sources)
    verify = lambda raw: json.loads(raw) == expected
    rank = lambda recipe: (len(recipe["steps"]), inv.canonical(recipe))
    return ri.reference_process_inputs(claims, sources), ri.reference_process_operators(), verify, rank


def followups(question, output):
    found = json.loads(output)["paths"]
    if not found:
        return []
    # Suggest an unresolved local question, not an instruction to change the
    # experiment, test, checker or parent status.
    return [{"purpose": "explain-disagreement-in-measurement",
             "derived_from": question["id"], "contradicted_paths": sorted(found),
             "status": "unresolved"}]


def interpretation():
    with open(__file__, "rb") as f:
        revision = hashlib.sha256(f.read()).hexdigest()
    return inv.Interpretation("lexical-gap-claim", revision, propose, prepare, followups, json.loads)


def retained_view(record, observations):
    """Recover a scoped historical observation, not a fresh verification or authority.

    No observation strings are interpreted as instructions. Project only the
    known schema and exact current source/result identity; ignore bad records.
    """
    try:
        q = record["question"]
        spec = q["spec"]
        adapter = interpretation()
        if (not inv.valid_record(record) or q["interpretation"] != adapter.name
                or q["revision"] != adapter.revision or record["status"] != "verified"
                or q["id"] != inv.identity({k: v for k, v in q.items() if k != "id"})
                or spec["purpose"] != "check-scoped-lexical-reference-claim"):
            return None
        matches = [o for o in observations if claim_paths(o)
                   and {k: o[k] for k in ("event", "commit", "result_sha256")} == spec["evidence"]
                   and o["reported_source"]["file_commit"] == spec["source_commit"]
                   and list(claim_paths(o)) == spec["claims"]]
        if len(matches) != 1:
            return None
        raw = base64.b64decode(record["output_b64"], validate=True)
        result = json.loads(raw)
        if pf.digest(raw) != record["output_sha256"] or result != record["output"] or result["kind"] != "contradictions":
            return None
        paths = result["paths"]
        if (not set(paths) <= set(spec["claims"]) or
                any(not isinstance(tests, list) or not set(tests) <= set(spec["tests"]) or
                    any(not isinstance(t, str) or not PATH.fullmatch(t) or not os.path.basename(t).startswith("test_")
                        for t in tests) for tests in paths.values())):
            return None
        return {"question_id": q["id"], "source_commit": spec["source_commit"],
                "source_basis": "reported-experiment-file-revision", "output": result,
                "open_questions": followups(q, raw), "record_sha256": record["record_sha256"]}
    except (KeyError, AttributeError, TypeError, ValueError, RecursionError):
        return None


def limits_for(roots, ops, source_count):
    # Reuse #968's observed-scope scratch bounds; no physical runtime claim.
    capacity = 3 * (source_count + len(ops) + len(roots))
    return dict(max_bytes=2 * sum(map(len, roots)) * capacity, max_events=capacity,
                max_states=capacity, max_probes=len(ops) * capacity ** 2)


def execution_scope(observation, context):
    roots = ri.reference_process_inputs(inv.canonical(observation["data"]), context["sources"])
    ops = ri.reference_process_operators()
    return inv.catalogue_identity(ops), limits_for(roots, ops, len(context["sources"]))


def consider(observation, context, previous):
    adapter = interpretation()
    outcomes = inv.questions(observation, context, (adapter,))
    if not outcomes:
        return None
    question, _ = outcomes[0]
    _, limits = execution_scope(observation, context)
    return inv.investigate(question, adapter, observation, context, previous, limits=limits)
