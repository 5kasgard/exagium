"""Read-only paired lexical context-reach replay (no model calls).

Use --cases for a pinned projection of the queue; or --queue for the actual queue JSON.
Use --repo with a full clean checkout of the pinned code commit for complete prompt
reconstruction. Without it, report only NEXT STEP + child history reach. Neither
mode tests comprehension, relevance of unlabelled evidence, or task success.
"""
import argparse
import ast
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import time
import tempfile

CAP, PREFIX = 3000, 1500
CODE = "ccd4d4893b94fd3df3573bb15ae8d3dc469af2c7"
BLOB = "63aa1f9cc8da2c694674ab46e6732bd6832fb078"
QUEUE_COMMIT = "a6d888b59540ef3676035340b42b33c2ee2b110a"
QUEUE_PATH = "audit/2026-11-17/queue.json"
ROOT = Path(__file__).resolve().parents[1]
FIXTURE = Path(__file__).with_name("context_packet_fixture.json")
PLAN = ("Pinned nine-item P24 lexical replay: keep title, ranked modules based on full text, file listing, "
        "tests and child history identical; compare 3000-character prefix to 1500 plus dated spans, "
        "within original character and byte budget. Independent exact source anchors frozen before scoring. "
        "Full-prompt lexical gate holds iff at least one missing late anchor is recovered and no old anchor "
        "is lost; fails otherwise. Missing pinned inputs invalidate. No model, token or semantic outcome claim.")
DATE = re.compile(r"\b20\d\d-\d\d-\d\d\b")


def packet(source):
    """Frozen pilot: preserve first 1500, spend rest on newest dated spans.

    Dates are syntactic hints, NOT validated timestamps or relevance scores.
    Equal dates favour later offsets. Count source headers against both character
    and UTF-8 byte budgets; a long span is clipped at a word boundary.
    """
    direct = source[:CAP]
    out = source[:PREFIX]
    marks = list(DATE.finditer(source))
    spans = [(m.group(), m.start(), marks[i+1].start() if i+1 < len(marks) else len(source))
             for i, m in enumerate(marks) if m.start() >= PREFIX]
    for _, start, end in sorted(spans, reverse=True):
        header = f"\n\n[next chars {start}:"
        # Include exact offset of the excerpt end (even when clipped).
        room = len(direct) - len(out) - len(header) - len(str(end)) - 2
        room_bytes = len(direct.encode()) - len(out.encode()) - len(header) - len(str(end)) - 2
        if min(room, room_bytes) < 80:
            break
        excerpt = source[start:min(end, start+room)]
        while len(excerpt.encode()) > room_bytes:
            excerpt = excerpt[:-1]
        if len(excerpt) < end-start:
            excerpt = excerpt.rsplit(maxsplit=1)[0] if any(c.isspace() for c in excerpt) else ""
        if not excerpt:
            continue
        out += f"{header}{start+len(excerpt)}]\n{excerpt}"
    assert len(out) <= len(direct) and len(out.encode()) <= len(direct.encode())
    return out


def history(items, parent_id):
    rows = []
    for k in items:
        if k.get("split_from") != parent_id:
            continue
        run = (k.get("runs") or [{}])[-1]
        status = "failed, closed" if str(run.get("worker") or "").startswith("drain-script") else k["status"]
        rows.append(f"- {k['id']} ({status}): {k['title'][:120]}"
                    + (f" | last: {str(run.get('result') or '')[:200]}" if k.get("runs") else ""))
    return "\n".join(rows) or "(none)"


def load_cases(queue_path, ids):
    raw = Path(queue_path).read_bytes()
    digest = hashlib.sha1(b"blob " + str(len(raw)).encode() + b"\0" + raw).hexdigest()
    if digest != BLOB:
        raise ValueError(f"queue blob mismatch: {digest}")
    items = json.loads(raw)["items"]
    by = {i["id"]: i for i in items}
    return [{"id": k, "title": by[k]["title"], "next": by[k]["next"],
             "history": history(items, k)} for k in ids]


def literal_definitions(path, names, namespace):
    """Load just the pinned pure functions/constants, not worker entrypoints."""
    tree = ast.parse(path.read_text())
    found = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in names:
            found.append(node)
        elif isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id in names
                                                 for t in node.targets):
            found.append(node)
    exec(compile(ast.Module(body=found, type_ignores=[]), str(path), "exec"), namespace)
    if not set(names).issubset(namespace):
        raise ValueError(f"source definitions missing in {path}")


def full_renderer(repo, verify=True):
    """Rebuild the exact splitter inputs from the pinned tracked source checkout."""
    repo = Path(repo).resolve()
    def git(*args):
        return subprocess.check_output(["git", "-C", str(repo), *args], text=True).strip()
    if verify and (git("rev-parse", "HEAD") != CODE or git("status", "--porcelain", "--untracked-files=all")):
        raise ValueError("full replay needs a clean checkout of the pinned main commit")
    import importlib.util
    ns = {"os": os, "re": re}
    literal_definitions(repo/"worker/split.py", ["DIRS", "PROMPT", "repo_files"], ns)
    literal_definitions(repo/"worker/code_job.py", ["REFUSE", "allowed"], ns)
    spec = importlib.util.spec_from_file_location("pinned_repo_index", repo/"worker/repo_index.py")
    ri = importlib.util.module_from_spec(spec)
    exec(compile((repo/"worker/repo_index.py").read_bytes(), str(repo/"worker/repo_index.py"), "exec"), ri.__dict__)
    lines, tests = ns["repo_files"](str(repo))
    mods = [m for m in ri.build(str(repo)) if ns["allowed"](m["path"])]
    listing = "\n".join(f"{p} ({n})" for p,n in sorted(lines.items()) if ns["allowed"](p))
    def pair(case, candidate):
        parts = ri.show(ri.rank(mods, case["title"] + " " + case["next"], 8)) or "(none matched)"
        base = dict(id=case["id"], title=case["title"], files=listing, tests=", ".join(tests),
                    parts=parts, history=case["history"])
        return tuple(ns["PROMPT"].format(**base, next=value) for value in (case["next"][:CAP], candidate))
    return pair


def evaluate(cases, fixture, render=None):
    by = {f["id"]: f for f in fixture}
    if set(by) != {c["id"] for c in cases}:
        raise ValueError("fixture/case IDs differ")
    rows = []
    for c in cases:
        start = time.perf_counter()
        source, f = c["next"], by[c["id"]]
        if f.get("source_sha256") and hashlib.sha256(source.encode()).hexdigest() != f["source_sha256"]:
            raise ValueError("source hash mismatch for " + c["id"])
        baseline, improved = source[:CAP], packet(source)
        old, new = render(c, improved) if render else (c["title"]+"\n"+baseline+"\n"+c["history"], c["title"]+"\n"+improved+"\n"+c["history"])
        row = {"id": c["id"], "baseline": [], "late": [],
               "chars": [len(old), len(new)], "bytes": [len(old.encode()), len(new.encode())]}
        for kind in ("baseline", "late"):
            for a in (f[kind] or []):
                s, e, quote = a["start"], a["end"], a["quote"]
                if source[s:e] != quote or not quote or not (0 <= s < e <= len(source)):
                    raise ValueError("fixture span mismatch for " + c["id"])
                if not (e <= CAP if kind == "baseline" else s >= CAP):
                    raise ValueError("fixture span on wrong side of cap")
                row[kind].append({"span": [s,e], "old": quote in old, "new": quote in new,
                                  "history": quote in c["history"]})
        row["elapsed_ms"] = round((time.perf_counter()-start)*1000,3)
        rows.append(row)
    baseline_anchors = [a for r in rows for a in r["baseline"]]
    anchors = [a for r in rows for a in r["baseline"] + r["late"]]
    late = [a for r in rows for a in r["late"]]
    return {"scope": "full splitter prompt" if render else "title + next + child history only",
            "cohort": len(rows), "anchors": len(anchors),
            "baseline_lost": sum(a["old"] and not a["new"] for a in baseline_anchors),
            "all_visible_lost": sum(a["old"] and not a["new"] for a in anchors),
            "late_recovered": sum(not a["old"] and a["new"] for a in late),
            "late_total": len(late), "late_baseline": sum(a["old"] for a in late),
            "late_candidate": sum(a["new"] for a in late),
            "chars": [sum(r["chars"][i] for r in rows) for i in (0,1)],
            "bytes": [sum(r["bytes"][i] for r in rows) for i in (0,1)],
            "model_calls": 0, "rows": rows}


def run():
    """Reconstruct tracked Python sources from pinned Git objects in a temp directory."""
    try:
        def git(*args):
            return subprocess.check_output(["git", "-C", str(ROOT), *args], stderr=subprocess.PIPE)
        fixture = json.loads(FIXTURE.read_text())
        dirs = {"worker", "router", "runner", "tasks", "store", "facts", "transfer",
                "experiments", "record", "counter", "probe", "loop", "audit"}
        paths = [p for p in git("ls-tree", "-r", "--name-only", CODE).decode().splitlines()
                 if p.endswith(".py") and p.split("/")[0] in dirs]
        if not paths:
            raise ValueError("pinned code tree unavailable")
        # Archive only the tracked files used by repo_files/repo_index; no checkout mutation.
        import io
        import tarfile
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp)
            with tarfile.open(fileobj=io.BytesIO(git("archive", CODE, "--", *paths))) as archive:
                for m in archive:
                    if m.isdir():
                        continue
                    dest = (target/m.name).resolve()
                    if not m.isfile() or target.resolve() not in dest.parents:
                        raise ValueError("unexpected archive entry")
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    dest.write_bytes(archive.extractfile(m).read())
            queue_path = target/"queue.json"
            queue_path.write_bytes(git("show", f"{QUEUE_COMMIT}:{QUEUE_PATH}"))
            cases = load_cases(queue_path, [f["id"] for f in fixture])
            return evaluate(cases, fixture, full_renderer(target, verify=False))
    except (ValueError, OSError, subprocess.CalledProcessError) as exc:
        return {"error": str(exc)}


def rule(result):
    if result.get("scope") != "full splitter prompt" or not result.get("anchors"):
        return {"verdict": "invalid", "why": "complete pinned input required"}
    if result["all_visible_lost"] or not result["late_recovered"]:
        return {"verdict": "fails", "why": "lexical preservation/recovery gate failed"}
    return {"verdict": "holds", "why": "lexical gate only; model/token/semantic adoption gate untested"}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--cases")
    group.add_argument("--queue")
    p.add_argument("--fixture", required=True)
    p.add_argument("--repo")
    args = p.parse_args()
    fixture = json.loads(Path(args.fixture).read_text())
    cases = load_cases(args.queue, [f["id"] for f in fixture]) if args.queue else json.loads(Path(args.cases).read_text())
    if args.repo and not args.queue:
        p.error("full replay requires the pinned queue blob")
    print(json.dumps(evaluate(cases, fixture, full_renderer(args.repo) if args.repo else None), indent=2))


if __name__ == "__main__":
    main()
