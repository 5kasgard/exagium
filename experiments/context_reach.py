"""Audit the direct parent-spec prefix seen by splitter and research generator (P24/P38/P39)."""
import ast
import json
import pathlib
import re
import subprocess

ROOT = pathlib.Path(__file__).resolve().parents[1]
QUEUE_REF = "origin/pilot/lgn-20261115"
QUEUE_PATH = "audit/2026-11-17/queue.json"
CONSUMERS = {"splitter": ("worker/split.py", "run", "PROMPT"),
             "research_generator": ("worker/generate.py", "_run", "DRAFT")}
DATE = re.compile(r"\b20\d{2}-\d{2}-\d{2}\b")
PLAN = ("Retrospective P24/P38/P39 diagnostic: pin HEAD and the live queue ref, read the literal next-field "
        "prefix limits from the actual splitter and research-generator function ASTs, and count open P/Q goals "
        "whose next text exceeds each prefix and whose complete date marker begins outside it. Holds iff at least "
        "one open P/Q goal has a date marker beyond the splitter prefix; fails otherwise; invalid on absent inputs, "
        "unrecognised source shape, or an empty cohort. This measures direct prefix visibility, not relevance, "
        "eligibility for a job, total context, or any improvement from a new representation. No model call.")


def prefix_limit(source, function, template):
    """Recognise only a literal positive prefix of the item's next field passed to format(next=...)."""
    defs = [n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name == function]
    if len(defs) != 1:
        raise ValueError(f"expected one {function}")
    caps = []
    for n in ast.walk(defs[0]):
        if not isinstance(n, ast.Call) or not isinstance(n.func, ast.Attribute) or n.func.attr != "format":
            continue
        if not isinstance(n.func.value, ast.Name) or n.func.value.id != template:
            continue
        for kw in n.keywords:
            if kw.arg != "next":
                continue
            v = kw.value
            if not isinstance(v, ast.Subscript) or not isinstance(v.slice, ast.Slice):
                raise ValueError("next is no longer a literal prefix")
            get, sl = v.value, v.slice
            if not (isinstance(get, ast.Call) and isinstance(get.func, ast.Attribute) and
                    get.func.attr == "get" and get.args and isinstance(get.args[0], ast.Constant)
                    and get.args[0].value == "next" and sl.lower is None and sl.step is None
                    and isinstance(sl.upper, ast.Constant) and type(sl.upper.value) is int and sl.upper.value > 0):
                raise ValueError("unrecognised next prefix")
            caps.append(sl.upper.value)
    if len(caps) != 1:
        raise ValueError(f"expected one next prefix in {function}, got {len(caps)}")
    return caps[0]


def audit(queue, limits):
    """Return IDs and character offsets only; never emit raw queue text or actual prompt contents."""
    items = queue["items"]
    goals = [i for i in items if i["status"] == "open" and re.match(r"^[PQ]\d", i["id"])]
    if len({i["id"] for i in goals}) != len(goals):
        raise ValueError("duplicate open goal IDs")
    by = {}
    for name, cap in limits.items():
        rows = []
        for i in goals:
            s = i.get("next", "")
            if not isinstance(s, str):
                raise ValueError(f"non-string next: {i['id']}")
            if len(s) > cap:
                starts = [m.start() for m in DATE.finditer(s) if m.start() >= cap]
                rows.append({"id": i["id"], "chars": len(s), "date_markers_beyond": starts})
        by[name] = {"limit_chars": cap, "over_limit": len(rows),
                    "with_dated_marker_beyond": sum(bool(r["date_markers_beyond"]) for r in rows),
                    "items": sorted(rows, key=lambda r: r["id"])}
    return {"queue_items": len(items), "open_pq_goals": len(goals), "consumers": by}


def run(repo=ROOT, queue_ref=QUEUE_REF):
    def git(*args):
        return subprocess.check_output(["git", "-C", str(repo), *args], text=True, stderr=subprocess.PIPE)
    # Resolve refs before reading; all content comes from immutable commits.
    code_sha = git("rev-parse", "--verify", "HEAD^{commit}").strip()
    queue_sha = git("rev-parse", "--verify", queue_ref + "^{commit}").strip()
    caps = {k: prefix_limit(git("show", f"{code_sha}:{p}"), fn, template)
            for k, (p, fn, template) in CONSUMERS.items()}
    result = audit(json.loads(git("show", f"{queue_sha}:{QUEUE_PATH}")), caps)
    return dict(result, code_sha=code_sha, queue_sha=queue_sha,
                queue_blob=git("rev-parse", f"{queue_sha}:{QUEUE_PATH}").strip())


def rule(r):
    if not r.get("open_pq_goals"):
        return {"verdict": "invalid", "why": "no open P/Q goals; nothing to measure"}
    s = r["consumers"]["splitter"]
    n = s["with_dated_marker_beyond"]
    return {"verdict": "holds" if n else "fails",
            "why": f"{n} of {r['open_pq_goals']} open P/Q goals have a date marker "
                   f"beyond the splitter's {s['limit_chars']}-character next prefix; "
                   "marker presence does not establish decision relevance or actual worker failure"}
