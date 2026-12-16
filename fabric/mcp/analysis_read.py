"""Source-local, read-only analysis. Host paths are trusted configuration, not query inputs."""
import hashlib
import json
import re
import sqlite3
import subprocess
from pathlib import Path
from functools import lru_cache

SHA = re.compile(r"[0-9a-f]{40}")
DIGEST = re.compile(r"[0-9a-f]{64}")
MAX_BYTES = 2048  # existing graph_q/shift_brief decision-response budget (P21)
GRAPH = {"item": 1, "why": 1, "file": 1, "finding": 1, "tree": 1,
         "path": 2, "orphans": 0, "owner": 0}
# Named, parameterized queries only. No arbitrary SQL or user-provided identifiers.
# Source and raw detail remain independently addressable in the original records.
STORE = {
    "edges": ("SELECT src,rel,dst,source,recorded_at FROM edges WHERE (?='' OR src=? OR dst=?) "
              "ORDER BY rel,src,dst,source,recorded_at", 3),
    "actors": ("SELECT actor,slot,window,calls,verified_passes,usd_total,usd_per_pass,tokens_total,source "
               "FROM actor_measure WHERE window='all' AND (?='' OR actor=? OR slot=?) "
               "ORDER BY actor,slot", 3),
    "loops": ("SELECT loop,metric,value,window,status,source FROM loop_health "
              "WHERE (?='' OR loop=?) ORDER BY loop", 2),
    "experiments": ("SELECT name,run_id,verdict,finished,file_commit,file FROM experiments "
                    "WHERE (?='' OR name=?) ORDER BY finished DESC,run_id DESC,name", 2),
    "ledger": ("SELECT seq,kind,plan_seq,outcome,file FROM ledger_entries "
               "WHERE (?='' OR kind=?) ORDER BY seq DESC", 2),
    "debt": ("SELECT reason,count(*) AS records FROM skipped WHERE (?='' OR reason=?) "
             "GROUP BY reason ORDER BY records DESC,reason", 2),
    "authors": ("SELECT id,model,provider,kind,source FROM author_cards "
                "WHERE (?='' OR id=?) ORDER BY id", 2),
}


def _json(value):
    return json.dumps(value, ensure_ascii=True, separators=(",", ":"), allow_nan=False)


def _error(code, **detail):
    return {"error": code, **detail}


def _page(base, rows, offset, limit, total):
    """Never silently cut a row; return an explicit error if even one cannot fit."""
    out = {**base, "offset": offset, "total": total, "rows": [], "next_offset": None}
    for row in rows[:limit]:
        candidate = {**out, "rows": out["rows"] + [row],
                     "next_offset": offset + len(out["rows"]) + 1}
        if len(_json(candidate).encode()) > MAX_BYTES:
            if not out["rows"]:
                return _error("row_too_large", revision=base["revision"], offset=offset,
                              hint="Retrieve original source record; no row silently omitted.")
            break
        out = candidate
    if offset + len(out["rows"]) >= total:
        out["next_offset"] = None
    return out


def _git(repo, *args):
    # Trusted local repository; proposed 20 s local command deadline, not a measured SLA.
    return subprocess.run(["git", "-C", str(repo), *args], check=True,
                          capture_output=True, timeout=20).stdout


def _head(repo):
    value = _git(repo, "rev-parse", "--verify", "HEAD^{commit}").decode().strip()
    if not SHA.fullmatch(value):
        raise ValueError("invalid head")
    return value


def _hash(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


@lru_cache(maxsize=4)  # provisional bounded verification cache; immutable host files only
def _verified_hash(path, fingerprint):
    return _hash(Path(path))


def _fingerprint(path):
    s = path.stat()
    return s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns


def _store(root):
    """The operator publishes closed immutable DBs, never a working database or WAL."""
    root = Path(root).resolve()
    with (root / "current.json").open(encoding="utf-8") as f:
        meta = json.load(f)
    rev, sources = meta["revision"], meta["sources"]
    if not DIGEST.fullmatch(rev) or set(sources) != {"main", "pilot", "proposals", "router_runs", "worker_runs"}:
        raise ValueError("invalid publication")
    if any(not isinstance(v, str) or not SHA.fullmatch(v) for v in sources.values()):
        raise ValueError("invalid source revision")
    path = root / (rev + ".sqlite")
    if path.is_symlink() or not path.is_file() or any(Path(str(path) + s).exists() for s in ("-wal", "-shm", "-journal")):
        raise ValueError("not an immutable publication")
    stamp = _fingerprint(path)
    if _verified_hash(str(path), stamp) != rev or _fingerprint(path) != stamp:
        raise ValueError("publication digest mismatch")
    return path, rev, sources, stamp


def discover():
    return {"graph": GRAPH, "store": list(STORE), "max_response_bytes": MAX_BYTES,
            "note": "Graph uses canonical graph_q record projection; store uses published canonical DB. Not a complete system index."}


def query(state, store_root, graph_module, domain, name, args=None,
          offset=0, limit=4, expected_revision=None):
    """Finite, paged read operation; no refresh, rebuild, credentials or execution request."""
    if type(offset) is not int or offset < 0 or type(limit) is not int or not 1 <= limit <= 8:
        return _error("invalid_page")  # provisional page bound, not a measured optimum
    if offset and not expected_revision:
        return _error("revision_required")
    args = [] if args is None else args
    if not isinstance(args, list) or any(not isinstance(a, str) or len(a) > 240 or "\x00" in a for a in args):
        return _error("invalid_arguments")
    try:
        if domain == "graph" and name in GRAPH and len(args) == GRAPH[name]:
            rev = _head(state)
            engine = _hash(Path(graph_module.__file__))
            revision = rev + ":" + engine
            if expected_revision is not None and expected_revision != revision:
                return _error("stale_revision", revision=revision)
            q = json.loads(_git(state, "show", rev + ":" + graph_module.QUEUE))
            findings = [json.loads(line) for line in _git(state, "show", rev + ":" + graph_module.REGISTER).splitlines() if line.strip()]
            r = graph_module.Record(q, findings)
            # No AST import edges yet: the canonical engine expects a code checkout.
            # Explicitly report this gap rather than conflate absent and unexamined links.
            rows = getattr(r, name)(*args)
            return _page({"revision": revision, "queue_commit": rev, "engine_sha256": engine,
                          "scope": "queue/findings projection; code imports excluded; canonical views may summarize",
                          "query": name}, rows[offset:offset+limit], offset, limit, len(rows))
        if domain == "store" and name in STORE and len(args) <= 1:
            path, rev, sources, stamp = _store(store_root)
            # A DB digest alone cannot distinguish identical contents built from different inputs.
            revision = rev + ":" + hashlib.sha256(_json(dict(sorted(sources.items()))).encode()).hexdigest()
            if expected_revision is not None and expected_revision != revision:
                return _error("stale_revision", revision=revision)
            sql, n = STORE[name]
            param = (args[0] if args else "",) * n
            db = sqlite3.connect(path.as_uri() + "?mode=ro&immutable=1", uri=True)
            try:
                db.row_factory = sqlite3.Row
                db.execute("PRAGMA query_only=ON")
                total = db.execute("SELECT count(*) FROM (" + sql + ")", param).fetchone()[0]
                rows = [dict(row) for row in db.execute(sql + " LIMIT ? OFFSET ?", (*param, limit, offset))]
            finally:
                db.close()
            if _fingerprint(path) != stamp:
                return _error("publication_changed")
            return _page({"revision": revision, "db_sha256": rev, "sources": sources,
                          "scope": "derived store; see debt and original records; no freshness guarantee", "query": name},
                         rows, offset, limit, total)
        return _error("unknown_query_or_arity")
    except (OSError, ValueError, KeyError, TypeError, sqlite3.Error, subprocess.SubprocessError, RecursionError):
        return _error("source_or_query_unavailable")
