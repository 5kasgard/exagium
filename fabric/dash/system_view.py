"""Read-through operational views over the P21 graph and P37b event record.

Run from a trusted checkout: python3 -I fabric/dash/system_view.py --serve
Open http://127.0.0.1:8765. Each explicit refresh fetches the queue ref and pins
one commit for queue + register. --local reads the existing local ref (no fetch).
--commit SHA --out FILE writes one hourly view from commits the caller already
fetched (dash-snapshot.yml; owner OK 2026-12-30), for chat.exagium.xyz/dash/system.
No model calls, scheduler, writes to Forge records, or private mail access.
"""
import argparse
import collections
import datetime as dt
import json
import os
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "worker"))
import graph_q as G
import flowmap

BRANCH = "pilot/lgn-20261115"
REF = "refs/remotes/origin/" + BRANCH
LEDGER = "ledger/calls.jsonl"   # on worker-runs: the model-call ledger flowmap joins to queue runs
WINDOW_DAYS = 14                 # conformance and outward counts in the hourly view


def git(repo, *args):
    return subprocess.run(["git", "-C", str(repo), *args], check=True,
                          capture_output=True, text=True, timeout=45).stdout.strip()


def project(record):
    """Enrich the canonical graph with view fields and recorded run history.

    Record.graph() owns all identities, path namespaces, link direction,
    raw statements and weak links. Do not infer additional topology here.
    """
    graph = record.graph()
    events = []
    for n in graph["nodes"]:
        if n["kind"] == "item":
            item = record.items[n["key"]]
            n.update(needs=item.get("needs"), next=item.get("next"),
                     value=item.get("value"))
            for ordinal, run in enumerate(item.get("runs") or []):
                events.append({"item": n["id"], "ordinal": ordinal, "at": run.get("at"),
                               "actor": run.get("actor") or run.get("worker"),
                               "from": run.get("from"), "to": run.get("to"),
                               "outcome": run.get("outcome"),
                               "reason": run.get("reason") or run.get("result")})
        elif n["kind"] == "finding":
            n["severity"] = record.findings[n["key"]].get("severity")
    counts = collections.Counter(i["status"] for i in record.items.values())
    return {**graph, "events": events, "status_counts": dict(counts)}


def read(repo, local=False):
    # Do not serve a stale previous response if fetch fails. No polling or timer.
    if not local:
        git(repo, "fetch", "--no-tags", "origin", f"+refs/heads/{BRANCH}:{REF}")
    commit = git(repo, "rev-parse", "--verify", REF + "^{commit}")
    observed = dt.datetime.now(dt.timezone.utc).isoformat()
    q, findings = G.load(str(repo), queue_ref=commit)
    register_present = G._show(str(repo), commit, G.REGISTER) is not None
    data = project(G.Record(q, findings))
    data["source"] = {
        "ref": REF, "commit": commit, "commit_at": git(repo, "show", "-s", "--format=%cI", commit),
        "read_at": observed, "mode": "local ref (not checked upstream)" if local else "remote fetch on request",
        "queue": G.QUEUE, "findings": G.REGISTER if register_present else None,
        "coverage": ["queue items", "recorded queue runs", "findings register"] if register_present else
                    ["queue items", "recorded queue runs"],
        "not_covered": ["runtime service topology", "model calls", "mail/wake delivery", "code imports", "unrecorded transitions"],
    }
    return data


def _pin(repo, commit, now):
    at = git(repo, "show", "-s", "--format=%cI", commit)
    age = (now - dt.datetime.fromisoformat(at)).total_seconds() / 3600
    return {"commit": commit, "commit_at": at, "age_hours": round(age, 1)}


def pinned(repo, commit, code=None, ledger=None, now=None):
    """One view from commits fixed by the caller: queue and register from one queue commit, the call ledger from its
    own commit. Fetches nothing. A missing optional source is named per source, never filled in; an unreadable one
    fails the build with the source named. The conformance rules are the worker/transitions.py imported beside this
    file, whatever --repo says: the caller passes that checkout's commit as `code` so the view records it."""
    now = now or dt.datetime.now(dt.timezone.utc)
    raw = G._show(str(repo), commit, G.QUEUE)
    if raw is None:
        raise RuntimeError(f"queue: no {G.QUEUE} at {commit[:12]}")
    try:
        q = json.loads(raw)
        if not isinstance(q, dict) or not isinstance(q.get("items"), list):
            raise ValueError("no items list")
    except ValueError as e:
        raise RuntimeError(f"queue at {commit[:12]}: {e}") from None
    text = G._show(str(repo), commit, G.REGISTER)
    register_present = text is not None
    findings = []
    for n, line in enumerate((text or "").splitlines(), 1):
        if line.strip():
            try:
                findings.append(json.loads(line))
            except ValueError as e:
                raise RuntimeError(f"findings register at {commit[:12]}, line {n}: {e}") from None
    record = G.Record(q, findings)
    data = project(record)
    pins = {"queue": {**_pin(repo, commit, now), "path": G.QUEUE},
            "findings": {**_pin(repo, commit, now), "path": G.REGISTER} if register_present
            else {"missing": G.REGISTER + " not at the queue commit"},
            "code": {**_pin(repo, code, now), "use": "transition rules for the conformance check"} if code
            else {"missing": "no code commit given"}}
    since = (now - dt.timedelta(days=WINDOW_DAYS)).strftime("%Y-%m-%dT%H:%M:%S")
    data["checks"] = {"window": {"since": since, "until": "snapshot time", "days": WINDOW_DAYS},
                      "conformance": record.conform(since=since, show=20),
                      "outward": record.outward(since=since, show=10)}
    covered = ["queue items", "recorded queue runs"] + (["findings register"] if register_present else [])
    not_covered = ["runtime service topology", "mail/wake delivery", "code imports", "unrecorded transitions"]
    if not register_present:
        not_covered.insert(0, "findings register")
    text = G._show(str(repo), ledger, LEDGER) if ledger else None
    if text is None:
        pins["ledger"] = {"missing": (LEDGER + " not at the ledger commit") if ledger else "no ledger commit given"}
        not_covered.insert(1, "model calls")
    else:
        lines = [l for l in text.splitlines() if l.strip()]
        calls = [c for c in map(flowmap._row, lines) if isinstance(c, dict)]
        pins["ledger"] = {**_pin(repo, ledger, now), "path": LEDGER, "malformed_lines": len(lines) - len(calls)}
        s = flowmap.summary(q, calls)
        rows = s["ledger_rows"]
        data["checks"]["model_calls"] = {
            "window": "all recorded history",
            "ledger_rows": rows, "associated_rows": s["joined_calls"], "shared_rows": s["shared_calls"],
            "unmatched_rows": s["unmatched_calls"], "unmatched_by_reason": s["unmatched_by_reason"],
            "usage_unknown_rows": s["usage_unknown_calls"], "duplicate_rows": s["duplicate_rows"],
            "coverage": round(s["joined_calls"] / rows, 3) if rows else None,
            "associated_rows_per_recorded_non_drained_done_item": s["calls_per_finished_item"],
            "attribution": s["attribution"]}
        covered.append("model calls (partly associated; see checks)")
    data["source"] = {
        "ref": BRANCH, "commit": commit, "commit_at": pins["queue"]["commit_at"],
        "read_at": now.isoformat(), "mode": "hourly snapshot, pinned commits", "status": "current",
        "queue": G.QUEUE, "findings": G.REGISTER if register_present else None,
        "pins": pins, "coverage": covered, "not_covered": not_covered,
    }
    return data


def write_pinned(repo, commit, code, ledger, out):
    """Write the view; if it cannot be built, keep the last good file and mark it so (never call it current)."""
    out = Path(out)
    tmp = out.with_name(out.name + ".tmp")
    try:
        data = pinned(repo, commit, code, ledger)
        msg = (f"system view: {sum(n['kind'] == 'item' for n in data['nodes'])} items, {len(data['edges'])} links, "
               f"queue {commit[:12]}, ledger {'pinned' if 'commit' in data['source']['pins']['ledger'] else 'missing'}")
    except (Exception, SystemExit) as e:   # any source or build failure (G.load exits on a missing queue): keep the last good view
        now = dt.datetime.now(dt.timezone.utc).isoformat()
        try:
            data = json.loads(out.read_text())
            if not isinstance(data, dict) or not isinstance(data.get("source"), dict) or "nodes" not in data:
                raise ValueError("no previous view")
            data["source"].update(status="last good, not current", failed_at=now, error=str(e)[:300])
            msg = f"system view FAILED ({e}); kept the last good view from {data['source'].get('read_at')}, marked not current"
        except (OSError, ValueError):
            data = {"error": f"system view could not be built: {str(e)[:300]}", "failed_at": now}
            msg = f"system view FAILED ({e}); no previous view to keep"
    try:
        tmp.write_text(json.dumps(data, separators=(",", ":")))
        os.replace(tmp, out)   # a reader never sees half a file
    finally:
        tmp.unlink(missing_ok=True)
    return msg


def serve(repo, local, port):
    html = Path(__file__).with_suffix(".html").read_bytes()
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            # Local-only, no arbitrary path/query/command inputs or cross-origin API.
            if self.headers.get("Host") != f"127.0.0.1:{self.server.server_port}":
                self.send_error(403)
                return
            if self.path == "/":
                code, typ, payload = 200, "text/html; charset=utf-8", html
            elif self.path == "/api/system":
                typ = "application/json"
                try:
                    code, payload = 200, json.dumps(read(repo, local)).encode()
                except (Exception, SystemExit) as e:
                    code, payload = 503, json.dumps({"error": str(e)}).encode()
            else:
                self.send_error(404)
                return
            self.send_response(code)
            self.send_header("Content-Type", typ)
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Security-Policy",
                             "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
    with HTTPServer(("127.0.0.1", port), Handler) as server:
        print(f"Read-only system view: http://127.0.0.1:{server.server_port}", flush=True)
        server.serve_forever()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo", type=Path, default=ROOT)
    p.add_argument("--local", action="store_true")
    p.add_argument("--serve", action="store_true")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--commit", help="queue commit already fetched: write a pinned view, fetch nothing")
    p.add_argument("--code-commit", help="code commit the conformance rules come from (the checkout)")
    p.add_argument("--ledger-commit", help="worker-runs commit holding " + LEDGER)
    p.add_argument("--out", type=Path, help="with --commit: file to write (keeps the last good one on failure)")
    a = p.parse_args()
    if a.commit:
        if not a.out:
            p.error("--commit needs --out")
        print(write_pinned(a.repo, a.commit, a.code_commit, a.ledger_commit, a.out))
    elif a.serve:
        serve(a.repo, a.local, a.port)
    else:
        print(json.dumps(read(a.repo, a.local)))


if __name__ == "__main__":
    main()
