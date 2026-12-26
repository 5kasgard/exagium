"""Read-through operational views over the P21 graph and P37b event record.

Run from a trusted checkout: python3 -I fabric/dash/system_view.py --serve
Open http://127.0.0.1:8765. Each explicit refresh fetches the queue ref and pins
one commit for queue + register. --local reads the existing local ref (no fetch).
No model calls, scheduler, writes to Forge records, or private mail access.
"""
import argparse
import collections
import datetime as dt
import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "worker"))
import graph_q as G

BRANCH = "pilot/lgn-20261115"
REF = "refs/remotes/origin/" + BRANCH


def git(repo, *args):
    return subprocess.run(["git", "-C", str(repo), *args], check=True,
                          capture_output=True, text=True, timeout=45).stdout.strip()


def project(record):
    """One projection; preserve direction, typed links, missing nodes and event order."""
    nodes, edges, events = {}, set(), []
    def node(kind, key, **fields):
        ident = f"{kind}:{key}"
        nodes.setdefault(ident, {"id": ident, "kind": kind, "key": key,
                                 "present": None if kind == "file" else False})
        nodes[ident].update(fields)
        return ident

    def edge(src, relation, dst):
        edges.add((src, relation, dst))

    for key, i in record.items.items():
        src = node("item", key, present=True, title=i.get("title", ""),
                   status=i["status"], needs=i.get("needs"), work_kind=i.get("kind"),
                   next=i.get("next"), value=i.get("value"))
        for b in i.get("blocked_by") or []:
            edge(src, "blocked_by", node("item", b))
        for relation in ("parent", "split_from", "generated_from"):
            target = i.get(relation)
            if isinstance(target, str) and target:
                edge(src, relation, node("item", target))
        for target in i.get("informs") or []:
            edge(src, "informs", node("item", target))
        # Keep normalized path semantics from P21; a touch is not proof of a write.
        for touch in i.get("touches") or []:
            edge(src, "touches", node("file", G.touch_key(touch)))
        for ordinal, run in enumerate(i.get("runs") or []):
            events.append({"item": src, "ordinal": ordinal, "at": run.get("at"),
                           "actor": run.get("actor") or run.get("worker"),
                           "from": run.get("from"), "to": run.get("to"),
                           "outcome": run.get("outcome"),
                           "reason": run.get("reason") or run.get("result")})
    for key, f in record.findings.items():
        src = node("finding", key, present=True, title=f.get("claim", ""),
                   status=f.get("status"), severity=f.get("severity"))
        if f.get("file"):
            edge(src, "located_in", node("file", f["file"]))
        for item in record.carried.get(key, []):
            edge(src, "carried_by", node("item", item))
    counts = collections.Counter(i["status"] for i in record.items.values())
    return {"nodes": sorted(nodes.values(), key=lambda n: n["id"]),
            "edges": [{"source": s, "relation": r, "target": t} for s, r, t in sorted(edges)],
            "events": events, "status_counts": dict(counts)}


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
    a = p.parse_args()
    if a.serve:
        serve(a.repo, a.local, a.port)
    else:
        print(json.dumps(read(a.repo, a.local)))


if __name__ == "__main__":
    main()
