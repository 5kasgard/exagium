"""Ask the record as a graph, so an agent reads a few hundred bytes instead of a 1.7 MB queue (owner 2026-12-11, P21).

    python3 -I worker/graph_q.py item ID          one item: status, what it waits on, what waits on it, parent and children,
                                                  files it writes, findings it carries, last run
    python3 -I worker/graph_q.py why ID           why it is not moving: every blocker up the chain, with the dead ones named
    python3 -I worker/graph_q.py file PATH        a file (or folder prefix): open items that write it, open findings in it,
                                                  modules it imports and that import it, tests that import it
    python3 -I worker/graph_q.py finding FID      a finding: claim, file, the items that carry it
    python3 -I worker/graph_q.py tree ID          an item's descendants (by parent, split_from and generated_from)
    python3 -I worker/graph_q.py path A B         shortest chain of links between two nodes (items, file:PATH, finding:FID);
                                                  a file hop links items that write the same path (co-writing, weak)
    python3 -I worker/graph_q.py orphans          open items whose blocker is done-and-gone, parked or missing
    python3 -I worker/graph_q.py owner            open items that need the owner or wait on the owner, with why
    python3 -I worker/graph_q.py focus ID         typed links around a node (--hops N); Record.graph() is the whole projection
    python3 -I worker/graph_q.py conform          recorded (from, outcome, to) against transitions.py (--since/--until ISO)
    python3 -I worker/graph_q.py outward          items and runs by a versioned outward/inward HYPOTHESIS from planned paths
  options: --repo .  --queue-ref origin/pilot/lgn-20261115 | --queue-file PATH  --max-bytes 2048

Zero model calls; the record is the only source (queue.json and audit/findings/register.jsonl on the queue branch, the
Python files of --repo for imports). Why: P21's timing test answered 5/5 system questions from a graph in 8 actions
against 3/5 in 18 from the table (audit/2026-11-17/web/TIMING-RESULT-2.md on the pilot branch); agents start from
`shift_brief.py` and need the next step to be as small.
"""
import argparse, ast, collections, hashlib, json, os, subprocess, sys, warnings

QUEUE = "audit/2026-11-17/queue.json"
REGISTER = "audit/findings/register.jsonl"
DEFAULT_MAX_BYTES = 2048   # same cap as shift_brief.py (2026-12-07 audit: ~500 tokens per answer)
STDLIB = set(getattr(sys, "stdlib_module_names", ()))
SKIP_DIRS = {".git", "node_modules", "__pycache__", ".venv", "venv"}
LIVE = lambda s: s not in ("done", "parked")
LINKS = ("blocked_by", "parent", "split_from", "generated_from", "informs")   # item -> item, as the item records them
# Which items serve an outside problem: a HYPOTHESIS from planned paths, not ground truth (GPT #291). Purpose can differ
# from the paths (a runner fix may unblock an outside experiment), so the label is versioned, "mixed" and "unknown" are
# kept, and a disagreement with the item's parent is reported. Prefixes: the Dec 12-26 overhead study's classify.py.
OUTWARD = {"version": "touch-paths-v3 (prefixes from the overhead study 2026-12-26; v2: a bare folder matches; v3: branch notes are not paths)",
           "outward": ("experiments/q54_", "transfer/", "experiments/minif2f", "runner/candidates/"),
           "research": ("research/cards/",)}
ANNOTATE = frozenset({"note"})   # an outcome that records something and moves nothing


def touch_key(t):
    """A `touches` entry as a path: drop a "(note)" suffix and a "branch:" / "router-runs:" prefix (review 2026-12-11)."""
    return t.split(" (")[0].split(":", 1)[-1].strip().rstrip("/")


def touch_parts(t):
    """A touch as ("note", text) or ("path", namespace or None, path). A branch note is recognised first (GPT #299):
    "branch: transfer/test" or "branch: v1.2" names a branch, not a planned path; so does any "x y: ..." free text."""
    head = str(t).split(" (")[0].strip()
    ns, sep, rest = head.partition(":")
    ns = ns.strip() if sep else None
    if ns and (ns.lower() == "branch" or " " in ns or not any(c in rest for c in "/.")):
        return ("note", head)
    return ("path", ns, touch_key(t))


def touch_node_key(t):
    """The path key a touch writes, branch kept ("router-runs:experiments/x"), or None for a note (GPT #299)."""
    part = touch_parts(t)
    return None if part[0] == "note" else (f"{part[1]}:{part[2]}" if part[1] else part[2])


def path_id(ns, key):
    return f"path:{ns}:{key}" if ns else f"path:{key}"


WEAK = frozenset({"same_path_as"})   # links focus does not follow unless asked: the same path on another branch


def more(xs, n):
    return ", ".join(xs[:n]) + (f" (+{len(xs) - n} more)" if len(xs) > n else "")


def _show(repo, ref, path):
    r = subprocess.run(["git", "-C", repo, "show", f"{ref}:{path}"], capture_output=True, text=True)
    return r.stdout if r.returncode == 0 else None


def load(repo, queue_ref=None, queue_file=None, register=None):
    """(queue dict, findings list). Findings: --register, else next to the queue (same ref, or ../../findings beside a file)."""
    if queue_ref and queue_ref.startswith("-"):
        sys.exit("a ref may not start with '-'")
    if queue_file:
        q = json.load(open(queue_file, encoding="utf-8"))
        reg = register or os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(queue_file))), "findings", "register.jsonl")
        text = open(reg, encoding="utf-8").read() if os.path.exists(reg) else None
    else:
        raw = _show(repo, queue_ref, QUEUE)
        if raw is None:
            sys.exit(f"no {QUEUE} at {queue_ref} (git fetch origin +refs/heads/pilot/lgn-20261115:refs/remotes/origin/pilot/lgn-20261115)")
        q = json.loads(raw)
        text = open(register, encoding="utf-8").read() if register else _show(repo, queue_ref, REGISTER)
    if text is None:   # say so: "0 findings" must mean none, not "not found" (review 2026-12-11)
        print("warning: no findings register found; finding answers are empty", file=sys.stderr)
        text = ""
    findings = [json.loads(l) for l in text.splitlines() if l.strip()]
    return q, findings


def _module_of(path):
    return path[:-3].replace(os.sep, ".").replace("/", ".")


def imports(repo):
    """{file: set(files it imports)} for the repo's Python files, resolved to files that exist (ast; nothing runs)."""
    files = []
    for root, dirs, names in os.walk(repo):
        dirs[:] = [d for d in dirs if d not in SKIP_DIRS]
        files += [os.path.relpath(os.path.join(root, n), repo) for n in names if n.endswith(".py")]
    files = [f.replace(os.sep, "/") for f in files]
    by_mod, by_name = {}, collections.defaultdict(set)
    for f in files:
        by_mod[_module_of(f)] = f
        by_name[os.path.basename(f)[:-3]].add(f)
    out = {}
    for f in files:
        try:
            with warnings.catch_warnings():   # other files' invalid escapes are theirs to fix, not this answer's noise
                warnings.simplefilter("ignore")
                tree = ast.parse(open(os.path.join(repo, f), encoding="utf-8", errors="replace").read())
        except (SyntaxError, ValueError):
            continue
        here, deps = os.path.dirname(f), set()
        for n in ast.walk(tree):
            mods = [a.name for a in n.names] if isinstance(n, ast.Import) else \
                   [n.module] if isinstance(n, ast.ImportFrom) and n.module else []
            for m in mods:
                if m in by_mod:
                    deps.add(by_mod[m])
                else:   # sibling import (scripts here put their own folder on sys.path, e.g. `import queue_ops as Q`)
                    top = m.split(".")[0]
                    sib = f"{here}/{top}.py" if here else f"{top}.py"
                    if sib in by_name.get(top, ()):
                        deps.add(sib)
                    elif len(by_name.get(top, ())) == 1 and top not in STDLIB:   # another folder put on sys.path
                        deps.add(next(iter(by_name[top])))   # (fabric/mcp/forge_mcp.py -> worker/queue_ops.py, test 2026-12-11)
        deps.discard(f)
        out[f] = deps
    return out


class Record:
    def __init__(self, q, findings, imp=None):
        self.q = q
        self.items = {i["id"]: i for i in q["items"]}
        self.findings = {f["id"]: f for f in findings}
        self.imp = imp or {}
        self.blocks = collections.defaultdict(list)     # blocker -> items waiting on it
        self.children = collections.defaultdict(list)
        self.informed_by = collections.defaultdict(list)
        self.writers = collections.defaultdict(list)    # touched path ("ns:path" on another branch) -> items
        self.notes = collections.defaultdict(list)      # "branch: x" and other touch notes -> items
        self.carried = collections.defaultdict(list)    # finding id -> items
        for i in self.items.values():
            for b in i.get("blocked_by") or []:
                self.blocks[b].append(i["id"])
            for k in ("parent", "split_from", "generated_from"):   # lineage: 8 parent, 188 split_from, 119 generated_from (2026-12-11)
                if isinstance(i.get(k), str) and i[k]:
                    self.children[i[k]].append(i["id"])
            for b in i.get("informs") or []:   # P21 round 2: the table arm missed informs links (TIMING-RESULT-2.md)
                self.informed_by[b].append(i["id"])
            for t in i.get("touches") or []:   # another branch's path is not main's, and a branch note is no path
                k = touch_node_key(t)
                (self.writers[k] if k else self.notes[touch_parts(t)[1]]).append(i["id"])
        for f in self.findings.values():
            for c in f.get("queue") or []:
                self.carried[f["id"]].append(c.split(" ")[0])
        self.imported_by = collections.defaultdict(set)
        for a, deps in self.imp.items():
            for d in deps:
                self.imported_by[d].add(a)

    def tag(self, x):
        i = self.items.get(x)
        return f"{x}[{i['status']}]" if i else f"{x}[missing]"

    def item(self, x):
        i = self.items.get(x)
        if not i:
            return [f"{x}: not in the queue"]
        runs = i.get("runs") or []
        last = runs[-1] if runs else None
        out = [f"{x} [{i['status']}] {i.get('kind', '')}/{i.get('needs', '')} value={i.get('value', '')}: {i['title']}"]
        if i.get("blocked_by"):
            out.append("waits on: " + ", ".join(self.tag(b) for b in i["blocked_by"]))
        if self.blocks.get(x):
            out.append("waited on by: " + ", ".join(self.tag(b) for b in self.blocks[x]))
        for k in ("parent", "split_from", "generated_from"):
            if isinstance(i.get(k), str) and i[k]:
                out.append(f"{k.replace('_', ' ')}: " + self.tag(i[k]))
        if i.get("informs"):
            out.append("informs: " + more([self.tag(b) for b in i["informs"]], 12))
        if self.informed_by.get(x):
            out.append("informed by: " + more([self.tag(b) for b in self.informed_by[x]], 12))
        if self.children.get(x):
            out.append(f"children ({len(self.children[x])}): " + more([self.tag(c) for c in self.children[x]], 12))
        if i.get("touches"):
            out.append("writes: " + more(i["touches"], 8))
        fs = [f for f, cs in self.carried.items() if x in cs]
        if fs:
            out.append("carries findings: " + more(fs, 8))
        if last:
            out.append(f"last run: {last.get('at', '?')} {last.get('worker', '?')} {last.get('outcome', '?')}: "
                       f"{str(last.get('result', ''))[:200]}")
        out.append("next: " + (i.get("next") or "")[:400])
        return out

    def why(self, x, seen=None, depth=0):
        if x not in self.items:
            return [f"{x}: not in the queue"]
        seen = seen if seen is not None else set()
        out = [] if depth else [self.tag(x) + ": " + self.items[x]["title"][:120]]
        for b in self.items[x].get("blocked_by") or []:
            pad = "  " * (depth + 1)
            bi = self.items.get(b)
            if not bi:
                out.append(f"{pad}{b}: MISSING (named as a blocker, not in the queue)")
            elif bi["status"] == "parked":
                out.append(f"{pad}{self.tag(b)}: DEAD (parked; {str((bi.get('runs') or [{}])[-1].get('result', ''))[:100]})")
            elif bi["status"] == "done":
                out.append(f"{pad}{self.tag(b)}: done (this link no longer holds the item back)")
            else:
                out.append(f"{pad}{self.tag(b)}: {bi['title'][:100]}")
                if b not in seen:
                    seen.add(b)
                    out += self.why(b, seen, depth + 1)
        if not depth and len(out) == 1:
            out.append("  no blockers: status " + self.items[x]["status"])
        return out

    def file(self, p):
        p = p.rstrip("/")
        hit = lambda k: k == p or k.startswith(p + "/")
        out = []
        live = lambda ids: sorted({i for i in ids if LIVE(self.items[i]["status"])})
        w = live(i for k, ids in self.writers.items() if hit(k) for i in ids)
        up = [i for i in live(i for k, ids in self.writers.items() if k and p.startswith(k + "/") for i in ids) if i not in w]
        out.append(f"open items that write {p}: " + (more([self.tag(i) for i in w], 20) or "none"))
        other = live(i for k, ids in self.writers.items() if ":" in k and hit(k.split(":", 1)[1]) for i in ids)
        if other:   # the same path on another branch (GPT #299: kept apart, still shown)
            out.append("open items that write it on another branch: " + more([self.tag(i) for i in other], 12))
        noted = live(i for k, ids in self.notes.items() if p in k for i in ids)
        if noted:
            out.append("open items with a note naming it (a branch, not a path): " + more([self.tag(i) for i in noted], 12))
        if up:   # they name a folder that holds it: they may write it, they do not say so (review 2026-12-11)
            out.append("open items that write a folder holding it: " + more([self.tag(i) for i in up], 12))
        fs = [f for f in self.findings.values() if f.get("status") == "open" and hit(f.get("file", ""))]
        out.append(f"open findings in it ({len(fs)}): " + "; ".join(f"{f['id']} {f.get('severity', '?')}: {f.get('claim', '')[:90]}"
                                                               for f in fs[:6]) + (f" (+{len(fs) - 6} more)" if len(fs) > 6 else ""))
        files = [f for f in self.imp if hit(f)]
        if len(files) == 1:
            f = files[0]
            out.append("imports: " + (", ".join(sorted(self.imp[f])) or "none in the repo"))
            users = sorted(self.imported_by.get(f, ()))
            tests = [u for u in users if os.path.basename(u).startswith("test_")]
            rest = [u for u in users if u not in tests]
            out.append(f"imported by ({len(rest)}): " + (more(rest, 15) or "nothing"))
            out.append("tests that import it: " + (", ".join(tests) or "none"))
        elif files:
            out.append(f"{len(files)} Python files under it; ask one file for its imports")
        return out

    def finding(self, fid):
        f = self.findings.get(fid)
        if not f:
            return [f"{fid}: not in the register"]
        return [f"{fid} [{f.get('status')}] {f.get('severity', '?')} {f.get('file', '')}: {f.get('claim', '')[:300]}",
                "carried by: " + (", ".join(self.tag(c) for c in self.carried.get(fid, [])) or "nothing (not queued)")]

    def tree(self, x, depth=0, seen=None):
        seen = seen if seen is not None else set()
        out = []
        for c in self.children.get(x, []):
            if c in seen:
                continue
            seen.add(c)
            out.append("  " * depth + self.tag(c) + " " + self.items[c]["title"][:90])
            out += self.tree(c, depth + 1, seen)
        return out if (out or depth) else [f"{x}: no children"]

    def neighbours(self, n):
        if n.startswith("file:"):
            p = n[5:]
            ns = [i for i in self.writers.get(p, [])] + ["finding:" + f["id"] for f in self.findings.values() if f.get("file") == p]
            ns += ["file:" + d for d in self.imp.get(p, ())] + ["file:" + d for d in self.imported_by.get(p, ())]
            return ns
        if n.startswith("finding:"):
            f = self.findings.get(n[8:]) or {}
            return self.carried.get(n[8:], []) + (["file:" + f["file"]] if f.get("file") else [])
        i = self.items.get(n)
        if not i:
            return []
        ns = list(i.get("blocked_by") or []) + self.blocks.get(n, []) + self.children.get(n, [])
        ns += [i[k] for k in ("parent", "split_from", "generated_from") if isinstance(i.get(k), str) and i[k]]
        ns += list(i.get("informs") or []) + self.informed_by.get(n, [])
        ns += ["file:" + k for k in filter(None, map(touch_node_key, i.get("touches") or []))]
        ns += ["finding:" + f for f, cs in self.carried.items() if n in cs]
        return ns

    def node(self, x):
        """An argument as a node id: items and findings by id, anything else as a file path."""
        if x in self.items or x.startswith(("file:", "finding:")):
            return x
        if x in self.findings:
            return "finding:" + x
        return "file:" + x.rstrip("/")

    def path(self, a, b, limit=8):
        a, b = self.node(a), self.node(b)
        prev, frontier = {a: None}, [a]
        for _ in range(limit):
            nxt = []
            for n in frontier:
                for m in self.neighbours(n):
                    if m not in prev:
                        prev[m] = n
                        if m == b:
                            chain = [m]
                            while prev[chain[-1]] is not None:
                                chain.append(prev[chain[-1]])
                            return [" -> ".join(self.tag(c) if c in self.items else c for c in reversed(chain))]
                        nxt.append(m)
            frontier = nxt
        return [f"no chain of {limit} links or fewer between {a} and {b}"]

    def orphans(self):
        out = []
        for i in self.items.values():
            if not LIVE(i["status"]):
                continue
            dead = [b for b in i.get("blocked_by") or [] if b not in self.items or self.items[b]["status"] == "parked"]
            if dead:
                out.append(f"{self.tag(i['id'])} waits on {', '.join(self.tag(b) for b in dead)}: {i['title'][:80]}")
        return out or ["no open item waits on a parked or missing blocker"]

    def owner(self):
        out = []
        for i in self.items.values():
            if not LIVE(i["status"]):
                continue
            why = "needs the owner" if i.get("needs") == "the owner" else \
                  "waiting on the owner" if i["status"] == "waiting on the owner" else None
            if why:
                out.append(f"{self.tag(i['id'])} {why}: {i['title'][:90]}")
        return out or ["nothing open needs or waits on the owner"]

    def graph(self):
        """One typed projection of the record for agents and the owner's view (P21; GPT #291). Each edge runs from the record
        that states it ("A blocked_by B" is written on A) and keeps the raw text. An item or finding node is "present"; an id
        named but in neither record is kind "ref", state "unresolved" (it could be either, or a typo); a path is "unchecked":
        nothing here checks a path against any code commit."""
        nodes, edges = {}, []

        def node(kind, key, state):
            n = nodes.setdefault(f"{kind}:{key}", {"id": f"{kind}:{key}", "kind": kind, "key": key, "state": state})
            if state == "present":
                n["state"] = "present"
            return n["id"]

        def ref(x):   # a named id: an item, else a finding, else unresolved (neither record has it)
            return node("item", x, "present") if x in self.items else node("finding", x, "present") \
                if x in self.findings else node("ref", x, "unresolved")

        for k, i in self.items.items():
            src = node("item", k, "present")
            nodes[src].update(status=i["status"], title=i.get("title", ""), work=i.get("kind"))
            for rel in LINKS:
                v = i.get(rel)
                for x in ([v] if isinstance(v, str) else v if isinstance(v, list) else []):
                    if isinstance(x, str) and x:
                        edges.append({"source": src, "relation": rel, "target": ref(x), "raw": x})
            for t in i.get("touches") or []:
                part = touch_parts(t)
                if part[0] == "note":   # a note, not a path: keep it raw
                    edges.append({"source": src, "relation": "touches", "raw": t, "target": node("ref", part[1], "unresolved")})
                    continue
                e = {"source": src, "relation": "touches", "raw": t, "target": path_id(part[1], part[2])}
                node("path", (part[1] + ":" if part[1] else "") + part[2], "unchecked")
                nodes[e["target"]].update(path=part[2], namespace=part[1])
                if part[1]:
                    e["namespace"] = part[1]   # e.g. router-runs: a branch, not main
                edges.append(e)
        for k, f in self.findings.items():
            src = node("finding", k, "present")
            nodes[src].update(status=f.get("status"), title=f.get("claim", ""))
            if f.get("file"):
                edges.append({"source": src, "relation": "located_in", "target": node("path", f["file"], "unchecked"),
                              "raw": f["file"]})
                nodes[edges[-1]["target"]].setdefault("path", f["file"])
            for c in f.get("queue") or []:
                edges.append({"source": src, "relation": "carried_by", "target": ref(str(c).split(" ")[0]), "raw": c})
        same = collections.defaultdict(list)   # one path on several branches: separate nodes, joined by a weak link
        for n in nodes.values():
            if n["kind"] == "path":
                same[n.get("path", n["key"])].append(n["id"])
        for ids in same.values():
            ids.sort()
            edges += [{"source": x, "relation": "same_path_as", "target": ids[0], "raw": None, "weak": True} for x in ids[1:]]
        return {"nodes": sorted(nodes.values(), key=lambda n: n["id"]), "edges": edges}

    def focus(self, nid, hops=1, limit=40, g=None, weak=False):
        """The edges within `hops` of one node, both directions, at most `limit` (a cut is said, not silent). Weak links
        (the same path on another branch) are shown but not followed unless weak=True. A bare path that exists on
        several branches is ambiguous, and says so."""
        g = g or self.graph()
        ids = {n["id"] for n in g["nodes"]}
        if nid not in ids and not nid.startswith(("item:", "finding:", "ref:", "path:")):   # an explicit id is taken as given
            part = touch_parts(nid)
            want = "item:" + nid if nid in self.items else "finding:" + nid if nid in self.findings else \
                "ref:" + nid if "ref:" + nid in ids else path_id(part[1], part[2]) if part[0] == "path" else "ref:" + part[1]
            if want.startswith("path:") and not part[1]:   # a bare path: main's node is only one of its branches
                alts = sorted(n["id"] for n in g["nodes"] if n["kind"] == "path" and n.get("path") == part[2])
                if len(alts) > 1:   # name one: "path:foo/bar.py" (main) or "branch-1:foo/bar.py" (GPT re-review of #856)
                    return {"focus": want, "found": False, "ambiguous": alts, "edges": [], "truncated": 0, "nodes": []}
                want = alts[0] if alts else want
            nid = want
        seen, frontier, keep, kept = {nid}, {nid}, [], set()
        for _ in range(hops):
            nxt = set()
            for k, e in enumerate(g["edges"]):
                if e["source"] in frontier or e["target"] in frontier:
                    if k not in kept:
                        kept.add(k)
                        keep.append(e)
                    if weak or e["relation"] not in WEAK:
                        nxt |= {e["source"], e["target"]} - seen
            seen |= nxt
            frontier = nxt
        by = {n["id"]: n for n in g["nodes"]}
        return {"focus": nid, "found": nid in by, "edges": keep[:limit], "truncated": max(0, len(keep) - limit),
                "nodes": [by[x] for x in sorted({e[k] for e in keep[:limit] for k in ("source", "target")} | {nid}) if x in by]}

    def focus_lines(self, nid, hops=1):
        f = self.focus(nid, hops, limit=60)
        if f.get("ambiguous"):
            return [f"{f['focus']}: on several branches; name one: " + ", ".join(f["ambiguous"])]
        if not f["found"]:
            return [f"{f['focus']}: not in the record"]
        st = {n["id"]: n["state"] if n["state"] != "present" else n.get("status") or "present" for n in f["nodes"]}
        out = [f"{f['focus']} [{st.get(f['focus'])}]: {len(f['edges']) + f['truncated']} links within {hops} hop(s)"]
        out += [f"{e['source']}[{st.get(e['source'])}] {e['relation']} {e['target']}[{st.get(e['target'])}]"
                + (f" (ns {e['namespace']})" if e.get("namespace") else "") for e in f["edges"]]
        return out + ([f"... {f['truncated']} more links cut"] if f["truncated"] else [])

    def conform(self, since=None, until=None, show=8):
        """Each recorded (from, outcome, to) checked against worker/transitions.py as it is NOW (GPT #291): the rules can
        postdate a run, so a mismatch is a candidate to check against the rule's history, not a bug. Consecutive failures
        are rebuilt from the item's earlier runs with queue_ops.failures, the same count the writer uses."""
        here = os.path.dirname(os.path.abspath(__file__))
        if here not in sys.path:
            sys.path.insert(0, here)
        import queue_ops, transitions as T
        rules = hashlib.sha256(json.dumps([sorted(map(list, T.TABLE.items())), T.MAX_FAILURES]).encode()).hexdigest()[:12]
        n, cands = collections.Counter(), []
        for i in self.items.values():
            runs = i.get("runs") or []
            for k, r in enumerate(runs):
                at = str(r.get("at") or "")
                if (since or until) and not at or (since and at < since) or (until and at >= until):
                    continue
                f, o, t = r.get("from"), r.get("outcome"), r.get("to")
                if not (f and o and t):
                    n["incomplete (no from, outcome or to)"] += 1
                    continue
                if o in ANNOTATE:
                    n["annotation (" + o + ")"] += 1
                    continue
                try:
                    want = T.next_status(f, o, queue_ops.failures({"runs": runs[:k + 1]}))
                except T.NotAllowed:
                    want = None
                if want == t:
                    n["conforms, stays (" + o + ")" if f == t else "conforms, moves"] += 1
                    continue
                n["no rule for (from, outcome)" if want is None else "rule gives another status"] += 1
                cands.append(f"{i['id']} run {k + 1} {at[:16]}: {f} + {o} -> {t} (rules: {want or 'none'})")
        out = [f"rules: current transitions.TABLE hash {rules} + next_status/queue_ops.failures as checked out (may postdate "
               f"older runs); window (UTC, as recorded): {since or 'start'} to {until or 'now'}"]
        out += [f"{v} {k}" for k, v in sorted(n.items(), key=lambda kv: -kv[1])]
        return out + ([f"candidates to check ({len(cands)}):"] + cands[:show] + ([f"(+{len(cands) - show} more)"] if len(cands) > show else []) if cands else [])

    def outward_label(self, i):
        keys = [p[2] + "/" for p in map(touch_parts, i.get("touches") or []) if p[0] == "path"]   # notes are not paths (v3);
        # touch_key drops a folder's "/", so it is put back (v1 missed "transfer/")
        ext = [k.startswith(OUTWARD["outward"]) for k in keys]
        rest = [k for k, e in zip(keys, ext) if not e and not k.startswith(OUTWARD["research"])]
        if not keys:
            return "unknown"
        return "outward" if all(ext) else "mixed" if any(ext) else "inward" if rest else "research"

    def outward(self, since=None, until=None, show=5):
        lab = {k: self.outward_label(i) for k, i in self.items.items()}
        by_status, work = collections.defaultdict(collections.Counter), collections.Counter()
        landed, closed = collections.Counter(), collections.Counter()
        for k, i in self.items.items():
            by_status[lab[k]][i["status"]] += 1
            for r in i.get("runs") or []:
                at = str(r.get("at") or "")
                if (since or until) and not at or (since and at < since) or (until and at >= until) \
                        or r.get("outcome") in ("claim", *ANNOTATE):
                    continue
                work[lab[k]] += 1
                landed[lab[k]] += r.get("outcome") in ("merged", "solved", "verdict", "confirm")
                closed[lab[k]] += r.get("outcome") == "decide_done"
        odd = []
        for k, i in self.items.items():
            p = next((i[x] for x in ("parent", "split_from", "generated_from") if isinstance(i.get(x), str) and i[x] in self.items), None)
            if p and "unknown" not in (lab[k], lab[p]) and lab[k] != lab[p] and {lab[k], lab[p]} & {"outward", "mixed"}:
                odd.append((k, p))
        out = [f"rule: {OUTWARD['version']} (a hypothesis from planned paths; purpose can differ); window: {since or 'start'} to {until or 'now'}"]
        for l in ("outward", "mixed", "research", "inward", "unknown"):
            if by_status[l] or work[l]:
                st = ", ".join(f"{v} {s}" for s, v in by_status[l].most_common(4))
                out.append(f"{l}: items {sum(by_status[l].values())} all time ({st}); events in window {work[l]} (claims and notes left out): landed {landed[l]} "
                           f"(merged/solved/verdict/confirm), closed by decision {closed[l]} (decide_done)")
        out.append(f"outward/mixed label differs from the parent's ({len(odd)}): " + (more([f"{k}={lab[k]} vs {p}={lab[p]}" for k, p in odd], show) or "none"))
        return out + ["outcomes, not verified results: check a sample by hand before relying on a share"]

    def spine(self, repo=None):
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        if root not in sys.path:
            sys.path.insert(0, root)
        from worker import spine as S
        calls = S.load_calls(repo) if repo else []
        return S.format_brief(S.audit(self.q, calls, repo=repo), max_bytes=2048).splitlines()


def cap(lines, n):
    """Join lines into at most n bytes; a cut is said, never silent (an over-long line is cut, not dropped)."""
    out, used = [], 0
    for k, l in enumerate(lines):
        trailer = f"... ({len(lines) - k} more lines; narrow the question)"
        room = n - used - len(trailer.encode()) - 2
        if len(l.encode()) + 1 > room:
            if room > 40 and not out:   # the first line alone is too long: keep its head
                out.append(l.encode()[:room - 4].decode(errors="ignore") + " ...")
                trailer = f"... ({len(lines) - k - 1} more lines; narrow the question)" if k + 1 < len(lines) else ""
            if trailer:
                out.append(trailer)
            break
        out.append(l)
        used += len(l.encode()) + 1
    return "\n".join(out)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=["item", "why", "file", "finding", "tree", "path", "orphans", "owner", "spine", "focus", "conform", "outward"])
    ap.add_argument("args", nargs="*")
    ap.add_argument("--repo", default=".")
    ap.add_argument("--queue-ref", default="origin/pilot/lgn-20261115")
    ap.add_argument("--queue-file")
    ap.add_argument("--register", help="findings register.jsonl (default: next to the queue)")
    ap.add_argument("--max-bytes", type=int, default=DEFAULT_MAX_BYTES)
    ap.add_argument("--since", help="conform/outward: runs at or after this UTC time, as recorded (2026-12-19 or 2026-12-19T08:00:00Z)")
    ap.add_argument("--until", help="conform/outward: runs before this UTC time, as recorded")
    ap.add_argument("--hops", type=int, default=1, help="focus: links out from the node")
    a = ap.parse_args(argv)
    need = {"item": 1, "why": 1, "file": 1, "finding": 1, "tree": 1, "path": 2,
            "orphans": 0, "owner": 0, "spine": 0, "focus": 1, "conform": 0, "outward": 0}[a.cmd]
    if len(a.args) != need:
        ap.error(f"{a.cmd} takes {need} argument(s)")
    q, findings = load(a.repo, a.queue_ref, a.queue_file, a.register)
    r = Record(q, findings, imports(a.repo) if a.cmd in ("file", "path") else None)
    fn = {"item": r.item, "why": r.why, "file": r.file, "finding": r.finding, "tree": r.tree, "path": r.path,
          "orphans": r.orphans, "owner": r.owner,
          "spine": lambda: r.spine(repo=os.path.abspath(a.repo)), "focus": lambda x: r.focus_lines(x, a.hops),
          "conform": lambda: r.conform(a.since, a.until), "outward": lambda: r.outward(a.since, a.until)}[a.cmd]
    print(cap(fn(*a.args), a.max_bytes))


if __name__ == "__main__":
    main()
