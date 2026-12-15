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
  options: --repo .  --queue-ref origin/pilot/lgn-20261115 | --queue-file PATH  --max-bytes 2048

Zero model calls; the record is the only source (queue.json and audit/findings/register.jsonl on the queue branch, the
Python files of --repo for imports). Why: P21's timing test answered 5/5 system questions from a graph in 8 actions
against 3/5 in 18 from the table (audit/2026-11-17/web/TIMING-RESULT-2.md on the pilot branch); agents start from
`shift_brief.py` and need the next step to be as small.
"""
import argparse, ast, collections, json, os, subprocess, sys, warnings

QUEUE = "audit/2026-11-17/queue.json"
REGISTER = "audit/findings/register.jsonl"
DEFAULT_MAX_BYTES = 2048   # same cap as shift_brief.py (2026-12-07 audit: ~500 tokens per answer)
STDLIB = set(getattr(sys, "stdlib_module_names", ()))
SKIP_DIRS = {".git", "node_modules", "__pycache__", ".venv", "venv"}
LIVE = lambda s: s not in ("done", "parked")


def touch_key(t):
    """A `touches` entry as a path: drop a "(note)" suffix and a "branch:" / "router-runs:" prefix (review 2026-12-11)."""
    return t.split(" (")[0].split(":", 1)[-1].strip().rstrip("/")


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
        self.writers = collections.defaultdict(list)    # touched path -> items
        self.carried = collections.defaultdict(list)    # finding id -> items
        for i in self.items.values():
            for b in i.get("blocked_by") or []:
                self.blocks[b].append(i["id"])
            for k in ("parent", "split_from", "generated_from"):   # lineage: 8 parent, 188 split_from, 119 generated_from (2026-12-11)
                if isinstance(i.get(k), str) and i[k]:
                    self.children[i[k]].append(i["id"])
            for b in i.get("informs") or []:   # P21 round 2: the table arm missed informs links (TIMING-RESULT-2.md)
                self.informed_by[b].append(i["id"])
            for t in i.get("touches") or []:
                self.writers[touch_key(t)].append(i["id"])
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
        ns += ["file:" + touch_key(t) for t in i.get("touches") or []]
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
    ap.add_argument("cmd", choices=["item", "why", "file", "finding", "tree", "path", "orphans", "owner", "spine"])
    ap.add_argument("args", nargs="*")
    ap.add_argument("--repo", default=".")
    ap.add_argument("--queue-ref", default="origin/pilot/lgn-20261115")
    ap.add_argument("--queue-file")
    ap.add_argument("--register", help="findings register.jsonl (default: next to the queue)")
    ap.add_argument("--max-bytes", type=int, default=DEFAULT_MAX_BYTES)
    a = ap.parse_args(argv)
    need = {"item": 1, "why": 1, "file": 1, "finding": 1, "tree": 1, "path": 2,
            "orphans": 0, "owner": 0, "spine": 0}[a.cmd]
    if len(a.args) != need:
        ap.error(f"{a.cmd} takes {need} argument(s)")
    q, findings = load(a.repo, a.queue_ref, a.queue_file, a.register)
    r = Record(q, findings, imports(a.repo) if a.cmd in ("file", "path") else None)
    fn = {"item": r.item, "why": r.why, "file": r.file, "finding": r.finding, "tree": r.tree, "path": r.path,
          "orphans": r.orphans, "owner": r.owner,
          "spine": lambda: r.spine(repo=os.path.abspath(a.repo))}[a.cmd]
    print(cap(fn(*a.args), a.max_bytes))


if __name__ == "__main__":
    main()
