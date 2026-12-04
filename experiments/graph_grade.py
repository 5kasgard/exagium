"""P35 step 2: score three graph tools against script-computed truth, on the record (set A) and on code (set B).

Tools, each run as it ships, read by one fixed reader per tool:
  v0        P21's web (audit/2026-11-17/web/build.py on pilot): its embedded nodes and edges.
  view      audit/2026-11-17/graph_view.py (PR #237) on pilot's QUEUE.md: path -> items.
  graphify  graphifyy==0.9.125, `graphify extract --code-only` with GRAPHIFY_BACKEND=none (no model, no key), over a
            copy of the repo with pilot's queue.json and the findings register added.
Truth: set A from experiments/graph_truth.py (PR #321); set B from Python's own ast module (never tree-sitter).
"""
import ast, json, os, shutil, subprocess, sys, tempfile, warnings

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import graph_truth as GT  # noqa: E402

GRAPHIFY = "graphifyy==0.9.125"
LIVE_OUT = GT.LIVE_OUT

PLAN = ("Score three graph tools (v0 = P21's web; view = graph_view.py from #237; graphify = graphifyy 0.9.125 "
        "code-only, no model) on two fixed question sets. Set A: graph_truth.py's 10 record questions, answered from "
        "each tool's graph by a fixed reader; a tool scores a question only if its answer equals the truth exactly; a "
        "question whose node or edge kinds are absent from the tool's graph is scored 'not covered' (0). v0 is also "
        "run on a seeded copy of the queue (one live item blocked by a parked one, one live two-item cycle) because Q5 "
        "and Q7 are empty on real data, plus one link to a missing id for Q6), and scores Q5-Q7 only if right on both; view's "
        "table lists only cross-batch overlaps, so its Q8 is read after path_key and is expected partial; graphify in "
        "code-only mode is expected to draw no item nodes (recorded); graphify carries no status, so only Q1 (item "
        "nodes adjacent to P11, either direction) is read from it, the rest not covered. Set B: in-repo Python import edges, truth from ast with a fixed resolver "
        "(module path from the repo root, then the importing file's own folder, then folders the file adds with "
        "sys.path.insert/append, string literals joined from its folder, its parent or the root; then relative imports; "
        "imports and from-imports left unresolved that match a repo file name are counted and published; a set B score "
        "on truth without sys.path folders is published beside it, outside the rule); B1 importers "
        "of worker/transitions.py, B2 what worker/queue_ops.py imports, B3 files worker/code_job.py reaches at any "
        "depth, B4 F1 of the whole file-to-file edge set. Touches paths are compared by graph_truth.path_key; "
        "'branch:' entries count as paths. Rule, fixed before the run: invalid if any tool fails to run or produce a "
        "graph, or if the truth controls fail. Otherwise the verdict names, per set, the tool with the most exact "
        "answers (B4 counts as exact at F1 >= 0.95), cost (seconds) breaking ties; it holds if those winners match the "
        "forecast written here before the run: v0 wins set A, graphify wins set B; fails otherwise. The decision either "
        "way: the winner of each set becomes that record's extractor for P21's triples; no tool is adopted for a set "
        "it lost.")

FORECAST = {"A": "v0", "B": "graphify"}


# ---------- set B truth: ast ----------
def py_files(root):
    out = []
    for d, dirs, files in os.walk(root):
        dirs[:] = sorted(x for x in dirs if not x.startswith(".") and x not in ("node_modules", "graphify-out", "__pycache__"))
        out += [os.path.relpath(os.path.join(d, f), root).replace(os.sep, "/") for f in sorted(files) if f.endswith(".py")]
    return out


def path_dirs(tree, src, root):
    """Folders a file adds with sys.path.insert/append: the string literals in each call, joined in order from the
    file's folder, its parent and the repo root; existing folders only (rule fixed in PLAN)."""
    out = []
    for n in ast.walk(tree):
        f = getattr(n, "func", None)
        if isinstance(n, ast.Call) and isinstance(f, ast.Attribute) and f.attr in ("insert", "append") \
                and isinstance(f.value, ast.Attribute) and f.value.attr == "path":
            lits = [c.value for a in n.args for c in ast.walk(a) if isinstance(c, ast.Constant) and isinstance(c.value, str)]
            if not lits:
                continue
            here = os.path.dirname(src)
            for base in (here, os.path.dirname(here), ""):
                d = os.path.normpath(os.path.join(base, *lits)).replace(os.sep, "/")
                if not os.path.isabs(d) and not d.startswith("..") and os.path.isdir(os.path.join(root, d)):
                    out.append("" if d == "." else d)
    return out


def resolve(mod, src, root, files, level=0, extra=()):
    """Repo file a module name points at, or None. Order: repo root, the importer's own folder (the repo's
    sys.path.insert(dirname(__file__)) pattern), then folders the file adds to sys.path; relative imports by level."""
    parts = mod.split(".") if mod else []
    bases = []
    if level:
        b = os.path.dirname(src)
        for _ in range(level - 1):
            b = os.path.dirname(b)
        bases = [b]
    else:
        bases = ["", os.path.dirname(src)] + list(extra)
    for b in bases:
        p = "/".join([x for x in [b] + parts if x])
        for cand in (p + ".py", p + "/__init__.py"):
            if cand in files:
                return cand
    return None


def import_edges(root, unresolved=None, use_sys_path=True):
    files = set(py_files(root))
    stems = {os.path.basename(f)[:-3] for f in files}
    edges = set()
    for f in sorted(files):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                tree = ast.parse(open(os.path.join(root, f), encoding="utf-8", errors="replace").read())
        except SyntaxError:
            continue
        extra = path_dirs(tree, f, root) if use_sys_path else []
        for n in ast.walk(tree):
            targets = []
            if isinstance(n, ast.Import):
                targets = [resolve(a.name, f, root, files, 0, extra) for a in n.names]
                if unresolved is not None:
                    unresolved += [(f, a.name) for a, t in zip(n.names, targets) if not t and a.name.split(".")[0] in stems]
            elif isinstance(n, ast.ImportFrom):
                base = resolve(n.module or "", f, root, files, n.level, extra) if (n.module or n.level) else None
                subs = [resolve(((n.module + ".") if n.module else "") + a.name, f, root, files, n.level, extra) for a in n.names]
                targets = [t for t in subs if t] + [base]
                if unresolved is not None and not base and not any(subs) and (n.module or "").split(".")[0] in stems:
                    unresolved.append((f, n.module))
            for t in targets:
                if t and t != f:
                    edges.add((f, t))
    return edges


def code_triples(root):
    """Sorted (source_file, 'imports', target_file) triples for resolved repo-file import edges."""
    return sorted((src, "imports", dst) for src, dst in import_edges(root))


def set_b(edges):
    imp = lambda f: sorted(a for a, b in edges if b == f)
    out = lambda f: sorted(b for a, b in edges if a == f)
    seen, todo = set(), out("worker/code_job.py")
    while todo:
        x = todo.pop()
        if x not in seen:
            seen.add(x); todo += out(x)
    return {"B1": imp("worker/transitions.py"), "B2": out("worker/queue_ops.py"), "B3": sorted(seen - {"worker/code_job.py"})}


def f1(got, truth):
    got, truth = set(got), set(truth)
    if not got and not truth:
        return 1.0
    p = len(got & truth) / len(got) if got else 0.0
    r = len(got & truth) / len(truth) if truth else 0.0
    return round(2 * p * r / (p + r), 4) if p + r else 0.0


# ---------- set A readers ----------
def answers_from_items(items, register=None):
    """Truth's own answer function, applied to the item list a tool's graph describes."""
    return GT.answer({"items": items}, register or [])


def v0_items(data, q):
    """Rebuild items from v0's graph data only: status, needs and touches from the item node; blocked_by from 'needs'
    edges; informs from 'informs' edges (v0 drops links to ids not in the queue, which the seeded Q6 case tests)."""
    nodes = {n["id"]: n for n in data["nodes"] if n.get("type") == "item"}
    items = {k: dict(id=k, status=n.get("status"), blocked_by=[], informs=[], touches=list(n.get("touches") or []),
                     needs=n.get("needs")) for k, n in nodes.items()}
    for e in data["edges"]:
        if e["kind"] == "needs" and e["t"] in items:
            items[e["t"]]["blocked_by"].append(e["s"])
        elif e["kind"] == "informs" and e["s"] in items:
            items[e["s"]]["informs"].append(e["t"])
    return list(items.values())


def run_v0(py, pilot_dir, queue_path, commit, tmp):
    out = os.path.join(tmp, "v0.html")
    t = _now()
    r = subprocess.run([py, os.path.join(pilot_dir, "audit/2026-11-17/web/build.py"), queue_path, commit, out],
                       capture_output=True, text=True, timeout=600)
    if r.returncode:
        raise RuntimeError("v0 build failed: " + r.stderr[-400:])
    return _scan_json(open(out).read()), round(_now() - t, 3)


def _scan_json(html):
    dec = json.JSONDecoder()
    i = html.find('{"nodes"')
    return dec.raw_decode(html[i:])[0]


def run_view(pilot_dir, tmp):
    d = os.path.join(tmp, "view")
    os.makedirs(os.path.join(d, "audit/2026-11-17"))
    shutil.copy(os.path.join(pilot_dir, "audit/2026-11-17/QUEUE.md"), os.path.join(d, "audit/2026-11-17/QUEUE.md"))
    t = _now()
    r = subprocess.run([sys.executable, "-I", os.path.join(ROOT, "audit/2026-11-17/graph_view.py")], cwd=d,
                       capture_output=True, text=True, timeout=300)
    if r.returncode:
        raise RuntimeError("graph_view failed: " + (r.stderr or r.stdout)[-400:])
    return json.load(open(os.path.join(d, "audit/2026-11-17/graph_by_path.json"))), round(_now() - t, 3)


def run_graphify(venv_bin, pilot_dir, tmp):
    src = os.path.join(tmp, "corpus")
    shutil.copytree(ROOT, src, ignore=shutil.ignore_patterns(".git", "graphify-out", "__pycache__"))
    for p in ("audit/2026-11-17/queue.json", "audit/findings/register.jsonl"):
        os.makedirs(os.path.dirname(os.path.join(src, p)), exist_ok=True)
        shutil.copy(os.path.join(pilot_dir, p), os.path.join(src, p))
    out = os.path.join(tmp, "gout")
    env = dict(os.environ, GRAPHIFY_BACKEND="none")
    t = _now()
    r = subprocess.run([os.path.join(venv_bin, "graphify"), "extract", src, "--code-only", "--out", out],
                       capture_output=True, text=True, timeout=1800, env=env, cwd=tmp)
    secs = round(_now() - t, 3)
    gj = [os.path.join(d, f) for d, _, fs in os.walk(out) for f in fs if f == "graph.json"]
    if r.returncode or not gj:
        raise RuntimeError(f"graphify failed (exit {r.returncode}): " + (r.stderr or r.stdout)[-600:])
    return json.load(open(gj[0])), secs, src


def graphify_file_edges(g, root):
    """File-to-file import edges: an imports/imports_from link whose two ends carry different repo .py source files."""
    sf = {}
    for n in g.get("nodes", []):
        s = str(n.get("source_file") or "").replace("\\", "/")
        if s.startswith(root):
            s = os.path.relpath(s, root).replace(os.sep, "/")
        sf[n.get("id")] = s.removeprefix("./") if s else ""
    out = set()
    for e in g.get("links", g.get("edges", [])):
        if e.get("relation") in ("imports", "imports_from"):
            a, b = sf.get(e.get("source"), ""), sf.get(e.get("target"), "")
            if a.endswith(".py") and b.endswith(".py") and a != b:
                out.add((a, b))
    return out


def graphify_items(g, ids):
    """Set A from graphify: nodes whose label is exactly a queue id; any link between two such nodes counts as a
    dependency (graphify has no status, so live/done questions are not covered)."""
    lab = {n.get("id"): str(n.get("label", "")) for n in g.get("nodes", [])}
    item_nodes = {k: v for k, v in lab.items() if v in ids}
    links = [(item_nodes[e["source"]], item_nodes[e["target"]]) for e in g.get("links", g.get("edges", []))
             if e.get("source") in item_nodes and e.get("target") in item_nodes]
    return len(set(item_nodes.values())), links


# ---------- seeded copy ----------
def seeded(q):
    q = json.loads(json.dumps(q))
    base = dict(kind="fix", severity="minor", needs="free", cost=0, value="low", next="seeded control", refs=[], touches=[])
    q["items"] += [dict(base, id="ZZ1", title="seed parked", status="parked", blocked_by=[]),
                   dict(base, id="ZZ2", title="seed blocked by parked", status="open", blocked_by=["ZZ1", "ZZ9"]),
                   dict(base, id="ZZ3", title="seed cycle a", status="open", blocked_by=["ZZ4"]),
                   dict(base, id="ZZ4", title="seed cycle b", status="open", blocked_by=["ZZ3"])]
    return q


def score_a(got, truth, covered):
    res = {}
    for k in GT.QUESTIONS:
        if k not in covered:
            res[k] = "not covered"
        else:
            g, t = got.get(k), truth.get(k)
            res[k] = "right" if (sorted(g) == sorted(t) if k == "Q7" else g == t) else "wrong"
    return res


def _now():
    import time
    return time.monotonic()


def run():
    q, reg, sha = GT.load()
    truth = GT.answer(q, reg)
    ctl = GT.controls(q, truth)
    tmp = tempfile.mkdtemp(prefix="graph_grade_")
    pilot = os.path.join(tmp, "pilot")
    subprocess.run(["git", "worktree", "add", "-f", "--detach", pilot, sha], cwd=ROOT, capture_output=True, check=True)
    venv = os.path.join(tmp, "venv")
    subprocess.run([sys.executable, "-m", "venv", venv], check=True)
    vb = os.path.join(venv, "bin")
    pip = subprocess.run([os.path.join(vb, "pip"), "install", "-q", "networkx", GRAPHIFY], capture_output=True, text=True, timeout=900)
    if pip.returncode:
        return {"error": "install failed: " + pip.stderr[-400:], "pilot_commit": sha}
    py = os.path.join(vb, "python")
    out = {"pilot_commit": sha, "truth_controls": ctl, "truth_A": truth}
    # v0, real and seeded
    data, secs = run_v0(py, pilot, os.path.join(pilot, "audit/2026-11-17/queue.json"), sha, tmp)
    covered_v0 = {f"Q{i}" for i in range(1, 9)}   # v0 draws no register: Q9, Q10 not covered
    out["v0"] = {"seconds": secs, "A": score_a(answers_from_items(v0_items(data, q)), truth, covered_v0)}
    sq = seeded(q)
    sp = os.path.join(tmp, "seeded.json"); json.dump(sq, open(sp, "w"))
    sdata, _ = run_v0(py, pilot, sp, sha, tmp)
    st = GT.answer(sq, reg); sg = answers_from_items(v0_items(sdata, sq))
    seeded_ok = {"Q5": sg["Q5"] == st["Q5"] and "ZZ2" in st["Q5"], "Q7": sorted(sg["Q7"]) == sorted(st["Q7"]) and bool(st["Q7"]),
                 "Q6": sg["Q6"] == st["Q6"] and bool(st["Q6"])}
    out["v0"]["seeded"] = seeded_ok
    for k, ok in seeded_ok.items():   # right only if right on the real queue and on the seeded copy
        if out["v0"]["A"][k] == "right" and not ok:
            out["v0"]["A"][k] = "wrong"
    # view: path -> items, only Q8 is answerable
    vd, vsecs = run_view(pilot, tmp)
    live = {i["id"] for i in q["items"] if i["status"] not in LIVE_OUT}
    vq8 = {}
    for p, v in vd.get("by_path", {}).items():
        if p.strip("-"):
            vq8.setdefault(GT.path_key(p), set()).update(set(v) & live)
    vq8 = {p: sorted(v) for p, v in sorted(vq8.items()) if len(v) > 1}
    out["view"] = {"seconds": vsecs, "A": score_a({"Q8": vq8}, truth, {"Q8"})}
    # graphify
    g, gsecs, corpus = run_graphify(vb, pilot, tmp)
    n_items, links = graphify_items(g, {i["id"] for i in q["items"]})
    q1 = sorted(({b for a, b in links if a == "P11"} | {a for a, b in links if b == "P11"}) - {"P11"})
    out["graphify"] = {"seconds": gsecs, "nodes": len(g.get("nodes", [])), "links": len(g.get("links", g.get("edges", []))),
                       "item_nodes": n_items, "item_links": len(links),
                       "A": score_a({"Q1": q1}, truth, {"Q1"} if n_items else set())}   # no status field: only Q1 is readable
    unres = []
    tb_edges = import_edges(corpus, unres)
    gb_edges = graphify_file_edges(g, corpus)
    tB, gB = set_b(tb_edges), set_b(gb_edges)
    out["truth_B"] = dict(tB, edges=len(tb_edges), unresolved_local=len(unres), unresolved_sample=unres[:15])
    out["graphify"]["B"] = {k: "right" if gB[k] == tB[k] else "wrong" for k in tB}
    out["graphify"]["B"]["B4_f1"] = f1(gb_edges, tb_edges)
    out["graphify"]["B_edges"] = len(gb_edges)
    plain = import_edges(corpus, None, use_sys_path=False)   # informational, not in the rule: truth without sys.path folders
    pB = set_b(plain)
    out["graphify"]["B_without_sys_path"] = dict({k: "right" if gB[k] == pB[k] else "wrong" for k in pB}, B4_f1=f1(gb_edges, plain), edges=len(plain))
    for t in ("v0", "view"):
        out[t]["B"] = {k: "not covered" for k in ("B1", "B2", "B3")}
        out[t]["B"]["B4_f1"] = 0.0
    subprocess.run(["git", "worktree", "remove", "-f", pilot], cwd=ROOT, capture_output=True)
    return out


def winner(r, s):
    def exact(t):
        if s == "A":
            return sum(v == "right" for v in r[t]["A"].values())
        b = r[t]["B"]
        return sum(b[k] == "right" for k in ("B1", "B2", "B3")) + (b["B4_f1"] >= 0.95)
    return sorted(("v0", "view", "graphify"), key=lambda t: (-exact(t), r[t]["seconds"]))[0], {t: exact(t) for t in ("v0", "view", "graphify")}


def rule(r):
    if r.get("error") or r.get("truth_controls"):
        return {"verdict": "invalid", "why": r.get("error") or f"truth controls: {r['truth_controls']}"}
    for t in ("v0", "view", "graphify"):
        if t not in r:
            return {"verdict": "invalid", "why": f"{t} did not run"}
    wa, ea = winner(r, "A"); wb, eb = winner(r, "B")
    ok = wa == FORECAST["A"] and wb == FORECAST["B"]
    return {"verdict": "holds" if ok else "fails",
            "why": f"set A winner {wa} {ea}; set B winner {wb} {eb}; forecast {FORECAST}; v0 seeded {r['v0'].get('seeded')}"}
