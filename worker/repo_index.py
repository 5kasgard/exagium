#!/usr/bin/env python3
"""The repository by its parts, by script: every Python module's purpose line, its functions and classes with their
approximate signatures (names only) and first docstring lines, its imports of other repo modules, and syntactic test-import references (not coverage).
Retrieval picks the parts an item's text is about, so a job loads the slice it needs instead of a bare file list
(owner 2026-11-21: z-axis partitioning for context; measured that day: worker prompts had a median of 512 tokens and
the splitter saw only file names).

    python3 -I worker/repo_index.py REPO "item text" [K]   -> the K most relevant parts, as the prompt would show them
Nothing is executed: modules are read with ast."""
import ast, copy, hashlib, json, math, os, re, subprocess, sys

DIRS = ("worker", "router", "runner", "facts", "transfer", "record", "counter", "probe", "loop", "audit", "tasks", "experiments")
WORD = re.compile(r"[a-z][a-z0-9]{2,}")
STOP = set("the and for with that this from not are was were has have its into when then than each only any all one two "
           "new add use used make run runs def self return none true false import file files item items test tests".split())


def words(text):
    return [w for w in WORD.findall(text.lower().replace("_", " ")) if w not in STOP]


def method_parts(cls):
    """Public class interface, including construction/call, without evaluating defaults or annotations."""
    out = []
    for n in cls.body:
        if not isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        if n.name.startswith("_") and n.name not in ("__init__", "__call__"):
            continue
        a = n.args
        names = [x.arg for x in a.posonlyargs] + (["/"] if a.posonlyargs else []) + [x.arg for x in a.args]
        names += (["*" + a.vararg.arg] if a.vararg else ["*"] if a.kwonlyargs else [])
        names += [x.arg for x in a.kwonlyargs] + (["**" + a.kwarg.arg] if a.kwarg else [])
        out.append({"sig": f"def {cls.name}.{n.name}({', '.join(names)})",
                    "doc": (ast.get_docstring(n) or "").strip().split("\n")[0][:160], "line": n.lineno})
    return out


def import_refs(tree, path):
    """Lexical references only; a from-member may be an attribute rather than a submodule."""
    package = os.path.dirname(path).replace(os.sep, "/").split("/")
    package = [p for p in package if p]
    refs = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            refs.update((x.name, "qualified" if "." in x.name else "bare") for x in n.names)
        elif isinstance(n, ast.ImportFrom):
            if n.level:
                if n.level > len(package):
                    continue
                base = ".".join(package[:len(package) - n.level + 1] + ([n.module] if n.module else []))
                kind = "relative"
            else:
                base = n.module or ""
                kind = "qualified" if "." in base else "bare"
            if not base:
                continue
            refs.add((base, kind))
            refs.update((f"{base}.{x.name}", "relative-member" if n.level else "member")
                        for x in n.names if x.name != "*")
    return [{"name": name, "kind": kind} for name, kind in sorted(refs)]


def qualified_name(path):
    n = os.path.splitext(path)[0].replace(os.sep, ".").replace("/", ".")
    return n[:-9] if n.endswith(".__init__") else n

def module(repo, path):
    if os.path.islink(os.path.join(repo, path)):
        return None
    with open(os.path.join(repo, path), "rb") as f:
        raw = f.read()
    src = raw.decode("utf-8", errors="replace")
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return None
    doc = (ast.get_docstring(tree) or "").strip().split("\n")[0][:200]
    parts, imports = [], set()
    for n in tree.body:
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if isinstance(n, ast.ClassDef):
                sig = f"class {n.name}"
            else:
                a = n.args
                names = [x.arg for x in a.posonlyargs + a.args] + ([f"*{a.vararg.arg}"] if a.vararg else []) \
                    + [x.arg for x in a.kwonlyargs] + ([f"**{a.kwarg.arg}"] if a.kwarg else [])
                sig = f"def {n.name}({', '.join(names)})"
            d = (ast.get_docstring(n) or "").strip().split("\n")[0][:160]
            part = {"sig": sig, "doc": d, "line": n.lineno}
            if isinstance(n, ast.ClassDef):
                part["members"] = method_parts(n)
            parts.append(part)
        elif isinstance(n, ast.Import):
            imports.update(x.name.split(".")[0] for x in n.names)
        elif isinstance(n, ast.ImportFrom) and n.module:
            imports.add(n.module.split(".")[0])
    for n in ast.walk(tree):   # imports inside functions count too (the worker imports lazily)
        if isinstance(n, ast.Import):
            imports.update(x.name.split(".")[0] for x in n.names)
        elif isinstance(n, ast.ImportFrom) and n.module:
            imports.add(n.module.split(".")[0])
    return {"path": path, "doc": doc, "lines": src.count("\n"), "parts": parts, "imports": sorted(imports),
            "import_refs": import_refs(tree, path),
            "blob": hashlib.sha1(b"blob " + str(len(raw)).encode() + b"\0" + raw).hexdigest()}


def build(repo):
    mods = []
    for d in DIRS:
        for root, _, fs in os.walk(os.path.join(repo, d)):
            for f in sorted(fs):
                if f.endswith(".py"):
                    m = module(repo, os.path.relpath(os.path.join(root, f), repo))
                    if m:
                        mods.append(m)
    return link_test_imports(mods)


def link_test_imports(mods):
    """Resolve lexical test references within the provided parsed module population."""
    qualified = {}
    for m in mods:
        qualified.setdefault(qualified_name(m["path"]), []).append(m)
        m["test_imports"] = []
    # Attribute references are only candidate imports. Absolute syntax can
    # resolve from the repo root or a script/test directory on sys.path;
    # relative syntax has a lexical package base. Do not execute imports.
    for t in mods:
        if not os.path.basename(t["path"]).startswith("test_"):
            continue
        package = os.path.dirname(t["path"]).replace(os.sep, ".").replace("/", ".")
        for ref in t["import_refs"]:
            kind, name = ref["kind"], ref["name"]
            candidates = {m["path"]: (m, "absolute-bare" if kind == "bare" else kind)
                          for m in qualified.get(name, [])}
            if not kind.startswith("relative"):
                local_kind = "bare" if kind == "bare" else "local-" + kind
                for m in qualified.get(f"{package}.{name}", []):
                    candidates.setdefault(m["path"], (m, local_kind))
            for m, resolved_kind in candidates.values():
                m["test_imports"].append({"path": t["path"], "reference": name,
                                          "kind": resolved_kind + ("-ambiguous" if len(candidates) > 1 else "")})
    for m in mods:
        m["test_imports"].sort(key=lambda x: (x["path"], x["kind"], x["reference"]))
        m["tested_by"] = sorted({x["path"] for x in m["test_imports"]})
    return mods



def reference_process_inputs(claims, sources):
    """Encode a prior untested-list record and explicit path-to-source-byte scope."""
    import base64
    def encode(value):
        return json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return (encode({"kind": "claim-record", "record": json.loads(claims)}),
            encode({"kind": "source-bundle", "sources": [
                [path, base64.b64encode(raw).decode("ascii")] for path, raw in sorted(sources.items())]}))


def reference_process_operators():
    """Trusted lexical-reference operations; callers can replace or omit any operator."""
    import base64
    if __package__:
        from .process_formulation import Operator
    else:
        from process_formulation import Operator
    with open(__file__, "rb") as f:
        revision = hashlib.sha256(f.read()).hexdigest()

    def encode(value):
        return json.dumps(value, sort_keys=True, separators=(",", ":")).encode()

    def kinds(*expected):
        return lambda data: tuple(json.loads(x).get("kind") for x in data) == expected

    def claims(data):
        return encode({"kind": "claims", "paths": sorted(set(json.loads(data[0])["record"]["untested"]))})

    def parse(entry):
        path, raw = entry
        return {"path": path, "import_refs": import_refs(ast.parse(base64.b64decode(raw)), path)}

    def bulk_read(data):
        return encode({"kind": "parsed", "modules": [parse(x) for x in json.loads(data[0])["sources"]]})

    def increment(data):
        state = json.loads(data[0])
        pending = state["sources"]
        modules = state.get("modules", []) + ([parse(pending[0])] if pending else [])
        if len(pending) <= 1:
            return encode({"kind": "parsed", "modules": modules})
        return encode({"kind": "partial", "sources": pending[1:], "modules": modules})

    def link(data):
        modules = link_test_imports(json.loads(data[0])["modules"])
        return encode({"kind": "references", "paths": {m["path"]: m["tested_by"] for m in modules}})

    def compare(data):
        claimed = json.loads(data[0])["paths"]
        refs = json.loads(data[1])["paths"]
        return encode({"kind": "contradictions", "paths": {p: refs[p] for p in claimed if refs.get(p)}})

    ops = [
        Operator("compare", revision, 2, kinds("claims", "references"), compare),
        Operator("link", revision, 1, kinds("parsed"), link),
        Operator("incremental-read", revision, 1,
                 lambda data: json.loads(data[0]).get("kind") in ("source-bundle", "partial"), increment),
        Operator("extract-claims", revision, 1, kinds("claim-record"), claims),
        Operator("bulk-read", revision, 1, kinds("source-bundle"), bulk_read),
    ]
    return ops


def formulate_reference_process(claims, sources, verify, rank, *, operators, **limits):
    """Formulate a lexical-reference audit from a caller-supplied operation catalogue and goal."""
    if __package__:
        from .process_formulation import formulate
    else:
        from process_formulation import formulate
    return formulate(reference_process_inputs(claims, sources), operators, verify, rank, **limits)


def documents(mods, include_members=False):
    """Historical rank input by default; callers can opt into method-level terms."""
    return {m["path"]: words(m["path"] + " " + m["doc"] + " " + " ".join(
        p["sig"] + " " + p["doc"] for p in
        (m["parts"] + [s for p in m["parts"] for s in p.get("members", [])] if include_members else m["parts"])))
            for m in mods}

def rank(mods, text, k=8, include_members=False):
    """The k modules whose names, purpose lines and part names share the most rare words with the text (tf-idf)."""
    docs = documents(mods, include_members)
    df = {}
    for ws in docs.values():
        for w in set(ws):
            df[w] = df.get(w, 0) + 1
    n, q = len(docs), set(words(text))
    score = {p: sum(math.log(n / df[w]) * (1 + math.log(ws.count(w))) for w in q if w in ws) for p, ws in docs.items()}
    named = {m["path"] for m in mods if m["path"] in text or os.path.basename(m["path"]) in text}   # a path the item names comes first
    return sorted((m for m in mods if score[m["path"]] > 0 or m["path"] in named),
                  key=lambda m: (m["path"] not in named, -score[m["path"]]))[:k]


def rank_bm25(mods, text, k=8, k1=1.5, b=0.75, include_members=False):
    """Okapi BM25 over the same per-module words (ported from RabbitHole rabbithole/search.py LocalCorpusProvider, owner's
    repo; P26). Kept beside rank() until experiments/retrieval_bm25.py decides which one the jobs use."""
    docs = documents(mods, include_members)
    df = {}
    for ws in docs.values():
        for w in set(ws):
            df[w] = df.get(w, 0) + 1
    n, avg = len(docs), (sum(len(w) for w in docs.values()) / len(docs)) if docs else 0.0
    q = words(text)
    score = {}
    for p, ws in docs.items():
        s, dl = 0.0, len(ws)
        for t in q:
            if t in df:
                tf = ws.count(t)
                idf = math.log(1.0 + (n - df[t] + 0.5) / (df[t] + 0.5))
                s += idf * (tf * (k1 + 1) / (tf + k1 * (1 - b + b * dl / max(1.0, avg))))
        score[p] = s
    named = {m["path"] for m in mods if m["path"] in text or os.path.basename(m["path"]) in text}
    return sorted((m for m in mods if score[m["path"]] > 0 or m["path"] in named),
                  key=lambda m: (m["path"] not in named, -score[m["path"]]))[:k]


def show(ms, max_parts=25):
    out = []
    for m in ms:
        head = f"{m['path']} ({m['lines']} lines; approximate signatures){' - ' + m['doc'] if m['doc'] else ''}"
        kinds = {}
        for ref in m.get("test_imports", []):
            kinds.setdefault(ref["path"], set()).add(ref["kind"])
        labels = [f"{p} ({'/'.join(sorted(kinds[p]))})" if p in kinds else p for p in m["tested_by"]]
        tb = ("  test import refs (syntactic, not coverage): " + ", ".join(labels)
              if labels else "  test import refs: (none found)")
        # Keep existing top-level rows first; class interfaces fill only spare context slots.
        take = max(0, max_parts)
        members = [s for p in m["parts"] for s in p.get("members", [])]
        parts = m["parts"] + members
        body = [f"  {p['sig']}{'  # ' + p['doc'] if p['doc'] else ''}" for p in parts[:take]]
        more = [f"  ... {len(parts) - take} more"] if len(parts) > take else []
        out.append("\n".join([head, tb] + body + more))
    return "\n\n".join(out)

def artifact_inventory(repo):
    """Pinned Git-tree metadata, all blobs, no extension/directory allowlist.
    Metadata is an observation, not permission to read, execute or edit payloads.
    Return None when unavailable rather than claim the repository is empty.
    """
    try:
        git = lambda *a: subprocess.run(["git", "--no-replace-objects", "-C", str(repo), *a],
                                       env=dict(os.environ, GIT_NO_LAZY_FETCH="1"), capture_output=True, check=True).stdout
        top = git("rev-parse", "--show-toplevel").decode("utf-8", errors="surrogateescape").rstrip("\n")
        if os.path.realpath(top) != os.path.realpath(repo):
            return None
        commit = git("rev-parse", "--verify", "HEAD^{commit}").decode("ascii").strip()
        if not re.fullmatch(r"[0-9a-f]{40}", commit):
            return None
        raw = git("ls-tree", "-r", "-l", "-z", commit)
        rows = []
        for entry in raw.split(b"\0"):
            if not entry:
                continue
            meta, path = entry.split(b"\t", 1)
            mode, kind, oid, size = meta.decode("ascii").split()
            if kind != "blob":  # e.g. submodule: a pointer, not its files
                continue
            rows.append(dict(path=path.decode("utf-8", errors="surrogateescape"),
                             mode=mode, blob=oid, bytes=int(size)))
        return dict(commit=commit, artifacts=rows)
    except (OSError, ValueError, UnicodeError, subprocess.CalledProcessError):
        return None


def observations(inventory, modules, projectors=()):
    """Merge views without changing inventory membership. A projector is an
    already-authorised callable supplied by the caller, never code from a blob.
    It may suggest query words for an artifact or abstain; no inference of execution fitness.
    """
    if inventory is None:
        return None
    by_path = {m["path"]: m for m in modules}
    projectors = tuple(projectors)
    rows = []
    for artifact in inventory["artifacts"]:
        m = by_path.get(artifact["path"])
        matches = m is not None and artifact["mode"] in ("100644", "100755") and m.get("blob") == artifact["blob"]
        row = (dict(m) if matches else dict(path=artifact["path"], doc="", parts=[], lines=None, tested_by=[]))
        row["artifact"] = dict(artifact, commit=inventory["commit"])
        row["view"] = "python-ast" if matches else "metadata-only"
        # A caller can contribute other query terms without declaring an extension.
        # The returned terms are observations from that projector, not trusted instructions.
        terms = []
        for project in projectors:
            try:
                value = project(dict(row["artifact"]))
            except Exception:
                continue
            if isinstance(value, str) and value.strip():
                terms.append(value[:200])  # same per-module purpose-line bound as module()
        if terms:
            row["doc"] = " ".join([row["doc"], *terms]).strip()
            row["view"] += "+caller-projected"
        rows.append(row)
    # Recompute lexical candidates only among matching parsed snapshot blobs.
    # Merely filtering tested_by would leave richer refs/ambiguity labels from
    # changed or untracked worktree files. No coverage or absence claim.
    link_test_imports([m for m in rows if m["view"].startswith("python-ast")])
    return rows


def exact_path(path, query):
    """Complete path occurrence; a prefix of another path is not an exact reference."""
    return path in query and bool(re.search(r"(?<![\w./@+-])" + re.escape(path) + r"(?![\w./@+-])", query))


def context_query(item, inventory):
    """Natural text and explicit tracked relationships kept separate."""
    query = item["title"] + " " + item.get("next", "")
    if inventory is None:
        return query, ()
    paths = {a["path"] for a in inventory["artifacts"]}
    return query, tuple(dict.fromkeys(p for p in (item.get("touches") or []) if isinstance(p, str) and p in paths))


def context_rank(modules, inventory, query, k=8, skip=(), projectors=(), preferred=None, ranker=None, explicit=()):
    """Explicit relationships, then text-named tracked paths, then legacy
    AST ranking or another caller-authorised ranker. These are local policies,
    not universal measures of computational fitness.
    """
    rows = observations(inventory, modules, projectors)
    if rows is None:
        return [m for m in rank(modules, query, k + len(skip)) if m["path"] not in skip][:k]
    by_path = {m["path"]: m for m in rows if m["path"] not in skip}
    explicit = tuple(dict.fromkeys(p for p in explicit if p in by_path))
    exact = [by_path[p] for p in explicit]
    exact.extend(m for p, m in by_path.items() if p not in explicit and exact_path(p, query))
    query = query + " " + " ".join(explicit)  # terms for non-exact relevance, never new exact matches
    named = {m["path"] for m in exact}
    remaining = [m for m in rows if m["path"] not in named and m["path"] not in skip]
    room = max(0, k - len(exact))
    if not room:
        return exact[:k]
    if ranker is None:
        # Use the same original module corpus for IDF and then map to pinned
        # observations. A prior selection preference is not an access guard.
        pri = {m["path"]: m for m in remaining if m["view"].startswith("python-ast")
               and (preferred is None or m["path"] in preferred)}
        legacy = rank([m for m in rows if m["view"].startswith("python-ast")
                       and (preferred is None or m["path"] in preferred)],
                      query, k + len(named) + len(skip))
        first = [pri[m["path"]] for m in legacy if m["path"] in pri][:room]
        used = {m["path"] for m in first}
        selected = first + rank([m for m in remaining if m["path"] not in used],
                                query, room - len(first)) if len(first) < room else first
    else:
        # Never accept fabricated artifact metadata from a caller-supplied
        # selection strategy: resolve its chosen paths back to this snapshot.
        current = {m["path"]: m for m in remaining}
        selected, used = [], set()
        for m in ranker(copy.deepcopy(remaining), query, room):
            path = m.get("path") if isinstance(m, dict) else None
            if isinstance(path, str) and path in current and path not in used:
                selected.append(current[path])
                used.add(path)
                if len(selected) == room:
                    break
    return exact[:k] + selected[:room]


def show_context(rows, max_parts=25):
    """Metadata-only rows are not evidence that tests or functionality are absent."""
    chunks = []
    for m in rows:
        artifact = m.get("artifact")
        if artifact is None:
            chunks.append(show([m], max_parts=max_parts))
            continue
        path = json.dumps(artifact["path"], ensure_ascii=True)
        identity = f"{path} ({artifact['bytes']} bytes; blob {artifact['blob']}; mode {artifact['mode']})"
        if m["view"].startswith("python-ast"):
            safe = dict(m, path=path, tested_by=[json.dumps(p, ensure_ascii=True) for p in m["tested_by"]],
                        test_imports=[dict(ref, path=json.dumps(ref["path"], ensure_ascii=True))
                                      for ref in m.get("test_imports", [])])
            desc = show([safe], max_parts=max_parts).replace(
                "test import refs (syntactic, not coverage):",
                "test import refs (matched pinned AST subset; syntactic, not coverage):")
            chunks.append(identity + "\n" + desc)
        else:
            # Only bounded metadata is shown for an unknown representation.
            chunks.append(identity + " — metadata only; contents/semantics not inspected" +
                          ("; caller query terms: " + json.dumps(m["doc"], ensure_ascii=True)
                           if m["view"].endswith("+caller-projected") else ""))
    return "\n\n".join(chunks)


if __name__ == "__main__":
    a = sys.argv[1:]
    if a and a[0] == "--mixed-artifacts":
        _, repo, query, *rest = a
        print(show_context(context_rank(build(repo), artifact_inventory(repo), query,
                                        int(rest[0]) if rest else 8, ranker=rank)))
    else:
        print(show(rank(build(a[0]), a[1], int(a[2]) if len(a) > 2 else 8)))
