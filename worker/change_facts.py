"""What a script can establish about a proposed change, without a model and without running it (queue Q100).

    python3 -I worker/change_facts.py REPO BASE_REF [ITEM_TEXT]   # about the working tree's changes since BASE_REF

The coder guessed names, keys and paths that a look into the repository settles, and learned of it, if at all, from a refusal
that ended the attempt. Counts: audit/notes/2026-12-11/failure-classes.md on the pilot branch.

    look(repo, files, new, item) -> (problems, facts)
problems  certain defects: a name that only another function binds, a name its repo module does not define, a call its signature
          cannot take, an import that fails where the tests run, a path that leaves the repository. They go into the coder's
          repair round like the other script checks. On the 599 recorded drafts, each on the commit it was written for: 43 of
          the 499 refused or failed ones have one, none of the 93 merged ones; the tests had passed in 9 of the 43. On the
          497 commits of main that change Python (to ccd4d4893): one, a test that is run from inside its own folder.
facts     looked-up lines for a judge of the diff, at most MAX_FACTS: where the names the change uses are defined, what a module
          named in the item offers, keys that nothing in the repository holds, imported modules that are scripts. Kept on
          record; no live judge reads them yet (router/review/q100-facts).
Lines, not files: added file context made diff review worse for all 8 models of SWE-PRBench (arXiv 2603.26130, cited in tier.py).
Python is read with ast and symtable. Standard library only (it runs in jobs that hold keys).
"""
import ast, builtins, collections, importlib.util, os, posixpath, re, subprocess, symtable, sys, warnings

SKIP_DIRS = {".git", "node_modules", "__pycache__", ".venv", "venv"}
STDLIB = set(getattr(sys, "stdlib_module_names", ()))
IMPLICIT = set(dir(builtins)) | {"__file__", "__name__", "__doc__", "__spec__", "__package__", "__class__", "__path__", "__annotations__"}
MAX_FACTS = 24        # lines a judge gets; a hypothesis (the median change of Dec 12-22 used 4 repo names), not a measured optimum
MAX_OFFER = 14        # functions listed for a module the item names
KEY = re.compile(r"[A-Za-z_][\w-]{3,}")
PY = re.compile(r"(?<![\w/.-])((?:[\w-]+/)+[\w-]+\.py)\b")


def parse(src):
    with warnings.catch_warnings():   # another file's invalid escape is not this change's problem
        warnings.simplefilter("ignore")
        try:
            return ast.parse(src)
        except (SyntaxError, ValueError):
            return None


FUNCS = (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)


def in_scope(node):
    """The nodes of one scope: everything below node, but not what is inside a nested function or class (those nodes themselves are given)."""
    stack = list(ast.iter_child_nodes(node))
    while stack:
        n = stack.pop()
        yield n
        if not isinstance(n, FUNCS + (ast.ClassDef,)):
            stack += list(ast.iter_child_nodes(n))


def added_lines(before, after):
    """Numbers of the lines of `after` whose text `before` does not hold anywhere. (A real diff took 10 s on a 3,000-line test
    file; a line the file already had says nothing new about names and paths.)"""
    old = set(before.split("\n"))
    return {i for i, line in enumerate(after.split("\n"), 1) if line not in old}


def unbound(src):
    """{name: line} for names that are read where no scope binds them, though the file binds them somewhere else: an import or
    a variable of another function. (A name the file binds nowhere is code_job.static_problems' to report.) symtable applies
    Python's own scope rules."""
    tree = parse(src)
    if tree is None or any(isinstance(n, ast.ImportFrom) and any(a.name == "*" for a in n.names) for n in ast.walk(tree)) \
            or "globals()" in src:
        return {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        top = symtable.symtable(src, "<change>", "exec")
    tables, bound, elsewhere = [top], set(IMPLICIT), set()
    for t in tables:   # grows while it is read
        tables += t.get_children()
        for s in t.get_symbols():
            binds = s.is_assigned() or s.is_imported() or s.is_namespace()
            elsewhere |= {s.get_name()} if binds or s.is_parameter() else set()
            bound |= {s.get_name()} if binds and (t is top or s.is_declared_global()) else set()
    out = {}
    for t in tables:
        for s in t.get_symbols():
            k = s.get_name()
            if s.is_referenced() and s.is_global() and k in elsewhere - bound:
                near = [n.lineno for n in (in_scope(tree) if t is top else ast.walk(tree))
                        if isinstance(n, ast.Name) and n.id == k and isinstance(n.ctx, ast.Load) and n.lineno >= t.get_lineno()]
                out[k] = min(near + [out.get(k, 10 ** 9)])
    return out


def signature(fn):
    a = fn.args
    d = [""] * (len(a.posonlyargs + a.args) - len(a.defaults)) + ["=" + short(x) for x in a.defaults]
    ps = [x.arg + v for x, v in zip(a.posonlyargs + a.args, d)] + ([f"*{a.vararg.arg}"] if a.vararg else ["*"] if a.kwonlyargs else [])
    ps += [x.arg + ("=" + short(v) if v is not None else "") for x, v in zip(a.kwonlyargs, a.kw_defaults)]
    return f"def {fn.name}({', '.join(ps + ([f'**{a.kwarg.arg}'] if a.kwarg else []))})"


def short(node, n=40):
    t = " ".join(ast.unparse(node).split())
    return t if len(t) <= n else t[:n - 3] + "..."


def misfit(call, fn):
    """Why this call cannot match the function's parameters, or None when it can (or when that cannot be told)."""
    if fn.decorator_list or any(isinstance(x, ast.Starred) for x in call.args) or any(k.arg is None for k in call.keywords):
        return None
    a = fn.args
    pos, kwonly = [x.arg for x in a.posonlyargs + a.args], [x.arg for x in a.kwonlyargs]
    kws = [k.arg for k in call.keywords]
    if len(call.args) > len(pos) and not a.vararg:
        return f"takes at most {len(pos)} positional arguments, gets {len(call.args)}"
    if not a.kwarg:
        odd = [k for k in kws if k not in pos[len(a.posonlyargs):] + kwonly]
        if odd:
            return f"has no parameter {odd[0]!r}"
    need = pos[:len(pos) - len(a.defaults)][len(call.args):] + [k for k, v in zip(kwonly, a.kw_defaults) if v is None]
    gone = [p for p in need if p not in kws]
    return f"misses its argument {gone[0]!r}" if gone else None


class Repo:
    """The repository's Python files as text, with the change laid over them."""

    def __init__(self, root, new=None):
        self.root, self.new, self.by_name, self._exports, self._trees = root, new or {}, collections.defaultdict(set), {}, {}
        for d, dirs, names in os.walk(root):
            dirs[:] = [x for x in dirs if x not in SKIP_DIRS]
            for n in names:
                if n.endswith(".py"):
                    self.by_name[n[:-3]].add(os.path.relpath(os.path.join(d, n), root).replace(os.sep, "/"))
        for p in self.new:
            if p.endswith(".py"):
                self.by_name[posixpath.basename(p)[:-3]].add(p)

    def exists(self, p):
        return p in self.new or os.path.exists(os.path.join(self.root, p))

    def isdir(self, p):
        return os.path.isdir(os.path.join(self.root, p)) or any(x.startswith(p + "/") for x in self.new)

    def text(self, p):
        if p in self.new:
            return self.new[p]
        try:
            return open(os.path.join(self.root, p), encoding="utf-8", errors="replace").read()
        except OSError:
            return ""

    def tree(self, p):
        if p not in self._trees:
            self._trees[p] = parse(self.text(p))
        return self._trees[p]

    def resolve(self, mod, frm):
        """The repo file `import mod` means in file frm, or None (standard library, third party, or not clear which)."""
        parts, here = mod.split("."), posixpath.dirname(frm)
        rel = "/".join(parts)
        for base in ("", here + "/" if here else ""):   # from the root, or beside the file (scripts here put their folder on sys.path)
            for p in (f"{base}{rel}.py", f"{base}{rel}/__init__.py"):
                if p in self.by_name.get(posixpath.basename(p)[:-3], ()):
                    return p
        hits = self.by_name.get(mod, ()) if len(parts) == 1 and mod not in STDLIB else ()
        return next(iter(hits)) if len(hits) == 1 else None   # another folder put on sys.path

    def exports(self, p):
        """{name: node} bound at the top of module p; None when it cannot be told (star import, __getattr__, not parsed)."""
        if p not in self._exports:
            tree, out = self.tree(p), {}
            stack = list(tree.body) if tree else []
            while stack:
                n = stack.pop()
                if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    out[n.name] = n
                    for g in ast.walk(n):
                        if isinstance(g, ast.Global):
                            out.update({x: out.get(x, g) for x in g.names})
                    continue
                if isinstance(n, (ast.Import, ast.ImportFrom)):
                    out.update({(a.asname or a.name).split(".")[0]: n for a in n.names})
                for m in ast.walk(n):
                    if isinstance(m, ast.Name) and isinstance(m.ctx, ast.Store):
                        out[m.id] = n
                    elif isinstance(m, ast.ExceptHandler) and m.name:
                        out[m.name] = n
                stack += [c for c in ast.iter_child_nodes(n) if isinstance(c, (ast.stmt, ast.ExceptHandler))]
            self._exports[p] = None if tree is None or "*" in out or "__getattr__" in out or "globals()" in self.text(p) else out
        return self._exports[p]

    def where(self, p, name):
        """One line on a definition: path:line, signature or value, first line of its docstring."""
        n = (self.exports(p) or {}).get(name)
        if n is None:
            return None
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
            what, doc = signature(n), (ast.get_docstring(n) or "").strip().split("\n")[0]
        elif isinstance(n, ast.ClassDef):
            what, doc = f"class {name}", (ast.get_docstring(n) or "").strip().split("\n")[0]
        elif isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in n.targets):
            what, doc = f"{name} = {short(n.value, 60)}", ""
        else:
            what, doc = name, ""
        return f"{p}:{n.lineno} {what}" + (f"  # {doc[:110]}" if doc else "")


def uses(tree, path, repo):
    """[(module file, name, line, call or None)] for every name of another repo module that this file reads. Scope by scope:
    the test files import different modules under one alias in different tests."""
    out = []

    def scope(node, seen):
        nodes, seen = list(in_scope(node)), dict(seen)   # seen: {alias: module file, or (module file, name)}
        for n in nodes:   # whatever this scope binds hides the outer meaning
            if isinstance(n, ast.Name) and not isinstance(n.ctx, ast.Load):
                seen.pop(n.id, None)
            elif isinstance(n, FUNCS[:2] + (ast.ClassDef,)):
                seen.pop(n.name, None)
            elif isinstance(n, ast.arg):
                seen.pop(n.arg, None)
        bound = collections.Counter(n.id for n in nodes if isinstance(n, ast.Name) and not isinstance(n.ctx, ast.Load))
        for n in nodes:
            if isinstance(n, ast.Import):
                for a in n.names:
                    alias, p = a.asname or a.name.split(".")[0], repo.resolve(a.name, path)
                    seen.pop(alias, None)
                    if p and (a.asname or "." not in a.name) and not bound[alias]:
                        seen[alias] = p
            elif isinstance(n, ast.ImportFrom) and n.module and not n.level:
                p = repo.resolve(n.module, path)
                for a in n.names:
                    alias, sub = a.asname or a.name, repo.resolve(f"{n.module}.{a.name}", path)
                    seen.pop(alias, None)
                    if sub and (not p or a.name not in (repo.exports(p) or {})):
                        seen[alias] = sub
                    elif p and a.name != "*":
                        out.append((p, a.name, n.lineno, None))
                        if not bound[alias]:
                            seen[alias] = (p, a.name)
        for n in nodes:
            call = n if isinstance(n, ast.Call) else None
            f = call.func if call else n
            if isinstance(f, ast.Attribute) and isinstance(f.value, ast.Name) and isinstance(seen.get(f.value.id), str) and isinstance(f.ctx, ast.Load):
                out.append((seen[f.value.id], f.attr, f.lineno, call))
            elif call and isinstance(f, ast.Name) and isinstance(seen.get(f.id), tuple):
                out.append((*seen[f.id], f.lineno, call))
            if call and isinstance(f, ast.Attribute) and f.attr == "object" and len(call.args) >= 2 and short(f.value).endswith("patch") \
                    and isinstance(call.args[0], ast.Name) and isinstance(seen.get(call.args[0].id), str) \
                    and isinstance(call.args[1], ast.Constant) and not any(k.arg == "create" for k in call.keywords):
                out.append((seen[call.args[0].id], str(call.args[1].value), call.lineno, None))   # mock.patch.object raises when there is none
        for n in nodes:
            if isinstance(n, FUNCS + (ast.ClassDef,)):
                scope(n, seen)

    scope(tree, {})
    return out


def fold(n, path, env):
    """The repo-relative path an expression gives ("." is the root, "../x" is outside it), or None when it is not a fixed path."""
    if isinstance(n, ast.Constant) and isinstance(n.value, str):
        return n.value
    if isinstance(n, ast.Name):
        return path if n.id == "__file__" else env.get(n.id)
    if isinstance(n, ast.NamedExpr):
        return fold(n.value, path, env)
    up = lambda p: None if p is None else posixpath.normpath(posixpath.join(p, ".."))
    if isinstance(n, ast.Attribute):
        return up(fold(n.value, path, env)) if n.attr == "parent" else None
    if isinstance(n, ast.Subscript) and isinstance(n.value, ast.Attribute) and n.value.attr == "parents" \
            and isinstance(n.slice, ast.Constant) and isinstance(n.slice.value, int) and n.slice.value >= 0:
        p = fold(n.value.value, path, env)
        for _ in range(n.slice.value + 1):
            p = up(p)
        return p
    if isinstance(n, ast.BinOp) and isinstance(n.op, ast.Div):
        a, b = fold(n.left, path, env), fold(n.right, path, env)
        return posixpath.normpath(posixpath.join(a, b)) if a and b else None
    if isinstance(n, ast.Call) and not n.keywords:
        on = n.func.value if isinstance(n.func, ast.Attribute) else None
        f = n.func.attr if on is not None else getattr(n.func, "id", "")
        if f in ("resolve", "absolute") and not n.args:
            return fold(on, path, env)
        if f in ("abspath", "realpath", "normpath", "Path") and len(n.args) == 1:
            return fold(n.args[0], path, env)
        if f == "dirname" and len(n.args) == 1:
            return up(fold(n.args[0], path, env))
        if f == "join" and n.args and (on is None or getattr(on, "attr", getattr(on, "id", "")) in ("path", "posixpath")):   # not ", ".join(x)
            args = [fold(a, path, env) for a in n.args]
            return posixpath.normpath(posixpath.join(*args)) if None not in args else None
    return None


def fixed_names(tree, path):
    """{name: repo path} for the names of a file that stand for one fixed path wherever they are assigned (HERE, ROOT, a local `here`)."""
    given, stores, env = collections.defaultdict(list), collections.Counter(), {}
    for n in ast.walk(tree):
        if isinstance(n, ast.Assign) and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name) and not isinstance(n.value, ast.Constant):
            given[n.targets[0].id].append(n.value)
        elif isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store):
            stores[n.id] += 1
        elif isinstance(n, ast.arg):
            stores[n.arg] += 1
    for _ in range(4):   # one name may be built from another
        for k, vs in given.items():
            got = {fold(v, path, env) for v in vs} if len(vs) == stores[k] and k not in env else set()
            if len(got) == 1 and None not in got:
                env[k] = got.pop()
    return env


def outside(tree, path):
    """[(line, path)] for expressions built on __file__ that leave the repository."""
    env, out = fixed_names(tree, path), []
    for n in ast.walk(tree):
        if isinstance(n, (ast.Call, ast.BinOp, ast.Attribute, ast.Subscript)):
            p = fold(n, path, env)
            if p and p.startswith("../") and any(isinstance(x, ast.Name) and (x.id == "__file__" or x.id in env) for x in ast.walk(n)):
                out.append((n.lineno, p))
    return out


def path_folders(nodes, path, env):
    """The folders these statements put on sys.path, seen from the root. One that cannot be read from the text, such as a
    temporary folder in a test, is left out."""
    out, nodes = set(), list(nodes)
    loops = {n.target.id: n.iter for n in nodes if isinstance(n, ast.For) and isinstance(n.target, ast.Name)}
    for n in nodes:
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr in ("insert", "append", "extend") \
                and short(n.func.value).endswith("sys.path") and n.args:
            got = n.args[-1]
        elif isinstance(n, (ast.Assign, ast.AugAssign)) and "sys.path" in short(n.targets[0] if isinstance(n, ast.Assign) else n.target):
            got = n.value
        else:
            continue
        for x in got.elts if isinstance(got, (ast.List, ast.Tuple)) else [got]:
            var = next((v.id for v in ast.walk(x) if isinstance(v, ast.Name) and v.id in loops), None)
            each = loops[var].elts if var and isinstance(loops[var], (ast.List, ast.Tuple)) else [None]
            for e in each:
                p = fold(x, path, {**env, **({var: fold(e, path, env)} if e is not None else {})})
                out |= {posixpath.normpath(p)} if p is not None else set()
    return out


def imports_in(nodes):
    """[(module, names or None, line)] these statements import, without those under `try: ... except ImportError`."""
    nodes = list(nodes)
    soft = {id(x) for n in nodes if isinstance(n, ast.Try) for h in n.handlers
            if h.type is None or re.search("ImportError|ModuleNotFoundError|Exception", short(h.type, 99)) for x in ast.walk(n)}
    out = []
    for n in nodes:
        if isinstance(n, ast.Import) and id(n) not in soft:
            out += [(a.name, None, n.lineno) for a in n.names]
        elif isinstance(n, ast.ImportFrom) and n.module and not n.level and id(n) not in soft:
            out.append((n.module, [a.name for a in n.names], n.lineno))
    return out


def import_check(repo, test, changed, packages):
    """What happens to imports when the tests job loads the item's test file from the root: (problems, {"m -> file"} for the
    imports that work through a folder on sys.path). Each test function is looked at by itself, with what the file and the
    modules it loads put on sys.path. packages: the names other files of the repository import, so that numpy is known and
    a module nobody ever had is not."""
    bad, good, memo = {}, set(), {}

    def env(f):
        if f not in memo:
            memo[f] = fixed_names(repo.tree(f), f) if "__file__" in repo.text(f) else {}
        return memo[f]

    def top(f):
        """(folders added, imports) of a file's own top level."""
        if (f,) not in memo:
            nodes = list(in_scope(repo.tree(f)))
            memo[(f,)] = path_folders(nodes, f, env(f)), imports_in(nodes)
        return memo[(f,)]

    def load(todo, folders):
        """Follow [(file, (folders added, imports))] into what each repo module does at its top; returns all folders added."""
        seen, wants = set(), []
        folders, todo = set(folders), list(todo)
        while todo:
            f, (more, imports) = todo.pop()
            folders |= more
            for mod, names, line in imports:
                if mod.split(".")[0] in STDLIB:
                    continue
                rel = mod.replace(".", "/")
                cand = [q for q in repo.by_name.get(rel.split("/")[-1], ()) if q == f"{rel}.py" or q.endswith(f"/{rel}.py")]
                cand += [f"{rel}/{n}.py" for n in names or () if repo.exists(f"{rel}/{n}.py")]
                wants.append((f, line, mod, rel, cand))
                for q in cand if len(cand) == 1 or names else []:
                    if q not in seen and repo.tree(q) is not None:
                        seen.add(q)
                        todo.append((q, top(q)))
        for f, line, mod, rel, cand in wants:
            hit = [d for d in folders if any(posixpath.normpath(f"{d}/{rel}{x}") in cand for x in (".py", "/__init__.py"))
                   or repo.isdir(posixpath.normpath(f"{d}/{rel}"))]
            if hit:
                good.update({f"{mod} -> {sorted(hit)[0]}/{rel}.py"} if "." not in hit and cand else ())
            elif len(cand) == 1:
                bad[(f, line, mod)] = (f"it is {cand[0]}, and nothing that {test} loads before it puts {posixpath.dirname(cand[0])}/ on "
                                       f"sys.path; import it as {cand[0][:-3].replace('/', '.')} or add that folder first")
            elif not cand and mod.split(".")[0] not in packages and not repo.isdir(mod.split(".")[0]) and importlib.util.find_spec(mod.split(".")[0]) is None:
                bad[(f, line, mod)] = "no file of that name in the repository, not in the standard library, not installed, and no other file imports it"
        return folders

    if repo.tree(test) is not None:
        # experiments/test_experiments.py loads every experiments/*.py by its path (run_one.load), not by an import
        by_path = [(p, top(p)) for p in changed if p.startswith("experiments/") and p != test and repo.tree(p) is not None]
        base = load([(test, top(test))] + by_path, {"."})
        for fn in [n for n in ast.walk(repo.tree(test)) if isinstance(n, FUNCS[:2])]:
            nodes = list(in_scope(fn))
            imports = imports_in(nodes)
            if imports:
                load([(test, (path_folders(nodes, test, env(test)), imports))], base)
    return [f"{f}:{line}: `import {mod}` fails when the tests run: {why}" for (f, line, mod), why in sorted(bad.items())], good


def packages(root):
    """First part of every module name that some tracked Python file imports (git grep on the checkout, so before the change)."""
    r = subprocess.run(["git", "-C", root, "grep", "-hoE", r"^\s*(import|from)\s+[A-Za-z_][A-Za-z0-9_]*", "--", "*.py"], capture_output=True, text=True)
    return {x.split()[-1] for x in r.stdout.split("\n") if x.split()}


def keys(tree, lines):
    """(read, written): string keys the file reads on the given lines ({key: line}), and those it writes anywhere."""
    read, written = {}, set()
    for n in ast.walk(tree):
        k = None
        if isinstance(n, ast.Subscript) and isinstance(n.slice, ast.Constant):
            k = n.slice.value
            if not isinstance(n.ctx, ast.Load):
                written.add(k); k = None
        elif isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.args and isinstance(n.args[0], ast.Constant):
            if n.func.attr == "get":
                k = n.args[0].value
            elif n.func.attr == "setdefault":
                written.add(n.args[0].value)
        elif isinstance(n, ast.Dict):
            written.update(x.value for x in n.keys if isinstance(x, ast.Constant))
        elif isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "dict":
            written.update(x.arg for x in n.keywords)
        if isinstance(k, str) and KEY.fullmatch(k) and n.lineno in lines:
            read[k] = min(n.lineno, read.get(k, n.lineno))
    return read, written


def nowhere(root, words):
    """Those of the words that no tracked file holds as a whole word (git grep on the checkout, so before the change). One
    call a word: each stops at its first match, where one call for all of them listed every "mean" in the result files."""
    return [w for w in words if subprocess.run(["git", "-C", root, "grep", "-qwIF", "-e", w], capture_output=True).returncode == 1]


def script_lines(tree):
    """Lines where importing the module runs it as a script: sys.argv read at its top, outside `if __name__ == ...`."""
    out, stack = [], list(tree.body)
    while stack:
        n = stack.pop()
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) or isinstance(n, ast.If) and "__name__" in short(n.test, 80):
            continue
        if isinstance(n, ast.Attribute) and n.attr == "argv":
            out.append(n.lineno)
        stack += list(ast.iter_child_nodes(n))
    return sorted(out)


def look(repo_dir, files, new, item=None):
    """(problems, facts) of a change: files is {path: text before}, new is {path: text after}. See the top of this file."""
    repo = Repo(repo_dir, new)
    item = item or {}
    asked = f"{item.get('title', '')} {item.get('next', '')}"
    own = set((item.get("code") or {}).get("files") or []) | {(item.get("code") or {}).get("test")}
    problems, facts, used, scripts, reads, writes = [], [], {}, {}, {}, set()
    for path, src in sorted(new.items()):
        before, tree = files.get(path, ""), parse(src)
        if not path.endswith(".py") or src == before or tree is None:
            continue
        lines = added_lines(before, src)
        # a file that asks whether a name is there may be written before it is: transfer/test_cp_fixture.py skips until families.py has it
        optional = {n.args[1].value for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and len(n.args) >= 2
                    and (n.func.id == "hasattr" or n.func.id == "getattr" and len(n.args) == 3) and isinstance(n.args[1], ast.Constant)}
        old = unbound(before)
        problems += [f"{path}: name '{k}' is used at line {ln}, but only another function imports or defines it"
                     for k, ln in sorted(unbound(src).items(), key=lambda x: x[1]) if k not in old]
        for mod, name, ln, call in uses(tree, path, repo):
            if ln not in lines or mod == path:
                continue
            ex, twins = repo.exports(mod), repo.by_name[posixpath.basename(mod)[:-3]] - {mod}   # which of two files of one name is meant depends on
            if name in optional or any(name in (repo.exports(q) or {name: 0}) for q in twins) and name not in (ex or {}):   # the order of sys.path
                continue
            if ex is not None and name not in ex and not (name.startswith("__") and name.endswith("__")) \
                    and not repo.exists(f"{posixpath.dirname(mod)}/{name}.py"):
                offer = [k for k, n in ex.items() if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))]
                problems.append(f"{path}:{ln}: {mod} defines no '{name}'" + (f"; it defines {', '.join(sorted(offer)[:MAX_OFFER])}" if offer else ""))
                continue
            used.setdefault((mod, name), ln)
            fn = (ex or {}).get(name)
            why = misfit(call, fn) if call is not None and not twins and isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)) else None
            if why:
                problems.append(f"{path}:{ln}: {name}() {why}; it is {mod}:{fn.lineno} {signature(fn)}")
            if mod not in new and mod not in scripts:
                t = parse(repo.text(mod))
                scripts[mod] = script_lines(t) if t else []
        if "__file__" in src:
            problems += [f"{path}:{ln}: this path is {p!r} seen from the repository's root: outside it" for ln, p in outside(tree, path) if ln in lines]
        r, w = keys(tree, lines)
        test = posixpath.basename(path).startswith("test_")
        reads.update({} if test else {k: (path, ln) for k, ln in r.items()})
        writes |= set() if test else w
    test = (item.get("code") or {}).get("test")
    if test and any(p.endswith(".py") and s != files.get(p, "") for p, s in new.items()):
        changed, there = [p for p in new if p.endswith(".py") and new[p] != files.get(p, "")], packages(repo_dir)
        bad, good = import_check(repo, test, changed, there)
        if bad:   # only what the change brings: what already failed before it is not its fault
            old = {re.sub(r":\d+: ", ": ", x) for x in import_check(Repo(repo_dir, {p: s for p, s in files.items() if s}), test,
                                                                   [p for p in changed if files.get(p)], there)[0]}
            problems += [x for x in bad if re.sub(r":\d+: ", ": ", x) not in old]
        mine = set()
        for p in changed:
            lines = added_lines(files.get(p, ""), new[p])
            mine |= {m for m, _, ln in imports_in(ast.walk(repo.tree(p) or ast.Module([], []))) if ln in lines}
        good = sorted(x for x in good if x.split(" -> ")[0] in mine)
        if good:
            facts.append(f"these imports work when the tests run {test} from the root, because it puts their folder on sys.path: {', '.join(good)}")
    for (mod, name), _ in sorted(used.items(), key=lambda x: x[1]):
        line = repo.where(mod, name)
        if line and mod not in new:
            facts.append(line)
    named = [p for p in dict.fromkeys(PY.findall(asked)) if p not in own and repo.exists(p) and not posixpath.basename(p).startswith("test_")]
    for p in named:
        offer = [signature(n)[4:] for n in (repo.exports(p) or {}).values() if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
        facts.append(f"the item names {p}, whose functions are: {', '.join(offer[:MAX_OFFER]) or '(none)'}"
                     + (f" (+{len(offer) - MAX_OFFER} more)" if len(offer) > MAX_OFFER else ""))
    facts += [f"importing {m} runs it as a script: it reads sys.argv at line {ls[0]}" for m, ls in sorted(scripts.items()) if ls]
    odd = nowhere(repo_dir, [k for k in reads if k not in writes and k not in asked][:40])
    facts += [f"key '{k}' is read at {reads[k][0]}:{reads[k][1]}; the repository without this change nowhere contains it" for k in odd]
    return list(dict.fromkeys(problems)), list(dict.fromkeys(facts))[:MAX_FACTS]


def main(a):
    root, ref = a[0], a[1]
    git = lambda *x: subprocess.run(["git", "-C", root, *x], capture_output=True, text=True, check=True).stdout
    paths = [p for p in git("diff", "--name-only", ref).split("\n") if p and os.path.isfile(os.path.join(root, p))]
    before = {}
    for p in paths:
        r = subprocess.run(["git", "-C", root, "show", f"{ref}:{p}"], capture_output=True, text=True)
        before[p] = r.stdout if r.returncode == 0 else ""
    new = {p: open(os.path.join(root, p), encoding="utf-8", errors="replace").read() for p in paths if p.endswith(".py")}
    problems, facts = look(root, before, new, {"next": " ".join(a[2:])})
    print("\n".join([f"PROBLEM {x}" for x in problems] + facts))
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
