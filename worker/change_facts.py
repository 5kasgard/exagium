"""What a script can establish about a proposed change, without a model and without running it (queue Q100).

    python3 -I worker/change_facts.py REPO BASE_REF [ITEM_TEXT]   # about the working tree's changes since BASE_REF

The coder guessed names, keys and paths that a look into the repository settles, and learned of it, if at all, from a refusal
that ended the attempt. Counts: audit/notes/2026-12-11/failure-classes.md on the pilot branch.

    look(repo, files, new, item) -> (problems, facts)
problems  likely defects: a name that only another function binds, a name its repo module does not define, a call its signature
          cannot take, a module nobody has, an experiment or test file that cannot be loaded, a path one step out of the
          repository. The coder gets them for its one repair. One that is still there afterwards refuses nothing: the draft is
          reviewed and tested, and the finding stays on record (code_job.draft). Reading cannot be certain, since a module can be
          filled at run time and a path can be meant: GPT's review of 2026-12-23 had four examples that run and were named here.
          And a refusal adds nothing: replayed on the 599 recorded drafts, each on the commit it was written for, 85 of the 499
          refused or failed ones have a finding and none of the 93 merged ones; of the 85, 75 failed their tests, 3 could not be
          loaded by run_one.py (the dry run shows it), and the other 7 were refused by the reviewer or the tier. A wrong one can
          still turn a good draft into a worse one, so what the text does not settle is not reported.
          Checked against real imports of the same drafts: all 25 failed imports named, none of the 679 files that load called
          broken. On the 497 commits of main that change Python: 4, of which one crashed when it ran (K201), two import a new
          package and one is a test run from its own folder. Scripts and table: audit/notes/2026-12-22/change-facts-replay.md.
facts     looked-up lines about the diff, kept on record, at most MAX_FACTS: where the names the change uses are defined, what a module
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


def tables(src):
    """Python's own symbol tables of a source that parses: the module's first, then those of every scope in it."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = [symtable.symtable(src, "<change>", "exec")]
    for t in out:   # grows while it is read
        out += t.get_children()
    return out


def binds(s):
    return s.is_assigned() or s.is_imported() or s.is_namespace()


def module_names(ts):
    """The names bound at the top of a module, also by `global` in a function or `:=` in a comprehension."""
    return {s.get_name() for t in ts for s in t.get_symbols() if t is ts[0] and (binds(s) or s.is_declared_global()) or binds(s) and s.is_declared_global()}


def made_at_run_time(tree):
    """Whether this module may have names that its text does not show."""
    return any(isinstance(n, ast.ImportFrom) and any(a.name == "*" for a in n.names)
               or isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in ("globals", "exec")
               or isinstance(n, ast.Subscript) and ast.unparse(n) == "sys.modules[__name__]"
               or isinstance(n, FUNCS[:2]) and n.name == "__getattr__" for n in ast.walk(tree)) \
        or any(isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in ("vars", "locals") and not n.args for n in in_scope(tree))


def unbound(src):
    """{name: line} for names that are read where no scope binds them, though the file binds them somewhere else: an import or
    a variable of another function. (A name the file binds nowhere is code_job.static_problems' to report.)"""
    tree = parse(src)
    if tree is None or made_at_run_time(tree):
        return {}
    ts = tables(src)
    bound, elsewhere = module_names(ts) | IMPLICIT, {s.get_name() for t in ts for s in t.get_symbols() if binds(s) or s.is_parameter()}
    lines = [collections.defaultdict(list), collections.defaultdict(list)]   # where each name is read: at the module's top, anywhere
    for reads, nodes in zip(lines, (in_scope(tree), ast.walk(tree))):
        for n in nodes:
            if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load):
                reads[n.id].append(n.lineno)
    out = {}
    for t in ts:
        for s in t.get_symbols():
            k = s.get_name()
            if s.is_referenced() and s.is_global() and k in elsewhere and k not in bound:
                out[k] = min([ln for ln in lines[t is not ts[0]][k] if ln >= t.get_lineno()] + [out.get(k, 10 ** 9)])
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
        self.root, self.new, self.by_name, self._exports, self._trees, self.about, self._installed = root, new or {}, collections.defaultdict(set), {}, {}, {}, {}
        for d, dirs, names in os.walk(root):
            dirs[:] = [x for x in dirs if x not in SKIP_DIRS]
            for n in names:
                if n.endswith(".py"):
                    self.by_name[n[:-3]].add(os.path.relpath(os.path.join(d, n), root).replace(os.sep, "/"))
        for p in self.new:
            if p.endswith(".py"):
                self.by_name[posixpath.basename(p)[:-3]].add(p)
        self.folders = {posixpath.dirname(p) for ps in self.by_name.values() for p in ps} - {""}
        for d in list(self.folders):
            self.folders |= {d[:m.start()] for m in re.finditer("/", d)}

    def exists(self, p):
        return p in self.new or os.path.exists(os.path.join(self.root, p))

    def isdir(self, p):
        return os.path.isdir(os.path.join(self.root, p)) or any(x.startswith(p + "/") for x in self.new)

    def called(self, rel):
        """The files and folders with Python code that `import` could mean by a/b, whatever folder is on sys.path."""
        name = rel.split("/")[-1]
        hits = {q for q in self.by_name.get(name, ()) if q == f"{rel}.py" or q.endswith(f"/{rel}.py")}
        return sorted(hits) or sorted(d + "/" for d in self.folders if d == rel or d.endswith("/" + rel))

    def has(self, name):
        return bool(self.by_name.get(name)) or any(d == name or d.endswith("/" + name) for d in self.folders)

    def installed(self, name):
        """installed(name), asked once: a test file imports the same modules hundreds of times."""
        if name not in self._installed:
            self._installed[name] = installed(name)
        return self._installed[name]

    def foreign(self, name, known):
        """A package from outside: another file imports it and the repository has nothing of that name, or it is installed here."""
        return self.installed(name) if self.has(name) else name in known or self.installed(name)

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
        """The repo file `import mod` means in file frm, or None (standard library, third party, or not clear which: a name that the
        standard library or an installed package has too is not settled by a file of that name in the checkout)."""
        parts, here = mod.split("."), posixpath.dirname(frm)
        if parts[0] in STDLIB or self.installed(parts[0]):
            return None
        rel = "/".join(parts)
        for base in ("", here + "/" if here else ""):   # from the root, or beside the file (scripts here put their folder on sys.path)
            for p in (f"{base}{rel}.py", f"{base}{rel}/__init__.py"):
                if p in self.by_name.get(posixpath.basename(p)[:-3], ()):
                    return p
        hits = self.by_name.get(mod, ()) if len(parts) == 1 else ()
        return next(iter(hits)) if len(hits) == 1 else None   # another folder put on sys.path

    def exports(self, p):
        """{name: node} of module p's top level, the node only where one statement always gives the name its value (None for the
        others); None for a module whose text does not show its names."""
        if p not in self._exports:
            tree = self.tree(p)
            if tree is None or made_at_run_time(tree):
                self._exports[p] = None
                return None
            ts = tables(self.text(p))
            times = collections.Counter(k for n in in_scope(tree) for k in given(n))
            late = {s.get_name() for t in ts[1:] for s in t.get_symbols() if binds(s) and s.is_declared_global()}
            out = {k: n for n in tree.body for m in [n, *in_scope(n)] for k in given(m) if times[k] == 1 and k not in late
                   and isinstance(n, FUNCS[:2] + (ast.ClassDef, ast.Assign, ast.AnnAssign, ast.Import, ast.ImportFrom))}
            self._exports[p] = {**out, **{k: None for k in sorted(module_names(ts)) if k not in out}}   # in the file's order
        return self._exports[p]

    def where(self, p, name):
        """One line on a definition: path:line, signature or value, first line of its docstring."""
        n = (self.exports(p) or {}).get(name)
        if n is None:
            return None
        if isinstance(n, FUNCS[:2]):
            what, doc = signature(n), (ast.get_docstring(n) or "").strip().split("\n")[0]
        elif isinstance(n, ast.ClassDef):
            what, doc = f"class {name}", (ast.get_docstring(n) or "").strip().split("\n")[0]
        elif isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in n.targets):
            what, doc = f"{name} = {short(n.value, 60)}", ""
        else:
            what, doc = name, ""
        return f"{p}:{n.lineno} {what}" + (f"  # {doc[:110]}" if doc else "")


def given(n):
    """The names that this one node binds in its scope."""
    if isinstance(n, ast.Name):
        return [] if isinstance(n.ctx, ast.Load) else [n.id]
    if isinstance(n, FUNCS[:2] + (ast.ClassDef,)):
        return [n.name]
    if isinstance(n, (ast.Import, ast.ImportFrom)):
        return [(a.asname or a.name).split(".")[0] for a in n.names]
    return [x for x in (getattr(n, "name", None), getattr(n, "rest", None)) if isinstance(x, str) and not isinstance(n, ast.alias)]   # except, match


def installed(name):
    """Whether a package of that name is installed here (this repository's own folders on sys.path do not count)."""
    try:
        spec = importlib.util.find_spec(name)
    except (ImportError, ValueError):
        return False
    return spec is not None and "-packages" in f"{spec.origin} {spec.submodule_search_locations}"


def expected(tree, errors):
    """ids of the nodes whose failure the code itself waits for: in a `try` that catches one of these errors, or under assertRaises or suppress."""
    out = set()
    for n in ast.walk(tree):
        if hasattr(n, "handlers") and any(re.search(errors, ast.unparse(h.type)) for h in n.handlers if h.type):
            inside = n.body
        elif isinstance(n, (ast.With, ast.AsyncWith)) and any(re.search("[rR]aises|suppress", ast.unparse(i.context_expr)) for i in n.items):
            inside = n.body
        elif isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr.startswith("assertRaises"):
            inside = n.args
        else:
            continue
        out |= {id(x) for b in inside for x in ast.walk(b)}
    return out


def filled(tree):
    """Names whose attributes this file changes in a way that it does not spell out: x.__dict__, vars(x), setattr(x, <computed>, ...)."""
    out = set()
    for n in ast.walk(tree):
        f = getattr(n.func, "id", "") if isinstance(n, ast.Call) and n.args else ""
        x = n.value if isinstance(n, ast.Attribute) and n.attr in ("__dict__", "__getattr__") else \
            n.args[0] if f == "vars" or f == "setattr" and len(n.args) > 1 and not isinstance(n.args[1], ast.Constant) else None
        out |= {x.id} if isinstance(x, ast.Name) else set()
    return out


def uses(tree, path, repo):
    """[(module file, name, line, call or None)] for every name of another repo module that this file certainly reads. Scope by
    scope: the test files import different modules under one alias in different tests. Where anything but one import binds the
    alias, it is left alone, there and in the functions inside; a name declared global or nonlocal, or whose module this file
    fills at run time, everywhere."""
    if made_at_run_time(tree):
        return []
    out, soft = [], expected(tree, "AttributeError|TypeError|ImportError")
    loose = {k for n in ast.walk(tree) if isinstance(n, (ast.Global, ast.Nonlocal)) for k in n.names} | filled(tree)

    def scope(node, outer):
        nodes, here = list(in_scope(node)), collections.defaultdict(set)   # here: {alias: {module file, or (module file, name), or None}}
        for n in nodes:
            if isinstance(n, ast.Import):
                for a in n.names:
                    here[a.asname or a.name.split(".")[0]].add(repo.resolve(a.name, path) if a.asname or "." not in a.name else None)
            elif isinstance(n, ast.ImportFrom):
                p = repo.resolve(n.module, path) if n.module and not n.level else None
                for a in n.names:
                    sub = repo.resolve(f"{n.module}.{a.name}", path) if n.module and not n.level else None
                    if not sub and p and id(n) not in soft:
                        out.append((p, a.name, n.lineno, None))
                    here[a.asname or a.name].add(sub or (p and (p, a.name)))
            elif not isinstance(n, ast.alias):
                for k in given(n) + ([n.arg] if isinstance(n, ast.arg) else []):
                    here[k].add(None)
        seen = {**outer, **{k: next(iter(v)) if len(v) == 1 else None for k, v in here.items()}}
        get = lambda x: seen.get(x.id) if isinstance(x, ast.Name) and x.id not in loose else None
        for n in nodes:
            if id(n) in soft:
                continue
            call = n if isinstance(n, ast.Call) else None
            f = call.func if call else n
            if isinstance(f, ast.Attribute) and isinstance(get(f.value), str) and isinstance(f.ctx, ast.Load):
                out.append((get(f.value), f.attr, f.lineno, call))
            elif call and isinstance(get(f), tuple):
                out.append((*get(f), f.lineno, call))
            if call and isinstance(f, ast.Attribute) and f.attr == "object" and len(call.args) >= 2 and short(f.value).endswith("patch") \
                    and isinstance(get(call.args[0]), str) and isinstance(call.args[1], ast.Constant):
                out.append((get(call.args[0]), str(call.args[1].value), call.lineno, None))   # mock.patch.object raises when there is none
        for n in nodes:
            if isinstance(n, FUNCS + (ast.ClassDef,)):
                scope(n, outer if isinstance(node, ast.ClassDef) else seen)   # a method does not see the names of its class

    scope(tree, {})
    return out


def set_at_run_time(tree):
    """(asked, patched): names of attributes that a file sets, or asks for before it uses them, and those a test replaces for a while."""
    asked, patched = set(), set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Attribute) and not isinstance(n.ctx, ast.Load):
            asked.add(n.attr)
        elif isinstance(n, ast.Call):
            f, words = n.func.attr if isinstance(n.func, ast.Attribute) else getattr(n.func, "id", ""), [a.value for a in n.args if isinstance(a, ast.Constant)]
            names = {str(w).split(".")[-1] for w in words if isinstance(w, str)}
            if f in ("setattr", "hasattr", "delattr") or f == "getattr" and len(n.args) == 3 or any(k.arg == "create" for k in n.keywords):
                asked |= names
            elif f in ("object", "patch"):
                patched |= names
    return asked, patched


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
            and isinstance(n.slice, ast.Constant) and isinstance(n.slice.value, int) and 0 <= n.slice.value < 32:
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
        if f in ("abspath", "realpath", "normpath", "Path", "str", "fspath") and len(n.args) == 1:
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


def outside(tree, path, repo):
    """[(line, path, what was meant)] for expressions built on __file__ that leave the repository, though without the steps out
    they name something in it, or in a folder of it: one dirname too many. Other paths out of it may be meant."""
    env, out = fixed_names(tree, path), []
    for n in ast.walk(tree):
        if isinstance(n, (ast.Call, ast.BinOp, ast.Attribute, ast.Subscript)):
            p = fold(n, path, env)
            if p and p.startswith("../") and any(isinstance(x, ast.Name) and (x.id == "__file__" or x.id in env) for x in ast.walk(n)):
                inside = re.sub(r"^(\.\./)+", "", p)
                folder = posixpath.dirname(inside)
                out += [(n.lineno, p, inside)] if inside != ".." and (repo.exists(inside) or repo.isdir(inside) or folder and repo.isdir(folder)) else []
    return [x for x in out if not any(y[0] == x[0] and y[1].startswith(x[1] + "/") for y in out)]   # the whole path, not its beginnings too


RUN_ONE, CONTRACT_TEST = "experiments/run_one.py", "experiments/test_experiments.py"
CONTRACT = ("PLAN", "run", "rule")   # what run_one.load() asks of an experiment
LOADERS = {"exec", "eval", "__import__", "importlib", "runpy", "site", "pkgutil", "imp"}
LOADING = {"modules", "chdir", "meta_path", "path_hooks", "addsitedir", "exec_module", "run_path", "run_module", "import_module", "load_module"}


MAKERS = {"ModuleType", "SimpleNamespace", "spec_from_file_location", "spec_from_loader", "SourceFileLoader", "import_module", "__import__", "find_spec", "importorskip"}


class Loading:
    """What sys.path holds while files run their top level in a fresh process, followed statement by statement. `may`: every
    folder that is on it for certain or perhaps. `open`: the text no longer settles it (a computed folder, a loader, exec), and
    from then on no import is called a failure. `bad`: [(file, line, module, files of that name)] for imports that must fail,
    `good`: imports that a folder on sys.path makes work."""

    def __init__(self, repo, known, may=()):
        self.repo, self.known, self.may, self.open = repo, known, set(may), False
        self.ran, self.later, self.busy, self.good, self.bad = set(), [], False, set(), []

    def run(self, f, sure=True):
        """Run file f's top level; sure: it runs for certain, so an import that fails in it fails the whole load."""
        if f not in self.ran:
            self.ran.add(f)
            tree = self.repo.tree(f)
            if tree is None:
                self.open = True
            else:
                self.block(tree.body, f, sure)
        return self

    def names(self, f):
        """(what f calls sys, its names for code of this repository, its fixed paths, the values its loops go through)"""
        if f not in self.repo.about:
            tree = self.repo.tree(f)
            nodes = list(ast.walk(tree))
            imports = [(n, a) for n in nodes if isinstance(n, (ast.Import, ast.ImportFrom)) for a in n.names]
            mine = {n.name for n in nodes if isinstance(n, FUNCS[:2] + (ast.ClassDef,))}
            mine |= {(a.asname or a.name).split(".")[0] for n, a in imports if self.repo.has((getattr(n, "module", None) or a.name).split(".")[0])}
            loops, stores = collections.defaultdict(list), collections.Counter(k for n in nodes for k in given(n) + ([n.arg] if isinstance(n, ast.arg) else []))
            for n in nodes:
                if isinstance(n, (ast.For, ast.comprehension)) and isinstance(n.target, ast.Name):
                    loops[n.target.id].append(n.iter)
            self.repo.about[f] = ({a.asname or a.name for n, a in imports if isinstance(n, ast.Import) and a.name == "sys"}, mine,
                                  fixed_names(tree, f) if "__file__" in self.repo.text(f) else {},
                                  {k: [e for it in its for e in it.elts] for k, its in loops.items()
                                   if stores[k] == len(its) and all(isinstance(it, (ast.List, ast.Tuple)) for it in its)})
        return self.repo.about[f]

    def block(self, body, f, sure):
        for n in body:
            if isinstance(n, FUNCS[:2]):   # its body runs when something calls it
                self.later.append((n.body, f))
                self.effects(n.decorator_list + n.args.defaults + [d for d in n.args.kw_defaults if d], f, bool(n.decorator_list))
            elif isinstance(n, ast.ClassDef):
                self.effects(n.decorator_list + n.bases, f, bool(n.decorator_list))
                self.block(n.body, f, sure)
            elif isinstance(n, (ast.Import, ast.ImportFrom)):
                self.imports(n, f, sure)
            elif isinstance(n, ast.If) and "__name__" in short(n.test, 80):   # `if __name__ == "__main__":` does not run on import
                continue
            else:
                inner = [b for k in ("body", "orelse", "finalbody") for b in [getattr(n, k, None)] if isinstance(b, list)]
                inner += [c.body for k in ("handlers", "cases") for c in getattr(n, k, None) or []]
                self.effects([c for c in ast.iter_child_nodes(n) if isinstance(c, (ast.expr, ast.withitem))] if inner else [n], f)
                for b in inner:
                    self.block(b, f, False)
                sure = sure and not (inner and re.search(r"\braise\b|\bexit\(", ast.unparse(n)))   # the file may end here: `raise SkipTest` where a tool is missing

    def effects(self, nodes, f, call=False):
        """What running these expressions can do to sys.path."""
        sysname, mine, env, loops = self.names(f)
        nodes = [x for n in nodes for x in ast.walk(n)]
        is_path = lambda x: isinstance(x, ast.Attribute) and x.attr == "path" and isinstance(x.value, ast.Name) and x.value.id in sysname
        read = set()   # the mentions of sys.path that are understood
        for n in nodes:
            got = None
            if isinstance(n, ast.Compare):
                read |= {id(x) for x in [n.left, *n.comparators] if is_path(x)}
            elif isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and is_path(n.func.value):
                read.add(id(n.func.value))
                if n.func.attr in ("insert", "append") and n.args:
                    got = [n.args[-1]]
                elif n.func.attr == "extend" and n.args:
                    got = getattr(n.args[0], "elts", [None])
            elif isinstance(n, (ast.Assign, ast.AugAssign)):
                to = n.targets[0] if isinstance(n, ast.Assign) else n.target
                to = to.value if isinstance(to, ast.Subscript) else to
                if is_path(to):
                    parts = [n.value.left, n.value.right] if isinstance(n.value, ast.BinOp) else [n.value]
                    read |= {id(x) for x in [to, *parts] if is_path(x)}
                    got = [e for x in parts if not is_path(x) for e in getattr(x, "elts", [None])]
            for x in got or []:
                var = next((v.id for v in ast.walk(x) if isinstance(v, ast.Name) and v.id in loops), None) if x is not None else None
                each = [fold(x, f, {**env, var: fold(e, f, env)} if var else env) for e in (loops[var] if var else [None])] if x is not None else [None]
                self.may |= {posixpath.normpath(p) for p in each if p}
                self.open |= not all(each)
        self.open |= any(is_path(x) and id(x) not in read or isinstance(x, ast.Name) and x.id in LOADERS or isinstance(x, ast.Attribute) and x.attr in LOADING
                         for x in nodes)
        if (call or any(isinstance(x, ast.Call) for x in nodes)) and any(isinstance(x, ast.Name) and x.id in mine for x in nodes):
            self.call()

    def call(self):
        """Code of the repository is called: every function of the files that ran so far may run now."""
        if not self.busy:
            self.busy = True
            while self.later:
                self.block(*self.later.pop(), False)
            self.busy = False

    def imports(self, n, f, sure):
        if isinstance(n, ast.ImportFrom) and (n.level or n.module == "sys" and any(a.name == "path" for a in n.names)) \
                or any((getattr(n, "module", None) or a.name).split(".")[0] in LOADERS and (a.asname or isinstance(n, ast.ImportFrom)) for a in n.names):
            self.open = True   # a relative import, sys.path or a loader under another name
            return
        for mod, names in [(a.name, []) for a in n.names] if isinstance(n, ast.Import) else [(n.module, [a.name for a in n.names])]:
            rel, std = mod.replace(".", "/"), mod.split(".")[0] in STDLIB
            found = []
            for d in sorted(self.may):
                at = posixpath.normpath(f"{d}/{rel}")
                up = [f"{d}/{'/'.join(rel.split('/')[:i])}/__init__.py" for i in range(1, rel.count("/") + 1)]
                files = [q for q in [posixpath.normpath(u) for u in up] + [f"{at}.py", f"{at}/__init__.py"] + [f"{at}/{x}.py" for x in names] if self.repo.exists(q)]
                if self.repo.exists(f"{at}.py") or self.repo.isdir(at):
                    found.append((d, files))
            for d, files in found:
                self.good |= {f"{mod} -> {files[-1]}"} if d != "." and files and not std else set()
                for q in files:
                    self.run(q, sure and len(found) == 1 and not std)
            if not found and sure and not self.open and not std and not self.repo.foreign(mod.split(".")[0], self.known):
                there = self.repo.called(rel)
                if there:
                    self.bad.append((f, n.lineno, mod, there))
                    need = there[0][:-len(rel) - (3 if there[0].endswith(".py") else 1)].rstrip("/") or "."
                    if len(there) > 1 or need in self.may:
                        self.open = True
                    else:   # go on as if that folder had been added, so that one repair can name every folder
                        self.may.add(need)
                        self.imports(n, f, sure)


def cannot_load(load, was, start, may, how):
    """The problem line for file start, which `load` ran with these folders on sys.path; None when nothing in it must fail, or
    only what failed before the change (was: the repository without it)."""
    if not load.bad or {x[::2] for x in load.bad} <= {x[::2] for x in Loading(was, load.known, may).run(start).bad}:
        return None
    folder = lambda d: "the repository's root" if d == "." else d + "/"
    missing = [folder(d) for d in sorted(load.may - set(may)) if any(d == "." or q.startswith(d + "/") for *_, there in load.bad for q in there)]
    return (f"{start}: {how} cannot load it. sys.path holds only {' and '.join(map(folder, sorted(may))) or 'the standard library'} there, so nothing is found for "
            + ", ".join(f"`import {mod}` ({f}:{line}; it is {' or '.join(there[:3])})" for f, line, mod, there in load.bad)
            + (f". Put {' and '.join(missing)} on sys.path at the top of {start}" if missing else ""))


def loads(repo, was, changed, test, known):
    """(problems, imports that a folder on sys.path makes work) when each changed experiment is loaded the way run_one.py does
    it and the item's test file the way unittest does it. What the test functions import is not judged: which folders earlier
    tests left on sys.path depends on their order."""
    problems, starts, good = [], [], set()
    if repo.exists(RUN_ONE):
        runner = Loading(repo, known)
        for n in ast.walk(repo.tree(RUN_ONE)):   # the folders run_one.py itself puts on sys.path
            if isinstance(n, ast.stmt) and not hasattr(n, "body") and "sys.path" in ast.unparse(n):
                runner.effects([n], RUN_ONE)
        # the test that loads every experiment may name one that it lets pass: K51 landed an experiment in two steps
        every = [n for n in ast.walk(repo.tree(CONTRACT_TEST) or ast.Module([], [])) if isinstance(n, ast.FunctionDef) and "glob(" in ast.unparse(n)]
        exempt = {c.value for n in every for c in ast.walk(n) if isinstance(c, ast.Constant)}
        for p in changed:
            if p.startswith("experiments/") and p != RUN_ONE and not posixpath.basename(p).startswith("test_"):
                gone = [k for k in CONTRACT if k not in (repo.exports(p) or CONTRACT)]
                if gone and posixpath.basename(p)[:-3] not in exempt:
                    problems.append(f"{p}: {RUN_ONE} refuses it: it defines no {' and no '.join(gone)} (experiments/README.md)")
                starts += [] if runner.open else [(p, runner.may, f"{RUN_ONE} (a fresh process, python3 -I)")]
    if test and repo.exists(test):
        starts.append((test, {"."}, "python3 -m unittest"))
    for start, may, how in starts:
        load = Loading(repo, known, may).run(start)
        problems += [x for x in [cannot_load(load, was, start, may, how)] if x]
        load.call()   # its functions too: a test file's tests
        good |= load.good
    return problems, good


def modules_made(tree):
    """Names of modules that a file makes or looks for while it runs: a stub in sys.modules, a file it writes, a loader's argument."""
    out = set()
    for n in ast.walk(tree):
        text = lambda: {c.value for c in ast.walk(n) if isinstance(c, ast.Constant) and isinstance(c.value, str)}
        if isinstance(n, ast.Constant) and isinstance(n.value, str) and n.value.endswith(".py"):
            out.add(posixpath.basename(n.value)[:-3])
        elif isinstance(n, ast.Call) and (n.func.attr if isinstance(n.func, ast.Attribute) else getattr(n.func, "id", "")) in MAKERS:
            out |= {w.split(".")[0] for w in text()}
        elif isinstance(n, (ast.Assign, ast.Call)) and any(isinstance(x, ast.Attribute) and x.attr == "modules" or isinstance(x, ast.Constant) and x.value == "sys.modules"
                                                           for x in ast.walk(n)):
            out |= {w.split(".")[0] for w in text()}
    return out


def nowhere_to_find(repo, tree, known, made):
    """{module: line} for the imports in this file of a module that nobody has: no file of the repository, not in the standard
    library, not installed, imported by no other file. Left out: an import under an `if` or `try`, in a test that may skip or
    expects the error, and a module that the change itself makes (modules_made)."""
    out, stack = {}, [(tree, False)]
    while stack:
        n, soft = stack.pop()
        if isinstance(n, (ast.Import, ast.ImportFrom)) and not soft and not getattr(n, "level", 0):
            for mod in [a.name for a in n.names] if isinstance(n, ast.Import) else [n.module]:
                first = mod.split(".")[0]
                if first not in STDLIB and first not in made and not repo.called(mod.replace(".", "/")) and not repo.foreign(first, known) \
                        and not (repo.has(first) and installed(first)):
                    out.setdefault(mod, n.lineno)
        soft = soft or isinstance(n, (ast.If, ast.Try, getattr(ast, "TryStar", ast.Try))) \
            or isinstance(n, (ast.With, ast.AsyncWith)) and any(re.search("[rR]aises|suppress|patch", ast.unparse(i.context_expr)) for i in n.items) \
            or isinstance(n, FUNCS[:2] + (ast.ClassDef,)) and any(re.search("skip|Skip", ast.unparse(x)) for x in [*n.decorator_list, *(n.body if isinstance(n, FUNCS[:2]) else ())])
        stack += [(c, soft) for c in ast.iter_child_nodes(n) if isinstance(c, (ast.stmt, ast.ExceptHandler, ast.match_case))]
    return out


def packages(root, new=None):
    """Names under which this repository uses packages from outside: the first part of every module that some tracked Python file
    imports (git grep on the checkout, so before the change), and what an `install` line or a requirements file names."""
    grep = lambda *a: subprocess.run(["git", "-C", root, "grep", "-hoE", *a], capture_output=True, text=True).stdout.split("\n")
    out = {x.split()[-1] for x in grep(r"^\s*(import|from)\s+[A-Za-z_][A-Za-z0-9_]*", "--", "*.py") if x.split()}
    for line in (grep(r"\binstall .*", "--", ".github", "*.sh", "*.py") + grep(r"^[A-Za-z0-9][A-Za-z0-9._-]*", "--", "*requirements*.txt")
                 + [x for s in (new or {}).values() for x in re.findall(r"\binstall .*", s)]):
        for w in re.findall(r"[A-Za-z0-9][A-Za-z0-9._-]*", line):   # mini-swe-agent is imported as minisweagent, opentimestamps-client as opentimestamps
            out |= {w.replace("-", ""), w.replace("-", "_"), *w.split("-")}
    return out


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
    changed = [p for p, src in sorted(new.items()) if p.endswith(".py") and src != files.get(p, "") and repo.tree(p) is not None]
    test, known = (item.get("code") or {}).get("test"), packages(repo_dir, new) if changed else set()
    trees = [repo.tree(p) for p in dict.fromkeys(changed + [test] * bool(test)) if repo.tree(p) is not None]
    made = set().union(*map(modules_made, trees))
    set_by = {p: set_at_run_time(repo.tree(p)) for p in dict.fromkeys(changed + [test] * bool(test))}
    for path in changed:
        before, src, tree = files.get(path, ""), new[path], repo.tree(path)
        lines, is_test = added_lines(before, src), posixpath.basename(path).startswith("test_")
        # what only a test sets or creates is missing when the code runs without it (K214: `mock.patch.object(Q, "gpu_qualifies", create=True)`)
        asked_for, patched = (set().union(*(v[i] for p, v in set_by.items() if is_test or not posixpath.basename(p).startswith("test_"))) for i in (0, 1))
        old = unbound(before)
        problems += [f"{path}: name '{k}' is used at line {ln}, but only another function imports or defines it"
                     for k, ln in sorted(unbound(src).items(), key=lambda x: x[1]) if k not in old]
        for mod, name, ln, call in uses(tree, path, repo):
            if ln not in lines or mod == path:
                continue
            ex, twins = repo.exports(mod), repo.by_name[posixpath.basename(mod)[:-3]] - {mod}   # which of two files of one name is meant depends on
            if name in asked_for or any(name in (repo.exports(q) or {name: 0}) for q in twins) and name not in (ex or {}):   # the order of sys.path
                continue
            if ex is not None and name not in ex and not (name.startswith("__") and name.endswith("__")) \
                    and not repo.exists(f"{posixpath.dirname(mod)}/{name}.py") and not repo.isdir(f"{posixpath.dirname(mod)}/{name}"):
                offer = [k for k, n in ex.items() if isinstance(n, FUNCS[:2] + (ast.ClassDef,))]
                problems.append(f"{path}:{ln}: {mod} defines no '{name}'" + (f"; it defines {', '.join(sorted(offer)[:MAX_OFFER])}" if offer else ""))
                continue
            used.setdefault((mod, name), ln)
            fn = (ex or {}).get(name)
            why = misfit(call, fn) if call is not None and not twins and name not in patched and isinstance(fn, FUNCS[:2]) else None
            if why:
                problems.append(f"{path}:{ln}: {name}() {why}; it is {mod}:{fn.lineno} {signature(fn)}")
            if mod not in new and mod not in scripts:
                t = repo.tree(mod)
                scripts[mod] = script_lines(t) if t else []
        problems += [f"{path}:{ln}: `import {mod}` finds nothing: no file of the repository has that name, it is not in the standard library, no other file imports it, and no workflow installs it"
                     for mod, ln in nowhere_to_find(repo, tree, known, made).items()]
        if "__file__" in src:
            problems += [f"{path}:{ln}: this path is {p!r} seen from the repository's root, so outside it; without the step out it is {inside}"
                         for ln, p, inside in outside(tree, path, repo) if ln in lines]
        r, w = keys(tree, lines)
        reads.update({} if is_test else {k: (path, ln) for k, ln in r.items()})
        writes |= set() if is_test else w
    if changed:
        bad, good = loads(repo, Repo(repo_dir, {p: s for p, s in files.items() if s}), changed, test, known)
        problems += bad
        mine = {m for p in changed for n in ast.walk(repo.tree(p)) if isinstance(n, (ast.Import, ast.ImportFrom)) and n.lineno in added_lines(files.get(p, ""), new[p])
                for m in ([a.name for a in n.names] if isinstance(n, ast.Import) else [n.module])}
        good = sorted(x for x in good if x.split(" -> ")[0] in mine)
        if good:
            facts.append(f"these imports work, because their folder is put on sys.path first: {', '.join(good)}")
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
