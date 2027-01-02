"""Static reach: which files a keyed job can run or read, and the route a PR would take (report-only).

Plan v2 step 3 (DESIGN-merge-rule-v4, Part 2). It changes no merge and no route: it only reports.

    python3 -I gate/reach.py --json [--rev REV]                 # the map of one revision (default: the working tree)
    python3 -I gate/reach.py route --base SHA --head SHA        # the route of one PR, read from git objects only

A job is keyed if it holds a secret (secrets.* in the job, its steps, the workflow env or a local action it uses, or
`secrets: inherit`), has a GITHUB_TOKEN with any write scope, spends (ROUTER_PAID_CALLS, ROUTER_PAID_POOLS, PAID_FALLBACK,
`ledger.py reserve`, a key for a pool in router/engines.py PAID or a dollar-capped pool in worker/ledger.py CAPS, or a
billed-compute key), has `id-token: write` (OIDC), or calls a reusable workflow. What keyed jobs run is followed to a fixed
point: run lines, Python imports (with the repo's sys.path.insert forms), runpy / spec_from_file_location / import_module
on literals, literal subprocess calls, string test paths iterated into a run (worker/code_job.py CI_TESTS), literal
open/Path/glob reads, computed paths rooted at a repo-root expression (os.path.join / pathlib chains from __file__, a
parameter default or an argparse --option default, followed into module functions three calls deep; literal parts kept,
each unknown part '*'), JS imports, built or deployed directories, the on.push / on.pull_request `paths` filters of a
workflow with a keyed job, and artifacts or job outputs that an unkeyed job hands to a keyed one (with what that job reads).
C sources that keyed code takes in are keyed-exec when keyed code calls a C compiler. Directories named on a `run:` line of
a keyed job, or of an unkeyed job whose artifact or outputs a keyed job takes in (`tar czf x.tgz data`, `cp -r data ...`),
make every file under them keyed-read. A call into another module that keyed code loads (an import alias, or
module_from_spec(spec_from_file_location(.., <path>))) with a root argument bound to a resolved path is followed into the
callee with that binding, two modules deep.

Where the tool cannot trace where a computed read points, it fails closed:
  - a join or pathlib chain whose root is unresolved (a parameter with no rooted default, a value bound elsewhere, the
    working directory) keeps its literal tail: it reaches `<tail>` at the repo root and `**/<tail>` at any depth, unknown
    parts '*', and the tail's longest literal prefix folder (wherever it occurs) is a gap. A pattern with no literal
    part reaches nothing and is recorded as a gap that covers no folder.
  - an os.walk, glob, listdir, scandir or Path.glob/rglob/iterdir whose root is unresolved and has no literal tail, or
    that walks the whole repository, is an "unresolved walk": every file that would otherwise be unseen is unknown. There
    are no exceptions (reach/4): a walk whose scope looks parse-only, or that every caller in its module binds to a
    root, is still an unresolved walk; the gap text says what it looks like, but syntactic proofs of either were broken
    by simple seeds (a read through a helper or a lambda, linecache, a docstring handed back, an alias, a lambda caller,
    a star import, getattr from a run line).
  - a read through a method of a path object (p.read_text(), p.read_bytes(), p.open()) reads the receiver's file, as
    open(p) does.
  - resolver work is capped per file over the whole parse (path evaluation, contexts and computed-read scopes, each node
    evaluated once: RESOLVE_CAP evaluations, RESOLVE_SECONDS as a backstop). A file that hits the cap, or that the
    resolver cannot take (RecursionError), keeps its imports and literal names (code files run, the rest read), is a
    gap over its own folder, and each walk in it is an unresolved walk. A file the parser cannot take (SyntaxError) is a
    gap over its own folder.

Scope: "keyed" and "unseen" are about GitHub Actions jobs in .github/workflows only. Code run outside Actions with keys is not
modelled: the Forge boxes, the MCP host (fabric/mcp/forge_mcp.py and what it runs), Vercel and Cloudflare builds started by
their own hooks, and anything run by hand. "unseen" means this scan saw no keyed Actions job reach the file, nothing more.
"unseen" is not "free" and never a merge route (reach/5, after four review rounds each found reads a static scan of
Python can miss: inline `python -c` code, directory copies, multi-argument Path(), capped files). A file becomes free
only when the job is made unable to read it (a keyed job that checks out only the paths it declares), not by inference.

Each tracked file gets exactly one class, strictest first:
  guard       the repo's own reservations, read from the policy revision (never copied here): workflow_guard.needs_owner
              (CODE_GUARD, CONTROL_WORKFLOWS, every .github file), tier.MERGE_REFUSE, tier.MERGE_ALLOW_NOT; plus the
              spend ledger and queue rules, the sandbox files, the guard tests, record/, AGENTS.md, AIM.md and this gate
  keyed-exec  run by a keyed job
  keyed-read  read as data or prompt by keyed code, or produced by an unkeyed job whose output a keyed job takes in
  unknown     a literal path in keyed code whose use was not traced, or a file directly in a folder where keyed code
              loads, runs or reads through a computed name (a gap: the reading file's own folder, and the longest literal
              prefix folder of a computed path); fails closed
  unseen      not reached and not in a gap directory as far as this scan can see; reported, never trusted
A PR's route is the strictest class of its changed files on BOTH revisions (guard > keyed > unknown > unseen); a capability
delta (new secret reference, a write scope, spend or pause markers, a risky trigger, a new or unpinned action, a module
that shadows the standard library, a dependency change in a deploy directory, a new outbound host in keyed-exec code)
raises the route to at least keyed. The policy (the reservations) is read from the base revision and applied to both
sides, so a PR cannot loosen the rule it is judged by. Head files are read with `git cat-file`, never checked out, and
no head code is run: Python is parsed with ast, YAML with yaml.safe_load.

What runs: `route` never runs head code; it executes only the policy revision's worker/workflow_guard.py (the base, or
--policy-rev). `--json --rev X` (the map of one revision) executes X's own worker/workflow_guard.py to read its
reservations, so run it only on a revision you would run anyway (main, or a commit you trust).
"""
import ast
import fnmatch
import functools
import hashlib
import json
import os
import re
import subprocess
import sys
import time
import warnings

POLICY_VERSION = "reach/5 (2027-01-03)"
ORDER = ["unseen", "unknown", "keyed-read", "keyed-exec", "guard"]      # strictness, low to high
ROUTE_OF = {"unseen": "unseen", "unknown": "unknown", "keyed-read": "keyed", "keyed-exec": "keyed", "guard": "guard"}
ROUTES = ["unseen", "unknown", "keyed", "guard"]
STDLIB = set(sys.stdlib_module_names) | set(sys.builtin_module_names)

# Reservations this design adds to the repo's own (DESIGN-merge-rule-v4 Part 1 point 6). The repo's own lists are read
# from worker/workflow_guard.py, worker/tier.py and worker/code_job.py at the policy revision.
EXTRA_GUARD_FILES = {"worker/ledger.py": "spend ledger", "worker/queue_ops.py": "queue rules", "worker/transitions.py": "queue rules",
                     "worker/split.py": "queue rules", "worker/backlog.py": "queue rules",
                     "runner/jail.py": "sandbox", "runner/limits.c": "sandbox", "loop/seccomp_filter.h": "sandbox", "loop/confine.c": "sandbox",
                     "tests/run_ci.py": "guard test", "tests/workflow_audit.py": "guard test", "tests/zizmor-baseline.json": "guard test",
                     "AGENTS.md": "agent instructions", "AIM.md": "agent instructions",
                     ".github/workflows/merge-gate.yml": "this gate"}
EXTRA_GUARD_DIRS = {"record/": "ledger writer (record/)", "gate/": "this gate"}

PAID_ENV = re.compile(r"ROUTER_PAID_CALLS|ROUTER_PAID_POOLS|PAID_FALLBACK|ledger\.py\s+reserve")
BILLED_COMPUTE = ("MODAL_", "VAST_", "VULTR_", "SCALEWAY_", "NEON_")
POOL_ALIAS = {"ANTHROPIC": "CLAUDE"}      # the Anthropic pool's key is CLAUDE_API_KEY (router/engines.py:308)
SECRET_RE = re.compile(r"secrets\.([A-Za-z_][A-Za-z_0-9]*)|secrets\[")
CODE_EXT = (".py", ".sh", ".bash", ".js", ".mjs", ".cjs", ".ts", "wrangler.toml", "wrangler.jsonc", "package.json", "Dockerfile")
BUILD_TOOLS = re.compile(r"\b(npm|npx|wrangler|vercel|node|pnpm|yarn|docker|modal|make|pip3?\s+install\s+(-e|\.)|bun|deno|tsc)\b")
# Gaps that make the files directly in their folder unknown: code loaded, run or read through a computed name. A computed
# sys.path entry is listed but covers nothing: imports are resolved against every top-level folder anyway.
GAP_COVERS_DIR = {"dynamic import", "dynamic load", "subprocess computed", "directory read computed",
                  "unparsed", "dynamic js import", "test discovery", "computed path", "computed path, unresolved root",
                  "resolver cap"}
# Gaps that make every otherwise-free file unknown: a walk the tool cannot bound (no exceptions since reach/4).
GAP_COVERS_REPO = {"unresolved walk"}
RESOLVE_CAP = 200000      # LooseEval evaluations per file (and per cross-module entry) before the file is a gap
RESOLVE_SECONDS = 30.0    # a backstop only: the evaluation count is what normally stops a runaway file
XDEPTH = 2                # modules followed across by a call with a bound root
DEP_FILES = re.compile(r"(^|/)(package(-lock)?\.json|npm-shrinkwrap\.json|yarn\.lock|pnpm-lock\.yaml|bun\.lockb?|requirements[\w.-]*\.txt|"
                       r"constraints[\w.-]*\.txt|pyproject\.toml|poetry\.lock|uv\.lock|Pipfile(\.lock)?|setup\.(py|cfg)|go\.(mod|sum)|"
                       r"Cargo\.(toml|lock)|Gemfile(\.lock)?|Dockerfile|deno\.(json|lock))$")
PAUSE_RE = re.compile(r"\bFREE_ONLY\b|worker/PAUSE\b")
HOST_RE = re.compile(r"\b(?:https?|wss?)://([A-Za-z0-9][A-Za-z0-9.-]*\.[A-Za-z]{2,})")


class PolicyError(RuntimeError):
    pass


def _yaml():
    try:
        import yaml
    except ImportError:       # the system python3 on GitHub's Ubuntu runners has PyYAML; without it nothing is judged
        raise PolicyError("PyYAML is needed to read workflows")
    return yaml


@functools.lru_cache(maxsize=None)
def norm(p):
    p = os.path.normpath(p)
    return None if p.startswith("..") or os.path.isabs(p) else ("" if p == "." else p)


# ---------------------------------------------------------------- one revision's files
class Tree:
    """The tracked files of one revision. rev=None: the working tree (git ls-files, read from disk). Otherwise every file is
    read from git objects (`git cat-file`), so a PR head is never checked out."""
    def __init__(self, repo, rev=None):
        self.repo, self.rev = repo, rev
        self.blob, self._text, self._cat = {}, {}, None
        if rev is None:
            out = subprocess.run(["git", "-C", repo, "ls-files", "-s", "-z"], capture_output=True, check=True).stdout.decode()
            for rec in out.split("\0"):
                if rec and "\t" in rec:
                    meta, path = rec.split("\t", 1)
                    mode, sha = meta.split()[:2]
                    if mode != "160000" and os.path.isfile(os.path.join(repo, path)):
                        self.blob[path] = "wt:" + sha
        else:
            self.commit = subprocess.run(["git", "-C", repo, "rev-parse", "--verify", rev + "^{commit}"],
                                         capture_output=True, text=True, check=True).stdout.strip()
            out = subprocess.run(["git", "-C", repo, "ls-tree", "-r", "-z", self.commit], capture_output=True, check=True).stdout.decode()
            for rec in out.split("\0"):
                if rec and "\t" in rec:
                    meta, path = rec.split("\t", 1)
                    mode, typ, sha = meta.split()
                    if typ == "blob":
                        self.blob[path] = sha
        self.files = sorted(self.blob)
        self.fileset = set(self.files)
        self.dirs = set()
        for f in self.files:
            p = os.path.dirname(f)
            while p and p not in self.dirs:
                self.dirs.add(p)
                p = os.path.dirname(p)
        self.tops = sorted({f.split("/")[0] for f in self.files if "/" in f and not f.startswith(".")})
        self._glob = {}

    def read(self, path):
        if path in self._text:
            return self._text[path]
        if path not in self.blob:
            return None
        if self.rev is None:
            with open(os.path.join(self.repo, path), "rb") as fh:
                data = fh.read()
            if self.blob[path].startswith("wt:"):        # key the fact cache by content, not by the staged blob
                self.blob[path] = "c:" + hashlib.sha1(data).hexdigest()
        else:
            if self._cat is None:
                self._cat = subprocess.Popen(["git", "-C", self.repo, "cat-file", "--batch"], stdin=subprocess.PIPE, stdout=subprocess.PIPE)
            self._cat.stdin.write((self.blob[path] + "\n").encode()); self._cat.stdin.flush()
            head = self._cat.stdout.readline().split()
            n = int(head[2])
            data = self._cat.stdout.read(n); self._cat.stdout.read(1)
        t = data.decode("utf-8", errors="replace")
        self._text[path] = t
        return t

    def key(self, path):
        self.read(path)
        return (path, self.blob[path])

    def close(self):
        if self._cat:
            self._cat.stdin.close(); self._cat.stdout.close(); self._cat.wait(); self._cat = None

    def tree(self, d):
        d = d.rstrip("/") + "/"
        return {f for f in self.files if f.startswith(d)}

    def match(self, pat):
        if pat not in self._glob:
            rx = re.compile(fnmatch.translate(pat))
            self._glob[pat] = {f for f in self.files if rx.match(f)}
        return self._glob[pat]


# ---------------------------------------------------------------- shell text
VARREF = re.compile(r"\$\{\{\s*env\.([A-Za-z_0-9]+)\s*\}\}|\$\{\{[^}]*\}\}|\$\{([A-Za-z_][A-Za-z_0-9]*)[^}]*\}|\$([A-Za-z_][A-Za-z_0-9]*)")
TOK = re.compile(r"[A-Za-z0-9_.${}\-/*]+")
INTERP = re.compile(r"(python3?|node|bash|sh|source|\.)\s+(?:-[A-Za-z]+\s+)*$")


def subst(tok, env, depth=0):
    """Replace variables with known values; unknown -> '*'. Returns (text, leading_unknown)."""
    lead = False

    def rep(m):
        nonlocal lead
        name = m.group(1) or m.group(2) or m.group(3)
        if name and name in env and depth < 4:
            v = str(env[name])
            if "$" in v:
                v2, lu = subst(v, {k: x for k, x in env.items() if k != name}, depth + 1)
                if lu and m.start() == 0:
                    lead = True
                return v2
            return v
        if name == "GITHUB_WORKSPACE":
            return "."
        if m.start() == 0:
            lead = True
        return "*"
    return VARREF.sub(rep, tok), lead


NOT_PATH_CMD = re.compile(r"^\s*(echo|printf|git\s+(commit|tag|log|show)|gh\s|curl\s|test\s+-z)\b")


def scan_shell(T, text, bases, src, gaps, env=None, strip=(), named=None):
    """Files and directories named in shell text, resolved against bases ('' = repo root). With `named` (a set), every
    directory named in the text is added to it: a multi-part one anywhere, a one-word one when it is an argument of a
    command (not inside quotes, not in echo/printf or a commit message)."""
    env = dict(env or {})
    for m in re.finditer(r"""(?m)(?:^|[;&|]\s*|\bexport\s+|echo\s+["']?)([A-Za-z_][A-Za-z_0-9]*)=["']?([^"'\s;>]+)""", text):
        env.setdefault(m.group(1), m.group(2))
    files, dirs, bases = set(), set(), list(bases)
    for d in re.findall(r"\bcd\s+([\w./$-]+)", text):
        d2, lu = subst(d, env)
        if lu or "*" in d2:
            continue
        for b in list(bases):
            c = norm(os.path.join(b, d2))
            if c and c in T.dirs and c not in bases:
                bases.insert(0, c)
    for m in re.findall(r"python3?\s+(?:-[IuBsSO]+\s+)*-m\s+([\w.]+)", text):
        for b in bases + [""]:
            for cand in (m.replace(".", "/") + ".py", m.replace(".", "/") + "/__init__.py", m.replace(".", "/") + "/__main__.py"):
                c = norm(os.path.join(b, cand))
                if c in T.fileset:
                    files.add(c)
        if m == "unittest":
            for args in re.findall(r"-m\s+unittest\s+((?:-\w+\s+)*(?:[\w.]+[ \t]*)+)", text):
                for a in args.split():
                    if a.startswith("-") or a.endswith(".py") or a == "discover":
                        continue
                    for b in bases + [""]:
                        c = norm(os.path.join(b, a.replace(".", "/") + ".py"))
                        if c in T.fileset:
                            files.add(c)
        if m in ("unittest", "pytest") and re.search(r"-m\s+unittest\s+discover|-m\s+pytest(\s|$)", text):
            gaps.append({"file": src, "kind": "test discovery", "dir": bases[0] if bases and bases[0] else None,
                         "detail": f"python -m {m} discovers files at run time"})
    for mt in TOK.finditer(text):
        tok = mt.group(0)
        t = tok.strip(",;:'\"()").rstrip(".")
        if not t or t in (".", ".."):
            continue
        if "$" in t or "*" in t:
            t2, lead = subst(t, env)
            pre = text[max(0, mt.start() - 40):mt.start()].split("\n")[-1]
            if lead and t2.startswith("*"):
                if INTERP.search(pre.rstrip("\"' ") + " ") or re.search(r"(python3?|node|bash|sh)\s+[\"']?$", pre):
                    gaps.append({"file": src, "kind": "interpreter on unresolved path", "dir": None, "detail": f"{pre.strip()[-30:]} {tok}"})
                continue
            if "/" not in t2 and "*" in t2:
                continue
            pat = t2[2:] if t2.startswith("./") else t2
            for sp in strip:
                if pat.startswith(sp + "/"):
                    pat = pat[len(sp) + 1:]
            if pat.strip("*/.") == "":
                continue
            prev = re.findall(r"[\w./-]+", pre)
            prev = prev[-1] if prev else ""
            if "*" in pat and not (re.search(r"\.[A-Za-z0-9]{1,6}$", pat) or pat.endswith("/") or
                                   re.search(r"(^|/)(python3?|node|bash|sh|source|cp|rsync|cat|cd|tar|ls|find|make|diff|cmp|sha256sum|jq)$", prev)):
                continue      # a name or a message, not a path read here
            hits = set()
            for b in bases + [""]:
                full = norm(os.path.join(b, pat))
                if full:
                    hits |= T.match(full) if "*" in full else ({full} & T.fileset)
            files |= hits
            continue
        t0 = t[2:] if t.startswith("./") else t
        for sp in strip:
            if t0.startswith(sp + "/"):
                t0 = t0[len(sp) + 1:]
        for b in bases + [""]:
            c = norm(os.path.join(b, t0))
            if not c:
                continue
            if c in T.fileset:
                files.add(c); break
            if c in T.dirs and named is not None:
                multi = "/" in t.strip("/") or t.endswith("/")
                seg = re.split(r"[\n;&|]", text[:mt.start()])[-1]
                line_ = text[:mt.start()].split("\n")[-1]
                if re.search(r"(^|\s)#", line_):
                    pass      # a shell comment names nothing the job works on
                elif multi or not (NOT_PATH_CMD.match(seg) or seg.count('"') % 2 or seg.count("'") % 2 or not seg.strip()):
                    named.add(c)
            if c in T.dirs and ("/" in t.strip("/") or t.endswith("/")):
                dirs.add(c); break
    return files, dirs, bases


# ---------------------------------------------------------------- Python: facts from content alone (cached by blob)
def const_str(n):
    return n.value if isinstance(n, ast.Constant) and isinstance(n.value, str) else None


def _fn(node):
    """The called name: a dotted name (os.path.join, self.x.open), or '(...).attr' when the receiver is an expression
    (Path(p).read_text -> '(...).read_text'). Linear in the name, never the receiver, so a deep chain is not re-printed
    at every call in it."""
    f, parts = node.func, []
    while isinstance(f, ast.Attribute):
        parts.append(f.attr)
        f = f.value
    parts.append(f.id if isinstance(f, ast.Name) else "(...)")
    return ".".join(reversed(parts))


MISSING = object()


def warm(n, kids, memo, one, budget):
    """Evaluate n and the subtree kids() reaches, children first, without deep recursion: one(x) then finds every child
    it asks for already in memo. Each node is evaluated once and ticks the budget once."""
    stack = [(n, False)]
    while stack:
        x, ready = stack.pop()
        if id(x) in memo:
            continue
        if ready:
            if budget is not None:
                budget.tick()
            memo[id(x)] = one(x)
        else:
            stack.append((x, True))
            stack.extend((c, False) for c in kids(x) if c is not None and id(c) not in memo)
    return memo[id(n)]


def _kids(n):
    """The sub-expressions the path evaluators look into."""
    if isinstance(n, ast.Call):
        return ([n.func.value] if isinstance(n.func, ast.Attribute) else []) + list(n.args) + [k.value for k in n.keywords]
    if isinstance(n, ast.Attribute):
        return [n.value]
    if isinstance(n, ast.Subscript):
        return [n.value]
    if isinstance(n, ast.BinOp):
        return [n.left, n.right]
    if isinstance(n, ast.JoinedStr):
        return [x.value for x in n.values if isinstance(x, ast.FormattedValue)]
    if isinstance(n, ast.Starred):
        return [n.value]
    return []


class PyEval:
    """Evaluate simple path expressions built from __file__ to ('path', repo-relative) or ('str', s), else None. Each node
    is evaluated once per instance (memoised by node id), and every evaluation ticks the file's Budget, so a deep chain
    costs linear work and a huge file stops at the cap instead of running for minutes."""
    def __init__(self, path, tree_, budget=None):
        self.path, self.env, self.budget, self._ev = path, {}, budget, {}
        for node in tree_.body:
            if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                v = self.ev(node.value)
                if v is not None:
                    self.env[node.targets[0].id] = v

    def ev(self, n):
        v = self._ev.get(id(n), MISSING)
        return v if v is not MISSING else warm(n, _kids, self._ev, self._ev1, self.budget)

    def _ev1(self, n):
        if isinstance(n, ast.Name):
            return ("path", self.path) if n.id == "__file__" else self.env.get(n.id)
        s = const_str(n)
        if s is not None:
            return ("str", s)
        if isinstance(n, ast.Call):
            fn = _fn(n)
            args = [self.ev(a) for a in n.args]
            if fn in ("os.path.abspath", "os.path.realpath", "str", "os.path.normpath", "pathlib.Path", "Path") and len(args) == 1:
                return args[0]
            if fn.endswith(".resolve") or fn.endswith(".absolute"):
                return self.ev(n.func.value)
            if fn in ("os.path.dirname", "dirname") and len(args) == 1 and args[0] and args[0][0] == "path":
                return ("path", os.path.dirname(args[0][1]))
            if fn in ("os.path.join", "join") and args and all(a is not None for a in args):
                if args[0][0] == "path":
                    p = os.path.join(args[0][1], *[a[1] for a in args[1:]])
                    q = norm(p)
                    return ("path", q if q is not None else p)
                if all(a[0] == "str" for a in args):
                    return ("str", os.path.join(*[a[1] for a in args]))
        if isinstance(n, ast.Attribute) and n.attr == "parent":
            v = self.ev(n.value)
            if v and v[0] == "path":
                return ("path", os.path.dirname(v[1]))
        if isinstance(n, ast.Subscript) and isinstance(n.value, ast.Attribute) and n.value.attr == "parents":
            v, k = self.ev(n.value.value), n.slice
            if v and v[0] == "path" and isinstance(k, ast.Constant) and isinstance(k.value, int):
                p = os.path.dirname(v[1])
                for _ in range(k.value):
                    p = os.path.dirname(p)
                return ("path", p)
        if isinstance(n, ast.BinOp) and isinstance(n.op, ast.Div):
            a, b = self.ev(n.left), self.ev(n.right)
            if a and b and a[0] == "path" and b[0] == "str":
                return ("path", norm(os.path.join(a[1], b[1])) or os.path.join(a[1], b[1]))
        return None


EXEC_FN = re.compile(r"(^|\.)(run|call|check_call|check_output|Popen|system|popen|execv\w*|execl\w*|run_path|run_module|spec_from_file_location|exec|sh)$")
READ_FN = re.compile(r"(^|\.)(open|read_text|read_bytes|load|loads|safe_load|load_all|loadtxt|genfromtxt|read_csv|read_json|glob|iglob|rglob|listdir|scandir|walk|iterdir|copy|copy2|copyfile|copytree|file_digest|fromfile|parse|ZipFile|TarFile|tarfile\.open)$")
PATHISH_FN = re.compile(r"^(os\.path\.(join|abspath|normpath|realpath)|join|str|Path|pathlib\.Path|PurePath|f)$")
FACTS = {}
STAR = ("str", "*")
GLOBCH = re.compile(r"[*?\[]")
COMPILER = re.compile(r"""["'](?:gcc|cc|clang|tcc|c99)["']|(?:^|[\s;&|(])(?:gcc|clang|tcc)\s""", re.M)
C_SRC = (".c", ".h", ".cc", ".cpp")


class CapHit(Exception):
    """Resolver work for one file (or one cross-module entry) passed RESOLVE_CAP evaluations or RESOLVE_SECONDS."""


class Budget:
    def __init__(self, cap=None, seconds=None):
        self.n, self.cap = 0, RESOLVE_CAP if cap is None else cap
        self.seconds = RESOLVE_SECONDS if seconds is None else seconds
        self.t0 = time.monotonic()

    def tick(self):
        self.n += 1
        if self.n > self.cap or (self.n % 1024 == 0 and time.monotonic() - self.t0 > self.seconds):
            raise CapHit(f"{self.n} evaluations")


TMP_FN = re.compile(r"(^|\.)(mkdtemp|gettempdir|TemporaryDirectory|mkstemp|NamedTemporaryFile|expanduser|home)$")


def tail_core(s):
    """The literal tail of a path relative to an unknown root: leading unknown segments (and anything before a '..')
    dropped, so it starts with a literal segment. None when no segment is literal."""
    segs = s.split("/")
    if ".." in segs:
        segs = segs[len(segs) - segs[::-1].index(".."):]
    segs = [x for x in segs if x not in ("", ".")]
    i = next((k for k, x in enumerate(segs) if not GLOBCH.search(x)), None)
    return None if i is None else "/".join(segs[i:])


def has_literal(pat):
    return any(x and x not in (".", "..") and not GLOBCH.search(x) for x in pat.split("/"))


class LooseEval(PyEval):
    """Path expressions with unknown parts kept as '*'. ('path', p): rooted at a repo-root expression (__file__, a module
    or local name built from it, a parameter default, an argparse --option default read back as `<args>.option`, a value
    bound by a caller). ('tail', p): relative to a root the tool cannot resolve (a parameter, the working directory, a
    value bound elsewhere), literal parts kept. ('abs', p): outside the repository (an absolute literal, a temp dir, ~).
    ('str', s): a string, '*' where unknown (an f-string with unknowns is '*' within its segment)."""
    def __init__(self, path, env, attrs, budget=None):
        self.path, self.env, self.attrs, self.budget, self._ev, self._lv = path, env, attrs, budget, {}, {}

    def lv(self, n):
        v = self._lv.get(id(n), MISSING)
        return v if v is not MISSING else warm(n, _kids, self._lv, self._lv1, self.budget)

    def _lv1(self, n):
        v = self.ev(n)
        if v is not None:
            return ("abs", v[1]) if v[0] == "str" and v[1].startswith(("/", "~")) else v
        if isinstance(n, ast.Name):
            return self.env.get(n.id, STAR)
        if isinstance(n, ast.Attribute):
            if n.attr == "parent":
                return self.dirname(self.lv(n.value))
            if isinstance(n.value, ast.Name) and n.attr in self.attrs:
                return self.attrs[n.attr]
            return STAR
        if isinstance(n, ast.JoinedStr):
            parts = []
            for x in n.values:
                if isinstance(x, ast.Constant):
                    parts.append(str(x.value))
                else:
                    v = self.lv(x.value)
                    parts.append(v[1] if v[0] == "str" else "*")
            return ("str", re.sub(r"\*+", "*", "".join(parts)))
        if isinstance(n, ast.Call):
            fn = _fn(n)
            if TMP_FN.search(fn):
                return ("abs", "/tmp/*")
            if fn in ("os.path.join", "join") or fn.endswith(".joinpath"):
                args = ([self.lv(n.func.value)] if fn.endswith(".joinpath") else []) + \
                       [STAR if isinstance(a, ast.Starred) else self.lv(a) for a in n.args]
                return self.join(args)
            if fn in ("os.path.abspath", "os.path.realpath", "str", "os.path.normpath", "pathlib.Path", "Path", "os.fspath") and len(n.args) == 1:
                return self.lv(n.args[0])
            if fn.endswith((".resolve", ".absolute", ".expanduser")) and isinstance(n.func, ast.Attribute):
                return self.lv(n.func.value)
            if fn.endswith((".with_name", ".with_suffix")) and isinstance(n.func, ast.Attribute) and len(n.args) == 1:
                b, a = self.lv(n.func.value), self.lv(n.args[0])
                if b[0] in ("path", "tail", "abs") and a[0] == "str":
                    if n.func.attr == "with_name":
                        return self.join([self.dirname(b), a]) if "/" in b[1] or b[0] == "path" else (b[0], a[1])
                    return (b[0], os.path.splitext(b[1])[0] + a[1])
                return STAR
            if fn in ("os.path.dirname", "dirname") and len(n.args) == 1:
                return self.dirname(self.lv(n.args[0]))
            if fn.endswith(".format") and const_str(n.func.value) is not None:
                return ("str", re.sub(r"\{[^{}]*\}", "*", n.func.value.value))
            return STAR
        if isinstance(n, ast.BinOp):
            a, b = self.lv(n.left), self.lv(n.right)
            if isinstance(n.op, ast.Div):
                return self.join([a, b])
            if isinstance(n.op, ast.Add) and b[0] == "str":
                if a == STAR and b == STAR:
                    return STAR
                return (a[0], re.sub(r"\*+", "*", a[1] + b[1]))
            if isinstance(n.op, ast.Mod) and const_str(n.left) is not None:
                return ("str", re.sub(r"%[-#0 +]*\d*(?:\.\d+)?[sdirfxXeEgGc]", "*", n.left.value))
        return STAR

    @staticmethod
    def dirname(b):
        if b[0] in ("path", "abs"):
            return (b[0], os.path.dirname(b[1]))
        if b[0] == "tail" and "/" in b[1]:
            return ("tail", os.path.dirname(b[1]))
        return STAR

    @staticmethod
    def join(args):
        """os.path.join / pathlib '/': rooted when a part is rooted, outside the repo when a part is absolute, else a tail
        relative to an unknown root (the first part, literal or '*', starts it)."""
        if not args:
            return STAR
        kind, p = None, ""
        for k, s in args:
            if k in ("path", "abs"):
                kind, p = k, s
            elif s.startswith(("/", "~")) and k == "str":
                kind, p = "abs", s
            elif kind is None:
                kind, p = "tail", s
            else:
                p = p + "/" + s if p else s
        if kind == "path":
            q = norm(p)
            return ("path", q) if q is not None else STAR
        return (kind, p)


PARSE_FN = re.compile(r"^(ast\.parse|compile|parse)$")
RUNS_FN = re.compile(r"(^|\.)(exec|eval|import_module|__import__|exec_module|spec_from_file_location|run_path|run_module|"
                     r"load_module|run|call|check_call|check_output|Popen|system|popen|execv\w*|execl\w*)$")
CONTENT_FN = re.compile(r"(^|\.)(open|read_text|read_bytes|load|loads|safe_load|load_all|loadtxt|genfromtxt|read_csv|read_json|"
                        r"fromfile|copy|copy2|copyfile|copytree|ZipFile|TarFile)$")
# methods that take in the file their receiver names: Path.read_text(), p.read_bytes(), p.open(...)
PATH_READ_METHODS = ("read_text", "read_bytes", "open")
PATH_PASS = ("resolve", "absolute", "expanduser")
WALK_FN = re.compile(r"^(os\.walk|walk|os\.listdir|listdir|os\.scandir|scandir|glob\.glob|glob\.iglob)$")


class Scopes:
    """Reads and runs through computed paths in one module: [(kind, pattern, line, detail, how)] with how 'root' (rooted
    at a repo-root expression), 'tail' (an unresolved root with a literal tail) or 'walk' (a walk that cannot be bounded:
    an unresolved walk over the repository, with no exceptions). Every scope that owns code is scanned: the module, each
    function and each lambda (a lambda also sees the names of its enclosing scope). Function scopes see their parameter
    defaults, their own simple assignments,
    `with ... as name`, and loop names over a literal tuple or list; a call to a module-level function with a rooted
    argument is followed into that function with the argument bound (three calls deep). Calls into another module with
    a rooted argument are collected in xcalls for the caller to follow."""
    def __init__(self, path, t, parent, module_env, budget):
        self.path, self.t, self.budget = path, t, budget
        self.top = {n.name: n for n in t.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}
        self.parent = parent
        self.nodes, self.own_of, self.by_owner = [], {}, {}
        stack = [(t, None)]      # one pass: the innermost function (or lambda) of every node
        while stack:
            node, fn = stack.pop()
            self.nodes.append(node)
            self.own_of[id(node)] = fn
            self.by_owner.setdefault(fn, []).append(node)
            inner = node if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)) else fn
            stack.extend((c, inner) for c in reversed(list(ast.iter_child_nodes(node))))
        self.owner = lambda node: self.own_of.get(id(node))
        menv = dict(module_env)
        for node in t.body:      # module names again, loosely, so ROOT = dirname(HERE) style chains with unknowns count
            if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                v = LooseEval(path, menv, {}, budget).lv(node.value)
                if v[0] in ("path", "tail", "abs"):
                    menv[node.targets[0].id] = v
        self.menv, self.attrs, self.calls_in = menv, {}, {}
        self.mod_alias = {}      # local name -> ("mod", dotted, level): a module this file imports
        for node in self.nodes:
            if isinstance(node, ast.Call):
                self.calls_in.setdefault(self.owner(node), []).append(node)
            elif isinstance(node, ast.Import):
                for a in node.names:
                    if a.asname:
                        self.mod_alias[a.asname] = ("mod", a.name, 0)
                    else:
                        self.mod_alias.setdefault(a.name.split(".")[0], ("mod", a.name.split(".")[0], 0))
            elif isinstance(node, ast.ImportFrom):
                for a in node.names:
                    if a.name != "*":
                        self.mod_alias.setdefault(a.asname or a.name, ("mod", ((node.module + ".") if node.module else "") + a.name, node.level))
        # argparse: ap.add_argument("--ledger", default=<rooted path>) is read back as <args>.ledger
        for node in self.nodes:
            if isinstance(node, ast.Call) and _fn(node).endswith(".add_argument") and node.args:
                flag = const_str(node.args[0])
                kw = {k.arg: k.value for k in node.keywords if k.arg}
                if flag and flag.startswith("--") and "default" in kw:
                    v = LooseEval(path, self.fenv(self.owner(node), {})[0], self.attrs, budget).lv(kw["default"])
                    dest = const_str(kw["dest"]) if "dest" in kw else flag[2:].replace("-", "_")
                    if v[0] == "path" and dest:
                        self.attrs[dest] = v
        self.out, self.seen, self.done, self.xcalls = [], set(), set(), []
        self._parse_only, self._outer = {}, {}

    def owned(self, fn):
        return [n for n in self.by_owner.get(fn, []) if n is not fn]

    def fenv(self, fn, bound):
        """(env, loop names -> element nodes, module names -> spec path) for one function scope."""
        if isinstance(fn, ast.Lambda):      # a lambda sees the names of the scope it sits in (computed once per scope)
            up = self.owner(fn)
            if id(up) not in self._outer:
                self._outer[id(up)] = self.fenv(up, {})[0]
            env = dict(self._outer[id(up)])
        else:
            env = dict(self.menv)
        mods, specs, multi = {}, {}, {}
        if fn is not None:
            a = fn.args
            pos = a.posonlyargs + a.args
            for arg, d in list(zip(pos[len(pos) - len(a.defaults):], a.defaults)) + \
                    [(x, d) for x, d in zip(a.kwonlyargs, a.kw_defaults) if d is not None]:
                v = LooseEval(self.path, self.menv, self.attrs, self.budget).lv(d)
                if v[0] == "path":
                    env[arg.arg] = v
        for k, v in bound.items():
            env[k] = v
        if isinstance(fn, ast.Lambda):
            return env, multi, mods
        own = self.owned(fn)
        E = LooseEval(self.path, env, self.attrs, self.budget)
        assigned, lists = set(bound), {}
        for node in own:
            if isinstance(node, (ast.Assign, ast.AnnAssign)):
                tg = node.targets if isinstance(node, ast.Assign) else [node.target]
                if len(tg) == 1 and isinstance(tg[0], ast.Name) and node.value is not None and tg[0].id not in assigned:
                    name, val = tg[0].id, node.value
                    if isinstance(val, (ast.Tuple, ast.List)):
                        lists[name] = val.elts
                    if isinstance(val, ast.Call) and _fn(val).endswith("spec_from_file_location") and len(val.args) > 1:
                        specs[name] = E.lv(val.args[1])
                    elif isinstance(val, ast.Call) and _fn(val).endswith("module_from_spec") and val.args and \
                            isinstance(val.args[0], ast.Name) and val.args[0].id in specs:
                        mods[name] = ("file", specs[val.args[0].id])
                    v = E.lv(val)
                    if v[0] in ("path", "tail", "abs"):
                        env[name] = v
                        assigned.add(name)
            elif isinstance(node, (ast.With, ast.AsyncWith)):
                for it in node.items:
                    if isinstance(it.optional_vars, ast.Name) and it.optional_vars.id not in assigned:
                        v = E.lv(it.context_expr)
                        if v[0] in ("path", "tail", "abs"):
                            env[it.optional_vars.id] = v
        if fn is not None:      # a module-level tuple of paths iterated in a function
            for node in self.t.body:
                if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name) \
                        and isinstance(node.value, (ast.Tuple, ast.List)):
                    lists.setdefault(node.targets[0].id, node.value.elts)
        for node in own:
            if isinstance(node, (ast.For, ast.AsyncFor, ast.comprehension)) and isinstance(node.target, ast.Name):
                it = node.iter
                if isinstance(it, ast.Call) and _fn(it) in ("sorted", "list", "tuple", "reversed") and it.args:
                    it = it.args[0]
                elts = it.elts if isinstance(it, (ast.Tuple, ast.List)) else lists.get(it.id) if isinstance(it, ast.Name) else None
                if elts and len(elts) <= 64 and node.target.id not in env:
                    multi[node.target.id] = elts
        return env, multi, mods

    def parse_only(self, fn):
        """A note only, never an exception: the walk's scope looks as if it only parses what it reads (it calls ast.parse
        or compile, every content read it can see sits inside such a call, and nothing in it runs code). reach/3 let such
        a walk cover nothing; the proof is syntactic and simple seeds broke it (a helper, a lambda, linecache, a docstring
        handed back), so reach/4 keeps it an unresolved walk over the repository and only says so in the gap."""
        key = id(fn)
        if key not in self._parse_only:
            calls = self.calls_in.get(fn, [])
            ok = any(PARSE_FN.match(_fn(c)) for c in calls)
            for c in calls:
                f = _fn(c)
                if RUNS_FN.search(f) and not PARSE_FN.match(f):
                    ok = False
                if ok and CONTENT_FN.search(f) and not WALK_FN.match(f):
                    cur, inside = self.parent.get(id(c)), False
                    while cur is not None and cur is not fn and not isinstance(cur, ast.stmt):
                        if isinstance(cur, ast.Call) and PARSE_FN.match(_fn(cur)):
                            inside = True
                            break
                        cur = self.parent.get(id(cur))
                    ok = ok and inside
            self._parse_only[key] = ok
        return self._parse_only[key]

    def rec(self, kind, v, node, detail=""):
        detail = detail or _unparse(node)
        if v[0] == "path" and v[1]:
            item = (kind, v[1], node.lineno, detail, "root")
        elif v[0] == "tail" or (v[0] == "str" and ("/" in v[1] or "*" in v[1]) and v != STAR):
            t = tail_core(v[1])
            if not t:
                return
            item = (kind, t, node.lineno, detail, "tail")
        else:
            return
        if item[:3] + (item[4],) not in self.seen:
            self.seen.add(item[:3] + (item[4],))
            self.out.append(item)

    def walk(self, v, suffix, node, fn):
        """A directory walk or glob: rooted or tail patterns as reads; an unbounded one as an unresolved walk, which covers
        the repository however its scope looks (parse-only or bound by every caller are notes, not proofs)."""
        if v[0] == "abs":
            return
        if v[0] == "path":
            pat = (v[1] + suffix) if v[1] else suffix.lstrip("/")
            if has_literal(pat):
                return self.rec("read", ("path", pat), node)
        elif v[0] in ("tail", "str") and v != STAR:
            t = tail_core(v[1] + suffix)
            if t:
                return self.rec("read", ("tail", t), node)
        key = ("walk", "", node.lineno, "walk")
        if key not in self.seen:
            self.seen.add(key)
            note = " (looks parse-only; not proven)" if self.parse_only(fn) else ""
            self.out.append(("read", "", node.lineno, _unparse(node) + note, "walk"))

    def path_method(self, c):
        """A read through a method of a path object (the receiver is the file), not a module function such as
        os.open(path) or gzip.open(path), whose first argument is the file."""
        if not (isinstance(c.func, ast.Attribute) and c.func.attr in PATH_READ_METHODS):
            return False
        r = c.func.value
        while isinstance(r, ast.Attribute):
            r = r.value
        return not (isinstance(r, ast.Name) and isinstance(c.func.value, (ast.Name, ast.Attribute)) and r.id in self.mod_alias)

    def vals(self, E, multi, n):
        if isinstance(n, ast.Name) and n.id in multi:
            return [E.lv(e) for e in multi[n.id]]
        return [E.lv(n)]

    def scan(self, fn, bound, depth):
        env, multi, mods = self.fenv(fn, bound)
        E = LooseEval(self.path, env, self.attrs, self.budget)
        for c in self.calls_in.get(fn, []):
            f = _fn(c)
            if f in ("walk", "listdir", "scandir", "glob", "iglob"):      # bare names count only when imported from os/glob
                src_ = self.mod_alias.get(f)
                f = src_[1] if src_ and src_[1] in ("os." + f, "glob." + f) else f
            if f in ("glob.glob", "glob.iglob") and c.args:
                for v in self.vals(E, multi, c.args[0]):
                    self.walk(v, "", c, fn)
            elif f in ("os.listdir", "os.scandir"):
                for v in (self.vals(E, multi, c.args[0]) if c.args else [STAR]):
                    self.walk(v, "/*", c, fn)
            elif f == "os.walk" and c.args:
                for v in self.vals(E, multi, c.args[0]):
                    self.walk(v, "/**", c, fn)
            elif isinstance(c.func, ast.Attribute) and c.func.attr in ("glob", "rglob", "iterdir") and \
                    not (isinstance(c.func.value, ast.Name) and c.func.value.id == "glob"):
                b = E.lv(c.func.value)
                a0 = E.lv(c.args[0]) if c.args else ("str", "*")
                a0 = a0[1] if a0[0] == "str" else "*"
                self.walk(b, "/" + ("**/" if c.func.attr == "rglob" else "") + a0, c, fn)
            elif self.path_method(c):
                if c.func.attr == "open":      # p.open(mode, ...): a write-only mode is a file it writes
                    mode = const_str(c.args[0]) if c.args else next((const_str(k.value) for k in c.keywords if k.arg == "mode"), None)
                    if mode and re.search(r"[wax]", mode) and "+" not in mode:
                        continue
                for v in self.vals(E, multi, c.func.value):
                    self.rec("read", v, c)
            elif EXEC_FN.search(f):
                args = c.args[1:2] if f.endswith("spec_from_file_location") else c.args[:1]
                for a in args:
                    for i, e in enumerate(a.elts if isinstance(a, (ast.List, ast.Tuple)) else [a]):
                        if not isinstance(e, ast.Starred):
                            for v in self.vals(E, multi, e):      # the program and any script it runs; the rest is its data
                                self.rec("exec" if i == 0 or v[1].endswith(CODE_EXT) else "read", v, c)
            elif READ_FN.search(f) and c.args:
                if re.search(r"(^|\.)open$", f):
                    mode = const_str(c.args[1]) if len(c.args) > 1 else next((const_str(k.value) for k in c.keywords if k.arg == "mode"), None)
                    if mode and re.search(r"[wax]", mode) and "+" not in mode:
                        continue      # a file it writes, not one it takes in
                for v in self.vals(E, multi, c.args[0]):
                    self.rec("read", v, c)
            if isinstance(c.func, ast.Name) and c.func.id in self.top and depth < 3:
                g = self.top[c.func.id]
                pos = [x.arg for x in g.args.posonlyargs + g.args.args]
                b = {}
                for name, a in zip(pos, c.args):
                    if not isinstance(a, ast.Starred):
                        b[name] = E.lv(a)
                for k in c.keywords:
                    if k.arg:
                        b[k.arg] = E.lv(k.value)
                if any(v[0] == "path" for v in b.values()):
                    key = (g.name, tuple(sorted(b.items())))
                    if key not in self.done:
                        self.done.add(key)
                        self.scan(g, b, depth + 1)
            elif isinstance(c.func, ast.Attribute) and isinstance(c.func.value, ast.Name):
                target = mods.get(c.func.value.id) or self.mod_alias.get(c.func.value.id)
                if target:
                    pos_v = [STAR if isinstance(a, ast.Starred) else E.lv(a) for a in c.args]
                    kw_v = {k.arg: E.lv(k.value) for k in c.keywords if k.arg}
                    if any(v[0] == "path" for v in pos_v + list(kw_v.values())):
                        self.xcalls.append((target, c.func.attr, tuple(pos_v), tuple(sorted(kw_v.items())), c.lineno))

    def run_all(self):
        """Every scope that owns code: the module, each function and each lambda (a comprehension belongs to the scope it
        sits in). Each is scanned unbound; a walk unbounded there is an unresolved walk even where every caller seen here
        binds a root, because callers this file cannot see (an alias, a lambda, a star import, getattr, a run line) can
        pass any root."""
        for fn in [None] + [n for n in self.nodes if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda))]:
            self.scan(fn, {}, 0)
        return self.out, self.xcalls

    def entry(self, name, pos, kw):
        """What module-level function `name` reads when called with these values bound to its parameters."""
        g = self.top.get(name)
        if g is None:
            return [], []
        params = [x.arg for x in g.args.posonlyargs + g.args.args]
        b = dict(zip(params, pos))
        b.update({k: v for k, v in kw if k in params or k in [x.arg for x in g.args.kwonlyargs]})
        b = {k: v for k, v in b.items() if v != STAR}
        if not any(v[0] == "path" for v in b.values()):
            return [], []
        self.out, self.seen, self.done, self.xcalls = [], set(), set(), []
        self.scan(g, b, 1)
        return list(self.out), self.xcalls


def _unparse(node, n=160):
    try:
        return ast.unparse(node)[:n]
    except (RecursionError, ValueError):
        return f"<line {getattr(node, 'lineno', '?')}: too deep to print>"


def computed_paths(path, t, parent, module_env, gaps, budget=None):
    """Scopes(...).run_all() under this file's resolver budget; a cap hit is a gap that covers the file's folder, and
    every walk in the file is then an unresolved walk."""
    try:
        S = Scopes(path, t, parent, module_env, budget or Budget())
        return S.run_all()
    except CapHit as e:
        gaps.append({"kind": "resolver cap", "line": 1, "detail": f"resolver stopped after {e}; computed reads not traced"})
        salvage_walks(t, gaps, "resolver cap")
    except RecursionError:
        gaps.append({"kind": "unparsed", "line": 1, "detail": "an expression too deep to resolve (RecursionError)"})
        salvage_walks(t, gaps, "unparsed")
    return [], []


XSCOPES, XPARSED = {}, {}


def cross_reads(T, callee, name, pos, kw, depth, gaps):
    """Computed reads of callee's module-level function `name` with the caller's bound values, and the calls it makes in
    turn (to XDEPTH modules): [(item, file)]."""
    k = (T.key(callee), name, pos, kw)
    if k in XSCOPES:
        return XSCOPES[k]
    res = []
    XSCOPES[k] = res      # a cycle reads what is found so far
    try:
        S = XPARSED.get(T.key(callee))
        if S is None:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                t = ast.parse(T.read(callee))
            parent = {}
            for n in ast.walk(t):
                for c in ast.iter_child_nodes(n):
                    parent[id(c)] = n
            S = XPARSED[T.key(callee)] = Scopes(callee, t, parent, PyEval(callee, t).env, Budget())
        S.budget = Budget()
        out, xcalls = S.entry(name, pos, kw)
    except CapHit as e:
        gaps.append({"file": callee, "line": 1, "kind": "resolver cap", "dir": os.path.dirname(callee),
                     "detail": f"following {name}(...) stopped after {e}"})
        return res
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        gaps.append({"file": callee, "line": 1, "kind": "unparsed", "dir": os.path.dirname(callee),
                     "detail": f"following {name}(...): did not parse or resolve"})
        return res
    res.extend((it, callee) for it in out)
    if depth < XDEPTH:
        for target, fname, p2, k2, line in xcalls:
            for f2 in sorted(resolve_target(T, callee, target)):
                res.extend(cross_reads(T, f2, fname, p2, k2, depth + 1, gaps))
    return res


def resolve_target(T, path, target):
    """The files a module alias names: a spec_from_file_location path, or an import resolved from path's folder, the
    repo root and every top-level folder (the repo's sys.path.insert forms)."""
    if target[0] == "file":
        v = target[1]
        return {v[1]} & T.fileset if v[0] == "path" else set()
    _, mod, level = target
    parts = mod.split(".") if mod else []
    fdir = os.path.dirname(path)
    if level:
        base = fdir
        for _ in range(level - 1):
            base = os.path.dirname(base)
        bases = [base]
    elif parts and parts[0] in STDLIB:
        return set()
    else:
        bases = [fdir, ""] + T.tops
    hits = set()
    for b in bases:
        for c in ("/".join([b] + parts) + ".py", "/".join([b] + parts + ["__init__.py"])):
            c = norm(c.lstrip("/"))
            if c in T.fileset and c != path:
                hits.add(c)
        if hits:
            break
    return hits


def _empty_facts():
    return {"imports": [], "loads": [], "sys_path": [], "literals": [], "paths": [], "globs": [], "gaps": [],
            "loop_attrs": set(), "loop_names": set(), "hosts": set(), "computed": [], "xcalls": [], "dynamic_loader": False,
            "compiles": False}


def py_facts(path, src):
    """What one Python file says, from its own text (see _py_facts). A file the parser or the resolver cannot take
    (SyntaxError, RecursionError on a very deep expression, MemoryError) is an 'unparsed' gap over its folder."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            t = ast.parse(src)
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        F = _empty_facts()
        F["gaps"].append({"kind": "unparsed", "line": 1, "detail": "did not parse; its imports are unknown"})
        return F
    budget = Budget()      # one budget for the whole file: path evaluation, contexts and the computed-read scopes
    try:
        return _py_facts(path, src, t, budget)
    except CapHit as e:
        return salvage_facts(path, t, "resolver cap", f"resolver stopped after {e}; only imports and literal names traced")
    except (RecursionError, MemoryError) as e:
        return salvage_facts(path, t, "unparsed", f"too deep to resolve ({type(e).__name__}); only imports and literal names traced")


def walk_calls(t):
    """Every call in the tree that walks or globs a directory, by name alone (no evaluation): linear, never capped."""
    for node in ast.walk(t):
        if isinstance(node, ast.Call):
            f = node.func
            name = f.attr if isinstance(f, ast.Attribute) else f.id if isinstance(f, ast.Name) else None
            if name in ("walk", "listdir", "scandir", "glob", "iglob", "rglob", "iterdir") and \
                    not (isinstance(f, ast.Attribute) and isinstance(f.value, ast.Name) and f.value.id == "ast"):
                yield node


def salvage_walks(t, gaps, why):
    """A file whose computed reads were not traced still fails closed on its walks: each is an unresolved walk."""
    for node in walk_calls(t):
        gaps.append({"kind": "unresolved walk", "line": node.lineno, "detail": f"{_unparse(node)} ({why}; not traced)"})


def salvage_facts(path, t, kind, detail):
    """What a file says when the resolver stopped on it: its imports (run), the literal names in its strings (code files
    as run, the rest as read, the strictest reading of a name whose use was not traced), a gap over its folder, and an
    unresolved walk for every walk it makes. Linear passes only."""
    F = _empty_facts()
    fdir = os.path.dirname(path)
    F["gaps"].append({"kind": kind, "line": 1, "detail": detail})
    for node in ast.walk(t):
        if isinstance(node, ast.Import):
            for a in node.names:
                F["imports"].append((a.name, 0, node.lineno))
        elif isinstance(node, ast.ImportFrom):
            F["imports"].append((node.module or "", node.level, node.lineno))
            for a in node.names:
                F["imports"].append((((node.module + ".") if node.module else "") + a.name, node.level, node.lineno))
        elif isinstance(node, ast.Constant) and isinstance(node.value, str) and len(node.value) <= 4000:
            s_ = node.value
            cands = sorted(c for c in {s_.strip()} | set(re.findall(r"[\w.\-/]+\.[A-Za-z0-9]{1,6}\b", s_))
                           if c and "\n" not in c and len(c) < 300)
            for c in cands:
                F["literals"].append(((c,), "exec" if c.endswith(CODE_EXT) else "read", False, node.lineno))
    salvage_walks(t, F["gaps"], kind)
    return F


def _py_facts(path, src, t, budget):
    """Imports, loads, literal paths with the context they are used in, globs, sys.path entries, names it iterates into a
    run, computed reads, calls into other modules with a bound root, and the gaps a static reading cannot close."""
    F = _empty_facts()
    E = PyEval(path, t, budget)
    fdir = os.path.dirname(path)
    parent = {}
    nodes = list(ast.walk(t))
    for n in nodes:
        for c in ast.iter_child_nodes(n):
            parent[id(c)] = n
    docstr = set()
    for node in nodes:
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node.body:
            b = node.body[0]
            if isinstance(b, ast.Expr) and const_str(b.value) is not None:
                docstr.add(id(b.value))
    def walked(b):
        for c in ast.walk(b):
            budget.tick()
            yield c
    for node in nodes:     # names iterated by a loop whose body runs something (code_job.CI_TESTS in queue_ops.main_red)
        if isinstance(node, ast.For) and any(isinstance(c, ast.Call) and EXEC_FN.search(_fn(c)) for b in node.body for c in walked(b)):
            for n in ast.walk(node.iter):
                if isinstance(n, ast.Name):
                    F["loop_names"].add(n.id)
                if isinstance(n, ast.Attribute):
                    F["loop_attrs"].add(n.attr)
    used_in = {}
    for node in nodes:
        if isinstance(node, ast.Call):
            fn = _fn(node)
            kind = "exec" if EXEC_FN.search(fn) else "read" if READ_FN.search(fn) else None
            if kind:
                for n in walked(node):
                    nm = n.id if isinstance(n, ast.Name) else n.attr if isinstance(n, ast.Attribute) else None
                    if nm and used_in.get(nm) != "exec":
                        used_in[nm] = kind
    is_test = os.path.basename(path).startswith("test_")

    ctx_memo = {}

    def context(node):
        """'exec' | 'read' | 'named' | ('assign', names, best): how a literal is used; an assignment is settled later
        against the names every file iterates into a run. A node that passes its value up (a path call, a '/' or '+', a
        container, p.resolve()) has its parent's context, so each answer is memoised and a deep chain costs linear work."""
        chain, cur, res = [], node, None
        while res is None:
            if id(cur) in ctx_memo:
                res = ctx_memo[id(cur)]
                break
            budget.tick()
            chain.append(id(cur))
            p = parent.get(id(cur))
            if p is None:
                res = "named"
            elif isinstance(p, ast.Call):
                fn = _fn(p)
                if EXEC_FN.search(fn):
                    res = "exec"
                elif READ_FN.search(fn) and cur is not p.func:
                    res = "read"
                elif re.search(r"(exists|isfile|isdir|is_file|is_dir)$", fn):
                    res = "named"
                elif (PATHISH_FN.match(fn) or fn.endswith(".format")) and cur is not p.func:
                    cur = p
                elif cur is p.func and isinstance(cur, ast.Attribute) and cur.attr in PATH_PASS:
                    cur = p      # (ROOT / 'x').resolve(): the same path
                elif cur is p.func and isinstance(cur, ast.Attribute) and cur.attr in PATH_READ_METHODS:
                    mode = const_str(p.args[0]) if p.args else next((const_str(k.value) for k in p.keywords if k.arg == "mode"), None)
                    res = "named" if cur.attr == "open" and mode and re.search(r"[wax]", mode) and "+" not in mode else "read"
                else:
                    res = "named"
            elif isinstance(p, ast.Attribute) and p.value is cur and p.attr in PATH_PASS + PATH_READ_METHODS:
                cur = p      # the receiver of a path method: settled at the call
            elif isinstance(p, (ast.JoinedStr, ast.FormattedValue, ast.BinOp, ast.List, ast.Tuple, ast.Set, ast.keyword, ast.Starred, ast.Dict)):
                cur = p
            elif isinstance(p, (ast.Assign, ast.AnnAssign)):
                if is_test:
                    res = "named"     # a literal assigned in a test is a fixture for the test, not traced further
                else:
                    tg = p.targets if isinstance(p, ast.Assign) else [p.target]
                    names = sorted({x.id for x0 in tg for x in ast.walk(x0) if isinstance(x, ast.Name)} |
                                   {x.attr for x0 in tg for x in ast.walk(x0) if isinstance(x, ast.Attribute)})
                    best = "named"
                    for nm in names:
                        if used_in.get(nm) == "exec" or nm in F["loop_names"]:
                            best = "exec"
                            break
                        if used_in.get(nm) == "read":
                            best = "read"
                    res = "exec" if best == "exec" else ("assign", tuple(names), best)
            else:
                res = "named"
        for k in chain:
            ctx_memo[k] = res
        return res

    for node in nodes:
        if isinstance(node, ast.Call) and _fn(node) in ("sys.path.insert", "sys.path.append"):
            arg = node.args[-1] if node.args else None
            v = E.ev(arg) if arg is not None else None
            F["sys_path"].append((node.lineno, norm(v[1]) if v else None, _unparse(node)))
        if isinstance(node, ast.Import):
            for a in node.names:
                F["imports"].append((a.name, 0, node.lineno))
        elif isinstance(node, ast.ImportFrom):
            F["imports"].append((node.module or "", node.level, node.lineno))
            for a in node.names:
                F["imports"].append((((node.module + ".") if node.module else "") + a.name, node.level, node.lineno))
        elif isinstance(node, ast.Call):
            fn = _fn(node)
            if fn in ("importlib.import_module", "__import__", "import_module"):
                s_ = const_str(node.args[0]) if node.args else None
                if s_:
                    F["imports"].append((s_, 0, node.lineno))
                else:
                    F["gaps"].append({"kind": "dynamic import", "line": node.lineno, "detail": _unparse(node)})
            elif fn.endswith("spec_from_file_location") or fn in ("runpy.run_path", "runpy.run_module", "exec", "execfile"):
                a = node.args[1] if fn.endswith("spec_from_file_location") and len(node.args) > 1 else (node.args[0] if node.args else None)
                v = E.ev(a) if a is not None else None
                cand = None
                if v:
                    cand = norm(v[1]) if v[0] == "path" else norm(os.path.join(fdir, v[1]))
                literal_exec = fn == "exec" and node.args and isinstance(node.args[0], ast.Constant)
                F["loads"].append((cand, node.lineno, fn, literal_exec, _unparse(node)))
            elif re.search(r"(subprocess\.(run|call|check_call|check_output|Popen)|os\.(system|popen|exec\w*))$", fn):
                txt = _unparse(node, None)
                argv = node.args[0] if node.args else None
                literal = argv is not None and (const_str(argv) is not None or (isinstance(argv, (ast.List, ast.Tuple)) and all(const_str(e) is not None for e in argv.elts)))
                if not literal and re.search(r"python|sys\.executable|\.py\b|\bnode\b|bash|\bsh\b|\.sh\b|unittest", txt):
                    F["gaps"].append({"kind": "subprocess computed", "line": node.lineno, "detail": txt[:160]})
    for node in nodes:
        s_ = const_str(node) if isinstance(node, ast.Constant) else None
        if s_ is None or id(node) in docstr or len(s_) > 4000:
            continue
        F["hosts"] |= set(HOST_RE.findall(s_))
        cands = {s_.strip()} | set(re.findall(r"[\w.\-/]+\.[A-Za-z0-9]{1,6}\b", s_))
        cands = sorted(c for c in cands if c and "\n" not in c and len(c) < 300)
        full = [c2 for c0 in cands for b in (fdir, "", os.path.dirname(fdir)) for c2 in [norm(os.path.join(b, c0))] if c2]
        if not full:
            continue
        shell = bool(re.match(r"\s*(python3?|node|bash|sh)\s", s_)) and not is_test
        F["literals"].append((tuple(cands), context(node), shell, node.lineno))
    for node in nodes:
        if isinstance(node, (ast.Call, ast.BinOp)):
            try:
                v = E.ev(node)
            except Exception:
                v = None
            if v and v[0] == "path" and norm(v[1]):
                F["paths"].append((norm(v[1]), context(node), node.lineno))
        if isinstance(node, ast.Call):
            fn = _fn(node)
            if re.search(r"(glob\.glob|glob\.iglob|\.glob|\.rglob|os\.listdir|os\.scandir|os\.walk|\.iterdir)$", fn):
                spec = None
                if fn.startswith("glob.") and node.args:
                    v = E.ev(node.args[0])
                    if v and "*" in v[1]:
                        spec = ("glob", v[0], v[1])
                elif fn in ("os.listdir", "os.scandir", "os.walk") and node.args:
                    v = E.ev(node.args[0])
                    if v:
                        spec = ("dir", v[0], v[1], fn == "os.walk")
                elif isinstance(node.func, ast.Attribute):
                    v = E.ev(node.func.value)
                    a0 = const_str(node.args[0]) if node.args else ""
                    if v and v[0] == "path":
                        spec = ("attr", v[1], a0 or "*", fn.endswith("rglob"))
                F["globs"].append((spec, node.lineno, _unparse(node)))
    F["dynamic_loader"] = bool(re.search(r"import_module|spec_from_file_location|exec_module|run_path|\.load\(", src))
    F["computed"], F["xcalls"] = computed_paths(path, t, parent, E.env, F["gaps"], budget)
    F["compiles"] = bool(COMPILER.search(src))
    return F


def py_deps(T, path, sys_dirs, loop_attrs):
    """dep -> (kind, how) with kind exec/read/named, and the gaps, for one file of one revision."""
    k = T.key(path)
    F = FACTS.get(k)
    if F is None:
        F = FACTS[k] = py_facts(path, T.read(path))
    fdir = os.path.dirname(path)
    gaps = [dict(g, file=path, dir=fdir) for g in F["gaps"]]
    own = []
    for line, c, txt in F["sys_path"]:
        if c is not None and (c in T.dirs or c == ""):
            own.append(c)
        else:
            gaps.append({"file": path, "line": line, "kind": "sys.path computed", "dir": fdir, "detail": txt})
    out = {}
    rank = {"exec": 0, "read": 1, "named": 2}

    def add(f, kind, how):
        if f == path or f not in T.fileset:
            return
        if f not in out or rank[kind] < rank[out[f][0]]:
            out[f] = (kind, how)

    def resolve_mod(mod, level=0):
        parts = mod.split(".") if mod else []
        if level:
            base = fdir
            for _ in range(level - 1):
                base = os.path.dirname(base)
            cands = [base]
        else:
            cands = [fdir] + own
        hits = set()
        for b in cands:
            for c in ("/".join([b] + parts) + ".py", "/".join([b] + parts + ["__init__.py"])):
                c = norm(c.lstrip("/"))
                if c in T.fileset:
                    hits.add(c)
        if not hits and not level and not (parts and parts[0] in STDLIB):
            for b in [""] + sorted(sys_dirs) + T.tops:
                for c in ("/".join([b] + parts) + ".py", "/".join([b] + parts + ["__init__.py"])):
                    c = norm(c.lstrip("/"))
                    if c in T.fileset:
                        hits.add(c)
        return hits
    for mod, level, line in F["imports"]:
        for h in resolve_mod(mod, level):
            add(h, "exec", f"import {mod} ({path}:{line})")
    for cand, line, fn, literal_exec, txt in F["loads"]:
        if cand and cand in T.fileset:
            add(cand, "exec", f"{fn} ({path}:{line})")
        elif not literal_exec:
            gaps.append({"file": path, "line": line, "kind": "dynamic load", "dir": fdir, "detail": txt})

    def settle(ctx):
        if isinstance(ctx, tuple):
            return "exec" if any(n in loop_attrs for n in ctx[1]) else ctx[2]
        return ctx
    for cands, ctx, shell, line in F["literals"]:
        k_ = settle(ctx)
        if k_ == "named" and shell:
            k_ = "exec"      # a shell command string
        for c0 in cands:
            for b in (fdir, "", os.path.dirname(fdir)):
                c = norm(os.path.join(b, c0))
                if c and c in T.fileset and c != path:
                    add(c, k_, f"literal '{c0}' [{k_}] ({path}:{line})")
                    break
    for c, ctx, line in F["paths"]:
        k_ = settle(ctx)
        add(c, k_, f"path expression [{k_}] ({path}:{line})")
    globs = []
    for spec, line, txt in F["globs"]:
        pat = None
        if spec and spec[0] == "glob":
            s_ = spec[2]
            if spec[1] == "path":
                pat = norm(s_)
            else:
                pat = norm(os.path.join(fdir, s_))
                if pat and not T.match(pat):
                    pat = norm(s_)
        elif spec and spec[0] == "dir":
            _, typ, s_, walk = spec
            d = norm(s_) if typ == "path" else None
            if d not in T.dirs and d != "":
                for b in (fdir, ""):
                    dd = norm(os.path.join(b, s_))
                    if dd in T.dirs:
                        d = dd; break
            if d == "":
                gaps.append({"file": path, "line": line, "kind": "whole-repo read", "dir": None,
                             "detail": txt + " walks the repository root (read as text; not counted file by file)"})
                continue
            if d in T.dirs:
                pat = d + ("/**" if walk else "/*")
        elif spec and spec[0] == "attr":
            d = norm(spec[1])
            if d in T.dirs:
                pat = d + "/" + ("**/" if spec[3] else "") + spec[2]
        if pat:
            hits = T.tree(pat[:-3]) if pat.endswith("/**") else T.match(pat)
            for h in sorted(hits):
                k_ = "exec" if (h.endswith(".py") and F["dynamic_loader"]) else "read"
                add(h, k_, f"glob {pat} ({path}:{line})")
            globs.append(pat)
        else:
            gaps.append({"file": path, "line": line, "kind": "directory read computed", "dir": fdir, "detail": txt})
    items = [(it, path, "") for it in F.get("computed", [])]
    for target, fname, pos, kw, line in F.get("xcalls", []):
        # a call into another module with a bound root: what the callee reads with that binding is read here too
        for callee in sorted(resolve_target(T, path, target)):
            for it, f2 in cross_reads(T, callee, fname, pos, kw, 1, gaps):
                items.append((it, f2, f" via {fname}(...) called at {path}:{line}"))
    apply_computed(T, items, add, gaps, globs, F["dynamic_loader"])
    return out, gaps, own, globs


def apply_computed(T, items, add, gaps, globs, dynamic_loader):
    """Computed reads and runs [((kind, pattern, line, detail, how), file, via)] into deps, reach globs and gaps."""
    for (kind, pat, line, txt, how), f, via in items:
        def put(hits, shown):
            for h in sorted(hits):
                k_ = "exec" if kind == "exec" or (h.endswith(".py") and dynamic_loader) else "read"
                add(h, k_, f"computed path {shown} [{k_}] ({f}:{line}){via}")
        if how == "walk":
            gaps.append({"file": f, "line": line, "dir": None, "detail": txt + via, "kind": "unresolved walk"})
            continue
        parts = pat.split("/")
        i = next((k for k, x in enumerate(parts) if GLOBCH.search(x)), len(parts))
        prefix = "/".join(parts[:i])
        if how == "root":
            if i == len(parts):
                put({pat} & T.fileset, pat)
                continue
            if not has_literal(pat):
                gaps.append({"file": f, "line": line, "kind": "computed path at repo root", "dir": None, "detail": f"{pat}: {txt}{via}"})
                continue
            hits = set(T.match(pat))
            if "**/" in pat:
                hits |= T.match(pat.replace("**/", ""))
            put(hits, pat)
            globs.append(pat)
            if prefix:
                gaps.append({"file": f, "line": line, "kind": "computed path", "dir": prefix, "detail": f"{pat}: {txt}{via}"})
            continue
        # how == "tail": the root is unresolved; the literal tail is reached at the repo root and at any depth
        pats = [pat, "**/" + pat]
        hits = set()
        for g in pats:
            hits |= T.match(g) | (T.match(g.replace("**/", "")) if "**/" in g else set())
        put(hits, "{" + ", ".join(pats) + "}")
        globs.extend(pats)
        if i < len(parts) and prefix:
            for d in sorted(x for x in T.dirs if x == prefix or x.endswith("/" + prefix)):
                gaps.append({"file": f, "line": line, "kind": "computed path, unresolved root", "dir": d,
                             "detail": f"{{{pat}, **/{pat}}}: {txt}{via}"})


def js_deps(T, path):
    src = T.read(path)
    fdir, out, gaps = os.path.dirname(path), {}, []
    for i, l in enumerate(src.splitlines(), 1):
        for m in re.findall(r"""(?:require\(|import\s*\(|from\s+|import\s+)\s*['"](\.{1,2}/[^'"]+)['"]""", l):
            base = norm(os.path.join(fdir, m))
            if base is None:
                continue
            for c in (base, base + ".js", base + ".mjs", base + ".cjs", base + ".ts", base + ".json", base + "/index.js", base + "/index.ts"):
                if c in T.fileset:
                    out.setdefault(c, ("exec", f"js import '{m}' ({path}:{i})"))
        if re.search(r"""(?:require|import)\s*\(\s*[^'"\s)]""", l):
            gaps.append({"file": path, "line": i, "kind": "dynamic js import", "dir": fdir, "detail": l.strip()[:160]})
        for m in re.findall(r"""['"`]([\w.\-/]+\.[A-Za-z0-9]{1,6})['"`]""", l):
            for b in (fdir, ""):
                c = norm(os.path.join(b, m))
                if c and c in T.fileset and c != path:
                    out.setdefault(c, ("named", f"literal '{m}' ({path}:{i})")); break
    return out, gaps


# ---------------------------------------------------------------- policy (the repo's own reservations)
def _assign(tree_, name):
    for node in tree_.body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == name for t in node.targets):
            return node.value
    return None


def _regex_of(expr, env):
    """A re.compile(...) whose pattern is string constants and known `.pattern` attributes, with re.I flags."""
    if not (isinstance(expr, ast.Call) and _fn(expr) == "re.compile" and expr.args):
        raise PolicyError(f"not a literal re.compile: {ast.unparse(expr)[:80]}")

    def s(n):
        if const_str(n) is not None:
            return n.value
        if isinstance(n, ast.BinOp) and isinstance(n.op, ast.Add):
            return s(n.left) + s(n.right)
        if isinstance(n, ast.Attribute) and n.attr == "pattern":
            key = ast.unparse(n.value)
            if key in env:
                return env[key].pattern
        raise PolicyError(f"pattern not readable: {ast.unparse(n)[:80]}")
    flags = 0
    for f in expr.args[1:] + [k.value for k in expr.keywords if k.arg == "flags"]:
        for part in ast.unparse(f).replace(" ", "").split("|"):
            flags |= {"re.I": re.I, "re.IGNORECASE": re.I, "re.M": re.M, "re.S": re.S, "re.X": re.X}.get(part, 0)
    return re.compile(s(expr.args[0]), flags)


class Policy:
    """The reservations, read from worker/workflow_guard.py, worker/tier.py, worker/code_job.py and worker/transitions.py of
    one revision (the base in `route`). workflow_guard.py is run to get needs_owner; the others are read as literals."""
    def __init__(self, T):
        self.rev = getattr(T, "commit", None) or "working tree"
        src = T.read("worker/workflow_guard.py")
        if src is None:
            raise PolicyError("worker/workflow_guard.py missing at the policy revision")
        ns = {"__name__": "workflow_guard_policy"}
        exec(compile(src, "worker/workflow_guard.py", "exec"), ns)
        self.needs_owner, self.code_guard, self.control = ns["needs_owner"], ns["CODE_GUARD"], set(ns["CONTROL_WORKFLOWS"])
        tier, cj = ast.parse(T.read("worker/tier.py") or ""), ast.parse(T.read("worker/code_job.py") or "")
        refuse = _assign(cj, "REFUSE")
        mr = _assign(tier, "MERGE_REFUSE")
        man = _assign(tier, "MERGE_ALLOW_NOT")
        if refuse is None or mr is None or man is None:
            raise PolicyError("code_job.REFUSE, tier.MERGE_REFUSE or tier.MERGE_ALLOW_NOT not found")
        cj_refuse = _regex_of(refuse, {})
        self.merge_refuse = _regex_of(mr, {"CJ.REFUSE": cj_refuse, "code_job.REFUSE": cj_refuse})
        self.merge_allow_not = set(ast.literal_eval(man))
        oo = _assign(ast.parse(T.read("worker/transitions.py") or ""), "OWNER_ONLY")
        self.owner_only = sorted(ast.literal_eval(oo)) if oo is not None else []
        self.source = {"workflow_guard": "worker/workflow_guard.py needs_owner/CODE_GUARD/CONTROL_WORKFLOWS",
                       "tier": "worker/tier.py MERGE_REFUSE (with code_job.REFUSE), MERGE_ALLOW_NOT",
                       "owner_only_categories": self.owner_only, "extra": sorted(EXTRA_GUARD_FILES) + sorted(EXTRA_GUARD_DIRS)}

    def guard(self, path, text):
        """The reasons a path is reserved for the owner, or []."""
        why = []
        try:
            if self.needs_owner(path, text):
                why.append("workflow_guard.needs_owner")
        except Exception as e:      # fail closed
            why.append(f"workflow_guard.needs_owner raised {type(e).__name__}")
        if self.merge_refuse.search(path):
            why.append("tier.MERGE_REFUSE")
        if path in self.merge_allow_not:
            why.append("tier.MERGE_ALLOW_NOT")
        if path in EXTRA_GUARD_FILES:
            why.append(EXTRA_GUARD_FILES[path])
        for d, w in EXTRA_GUARD_DIRS.items():
            if path.startswith(d):
                why.append(w)
        return why


def spend_keys(T):
    """Secret-name prefixes that spend: router/engines.py PAID pools and the dollar-capped pools in worker/ledger.py CAPS."""
    pools = set()
    for f, name, test in (("router/engines.py", "PAID", lambda v: True), ("worker/ledger.py", "CAPS", lambda v: isinstance(v, dict) and "usd" in v)):
        src = T.read(f)
        node = _assign(ast.parse(src), name) if src else None
        if isinstance(node, ast.Dict):
            for k, v in zip(node.keys, node.values):
                try:
                    if const_str(k) and test(ast.literal_eval(v) if not isinstance(v, ast.Call) else True):
                        pools.add(k.value)
                except ValueError:
                    pools.add(k.value)
    pref = set(BILLED_COMPUTE)
    for p in pools:
        up = p.split("_")[0].upper()
        pref.add(POOL_ALIAS.get(up, up) + "_")
    return sorted(pools), tuple(sorted(pref))


# ---------------------------------------------------------------- workflows and the fixed point
def _dump(y, x):
    return y.dump(x, default_flow_style=False, sort_keys=True, Dumper=getattr(y, "CSafeDumper", y.SafeDumper))


YAML = {}


def load_yaml(y, T, path):
    """yaml.safe_load of one file, cached by blob (the C loader when present: same result, faster)."""
    k = T.key(path)
    if k not in YAML:
        try:
            YAML[k] = (y.load(T.read(path), Loader=getattr(y, "CSafeLoader", y.SafeLoader)), None)
        except Exception as e:
            YAML[k] = (None, e)
    if YAML[k][1] is not None:
        raise YAML[k][1]
    return YAML[k][0]


def perm_write(perms):
    """(write scopes, oidc) of a permissions value; unset counts as write (fail closed: the repo default is not visible)."""
    if perms is None or perms == "__unset__" or perms == "write-all":
        return ["*"], perms == "write-all"
    if isinstance(perms, dict):
        w = sorted(str(k) for k, v in perms.items() if v == "write")
        return w, perms.get("id-token") == "write"
    if perms in ("read-all", {}):
        return [], False
    return ["?"], False


def path_filters(on):
    """The on.push / on.pull_request / on.pull_request_target `paths` globs of a workflow (negations dropped: a keyed
    workflow's filter only ever widens what counts as its input)."""
    out = set()
    if isinstance(on, dict):
        for ev in ("push", "pull_request", "pull_request_target"):
            spec = on.get(ev)
            ps = spec.get("paths") if isinstance(spec, dict) else None
            for g in ([ps] if isinstance(ps, str) else ps or []):
                g = str(g).strip()
                if g and not g.startswith("!"):
                    out.add(g[2:] if g.startswith("./") else g)
    return sorted(out)


def workflow_jobs(T, y, gaps, spend_prefixes):
    jobs = []
    for rel in [f for f in T.files if re.match(r"^\.github/workflows/[^/]+\.ya?ml$", f)]:
        try:
            w = load_yaml(y, T, rel) or {}
        except Exception as e:
            gaps.append({"file": rel, "kind": "unparsed workflow", "dir": None, "detail": str(e)[:160]})
            jobs.append({"workflow": rel, "job": "*", "keyed": ["unparsed"], "entries": {}, "build_dirs": set(), "run_dirs": {},
                         "uploads": [], "needs": [], "outputs_used": False})
            continue
        if not isinstance(w, dict):
            continue
        top_perm = w.get("permissions", "__unset__")
        wenv = w.get("env") or {}
        wdefault = ((w.get("defaults") or {}).get("run") or {}).get("working-directory")
        on = w.get(True, w.get("on"))
        for jname, job in (w.get("jobs") or {}).items():
            job = job if isinstance(job, dict) else {}
            steps = [s if isinstance(s, dict) else {} for s in (job.get("steps") or [])]
            local_actions = [str(s.get("uses"))[2:].rstrip("/") for s in steps if str(s.get("uses", "")).startswith("./")]
            la_text = "".join(T.read(f"{la}/{a}") or "" for la in local_actions for a in ("action.yml", "action.yaml"))
            full = _dump(y, job) + "\n" + _dump(y, wenv) + "\n" + la_text
            secrets = sorted({m for m in SECRET_RE.findall(full) if m})
            holds = bool(SECRET_RE.search(full)) or "secrets" in job
            perms = job.get("permissions", top_perm)
            write, oidc = perm_write(perms)
            spend = sorted({f"key {s}" for s in secrets if s.startswith(spend_prefixes)} |
                           {f"{m} set" for m in PAID_ENV.findall(full)})
            reasons = []
            if holds:
                reasons.append("secret")
            if write:
                reasons.append("write-token")
            if spend:
                reasons.append("spend")
            if oidc:
                reasons.append("oidc")
            if job.get("uses"):
                reasons.append("reusable workflow")
            jwd = ((job.get("defaults") or {}).get("run") or {}).get("working-directory") or wdefault
            entries, build_dirs, strip, run_dirs = {}, set(), [], {}
            for st in steps:
                wv = st.get("with") or {}
                if "actions/checkout" in str(st.get("uses", "")) and wv.get("path") and not wv.get("repository") and \
                        str(wv.get("ref") or "main") in ("main", "${{ github.sha }}", "${{ github.ref }}"):
                    strip.append(str(wv["path"]).strip("./"))
            env_acc = {str(k): str(v) for k, v in list(wenv.items()) + list((job.get("env") or {}).items())}
            for i, st in enumerate(steps):
                senv = dict(env_acc)
                senv.update({str(k): str(v) for k, v in (st.get("env") or {}).items()})
                for m in re.finditer(r"""echo\s+["']?([A-Za-z_][A-Za-z_0-9]*)=([^"'\s>]+)["']?\s*>>\s*["']?\$GITHUB_ENV""", str(st.get("run", ""))):
                    env_acc.setdefault(m.group(1), m.group(2))
                wd = st.get("working-directory") or jwd
                bases = [b for b in ([norm(str(wd))] if wd and "${{" not in str(wd) and norm(str(wd)) is not None else []) if b] + [""]
                f_, d_, bb = set(), set(), bases
                if "run" in st:
                    named = set()
                    f_, d_, bb = scan_shell(T, str(st["run"]), bases, rel, gaps, env=senv, strip=strip, named=named)
                    for d in sorted(named):
                        run_dirs.setdefault(d, f"{rel}:{jname} step {i} names {d}/ on a run line")
                wtxt = "\n".join(str(v) for v in (st.get("with") or {}).values())
                if wtxt:
                    f2, d2, _ = scan_shell(T, wtxt, bases, rel, gaps, env=senv, strip=strip)
                    f_, d_ = f_ | f2, d_ | d2
                for x in sorted(f_):
                    entries.setdefault(x, f"{rel}:{jname} step {i} ({(st.get('name') or str(st.get('run', '')))[:40]!r})")
                if "run" in st and BUILD_TOOLS.search(str(st["run"])):
                    build_dirs |= {b for b in bb if b}
                for d in sorted(d_):
                    if "run" in st and re.search(r"(rsync|cp\s+-r|scp|wrangler|vercel|deploy|tar|zip|python3?\s+-m\s+(unittest|pytest))[^\n]*" + re.escape(d.split("/")[-1]), str(st["run"])):
                        build_dirs.add(d)
            if rel == ".github/workflows/review.yml" and jname == "review":
                for x in sorted(T.tree("router/review")):
                    entries.setdefault(x, "review.yml prompt allowlist router/review/**")
            for b in sorted(build_dirs):
                for x in sorted(T.tree(b)):
                    if not (x.endswith(".md") or os.path.basename(x).startswith("test_")):
                        entries.setdefault(x, f"{rel}:{jname} builds, deploys or tests {b}/")
            for la in local_actions:
                for x in sorted(T.tree(la)):
                    entries.setdefault(x, f"local action {la}")
                for a in ("action.yml", "action.yaml"):
                    txt = T.read(f"{la}/{a}")
                    if txt:
                        try:
                            ay = y.safe_load(txt) or {}
                        except Exception:
                            ay = {}
                        runs = ay.get("runs") or {} if isinstance(ay, dict) else {}
                        if runs.get("main"):
                            c = norm(os.path.join(la, str(runs["main"])))
                            if c in T.fileset:
                                entries.setdefault(c, "local action main")
                        for s in runs.get("steps") or []:
                            f_, _, _ = scan_shell(T, str((s or {}).get("run", "")), [la, ""], f"{la}/{a}", gaps)
                            for x in sorted(f_):
                                entries.setdefault(x, f"local action {la} step")
            if isinstance(job.get("uses"), str) and job["uses"].startswith("./"):
                c = norm(job["uses"][2:].split("@")[0])
                if c in T.fileset:
                    entries.setdefault(c, "reusable workflow called")
            uploads = [str((s.get("with") or {}).get("name", "")) for s in steps if "upload-artifact" in str(s.get("uses", ""))]
            downloads = [s for s in steps if "download-artifact" in str(s.get("uses", ""))]
            needs = job.get("needs") or []
            needs = [needs] if isinstance(needs, str) else list(needs)
            for s in downloads:
                wv = s.get("with") or {}
                if wv.get("run-id"):
                    gaps.append({"file": rel, "kind": "artifact from another run", "dir": None, "detail": f"{jname}: run-id {wv.get('run-id')}"})
            jobs.append({"workflow": rel, "job": jname, "keyed": reasons, "secrets": secrets, "write": write, "oidc": oidc,
                         "spend": spend, "entries": entries, "build_dirs": build_dirs, "run_dirs": run_dirs, "uploads": uploads,
                         "downloads": bool(downloads), "needs": needs, "outputs_used": bool(re.search(r"needs\.[\w-]+\.outputs", full)),
                         "triggers": sorted(map(str, on)) if isinstance(on, (dict, list)) else [str(on)],
                         "path_filters": path_filters(on)})
    return jobs


def analyze(T, policy=None):
    """The reach map of one revision: {file: {class, why}} plus jobs, gaps and globs."""
    y = _yaml()
    policy = policy or Policy(T)
    pools, prefixes = spend_keys(T)
    gaps = []
    jobs = workflow_jobs(T, y, gaps, prefixes)
    # names any file iterates into a run (a string list run as tests elsewhere: code_job.CI_TESTS -> queue_ops.main_red)
    loop_attrs, sys_dirs = set(), set()
    for f in T.files:
        if f.endswith(".py"):
            k = T.key(f)
            if k not in FACTS:
                FACTS[k] = py_facts(f, T.read(f))
            loop_attrs |= FACTS[k]["loop_attrs"]
    cache, pyglobs = {}, {}

    def deps(p):
        if p in cache:
            return cache[p]
        if p.endswith(".py"):
            out, g, own, gl = py_deps(T, p, sys_dirs, loop_attrs)
            sys_dirs.update(own)
            pyglobs[p] = gl
        elif p.endswith((".sh", ".bash")):
            g = []
            f_, _, _ = scan_shell(T, T.read(p), [os.path.dirname(p), ""], p, g)
            for x in g:
                if x.get("dir") is None and x["kind"] != "interpreter on unresolved path":
                    x["dir"] = os.path.dirname(p)
            out = {x: ("exec" if x.endswith(CODE_EXT) else "read", f"named in {p}") for x in f_}
        elif p.endswith((".js", ".mjs", ".cjs", ".ts")):
            out, g = js_deps(T, p)
        elif os.path.basename(p) in ("wrangler.toml", "wrangler.jsonc", "wrangler.json", "package.json", "Dockerfile"):
            d0 = os.path.dirname(p)
            out = {x: ("exec", f"built or deployed with {p}") for x in T.tree(d0)
                   if not os.path.basename(x).startswith("test_") and not x.endswith(".md")} if d0 else {}
            g = []
        else:
            out, g = {}, []
        cache[p] = (out, g)
        return cache[p]

    allowed = [("exec",), ("exec", "read"), ("exec", "read", "named")]
    level, via, followed = {}, {}, set()
    for _round in range(2):     # twice, so sys.path folders learned late are applied
        cache.clear(); level.clear(); via.clear(); followed.clear()
        for j in jobs:
            if not j["keyed"]:
                continue
            tag = f"{j['workflow']}:{j['job']}"
            for lvl, ok in enumerate(allowed):
                todo = []

                def mark(f, how):
                    if f not in level or lvl < level[f]:
                        level[f], via[f] = lvl, how
                for e, how in sorted(j["entries"].items()):
                    k = "exec" if (e.endswith(CODE_EXT) or "builds" in how or "action" in how or "reusable" in how) else "read"
                    if k in ok:
                        mark(e, f"{tag}: {how}")
                        if k == "exec":
                            todo.append(e)
                seen = set(todo)
                while todo:
                    p = todo.pop()
                    if lvl == 0:
                        followed.add(p)
                    for d, (k, how) in deps(p)[0].items():
                        if k not in ok or d in seen:
                            continue
                        seen.add(d); mark(d, how)
                        if k == "exec" or (k == "named" and d.endswith(CODE_EXT)):
                            todo.append(d)      # a file only read is not run: its own imports are not followed
    # gaps that count: in workflows, in keyed-exec files
    live_gaps = gaps + [g for p in sorted(followed) for g in deps(p)[1]]
    # C sources that keyed code takes in are compiled and run when keyed code calls a C compiler (runner/jail.py)
    cc = [p for p in sorted(followed) if p.endswith((".py", ".sh", ".bash")) and COMPILER.search(T.read(p) or "")]
    if cc:
        for f in [f for f, lv in level.items() if lv == 1 and f.endswith(C_SRC)]:
            level[f], via[f] = 0, f"{via[f]}; a C source, and keyed code compiles C ({cc[0]})"
    # artifacts and job outputs an unkeyed job hands to a keyed one: what the producer runs, and what it reads, is keyed-read
    # directories a keyed job names on a run line: everything under them is what the job works on
    run_dirs = {}
    for j in jobs:
        if j["keyed"]:
            for d, how in sorted(j.get("run_dirs", {}).items()):
                run_dirs.setdefault(d, how)
                for f in sorted(T.tree(d)):
                    if f not in level or level[f] > 1:
                        level[f], via[f] = 1, how
    by = {(j["workflow"], j["job"]): j for j in jobs}
    fed = {}
    for j in jobs:
        if not j["keyed"] or not (j.get("downloads") or j.get("outputs_used")):
            continue
        for n in j["needs"]:
            p = by.get((j["workflow"], n))
            if not p or p["keyed"] or not (p["uploads"] or j.get("outputs_used")):
                continue
            seen = {e for e in p["entries"]}
            todo = sorted((e for e in seen if e.endswith(CODE_EXT)), reverse=True)
            read = {}
            for d, how in sorted(p.get("run_dirs", {}).items()):
                for f in sorted(T.tree(d)):
                    read.setdefault(f, f"named on a run line of unkeyed {p['workflow']}:{p['job']} ({how})")
                run_dirs.setdefault(d, f"a run line of unkeyed {p['workflow']}:{p['job']}, which feeds keyed {j['job']}")
            while todo:
                q = todo.pop()
                out_, g_ = deps(q)
                live_gaps.extend(g_)      # a computed read in the producer feeds the keyed job too
                for d, (k, how) in sorted(out_.items()):
                    if k == "exec" and d not in seen:
                        seen.add(d); todo.append(d)
                    elif k == "read":
                        read.setdefault(d, how)      # taken in as data: keyed-read, not run, not scanned as code
            for f in sorted(seen):
                fed.setdefault(f, f"produced by unkeyed {p['workflow']}:{p['job']} for keyed {j['job']}")
            for f, how in read.items():
                fed.setdefault(f, f"read by unkeyed {p['workflow']}:{p['job']} into what keyed {j['job']} takes in: {how}")
    # the on.push / on.pull_request `paths` filters of a workflow with a keyed job: the files it is started for
    filt = {}
    for j in jobs:
        if j["keyed"]:
            for g in j.get("path_filters", []):
                filt.setdefault(g, f"path filter {g} of {j['workflow']} (keyed job {j['job']})")
    filtered = {}
    for g, how in sorted(filt.items()):
        for f in T.match(g) | (T.match(g.replace("**/", "")) if "**/" in g else set()):
            filtered.setdefault(f, how)
    uniq = {}
    for g in live_gaps:
        uniq.setdefault((g["file"], g.get("line"), g["kind"], g.get("detail"), g.get("dir")), g)
    live_gaps = list(uniq.values())
    live_gaps.sort(key=lambda g: (g["kind"], g["file"], g.get("line") or 0, str(g.get("detail")), str(g.get("dir"))))
    gap_dirs, repo_gap = {}, None
    for g in live_gaps:
        if g["kind"] in GAP_COVERS_DIR and g.get("dir") is not None:
            gap_dirs.setdefault(g["dir"], f"{g['kind']} at {g['file']}:{g.get('line', '?')}")
        if g["kind"] in GAP_COVERS_REPO and repo_gap is None:
            n = sum(1 for x in live_gaps if x["kind"] in GAP_COVERS_REPO)
            repo_gap = f"{g['kind']} at {g['file']}:{g.get('line', '?')} ({g['detail'][:80]})" + (f" and {n - 1} more" if n > 1 else "")
    files = {}
    names = ["keyed-exec", "keyed-read", "unknown"]
    for f in T.files:
        why = policy.guard(f, T.read(f) if f.startswith(".github/") else None)
        if why:
            files[f] = {"class": "guard", "why": "; ".join(why)}
        elif f in level and level[f] < 2:
            files[f] = {"class": names[level[f]], "why": via[f]}
        elif f in fed:
            files[f] = {"class": "keyed-read", "why": fed[f]}
        elif f in filtered:
            files[f] = {"class": "keyed-read", "why": filtered[f]}
        elif f in level:
            files[f] = {"class": "unknown", "why": "named in keyed code, use not traced: " + via[f]}
        elif os.path.dirname(f) in gap_dirs:
            files[f] = {"class": "unknown", "why": "in a gap folder: " + gap_dirs[os.path.dirname(f)]}
        elif repo_gap:
            files[f] = {"class": "unknown", "why": "keyed code walks files it cannot bound: " + repo_gap}
        else:
            files[f] = {"class": "unseen", "why": "not reached, in no gap folder"}
    reach_globs = sorted({g for p in cache for g in pyglobs.get(p, []) if g and has_literal(g)} | {b.rstrip("/") + "/**" for j in jobs if j["keyed"] for b in j["build_dirs"]} | set(filt))
    return {"rev": getattr(T, "commit", None) or "working tree", "files": files, "jobs": jobs, "gaps": live_gaps,
            "gap_dirs": gap_dirs, "repo_gap": repo_gap, "run_dirs": run_dirs, "reach_globs": reach_globs, "spend_pools": pools,
            "policy": policy}


def class_of_new(M, path):
    """A path absent from a revision: unknown if a keyed glob, a keyed build/deploy folder, a keyed run-line folder or a
    gap folder would take it in, or an unresolved walk takes in every file; else None."""
    for g in M["reach_globs"]:
        if fnmatch.fnmatchcase(path, g) or (g.endswith("/**") and path.startswith(g[:-2])):
            return {"class": "unknown", "why": f"new path under keyed glob {g}"}
    for d, how in sorted(M.get("run_dirs", {}).items()):
        if path.startswith(d + "/"):
            return {"class": "unknown", "why": f"new path under {how}"}
    if os.path.dirname(path) in M["gap_dirs"]:
        return {"class": "unknown", "why": "new path in a gap folder: " + M["gap_dirs"][os.path.dirname(path)]}
    if M.get("repo_gap"):
        return {"class": "unknown", "why": "new path; " + M["repo_gap"]}
    return None


# ---------------------------------------------------------------- capability deltas
def _on(y, text):
    try:
        w = y.safe_load(text or "") or {}
    except Exception:
        return None, None
    if not isinstance(w, dict):
        return None, None
    return w, w.get(True, w.get("on"))


def _uses(y, text):
    out = set()
    try:
        w = y.safe_load(text or "") or {}
    except Exception:
        return out
    for job in ((w.get("jobs") if isinstance(w, dict) else None) or {}).values():
        if not isinstance(job, dict):
            continue
        if isinstance(job.get("uses"), str):
            out.add(job["uses"])
        for s in job.get("steps") or []:
            if isinstance(s, dict) and isinstance(s.get("uses"), str):
                out.add(s["uses"])
    if isinstance(w, dict) and isinstance(w.get("runs"), dict):
        for s in w["runs"].get("steps") or []:
            if isinstance(s, dict) and isinstance(s.get("uses"), str):
                out.add(s["uses"])
    return out


def _perms(y, text):
    w, _ = _on(y, text)
    out = {}
    if not w:
        return out
    top = w.get("permissions", "__unset__")
    for n, job in (w.get("jobs") or {}).items():
        if isinstance(job, dict):
            ws, oidc = perm_write(job.get("permissions", top))
            out[n] = set(ws) | ({"id-token"} if oidc else set())
    return out


def deltas(y, changed, bt, ht, bmap, hmap, prefixes):
    """Capability changes a diff makes, whatever the files' classes."""
    out = []
    paid = re.compile(PAID_ENV.pattern + "|" + "|".join(re.escape(p) + r"[A-Z_0-9]*" for p in prefixes)) if prefixes else PAID_ENV
    deploy_dirs = set()
    for M in (bmap, hmap):
        for j in M["jobs"]:
            if j["keyed"]:
                deploy_dirs |= j["build_dirs"]
    for p in changed:
        b, h = bt.read(p), ht.read(p)
        bb, hh = b or "", h or ""
        is_ci = p.startswith(".github/")
        if is_ci:
            new = sorted(set(SECRET_RE.findall(hh)) - set(SECRET_RE.findall(bb)) - {""})
            if new or ("secrets: inherit" in hh and "secrets: inherit" not in bb):
                out.append({"kind": "new secret reference", "file": p, "detail": ", ".join(new) or "secrets: inherit"})
        if re.match(r"^\.github/workflows/[^/]+\.ya?ml$", p):
            pb, ph = _perms(y, b) if b is not None else {}, _perms(y, h) if h is not None else {}
            for job, ws in sorted(ph.items()):
                up = sorted(ws - pb.get(job, set()))
                if up:
                    out.append({"kind": "permission raised to write", "file": p, "detail": f"{job}: {', '.join(up)}"})
            _, ob = _on(y, b) if b is not None else (None, None)
            _, oh = _on(y, h) if h is not None else (None, None)

            def trig(o):
                return set(map(str, o)) if isinstance(o, (dict, list)) else ({str(o)} if o else set())
            risky = sorted((trig(oh) - trig(ob)) & {"pull_request_target", "workflow_run", "issue_comment"})
            if risky:
                out.append({"kind": "new risky trigger", "file": p, "detail": ", ".join(risky)})
        if is_ci and p.endswith((".yml", ".yaml")):
            ub, uh = _uses(y, b) if b is not None else set(), _uses(y, h) if h is not None else set()
            for u in sorted(uh - ub):
                if u.startswith("./"):
                    continue
                ref = u.split("@", 1)[1] if "@" in u else ""
                pinned = bool(re.fullmatch(r"[0-9a-f]{40}", ref)) or (u.startswith("docker://") and "@sha256:" in u)
                out.append({"kind": "new third-party action" if pinned else "new unpinned third-party action", "file": p, "detail": u})
        live = [(M["files"].get(p) or {}).get("class", "unseen") for M in (bmap, hmap)]
        for kind, rx in (("paid marker", paid), ("pause guard", PAUSE_RE)):
            if p.endswith((".md", ".txt")) or live == ["unseen", "unseen"]:
                break      # a mention in prose, or in a file no keyed job reaches on either side, spends and stops nothing
            nb, nh = len(rx.findall(bb)), len(rx.findall(hh))
            if nb != nh:
                out.append({"kind": f"{kind} {'added' if nh > nb else 'removed'}", "file": p, "detail": f"{nb} -> {nh}"})
        if h is not None and b is None and p.endswith(".py"):
            stem = os.path.basename(p)[:-3]
            name = os.path.basename(os.path.dirname(p)) if stem == "__init__" else stem
            if name in STDLIB:
                out.append({"kind": "new stdlib-shadowing module", "file": p, "detail": name})
        if DEP_FILES.search(p):
            d = os.path.dirname(p)
            keyed = any((M["files"].get(p) or {}).get("class", "unseen") not in ("unseen",) for M in (bmap, hmap))
            if keyed or any(d == x or d.startswith(x + "/") for x in deploy_dirs):
                out.append({"kind": "dependency change in a deploy or keyed directory", "file": p, "detail": d or "(root)"})
        if any((M["files"].get(p) or {}).get("class") == "keyed-exec" for M in (bmap, hmap)):
            new = sorted(set(HOST_RE.findall(hh)) - set(HOST_RE.findall(bb)))
            if new:
                out.append({"kind": "new outbound host in keyed-exec code", "file": p, "detail": ", ".join(new)})
    return out


# ---------------------------------------------------------------- commands
def changed_files(repo, base, head):
    mb = subprocess.run(["git", "-C", repo, "merge-base", base, head], capture_output=True, text=True)
    left = mb.stdout.strip() if mb.returncode == 0 and mb.stdout.strip() else base
    out = subprocess.run(["git", "-C", repo, "diff", "--name-only", "--no-renames", "-z", left, head], capture_output=True, check=True).stdout.decode()
    return left, sorted(p for p in out.split("\0") if p)


def tool_digest():
    with open(os.path.abspath(__file__), "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()[:16]


def route(repo, base, head, policy_rev=None):
    y = _yaml()
    left, changed = changed_files(repo, base, head)
    bt, ht = Tree(repo, left), Tree(repo, head)
    pt = Tree(repo, policy_rev) if policy_rev else Tree(repo, base)
    policy = Policy(pt)
    bmap, hmap = analyze(bt, policy), analyze(ht, policy)
    classes, unknown = {}, {}
    for p in changed:
        sides = {}
        for side, T, M in (("base", bt, bmap), ("head", ht, hmap)):
            c = M["files"].get(p) or class_of_new(M, p)
            if c:
                sides[side] = c
        worst = max((c["class"] for c in sides.values()), key=ORDER.index, default="unseen")
        classes[p] = {"class": worst, **{s: c["class"] for s, c in sides.items()}}
        if worst == "unknown":
            unknown[p] = "; ".join(sorted({c["why"] for c in sides.values() if c["class"] == "unknown"}))
    _, prefixes = spend_keys(pt)
    d = deltas(y, changed, bt, ht, bmap, hmap, prefixes)
    from_classes = max((ROUTE_OF[c["class"]] for c in classes.values()), key=ROUTES.index, default="unseen")
    final = from_classes
    if d and ROUTES.index(final) < ROUTES.index("keyed"):
        final = "keyed"
    for T in (bt, ht, pt):
        T.close()
    return {"route": final, "route_from_classes": from_classes, "base": bt.commit, "head": ht.commit, "policy_rev": policy.rev,
            "classes": classes, "deltas": d, "unknown_reasons": unknown,
            "policy_version": POLICY_VERSION, "tool_sha256": tool_digest()}


def map_json(repo, rev=None):
    T = Tree(repo, rev)
    M = analyze(T)
    T.close()
    counts = {}
    for v in M["files"].values():
        counts[v["class"]] = counts.get(v["class"], 0) + 1
    return {"rev": M["rev"], "policy_version": POLICY_VERSION, "tool_sha256": tool_digest(), "policy": M["policy"].source,
            "counts": dict(sorted(counts.items(), key=lambda x: ORDER.index(x[0]))),
            "keyed_jobs": [{"job": f"{j['workflow']}:{j['job']}", "why": j["keyed"], "secrets": j.get("secrets", []),
                            "write": j.get("write", []), "spend": j.get("spend", [])} for j in M["jobs"] if j["keyed"]],
            "unkeyed_jobs": [f"{j['workflow']}:{j['job']}" for j in M["jobs"] if not j["keyed"]],
            "spend_pools": M["spend_pools"], "gap_dirs": M["gap_dirs"], "repo_gap": M["repo_gap"], "run_dirs": M["run_dirs"],
            "reach_globs": M["reach_globs"],
            "gaps": sorted(({k: g.get(k) for k in ("file", "line", "kind", "dir", "detail")} for g in M["gaps"]),
                           key=lambda g: (g["kind"], g["file"], g["line"] or 0, g["detail"])),
            "files": M["files"]}


def _md(s):
    """A value safe inside a markdown table cell: no column break, code span, link, image or HTML from a path or detail."""
    s = str(s)[:300].replace("\\", "\\\\").replace("`", "'").replace("\n", " ")     # cut first: never half an escape
    return re.sub(r"([|\[\]()<])", r"\\\1", s)


def summary(out):
    """Markdown for the job summary: the route, why, and every changed file's class."""
    L = [f"## merge-gate (report-only): route **{out['route']}**", "",
         f"Base `{out['base'][:12]}`, head `{out['head'][:12]}`, policy from `{out['policy_rev'][:12]}`, {out['policy_version']}, "
         f"tool {out['tool_sha256']}. From file classes: {out['route_from_classes']}. This changes no merge and no route.", ""]
    if out["deltas"]:
        L += ["### Capability changes", "", "| kind | file | detail |", "|---|---|---|"]
        L += [f"| {_md(d['kind'])} | {_md(d['file'])} | {_md(d['detail'])} |" for d in out["deltas"]] + [""]
    L += ["### Changed files", "", "| file | class | base | head |", "|---|---|---|---|"]
    rows = sorted(out["classes"].items(), key=lambda x: (-ORDER.index(x[1]["class"]), x[0]))
    L += [f"| {_md(p)} | {c['class']} | {c.get('base', 'absent')} | {c.get('head', 'absent')} |" for p, c in rows[:300]]
    if len(rows) > 300:
        L.append(f"| ... {len(rows) - 300} more | | | |")
    if out["unknown_reasons"]:
        L += ["", "### Why unknown", ""] + [f"- {_md(p)}: {_md(w)}" for p, w in sorted(out["unknown_reasons"].items())[:100]]
    return "\n".join(L) + "\n"


def main(argv):
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", nargs="?", choices=["map", "route"], default="map")
    ap.add_argument("--json", action="store_true", help="print the map as JSON (the default output)")
    ap.add_argument("--rev", help="revision for the map (default: the working tree)")
    ap.add_argument("--base"); ap.add_argument("--head")
    ap.add_argument("--policy-rev", help="revision to read the reservations from (default: --base)")
    ap.add_argument("--summary", help="route: also append a markdown summary to this file (the job summary)")
    ap.add_argument("--repo", default=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    a = ap.parse_args(argv)
    try:
        if a.cmd == "route":
            if not (a.base and a.head):
                ap.error("route needs --base and --head")
            out = route(a.repo, a.base, a.head, a.policy_rev)
            if a.summary:
                with open(a.summary, "a") as fh:
                    fh.write(summary(out))
        else:
            out = map_json(a.repo, a.rev)
    except (PolicyError, subprocess.CalledProcessError) as e:
        err = {"route": "unknown", "error": f"{type(e).__name__}: {e}", "policy_version": POLICY_VERSION}
        print(json.dumps(err))
        if a.summary:
            with open(a.summary, "a") as fh:
                fh.write(f"## merge-gate (report-only): route **unknown**\n\nNot judged: {_md(err['error'])}\n")
        return 2
    print(json.dumps(out, indent=1, sort_keys=True, default=sorted))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
