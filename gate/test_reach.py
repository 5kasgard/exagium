"""gate/reach.py on small repos built in temp folders with git: keyed detection, the fixed point, guards read from the
repo's own policy files, unknown on dynamic loads, every capability delta, route = strictest class, and head files read
from git objects rather than the working tree. Standard library and PyYAML only (the system python3 on the runners)."""
import json
import os
import subprocess
import sys
import tempfile
import textwrap
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import reach  # noqa: E402

POLICY = {
    "worker/workflow_guard.py": '''
        import os, re
        CODE_GUARD = re.compile(r"^(AGENTS\\.md|special/guarded\\.py)$")
        CONTROL_WORKFLOWS = {"ctl.yml"}
        def needs_owner(path, text=None):
            path = str(path or "")
            return bool(CODE_GUARD.match(path)) or path.startswith(".github/")
        ''',
    "worker/code_job.py": '''
        import re
        REFUSE = re.compile(r"^\\.github/|^worker/ledger\\.py$", re.I)
        CI_TESTS = ["pkg/test_a.py"]
        ''',
    "worker/tier.py": '''
        import re
        import code_job as CJ
        MERGE_REFUSE = re.compile(CJ.REFUSE.pattern + r"|^router/engines\\.py$", re.I)
        MERGE_ALLOW_NOT = {"experiments/run_one.py"}
        ''',
    "worker/transitions.py": 'OWNER_ONLY = {"guard-merge": "g", "keyed-merge": "k"}\n',
    "router/engines.py": 'PAID = {"cerebras": dict(calls_per_day=1)}\n',
    "worker/ledger.py": 'CAPS = {"groq": {"calls": 1}, "anthropic": {"calls": 1, "usd": 0.3}}\n',
}

WF_HEAD = "on: workflow_dispatch\n"


def wf(perms, body, env=None, extra_job=""):
    e = f"    env:\n" + "".join(f"      {k}: {v}\n" for k, v in env.items()) if env else ""
    return (f"{WF_HEAD}permissions: {perms}\njobs:\n  a:\n    runs-on: ubuntu-24.04\n{e}    steps:\n"
            + "".join(f"      - run: {line}\n" for line in body) + extra_job)


class Repo:
    def __init__(self, files):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = self.tmp.name
        self.git("init", "-q", "-b", "main")
        self.write({**{k: textwrap.dedent(v) for k, v in POLICY.items()}, **files})
        self.base = self.commit("base")

    def git(self, *a):
        return subprocess.run(["git", "-C", self.path, "-c", "user.name=t", "-c", "user.email=t@t.invalid", *a],
                              capture_output=True, text=True, check=True).stdout.strip()

    def write(self, files):
        for p, t in files.items():
            full = os.path.join(self.path, p)
            if t is None:
                if os.path.exists(full):
                    os.remove(full)
                continue
            os.makedirs(os.path.dirname(full), exist_ok=True)
            with open(full, "w") as fh:
                fh.write(t)

    def commit(self, msg):
        self.git("add", "-A")
        self.git("commit", "-q", "--allow-empty", "-m", msg)
        return self.git("rev-parse", "HEAD")

    def map(self, rev=None):
        T = reach.Tree(self.path, rev)
        m = reach.analyze(T)
        T.close()
        return m

    def cls(self, rev=None):
        return {f: v["class"] for f, v in self.map(rev)["files"].items()}

    def route(self, files, branch="pr"):
        self.git("checkout", "-q", "-b", branch, self.base)
        self.write(files)
        head = self.commit("head")
        self.git("checkout", "-q", "main")
        return reach.route(self.path, self.base, head)

    def close(self):
        self.tmp.cleanup()


BASIC = {
    ".github/workflows/secret.yml": wf("{contents: read}", ["python3 a/s.py"], env={"K": "${{ secrets.K }}"}),
    ".github/workflows/write.yml": wf("{contents: write}", ["python3 a/w.py"]),
    ".github/workflows/oidc.yml": wf("{contents: read, id-token: write}", ["python3 a/o.py"]),
    ".github/workflows/spend.yml": wf("{contents: read}", ["python3 a/p.py"], env={"ROUTER_PAID_CALLS": "'3'"}),
    ".github/workflows/clean.yml": wf("{contents: read}", ["python3 a/c.py"]),
    "a/s.py": "import helper\nimport sys, os\nsys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'lib'))\nimport libmod\n",
    "a/helper.py": "X = 1\n",
    "lib/libmod.py": "Y = 2\n",
    "a/w.py": "print(open('data/in.json').read())\n",
    "data/in.json": "{}\n",
    "a/o.py": "pass\n", "a/p.py": "pass\n", "a/c.py": "import cdep\n", "a/cdep.py": "pass\n",
    "special/guarded.py": "pass\n", "router/engines.py": 'PAID = {"cerebras": dict(calls_per_day=1)}\n',
    "experiments/run_one.py": "pass\n", "notes/free.md": "hello\n",
}


class Keyed(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.r = Repo(BASIC)
        cls.m = cls.r.map()
        cls.c = {f: v["class"] for f, v in cls.m["files"].items()}

    @classmethod
    def tearDownClass(cls):
        cls.r.close()

    def test_secret_write_oidc_and_spend_make_a_job_keyed(self):
        why = {j["workflow"].split("/")[-1]: j["keyed"] for j in self.m["jobs"]}
        self.assertIn("secret", why["secret.yml"])
        self.assertIn("write-token", why["write.yml"])
        self.assertIn("oidc", why["oidc.yml"])
        self.assertIn("spend", why["spend.yml"])
        self.assertEqual(why["clean.yml"], [])
        for f in ("a/s.py", "a/w.py", "a/o.py", "a/p.py"):
            self.assertEqual(self.c[f], "keyed-exec", f)

    def test_unkeyed_job_leaves_its_files_free(self):
        self.assertEqual(self.c["a/c.py"], "unseen")
        self.assertEqual(self.c["a/cdep.py"], "unseen")
        self.assertEqual(self.c["notes/free.md"], "unseen")

    def test_imports_are_followed_including_sys_path_insert(self):
        self.assertEqual(self.c["a/helper.py"], "keyed-exec")
        self.assertEqual(self.c["lib/libmod.py"], "keyed-exec")

    def test_literal_read_is_keyed_read(self):
        self.assertEqual(self.c["data/in.json"], "keyed-read")

    def test_guards_come_from_the_repo_policy_files(self):
        self.assertEqual(self.c["special/guarded.py"], "guard")           # workflow_guard.CODE_GUARD
        self.assertIn("workflow_guard.needs_owner", self.m["files"]["special/guarded.py"]["why"])
        self.assertEqual(self.c["router/engines.py"], "guard")            # tier.MERGE_REFUSE
        self.assertEqual(self.c["worker/ledger.py"], "guard")             # code_job.REFUSE inside MERGE_REFUSE
        self.assertEqual(self.c["experiments/run_one.py"], "guard")       # tier.MERGE_ALLOW_NOT
        self.assertEqual(self.c[".github/workflows/clean.yml"], "guard")

    def test_the_policy_is_read_not_copied(self):
        r = Repo({"special/guarded.py": "pass\n", "other/now_guarded.py": "pass\n"})
        try:
            self.assertEqual(r.cls()["other/now_guarded.py"], "unseen")
            wg = textwrap.dedent(POLICY["worker/workflow_guard.py"]).replace("special/guarded", "other/now_guarded")
            r.write({"worker/workflow_guard.py": wg})
            r.commit("move the guard")
            c = r.cls("HEAD")
            self.assertEqual(c["other/now_guarded.py"], "guard")
            self.assertEqual(c["special/guarded.py"], "unseen")
        finally:
            r.close()


class Edges(unittest.TestCase):
    def test_ci_tests_strings_run_by_a_keyed_job(self):
        r = Repo({
            ".github/workflows/claim.yml": wf("{contents: write}", ["python3 tools/claim.py"]),
            "tools/claim.py": textwrap.dedent('''
                import os, subprocess, sys
                sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "worker"))
                import code_job as CJ
                def main_red():
                    for t in CJ.CI_TESTS:
                        subprocess.run([sys.executable, "-m", "unittest", t])
                '''),
            "pkg/test_a.py": "import pkg_mod\n", "pkg/pkg_mod.py": "pass\n", "pkg/test_b.py": "pass\n",
        })
        try:
            c = r.cls()
            self.assertEqual(c["pkg/test_a.py"], "keyed-exec")      # a string in CI_TESTS, run by a loop in a keyed job
            self.assertEqual(c["pkg/pkg_mod.py"], "keyed-exec")     # and what it imports
            self.assertEqual(c["pkg/test_b.py"], "unseen")
        finally:
            r.close()

    def test_dynamic_import_makes_its_folder_unknown(self):
        r = Repo({
            ".github/workflows/k.yml": wf("{contents: read}", ["python3 dyn/loader.py"], env={"K": "${{ secrets.K }}"}),
            "dyn/loader.py": "import importlib, sys\nmod = importlib.import_module(sys.argv[1])\n",
            "dyn/plugin.py": "pass\n", "dyn/sub/deep.py": "pass\n", "elsewhere/x.py": "pass\n",
        })
        try:
            m = r.map()
            self.assertEqual(m["files"]["dyn/plugin.py"]["class"], "unknown")
            self.assertIn("dynamic import", m["files"]["dyn/plugin.py"]["why"])
            self.assertEqual(m["files"]["elsewhere/x.py"]["class"], "unseen")
            self.assertEqual(m["files"]["dyn/sub/deep.py"]["class"], "unseen")     # the folder itself, not below it
        finally:
            r.close()

    def test_named_but_untraced_literal_is_unknown(self):
        r = Repo({
            ".github/workflows/k.yml": wf("{contents: write}", ["python3 t/k.py"]),
            "t/k.py": "import os\nprint(os.path.exists('conf/x.txt'))\n", "conf/x.txt": "1\n",
        })
        try:
            self.assertEqual(r.cls()["conf/x.txt"], "unknown")
        finally:
            r.close()

    def test_artifact_from_an_unkeyed_job_into_a_keyed_one_is_keyed_read(self):
        w = (WF_HEAD + "permissions: {contents: read}\njobs:\n"
             "  build:\n    runs-on: ubuntu-24.04\n    steps:\n      - run: python3 b/make.py\n"
             "      - uses: actions/upload-artifact@0000000000000000000000000000000000000000\n        with: {name: out, path: out}\n"
             "  push:\n    needs: build\n    runs-on: ubuntu-24.04\n    permissions: {contents: write}\n    steps:\n"
             "      - uses: actions/download-artifact@0000000000000000000000000000000000000000\n        with: {name: out}\n"
             "      - run: git push\n")
        r = Repo({".github/workflows/feed.yml": w, "b/make.py": "import b_lib\n", "b/b_lib.py": "pass\n"})
        try:
            c = r.cls()
            self.assertEqual(c["b/make.py"], "keyed-read")
            self.assertEqual(c["b/b_lib.py"], "keyed-read")
        finally:
            r.close()


FEED_WF = (WF_HEAD + "permissions: {contents: read}\njobs:\n"
           "  build:\n    runs-on: ubuntu-24.04\n    steps:\n      - run: python3 b/make.py\n"
           "      - uses: actions/upload-artifact@0000000000000000000000000000000000000000\n        with: {name: out, path: out}\n"
           "  push:\n    needs: build\n    runs-on: ubuntu-24.04\n    permissions: {contents: write}\n    steps:\n"
           "      - uses: actions/download-artifact@0000000000000000000000000000000000000000\n        with: {name: out}\n"
           "      - run: git push\n")

REC_PY = """
import argparse, os, re
def _listdir(ledger, sub, pattern):
    d = os.path.join(ledger, sub)
    return [os.path.join(d, n) for n in sorted(os.listdir(d)) if pattern.fullmatch(n)]
def ingest(a):
    d = os.path.join(a.ledger, "inbox")
    for n in sorted(os.listdir(d)):
        print(open(os.path.join(d, n)).read())
def anchors(a):
    for p in _listdir(a.ledger, "anchors", re.compile(r".*")):
        print(open(p, "rb").read())
def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser()
    ap.add_argument("--ledger", default=os.path.join(here, "..", "ledger"))
    a = ap.parse_args()
    ingest(a); anchors(a)
"""

ARMS_PY = """
import glob, os
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
def table(task, root=ROOT):
    return sorted(glob.glob(os.path.join(root, "runner", "results", "**", f"dev-{task}.txt"), recursive=True))
print(table("x"))
"""

CC_PY = """
import glob, os, subprocess
HERE = os.path.dirname(os.path.abspath(__file__))
for d in glob.glob(os.path.join(HERE, "cands", "*")):
    subprocess.run(["gcc", "-o", "/tmp/x", os.path.join(d, "infer.c")])
"""


class FeedsAndComputedReads(unittest.TestCase):
    """Regressions from the FIX-FIRST reviews of PR #1082: files that keyed jobs consume, labelled free before."""

    def test_a_file_an_unkeyed_producer_reads_into_a_keyed_artifact_is_keyed_read(self):
        # a read-only build copies data/in.json into the artifact `out`; a contents-write job downloads `out`
        r = Repo({".github/workflows/feed.yml": FEED_WF, "data/in.json": "{}\n", "data/other.json": "{}\n",
                  "b/make.py": "import os, shutil\nos.makedirs('out', exist_ok=True)\nshutil.copy('data/in.json', 'out/in.json')\n"})
        try:
            m = r.map()
            self.assertEqual(m["files"]["data/in.json"]["class"], "keyed-read", m["files"]["data/in.json"]["why"])
            self.assertEqual(m["files"]["data/other.json"]["class"], "unseen")
            self.assertEqual(r.route({"data/in.json": "[]\n"})["route"], "keyed")
        finally:
            r.close()

    def test_a_pathlib_method_read_in_the_producer_is_keyed_like_open(self):
        # b/make.py reads data/in.json through a method on a path object; open(<same path>) is the paired control.
        # No walk anywhere in the fixture, so the repo-wide fallback cannot hide a miss.
        for form, expr in (("read_text", "(ROOT / 'data' / 'in.json').read_text()"),
                           ("read_bytes", "(ROOT / 'data' / 'in.json').read_bytes().decode()"),
                           ("path.open", "(ROOT / 'data' / 'in.json').open().read()"),
                           ("path.open mode", "(ROOT / 'data' / 'in.json').open('r', encoding='utf-8').read()"),
                           ("open()", "open(ROOT / 'data' / 'in.json').read()")):
            with self.subTest(form=form):
                make = ("from pathlib import Path\nROOT = Path(__file__).resolve().parent.parent\n"
                        f"Path('out').write_text({expr})\n")
                r = Repo({".github/workflows/feed.yml": FEED_WF, "data/in.json": "{}\n", "data/other.json": "{}\n",
                          "b/make.py": make})
                try:
                    m = r.map()
                    self.assertFalse([g for g in m["gaps"] if g["kind"] == "unresolved walk"], m["gaps"])
                    self.assertEqual(m["files"]["data/in.json"]["class"], "keyed-read", m["files"]["data/in.json"]["why"])
                    self.assertEqual(m["files"]["data/other.json"]["class"], "unseen")
                    self.assertEqual(r.route({"data/in.json": "[]\n"})["route"], "keyed")
                finally:
                    r.close()

    def test_a_path_method_opened_for_writing_is_not_a_read(self):
        make = "from pathlib import Path\nROOT = Path(__file__).resolve().parent.parent\n(ROOT / 'data' / 'in.json').open('w').write('x')\n"
        r = Repo({".github/workflows/feed.yml": FEED_WF, "data/in.json": "{}\n", "b/make.py": make})
        try:
            self.assertEqual(r.map()["files"]["data/in.json"]["class"], "unseen")
        finally:
            r.close()

    def test_computed_reads_rooted_at_an_argparse_default_reach_the_folder_they_name(self):
        # record/record.py: --ledger defaults to <here>/../ledger; ingest lists <ledger>/inbox; check-anchors lists
        # <ledger>/anchors through a helper function
        r = Repo({".github/workflows/rec.yml": wf("{contents: write}", ["python3 -I tool/rec.py"]), "tool/rec.py": REC_PY,
                  "ledger/inbox/a.json": "{}\n", "ledger/anchors/000001.sigstore.json": "{}\n", "elsewhere/b.json": "{}\n"})
        try:
            c = r.cls()
            self.assertEqual(c["ledger/inbox/a.json"], "keyed-read")
            self.assertEqual(c["ledger/anchors/000001.sigstore.json"], "keyed-read")
            # _listdir(ledger, ...) lists a parameter: every caller here binds the ledger root, but that was a syntactic
            # proof (reach/3) and callers this file cannot see can pass any root, so it is an unresolved walk (reach/4)
            self.assertEqual(c["elsewhere/b.json"], "unknown")
            self.assertEqual(r.route({"ledger/inbox/zz-test.json": "{}\n"})["route"], "keyed")
            self.assertEqual(r.route({"ledger/anchors/000001.sigstore.json": "[]\n"}, branch="a")["route"], "keyed")
        finally:
            r.close()

    def test_a_glob_rooted_at_a_parameter_default_is_a_reach_glob_and_its_prefix_a_gap(self):
        # runner/proposals/arms.py: table(task, root=ROOT) globs <root>/runner/results/**/dev-<task>.txt
        r = Repo({".github/workflows/p.yml": wf("{contents: read}", ["python3 runner/proposals/arms.py"], env={"K": "${{ secrets.K }}"}),
                  "runner/proposals/arms.py": ARMS_PY, "runner/results/2026/ci/dev-adult.txt": "1\n", "runner/results/dev-top.txt": "1\n",
                  "runner/results/notes.md": "n\n", "runner/results/2026/ci/other.json": "{}\n", "elsewhere/dev-adult.txt": "1\n"})
        try:
            m = r.map()
            c = {f: v["class"] for f, v in m["files"].items()}
            self.assertEqual(c["runner/results/2026/ci/dev-adult.txt"], "keyed-read")
            self.assertEqual(c["runner/results/dev-top.txt"], "keyed-read")      # ** also matches no folder
            self.assertEqual(c["runner/results/notes.md"], "unknown")            # directly in the literal prefix: a gap
            self.assertEqual(c["elsewhere/dev-adult.txt"], "unseen")
            self.assertIn("runner/results/**/dev-*.txt", m["reach_globs"])
            self.assertEqual(r.route({"runner/results/2026/ci/dev-adult.txt": "2\n"})["route"], "keyed")
        finally:
            r.close()

    def test_path_filters_of_a_keyed_workflow_are_reach_globs(self):
        keyed = ("on:\n  push:\n    branches: [main]\n    paths: [\"inbox/**\"]\n  pull_request:\n    paths: [\"queue/*.json\", \"!queue/skip.json\"]\n"
                 "permissions: {contents: write}\njobs:\n  a:\n    runs-on: ubuntu-24.04\n    steps:\n      - run: echo hi\n")
        clean = ("on:\n  push:\n    paths: [\"docs/**\"]\npermissions: {contents: read}\njobs:\n  a:\n    runs-on: ubuntu-24.04\n"
                 "    steps:\n      - run: echo hi\n")
        r = Repo({".github/workflows/k.yml": keyed, ".github/workflows/c.yml": clean, "inbox/a.json": "{}\n",
                  "queue/q.json": "{}\n", "docs/d.md": "d\n"})
        try:
            m = r.map()
            c = {f: v["class"] for f, v in m["files"].items()}
            self.assertEqual(c["inbox/a.json"], "keyed-read")
            self.assertIn("path filter", m["files"]["inbox/a.json"]["why"])
            self.assertEqual(c["queue/q.json"], "keyed-read")
            self.assertEqual(c["docs/d.md"], "unseen")                                 # an unkeyed workflow's filter
            self.assertEqual(r.route({"inbox/new.json": "{}\n"})["route"], "keyed")
        finally:
            r.close()

    def test_a_computed_path_with_no_literal_prefix_reads_no_file(self):
        src = "import os, sys\nROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))\nprint(open(os.path.join(ROOT, sys.argv[1])).read())\n"
        r = Repo({".github/workflows/k.yml": wf("{contents: write}", ["python3 t/k.py"]), "t/k.py": src, "notes/n.md": "n\n"})
        try:
            m = r.map()
            self.assertEqual(m["files"]["notes/n.md"]["class"], "unseen")
            self.assertIn("computed path at repo root", {g["kind"] for g in m["gaps"]})
        finally:
            r.close()

    def test_c_sources_compiled_by_keyed_code_are_keyed_exec(self):
        r = Repo({".github/workflows/k.yml": wf("{contents: write}", ["python3 r/run.py"]), "r/run.py": CC_PY,
                  "r/cands/a/infer.c": "int main(){return 0;}\n", "r/cands/a/README.md": "r\n"})
        try:
            c = r.cls()
            self.assertEqual(c["r/cands/a/infer.c"], "keyed-exec")
            self.assertEqual(c["r/cands/a/README.md"], "keyed-read")
        finally:
            r.close()


PROPOSE_PY = """
import importlib.util, os, sqlite3
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
def store_context():
    sb_path = os.path.join(ROOT, "store", "build.py")
    spec_b = importlib.util.spec_from_file_location("_b", sb_path)
    SB = importlib.util.module_from_spec(spec_b)
    spec_b.loader.exec_module(SB)
    db = sqlite3.connect(":memory:")
    SB.ingest_lineage(db, ROOT)
    SB.ingest_compositions(db, ROOT)
    return db
print(store_context())
"""

BUILD_PY = """
import glob, json, os
def ingest_lineage(db, repo):
    patterns = (os.path.join(repo, "distill", "*", "lineage.json"),
                os.path.join(repo, "runner", "candidates", "*", "lineage.json"))
    for pat in patterns:
        for f in sorted(glob.glob(pat)):
            db.execute("select ?", (open(f).read(),))
def ingest_compositions(db, repo):
    for f in sorted(glob.glob(os.path.join(repo, "compose", "*", "lineage.json"))):
        db.execute("select ?", (json.load(open(f)),))
"""

CALLER_PY = """
import os
import lib.loader as L
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
print(L.take(os.path.join(ROOT, "compose", "adult", "lineage.json")))
"""

TAIL_PY = """
import glob, os, pathlib
def read_cards(root):
    return [open(p).read() for p in glob.glob(os.path.join(root, "research", "cards", "*.md"))]
def provenance(root_path):
    cards_dir = pathlib.Path(root_path) / "facts" / "notes"
    return [p.read_text() for p in cards_dir.glob("*.md")]
"""

WALK_PY = """
import os, sys
def scrub(p):
    for d, _, names in os.walk(p):
        for n in names:
            print(open(os.path.join(d, n)).read())
scrub(sys.argv[1])
"""

PARSE_WALK_PY = """
import ast, os, sys
def imports(repo):
    out = {}
    for root, dirs, names in os.walk(repo):
        for n in names:
            if n.endswith(".py"):
                tree = ast.parse(open(os.path.join(root, n)).read())
                out[n] = [a.name for x in ast.walk(tree) if isinstance(x, ast.Import) for a in x.names]
    return out
print(imports(sys.argv[1]))
"""


class FailClosed(unittest.TestCase):
    """Where the tool cannot trace where a computed read points, it fails closed (reach/3)."""

    def keyed(self, cmd):
        return wf("{contents: read}", [cmd], env={"K": "${{ secrets.K }}"})

    def test_propose_into_store_build_reads_compose_lineage(self):
        r = Repo({".github/workflows/propose.yml": self.keyed("python3 runner/proposals/propose.py"),
                  "runner/proposals/propose.py": PROPOSE_PY, "store/build.py": BUILD_PY,
                  "compose/adult/lineage.json": "{}\n", "distill/optdigits/lineage.json": "{}\n",
                  "runner/candidates/mlp/lineage.json": "{}\n", "compose/README.md": "r\n", "elsewhere/x.json": "{}\n"})
        try:
            m = r.map()
            c = {f: v["class"] for f, v in m["files"].items()}
            self.assertEqual(c["store/build.py"], "keyed-exec", m["files"]["store/build.py"]["why"])
            self.assertEqual(c["compose/adult/lineage.json"], "keyed-read", m["files"]["compose/adult/lineage.json"]["why"])
            self.assertEqual(c["distill/optdigits/lineage.json"], "keyed-read")
            self.assertEqual(c["runner/candidates/mlp/lineage.json"], "keyed-read")
            self.assertEqual(c["compose/README.md"], "unknown")          # directly in the literal prefix: a gap
            self.assertEqual(c["elsewhere/x.json"], "unseen")
            self.assertEqual(r.route({"compose/adult/lineage.json": "[]\n"})["route"], "keyed")
            self.assertEqual(r.route({"compose/new/lineage.json": "[]\n"}, branch="n")["route"], "keyed")
        finally:
            r.close()

    def test_a_call_into_another_module_is_followed_with_the_bound_root(self):
        # the callee opens its parameter; only the caller's binding says which file it is
        r = Repo({".github/workflows/k.yml": self.keyed("python3 app/caller.py"), "app/caller.py": CALLER_PY,
                  "lib/loader.py": "import json\ndef take(path):\n    return json.load(open(path))\n",
                  "compose/adult/lineage.json": "{}\n", "elsewhere/x.json": "{}\n"})
        try:
            m = r.map()
            f = m["files"]["compose/adult/lineage.json"]
            self.assertEqual(f["class"], "keyed-read", f["why"])
            self.assertIn("via take(...)", f["why"])
            self.assertEqual(m["files"]["elsewhere/x.json"]["class"], "unseen")
        finally:
            r.close()

    def test_an_unresolved_root_keeps_its_literal_tail(self):
        r = Repo({".github/workflows/k.yml": self.keyed("python3 t/cards.py"), "t/cards.py": TAIL_PY,
                  "research/cards/R1.md": "c\n", "deep/research/cards/R2.md": "c\n", "research/cards/index.json": "{}\n",
                  "facts/notes/n.md": "n\n", "other/notes/n.md": "n\n", "elsewhere/a.md": "a\n"})
        try:
            m = r.map()
            c = {f: v["class"] for f, v in m["files"].items()}
            self.assertEqual(c["research/cards/R1.md"], "keyed-read", m["files"]["research/cards/R1.md"]["why"])
            self.assertEqual(c["deep/research/cards/R2.md"], "keyed-read")        # **/<tail>
            self.assertEqual(c["research/cards/index.json"], "unknown")           # the tail's literal prefix is a gap
            self.assertEqual(c["facts/notes/n.md"], "keyed-read")                 # a pathlib chain from a parameter
            self.assertEqual(c["other/notes/n.md"], "unseen")
            self.assertEqual(c["elsewhere/a.md"], "unseen")
            self.assertIn("research/cards/*.md", m["reach_globs"])
            self.assertIn("**/research/cards/*.md", m["reach_globs"])
        finally:
            r.close()

    def test_an_unresolved_walk_makes_free_files_unknown(self):
        r = Repo({".github/workflows/k.yml": self.keyed("python3 t/scrub.py ."), "t/scrub.py": WALK_PY, "notes/n.md": "n\n"})
        try:
            m = r.map()
            self.assertEqual(m["files"]["notes/n.md"]["class"], "unknown")
            self.assertIn("unresolved walk", m["files"]["notes/n.md"]["why"])
            self.assertEqual(r.route({"notes/new.md": "n\n"})["route"], "unknown")
        finally:
            r.close()
        # a walk whose function looks parse-only is still an unresolved walk: the proof was syntactic (reach/4)
        r = Repo({".github/workflows/k.yml": self.keyed("python3 t/imports.py ."), "t/imports.py": PARSE_WALK_PY, "notes/n.md": "n\n"})
        try:
            m = r.map()
            self.assertEqual(m["files"]["notes/n.md"]["class"], "unknown")
            walks = [g for g in m["gaps"] if g["kind"] == "unresolved walk"]
            self.assertTrue(walks and "looks parse-only; not proven" in walks[0]["detail"], m["gaps"])
        finally:
            r.close()

    def test_a_directory_named_on_a_run_line_is_keyed_read(self):
        keyed = wf("{contents: write}", ["tar czf /tmp/x.tgz data && python3 t/up.py  # the runner keeps notes",
                                          "echo \"configs\""])
        feed = FEED_WF.replace("python3 b/make.py", "cp -r fixtures out/")
        r = Repo({".github/workflows/k.yml": keyed, ".github/workflows/feed.yml": feed, "t/up.py": "pass\n",
                  "data/in.json": "{}\n", "data/sub/deep.json": "{}\n", "fixtures/a.json": "{}\n", "configs/c.json": "{}\n",
                  "notes/n.md": "n\n"})
        try:
            m = r.map()
            c = {f: v["class"] for f, v in m["files"].items()}
            self.assertEqual(c["data/in.json"], "keyed-read", m["files"]["data/in.json"]["why"])
            self.assertEqual(c["data/sub/deep.json"], "keyed-read")
            self.assertEqual(c["fixtures/a.json"], "keyed-read")        # named by an unkeyed artifact producer
            self.assertEqual(c["configs/c.json"], "unseen")               # a word in an echo names nothing
            self.assertEqual(c["notes/n.md"], "unseen")                   # nor does a shell comment
            self.assertEqual(r.route({"data/new.json": "{}\n"})["route"], "keyed")
        finally:
            r.close()

    def test_a_file_that_hits_the_resolver_cap_is_a_gap_over_its_folder(self):
        src = "import os\nROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))\n" + "".join(
            f"def f{i}(d=ROOT):\n    return open(os.path.join(d, 'cap', 'x{i}.json')).read()\n" for i in range(40))
        r = Repo({".github/workflows/k.yml": self.keyed("python3 capped/k.py"), "capped/k.py": src,
                  "capped/data.json": "{}\n", "notes/n.md": "n\n"})
        old = reach.RESOLVE_CAP
        try:
            reach.RESOLVE_CAP = 50
            m = r.map()
            self.assertIn("resolver cap", {g["kind"] for g in m["gaps"]})
            self.assertEqual(m["files"]["capped/data.json"]["class"], "unknown", m["files"]["capped/data.json"]["why"])
            self.assertIn("resolver cap", m["files"]["capped/data.json"]["why"])
        finally:
            reach.RESOLVE_CAP = old
            r.close()

    def test_a_very_deep_expression_resolves_in_linear_work(self):
        # reach/3 hit RecursionError here and made the folder a gap; reach/4 evaluates children first, without deep
        # recursion, so the chain resolves to the file it names (deep/aaa..., which does not exist)
        deep = "import os\nROOT = os.path.dirname(os.path.abspath(__file__))\nX = ROOT" + " + 'a'" * 1000 + "\nprint(open(X).read())\n"
        r = Repo({".github/workflows/k.yml": self.keyed("python3 deep/k.py"), "deep/k.py": "pass\n", "deep/data.json": "{}\n"})
        try:
            out = r.route({"deep/k.py": deep})
            self.assertEqual(out["route"], "keyed")
            m = r.map(r.git("rev-parse", "pr"))
            self.assertEqual([g for g in m["gaps"] if g["kind"] in ("unparsed", "resolver cap")], [])
            self.assertEqual(m["files"]["deep/data.json"]["class"], "unseen")
        finally:
            r.close()

    def test_nesting_the_parser_refuses_is_an_unparsed_gap(self):
        src = "X = " + "[" * 300 + "]" * 300 + "\n"
        r = Repo({".github/workflows/k.yml": self.keyed("python3 deep/k.py"), "deep/k.py": src, "deep/data.json": "{}\n"})
        try:
            m = r.map()
            self.assertIn("unparsed", {g["kind"] for g in m["gaps"]})
            self.assertEqual(m["files"]["deep/data.json"]["class"], "unknown")
        finally:
            r.close()

    def test_a_file_the_resolver_cannot_take_keeps_its_imports_literals_and_walks(self):
        src = "import helper, os, sys\nprint(open('data/in.json').read())\nprint(os.listdir(sys.argv[1]))\n"
        r = Repo({".github/workflows/k.yml": self.keyed("python3 s/k.py ."), "s/k.py": src, "s/helper.py": "pass\n",
                  "data/in.json": "{}\n", "notes/n.md": "n\n"})
        real = reach._py_facts

        def boom(path, src_, t, budget):
            if path == "s/k.py":
                raise RecursionError("simulated")
            return real(path, src_, t, budget)
        try:
            reach.FACTS.clear()
            reach._py_facts = boom
            m = r.map()
            c = {f: v["class"] for f, v in m["files"].items()}
            kinds = {g["kind"] for g in m["gaps"]}
            self.assertIn("unparsed", kinds)
            self.assertIn("unresolved walk", kinds)
            self.assertEqual(c["s/helper.py"], "keyed-exec")      # its imports are still followed
            self.assertEqual(c["data/in.json"], "keyed-read")     # its literal names are still read
            self.assertEqual(c["notes/n.md"], "unknown")          # its walk still covers the repo
        finally:
            reach._py_facts = real
            reach.FACTS.clear()
            r.close()

ROOTED = "import os, sys\nROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))\n"
WALKER = "    return [open(os.path.join(a, n)).read() for a, _, ns in os.walk(d) for n in ns]\n"

# Seeds from the separate check of a5845ec: each fooled a "proved exception" to the unresolved-walk rule or was never
# scanned. Every fixture has exactly one walk, so a miss cannot hide behind another file's repo-wide gap.
SEEDS = {
    # parse-only was fooled by ...
    "A docstring of the parsed file": {"t/s.py": """
import ast, os, sys
def docs(repo):
    out = []
    for root, _, names in os.walk(repo):
        for n in names:
            out.append(ast.get_docstring(ast.parse(open(os.path.join(root, n)).read())))
    return out
print(docs(sys.argv[1]))
"""},
    "B read through a same-module helper": {"t/s.py": """
import ast, os, sys
def _read(p):
    return open(p).read()
def texts(repo):
    out = []
    for root, _, names in os.walk(repo):
        for n in names:
            src = _read(os.path.join(root, n))
            ast.parse(src)
            out.append(src)
    return out
print(texts(sys.argv[1]))
"""},
    "C linecache": {"t/s.py": """
import ast, linecache, os, sys
def lines(repo):
    out = []
    for root, _, names in os.walk(repo):
        for n in names:
            ast.parse("x = 1")
            out.append(linecache.getlines(os.path.join(root, n)))
    return out
print(lines(sys.argv[1]))
"""},
    "D lambda reader": {"t/s.py": """
import ast, os, sys
rd = lambda p: open(p).read()
def texts(repo):
    out = []
    for root, _, names in os.walk(repo):
        for n in names:
            src = rd(os.path.join(root, n))
            ast.parse(src)
            out.append(src)
    return out
print(texts(sys.argv[1]))
"""},
    # a lambda owner was never scanned
    "E walk inside a lambda": {"t/s.py": """
import os, sys
seedE = lambda repo: [open(os.path.join(r, n)).read() for r, _, ns in os.walk(repo) for n in ns]
print(seedE(sys.argv[1]))
"""},
    # bound-by-all-callers was fooled by ...
    "F1 same-module alias": {"t/s.py": ROOTED + "def _x(d):\n" + WALKER + "_x(os.path.join(ROOT, 'data'))\ny = _x\nprint(y(sys.argv[1]))\n"},
    "F2 lambda caller": {"t/s.py": ROOTED + "def _x(d):\n" + WALKER + "_x(os.path.join(ROOT, 'data'))\nrun = lambda: _x('.')\nprint(run())\n"},
    "G star import": {"t/s.py": "from graph_q import *\nprint(walk_all('.'))\n",
                      "t/graph_q.py": ROOTED + "def walk_all(d):\n" + WALKER + "walk_all(os.path.join(ROOT, 'data'))\n"},
    "H getattr from a run line": {"t/s.py": ROOTED + "def _x(d):\n" + WALKER + "_x(os.path.join(ROOT, 'data'))\n",
                                  "run": "cd t && python3 -c \"import s as g; getattr(g,'_x')('.')\""},
}


class ReviewSeeds(unittest.TestCase):
    """reach/4: each seed must be an unresolved walk that covers the repo."""

    def test_each_seed_is_an_unresolved_walk_over_the_repo(self):
        for name, files in SEEDS.items():
            with self.subTest(seed=name):
                files = dict(files)
                body = ["python3 t/s.py ."] + ([files.pop("run")] if "run" in files else [])
                r = Repo(dict(files, **{".github/workflows/k.yml": wf("{contents: read}", body, env={"K": "${{ secrets.K }}"}),
                                        "notes/n.md": "n\n", "data/d.json": "{}\n"}))
                try:
                    m = r.map()
                    walks = [g for g in m["gaps"] if g["kind"] == "unresolved walk"]
                    self.assertTrue(walks, m["gaps"])
                    self.assertEqual(m["files"]["notes/n.md"]["class"], "unknown", m["files"]["notes/n.md"]["why"])
                    self.assertIn("unresolved walk", m["files"]["notes/n.md"]["why"])
                    self.assertEqual(r.route({"notes/new.md": "n\n"})["route"], "unknown")
                finally:
                    r.close()


def deep_chains(size):
    """About `size` bytes of 600-deep pathlib chains, the shape that took 75 s per 36 KB at a5845ec."""
    line = "x = Path(__file__)" + ' / "a"' * 600 + "\n"
    return "from pathlib import Path\n" + line * max(1, size // len(line))


class WholeParseBudget(unittest.TestCase):
    def test_a_megabyte_of_deep_chains_finishes_with_a_cap_gap(self):
        import time
        r = Repo({".github/workflows/k.yml": wf("{contents: read}", ["python3 deep/big.py"], env={"K": "${{ secrets.K }}"}),
                  "deep/big.py": deep_chains(1 << 20), "deep/data.json": "{}\n", "notes/n.md": "n\n"})
        try:
            exe = [sys.executable, "-I", os.path.join(HERE, "reach.py"), "--json", "--repo", r.path]
            t0 = time.monotonic()
            out = subprocess.run(exe, capture_output=True, text=True, check=True, timeout=600).stdout
            dt = time.monotonic() - t0
            sys.stderr.write(f"\n[1 MB of deep chains: --json took {dt:.1f} s]\n")
            m = json.loads(out)
            self.assertLess(dt, 60)
            kinds = {g["kind"] for g in m["gaps"]}
            self.assertIn("resolver cap", kinds)
            self.assertEqual(m["files"]["deep/data.json"]["class"], "unknown", m["files"]["deep/data.json"]["why"])
        finally:
            r.close()

    def test_a_walk_in_a_capped_file_still_covers_the_repo(self):
        src = "import os, sys\n" + "".join(f"def f{i}(d=os.path.dirname(__file__)):\n    return os.path.join(d, 'x{i}')\n" for i in range(40)) \
              + "print([n for _, _, n in os.walk(sys.argv[1])])\n"
        r = Repo({".github/workflows/k.yml": wf("{contents: read}", ["python3 capped/k.py ."], env={"K": "${{ secrets.K }}"}),
                  "capped/k.py": src, "notes/n.md": "n\n"})
        old = reach.RESOLVE_CAP
        try:
            reach.RESOLVE_CAP = 20
            m = r.map()
            kinds = {g["kind"] for g in m["gaps"]}
            self.assertIn("resolver cap", kinds)
            self.assertIn("unresolved walk", kinds)
            self.assertEqual(m["files"]["notes/n.md"]["class"], "unknown")
        finally:
            reach.RESOLVE_CAP = old
            reach.FACTS.clear()
            r.close()


class Summary(unittest.TestCase):
    def test_markdown_in_a_path_is_escaped(self):
        s = reach._md("a|b`[x](http://e.invalid)<img>")
        for ch in "[]()<|":
            self.assertNotIn(ch, s.replace("\\" + ch, ""))


class Routes(unittest.TestCase):
    def setUp(self):
        self.r = Repo(dict(BASIC, **{"dyn/loader.py": "import importlib, sys\nimportlib.import_module(sys.argv[1])\n", "dyn/p.py": "pass\n",
                                     ".github/workflows/dyn.yml": wf("{contents: write}", ["python3 dyn/loader.py"])}))

    def tearDown(self):
        self.r.close()

    def test_route_is_the_strictest_class(self):
        cases = [({"notes/free.md": "changed\n"}, "unseen"),
                 ({"notes/free.md": "c\n", "dyn/p.py": "x = 1\n"}, "unknown"),
                 ({"notes/free.md": "c\n", "dyn/p.py": "x = 1\n", "data/in.json": "[]\n"}, "keyed"),
                 ({"a/helper.py": "X = 2\n", "special/guarded.py": "x = 1\n"}, "guard")]
        for i, (files, want) in enumerate(cases):
            with self.subTest(want=want):
                out = self.r.route(files, branch=f"b{i}")
                self.assertEqual(out["route"], want, out["classes"])
                self.assertEqual(out["deltas"], [])

    def test_both_revisions_count(self):
        # a/c.py is free at base; the head makes a keyed file import it, so it is keyed on the head side
        out = self.r.route({"a/helper.py": "import c_new\n", "a/c_new.py": "pass\n"})
        self.assertEqual(out["classes"]["a/c_new.py"], {"class": "keyed-exec", "head": "keyed-exec"})
        # removing a keyed file: keyed on the base side
        out = self.r.route({"a/o.py": None, ".github/workflows/oidc.yml": None}, branch="rm")
        self.assertEqual(out["classes"]["a/o.py"]["base"], "keyed-exec")
        self.assertNotIn("head", out["classes"]["a/o.py"])

    def test_every_delta_kind(self):
        sec = BASIC[".github/workflows/secret.yml"]
        head = {
            ".github/workflows/secret.yml": sec.replace("${{ secrets.K }}", "${{ secrets.K }}\n      K2: ${{ secrets.NEW_KEY }}"),
            ".github/workflows/clean.yml": wf("{contents: write}", ["python3 a/c.py"], env={"PAID_FALLBACK": "'1'"}),
            ".github/workflows/new.yml": ("on:\n  workflow_run:\n    workflows: [x]\n  pull_request_target:\npermissions: {contents: read}\njobs:\n"
                                          "  a:\n    runs-on: ubuntu-24.04\n    steps:\n      - uses: someone/act@v1\n"
                                          "      - uses: other/act@1111111111111111111111111111111111111111\n"),
            "a/s.py": BASIC["a/s.py"] + "URL = 'https://upload.example.net/x'\n",
            "pkg/json.py": "pass\n",
            "svc/package.json": '{"dependencies": {"left-pad": "1.0.0"}}\n',
            ".github/workflows/pause.yml": wf("{contents: read}", ["echo ok"]),
        }
        self.r.write({"svc/package.json": "{}\n", "svc/index.js": "export default {}\n",
                      ".github/workflows/deploy.yml": wf("{contents: read}", ["cd svc && npx wrangler deploy"], env={"T": "${{ secrets.CF }}"}),
                      ".github/workflows/pause.yml": wf("{contents: read}", ["if [ -f worker/PAUSE ]; then echo paused; exit 0; fi"])})
        self.r.base = self.r.commit("deploy dir and pause check")
        out = self.r.route(head)
        kinds = {d["kind"] for d in out["deltas"]}
        for k in ("new secret reference", "permission raised to write", "paid marker added", "pause guard removed",
                  "new risky trigger", "new unpinned third-party action", "new third-party action",
                  "new stdlib-shadowing module", "dependency change in a deploy or keyed directory",
                  "new outbound host in keyed-exec code"):
            self.assertIn(k, kinds)
        trig = [d for d in out["deltas"] if d["kind"] == "new risky trigger"][0]
        self.assertEqual(trig["detail"], "pull_request_target, workflow_run")
        self.assertEqual([d["file"] for d in out["deltas"] if d["kind"] == "new stdlib-shadowing module"], ["pkg/json.py"])

    def test_a_delta_raises_a_free_route_to_keyed(self):
        out = self.r.route({"pkg/json.py": "pass\n"})
        self.assertEqual(out["route_from_classes"], "unseen")
        self.assertEqual(out["route"], "keyed")

    def test_a_paid_marker_in_prose_or_an_unreached_file_is_no_delta(self):
        out = self.r.route({"notes/free.md": "set ROUTER_PAID_CALLS to spend\n", "notes/tool.py": "X = 'ROUTER_PAID_CALLS'\n"})
        self.assertEqual((out["route"], out["deltas"]), ("unseen", []))
        out = self.r.route({"a/helper.py": "import os\nP = os.environ.get('ROUTER_PAID_CALLS')\n"}, branch="k")
        self.assertEqual([d["kind"] for d in out["deltas"]], ["paid marker added"])

    def test_head_files_come_from_git_objects_not_the_working_tree(self):
        self.r.git("checkout", "-q", "-b", "h", self.r.base)
        self.r.write({"a/helper.py": "import brand_new\n", "a/brand_new.py": "pass\n"})
        head = self.r.commit("head")
        self.r.git("checkout", "-q", "main")
        # the working tree is the base, plus a decoy that would say otherwise if it were read
        self.r.write({"a/brand_new.py": "decoy\n", "a/helper.py": "X = 1\n"})
        self.assertFalse(self.r.git("status", "--porcelain", "a/helper.py"))
        out = reach.route(self.r.path, self.r.base, head)
        self.assertEqual(out["classes"]["a/brand_new.py"]["head"], "keyed-exec")
        T = reach.Tree(self.r.path, head)
        self.assertEqual(T.read("a/helper.py"), "import brand_new\n")
        T.close()

    def test_policy_comes_from_the_base_not_the_head(self):
        wg = textwrap.dedent(POLICY["worker/workflow_guard.py"]).replace("special/guarded", "nothing/here")
        out = self.r.route({"worker/workflow_guard.py": wg, "special/guarded.py": "x = 2\n"})
        self.assertEqual(out["classes"]["special/guarded.py"]["class"], "guard")


class Cli(unittest.TestCase):
    def test_json_map_and_route_from_the_command_line(self):
        r = Repo(BASIC)
        try:
            exe = [sys.executable, "-I", os.path.join(HERE, "reach.py")]
            m = json.loads(subprocess.run(exe + ["--json", "--repo", r.path], capture_output=True, text=True, check=True).stdout)
            self.assertEqual(m["files"]["a/s.py"]["class"], "keyed-exec")
            self.assertEqual(sum(m["counts"].values()), len(m["files"]))
            r.git("checkout", "-q", "-b", "x")
            r.write({"notes/free.md": "y\n"})
            head = r.commit("h")
            out = json.loads(subprocess.run(exe + ["route", "--repo", r.path, "--base", r.base, "--head", head],
                                            capture_output=True, text=True, check=True).stdout)
            self.assertEqual(set(out), {"route", "route_from_classes", "base", "head", "policy_rev", "classes", "deltas",
                                        "unknown_reasons", "policy_version", "tool_sha256"})
            self.assertEqual(out["route"], "unseen")
        finally:
            r.close()


if __name__ == "__main__":
    unittest.main()
