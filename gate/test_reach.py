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
        self.assertEqual(self.c["a/c.py"], "free")
        self.assertEqual(self.c["a/cdep.py"], "free")
        self.assertEqual(self.c["notes/free.md"], "free")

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
            self.assertEqual(r.cls()["other/now_guarded.py"], "free")
            wg = textwrap.dedent(POLICY["worker/workflow_guard.py"]).replace("special/guarded", "other/now_guarded")
            r.write({"worker/workflow_guard.py": wg})
            r.commit("move the guard")
            c = r.cls("HEAD")
            self.assertEqual(c["other/now_guarded.py"], "guard")
            self.assertEqual(c["special/guarded.py"], "free")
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
            self.assertEqual(c["pkg/test_b.py"], "free")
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
            self.assertEqual(m["files"]["elsewhere/x.py"]["class"], "free")
            self.assertEqual(m["files"]["dyn/sub/deep.py"]["class"], "free")     # the folder itself, not below it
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


class Routes(unittest.TestCase):
    def setUp(self):
        self.r = Repo(dict(BASIC, **{"dyn/loader.py": "import importlib, sys\nimportlib.import_module(sys.argv[1])\n", "dyn/p.py": "pass\n",
                                     ".github/workflows/dyn.yml": wf("{contents: write}", ["python3 dyn/loader.py"])}))

    def tearDown(self):
        self.r.close()

    def test_route_is_the_strictest_class(self):
        cases = [({"notes/free.md": "changed\n"}, "free"),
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
        self.assertEqual(out["route_from_classes"], "free")
        self.assertEqual(out["route"], "keyed")

    def test_a_paid_marker_in_prose_or_an_unreached_file_is_no_delta(self):
        out = self.r.route({"notes/free.md": "set ROUTER_PAID_CALLS to spend\n", "notes/tool.py": "X = 'ROUTER_PAID_CALLS'\n"})
        self.assertEqual((out["route"], out["deltas"]), ("free", []))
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
            self.assertEqual(out["route"], "free")
        finally:
            r.close()


if __name__ == "__main__":
    unittest.main()
