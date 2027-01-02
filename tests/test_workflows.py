"""Every workflow file parses with no duplicate keys (2026-11-20: tier.yml defined 'actions' twice; yaml.safe_load took
the last value silently, GitHub refused the file, and the scheduled tier stopped running)."""
import glob, os, re, sys, unittest
import yaml


class UniqueKeyLoader(yaml.SafeLoader):
    pass


def _mapping(loader, node, deep=False):
    keys = set()
    for k, _ in node.value:
        key = loader.construct_object(k, deep=deep)
        if key in keys:
            raise yaml.constructor.ConstructorError(None, None, f"duplicate key {key!r}", k.start_mark)
        keys.add(key)
    return loader.construct_mapping(node, deep)


UniqueKeyLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _mapping)



class TestArtifactApart(unittest.TestCase):
    """Audit 2026-11-21 (B F2, R1 F2): model code runs in worker.yml's test job. Its artifact holds only test.json and is
    unpacked into its own folder, never over the draft job's draft.json and bundle.json."""
    def test_worker_test_artifact(self):
        w = yaml.safe_load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".github", "workflows", "worker.yml")))
        up = [s for s in w["jobs"]["test"]["steps"] if "upload-artifact" in str(s.get("uses"))]
        self.assertEqual([s["with"]["path"] for s in up], ["tested/test.json"])
        down = [s for s in w["jobs"]["land"]["steps"] if "download-artifact" in str(s.get("uses")) and s["with"]["name"] == "test"]
        self.assertEqual([s["with"]["path"] for s in down], ["tested"])
        self.assertIn("cp tested/test.json job/test.json", yaml.dump(w["jobs"]["land"]))
        self.assertIn("sums", w["jobs"]["draft"]["outputs"])                       # land checks the draft job's own hashes
        self.assertEqual(w["jobs"]["land"]["env"]["DRAFT_SUMS"], "${{ needs.draft.outputs.sums }}")
        self.assertIn('[ "$got" != "$DRAFT_SUMS" ]', open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".github", "workflows", "worker.yml")).read())


class Workflows(unittest.TestCase):
    def test_no_grep_count_or_echo(self):
        """'grep -c' prints 0 and exits 1 when nothing matches, so '|| echo 0' yields two lines (killed the idle job, 2026-11-20)."""
        import re
        root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".github", "workflows")
        for f in sorted(glob.glob(os.path.join(root, "*.yml"))):
            for n, line in enumerate(open(f).read().splitlines(), 1):
                self.assertFalse(re.search(r"grep -c[^|]*\|\|\s*echo", line), f"{os.path.basename(f)}:{n}: {line.strip()}")

    def test_no_duplicate_keys(self):
        root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".github", "workflows")
        files = sorted(glob.glob(os.path.join(root, "*.yml")))
        self.assertTrue(files)
        for f in files:
            with self.subTest(f=os.path.basename(f)):
                yaml.load(open(f), Loader=UniqueKeyLoader)



class MergeAllowlist(unittest.TestCase):
    """Audit 2026-11-21 (R1 F1, A F1, B F1): the tier auto-merged model-written code into files that jobs holding keys run
    (router/probe.py #19, worker/digest.py #15, router/decisions_route.py #14, router/bench6/illusion/illusion.py #42).
    Auto-merge now takes only experiment modules. This fails if a privileged job (any secret, the token, or write
    permission) names, runs or imports a file the tier may merge."""
    ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")

    def _tier(self):
        import sys
        sys.path.insert(0, os.path.join(self.ROOT, "worker"))
        import tier
        return tier

    def _privileged_jobs(self, root=None):
        """Every job that holds a key or a write token, by parsing the workflow (Z.ai review 2026-11-22 F005: the scan read
        only each job's own text, so a secret set in the workflow-level env, a reusable-workflow call with 'secrets:',
        or a local action holding the token was invisible). Unparsed or unknown forms count as privileged."""
        import re
        root = root or self.ROOT
        key = r"secrets\.|secrets\[|github\.token|GH_TOKEN|GITHUB_TOKEN"
        for f in sorted(glob.glob(os.path.join(root, ".github", "workflows", "*.y*ml"))):
            w = yaml.safe_load(open(f)) or {}
            top = w.get("permissions")
            wenv = yaml.dump(w.get("env") or {})          # workflow-level env reaches every job
            for name, job in (w.get("jobs") or {}).items():
                job = job or {}
                text = yaml.dump(job) + "\n" + wenv + self._local_actions(job, root)
                perms = job.get("permissions", top)
                write = perms is None or perms == "write-all" or (isinstance(perms, dict) and "write" in perms.values())
                reusable = "uses" in job                     # a called workflow: its own jobs may hold anything
                if write or reusable or "secrets" in job or re.search(key, text):
                    yield os.path.basename(f), name, text

    def _local_actions(self, job, root):
        """The text of local composite actions a job uses (uses: ./path), which run in the job with its keys."""
        out = []
        for st in job.get("steps") or []:
            u = str((st or {}).get("uses", ""))
            if u.startswith("./"):
                for fn in ("action.yml", "action.yaml"):
                    p = os.path.join(root, u[2:], fn)
                    if os.path.isfile(p):
                        out.append(open(p, errors="replace").read())
        return "\n".join(out)

    def _run_or_imported(self, text, root=None):
        """Python files a job's text names (any path, 'cd DIR && python3 X.py', 'python -m a.b'), the shell scripts it runs
        and what those name in turn (Z.ai F005: a .sh wrapper hid the Python it ran), and everything those import,
        resolved against every top-level folder and each file's own folder."""
        import re
        root = root or self.ROOT
        tops = [d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d)) and not d.startswith(".")]

        def named(t, here=""):
            found = set(re.findall(r"[\w./-]+\.py\b", t))
            for d, m in re.findall(r"cd\s+([\w./-]+)[^\n]*?python3?\s+(?:-I\s+)?([\w./-]+\.py)", t):
                found.add(os.path.join(d, m))
            for m in re.findall(r"python3?\s+(?:-I\s+)?-m\s+([\w.]+)", t):
                found.add(m.replace(".", "/") + ".py")
            found |= set(re.findall(r"[\w./-]+\.sh\b", t))
            out = set()
            for x in found:
                # "$TOOLS"/worker/x.py (worker.yml land runs its helpers from a copy outside the checkout): the same file
                for c in (x, os.path.join(here, x), x.lstrip("/")):
                    c = os.path.normpath(c.lstrip("./") if c.startswith("./") else c)
                    if os.path.isfile(os.path.join(root, c)):
                        out.add(c)
            return out

        seen = named(text)
        todo = list(seen)
        while todo:
            p = todo.pop()
            src = open(os.path.join(root, p), errors="replace").read()
            nxt = set()
            if p.endswith(".sh"):
                nxt = named(src, os.path.dirname(p))
            else:
                names = set()
                for line in re.findall(r"^\s*(?:import|from)\s+([^\n#]+)", src, re.M):
                    names |= {x.strip().split(" ")[0].split(".")[0] for x in re.split(r"[,\s]+import\s+|,", line) if x.strip()}
                for n in names:
                    for d in [os.path.dirname(p)] + tops:
                        c = os.path.normpath(os.path.join(d, n + ".py"))
                        if os.path.isfile(os.path.join(root, c)):
                            nxt.add(c)
            for c in nxt - seen:
                seen.add(c); todo.append(c)
        return seen

    def test_guard_controls(self):
        """Known-answer controls for the guard (Z.ai F005): each fixture hides a keyed job that runs experiments/x.py one
        way the old scan missed. The guard must see every one; a keyless read-only job must stay unprivileged."""
        import tempfile, textwrap
        with tempfile.TemporaryDirectory() as root:
            os.makedirs(os.path.join(root, ".github", "workflows")); os.makedirs(os.path.join(root, "experiments"))
            os.makedirs(os.path.join(root, "scripts")); os.makedirs(os.path.join(root, ".github", "act"))
            open(os.path.join(root, "experiments", "x.py"), "w").write("print(1)\n")
            open(os.path.join(root, "scripts", "wrap.sh"), "w").write("#!/bin/sh\npython3 experiments/x.py\n")
            open(os.path.join(root, ".github", "act", "action.yml"), "w").write(
                "runs:\n  using: composite\n  steps:\n    - run: echo ${{ secrets.K }}\n      shell: bash\n")
            wf = {
                "env.yml": "on: push\npermissions: {contents: read}\nenv:\n  K: ${{ secrets.K }}\njobs:\n  a:\n    runs-on: x\n    steps:\n      - run: python3 experiments/x.py\n",
                "inherit.yml": "on: push\npermissions: {contents: read}\njobs:\n  a:\n    uses: ./.github/workflows/env.yml\n    secrets: inherit\n",
                "wrap.yml": "on: push\npermissions: {contents: read}\njobs:\n  a:\n    runs-on: x\n    env: {K: '${{ secrets.K }}'}\n    steps:\n      - run: sh scripts/wrap.sh\n",
                "action.yml": "on: push\npermissions: {contents: read}\njobs:\n  a:\n    runs-on: x\n    steps:\n      - uses: ./.github/act\n      - run: python3 experiments/x.py\n",
                "clean.yml": "on: push\npermissions: {contents: read}\njobs:\n  a:\n    runs-on: x\n    steps:\n      - run: python3 experiments/x.py\n",
            }
            for n, t in wf.items():
                open(os.path.join(root, ".github", "workflows", n), "w").write(textwrap.dedent(t))
            jobs = {wfn: t for wfn, _, t in self._privileged_jobs(root)}
            self.assertEqual(sorted(jobs), ["action.yml", "env.yml", "inherit.yml", "wrap.yml"])
            self.assertIn("experiments/x.py", self._run_or_imported(jobs["wrap.yml"], root))   # through the .sh wrapper
            self.assertIn("experiments/x.py", self._run_or_imported(jobs["env.yml"], root))

    def _ci_tests(self, root=None):
        """code_job.CI_TESTS, read from the source (not imported), and a check that main_red still runs exactly that list."""
        import ast
        root = root or self.ROOT
        tree = ast.parse(open(os.path.join(root, "worker", "code_job.py")).read())
        tests = [ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign)
                 and any(getattr(t, "id", None) == "CI_TESTS" for t in n.targets)]
        self.assertEqual(len(tests), 1, "worker/code_job.py: one CI_TESTS list")
        src = open(os.path.join(root, "worker", "queue_ops.py")).read()
        fn = next(n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == "main_red")
        self.assertIn("code_job.CI_TESTS", ast.get_source_segment(src, fn))   # the edge this scan models
        return tests[0]

    def _main_red_runs(self, text, root=None):
        """Files a job runs through queue_ops' main_red, which imports nothing of them: it runs each code_job.CI_TESTS path,
        a string, with `python -m unittest` (2027-01-02: worker.yml's claim job ran them with a write token, and the scan
        above, which follows imports and paths in job text, missed it). A job reaches main_red when it runs
        `queue_ops.py main-red`, calls main_red itself, or runs `queue_ops.py claim` (or Q.claim) without handing it a
        result through --main-red-result. text: the job's raw run: scripts (_raw_runs), line breaks as written."""
        joined = text.replace("\\\n", " ")   # shell continuations: a flag on the next line counts
        claims = [ln for ln in joined.splitlines() if re.search(r"queue_ops\.py\W+claim\b|\b(?:Q|QO|queue_ops)\.claim\(", ln)]
        if re.search(r"queue_ops\.py\W+main-red\b|\bmain_red\(", text) or any("--main-red-result" not in ln for ln in claims):
            return self._run_or_imported("\n".join(self._ci_tests(root)), root)
        return set()

    def _raw_runs(self, wf, name, root=None):
        """A job's run: scripts as written, and its local actions' text: yaml.dump folds lines, which a line-wise check can't read."""
        root = root or self.ROOT
        with open(os.path.join(root, ".github", "workflows", wf)) as f:
            job = (yaml.safe_load(f) or {})["jobs"][name] or {}
        return "\n".join(str((st or {}).get("run", "")) for st in job.get("steps") or []) + "\n" + self._local_actions(job, root)

    def test_main_red_edge_controls(self):
        """Known answers for _main_red_runs: the 2026-12-31 claim job (tests and main_red with the write token) is caught;
        a claim that reads the read-only job's result is not."""
        old = 'run: |\n  python3 -I worker/queue_ops.py claim "$Q" "$W" "$O" "${TYPES:-}" || rc=$?\n'
        new = 'run: |\n  python3 -I worker/queue_ops.py claim "$Q" "$W" "$O" "${TYPES:-}" \\\n    --main-red-result "$R" || rc=$?\n'
        ran = self._main_red_runs(old)
        self.assertIn("experiments/test_experiments.py", ran)
        self.assertIn("worker/test_worker.py", ran)
        self.assertEqual(self._main_red_runs(new), set())
        self.assertIn("experiments/test_experiments.py", self._main_red_runs("python3 -I worker/queue_ops.py main-red out.json"))
        self.assertIn("experiments/test_experiments.py", self._main_red_runs(
            "python3 -I -c \"import sys;sys.path.insert(0,'worker');import queue_ops as Q;Q.claim(a, b, c)\""))

    def test_no_privileged_job_runs_a_mergeable_file(self):
        tier = self._tier()
        jobs = list(self._privileged_jobs())
        ran = set().union(*(self._run_or_imported(t) | self._main_red_runs(self._raw_runs(wf, name)) for wf, name, t in jobs))
        self.assertIn("worker/queue_ops.py", ran)   # control: the claim and land jobs run queue code
        self.assertIn("worker/split.py", ran)   # controls: the scan finds what keyed jobs really run
        self.assertIn("router/probe.py", ran)
        self.assertIn("transfer/tasks.py", ran)   # via tasks/build.py in the scoring jobs (gate review 2026-11-21)
        self.assertEqual(sorted(p for p in ran if tier.merge_allowed(p)), [])
        # and no privileged job mentions experiments at all, apart from three that only name the folder: the record job
        # (copies verdict.json, runs no experiment code), the idle job (dispatch_experiments.py checks that a file exists),
        # anchor-test (record/experiments/anchors/, another folder). Gate review 2026-11-21: loops, PYTHONPATH, -s, and
        # variables escaped every narrower pattern.
        known = {("experiment.yml", "record"), ("worker.yml", "idle"), ("anchor-test.yml", "try")}
        for wf, name, text in jobs:
            if (wf, name) not in known:
                self.assertNotRegex(text, r"\bexperiments\b", f"{wf}:{name}")

    def test_known_cases(self):
        tier = self._tier()
        for p in ("router/probe.py", "worker/digest.py", "worker/classify.py", "worker/test_worker.py", "facts/check.py",
                  "router/bench6/illusion/illusion.py", "runner/proposals/judge.py", "runner/jail.py", ".github/x.yml",
                  "AGENTS.md", "README.md", "runner/CONTRACT.md", "router/bench/tasks/T1.md", "runner/proposals/PLAN.md",
                  "transfer/tasks.py", "transfer/meter.py", "runner/candidates/label-knn/train.py", "ledger/inbox/x.json",
                  "experiments/../worker/split.py", "experiments/run_one.py", "experiments/json.py", "experiments/yaml.py", "experiments/a.py\n",
                  "Experiments/a.py", "experiments/sub/a.py", ".agents/a.md", "experiments/A.py", ""):
            self.assertFalse(tier.merge_allowed(p), repr(p))
        for p in ("experiments/queue_drift.py", "experiments/test_experiments.py", "experiments/new_one.py"):
            self.assertTrue(tier.merge_allowed(p), p)

    def test_renames_and_removals_go_to_a_person(self):
        tier = self._tier()
        item = {"code": {"files": ["experiments/x.py"]}}
        f = {"filename": "experiments/x.py", "additions": 1, "deletions": 0}
        self.assertTrue(tier.merge_decision(item, [dict(f, status="modified")], "approve")[0])
        self.assertFalse(tier.merge_decision(item, [dict(f, status="renamed", previous_filename="worker/split.py")], "approve")[0])
        self.assertFalse(tier.merge_decision(item, [dict(f, status="removed")], "approve")[0])
class PauseStopsSpending(unittest.TestCase):
    """Audit 2026-11-21 (R1 F4, B F4): worker/PAUSE stopped the claim but not the idle job's spending (generator, Claude
    splitter, classifier, experiments), and router.yml and wiring.yml never looked at it."""
    WF = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".github", "workflows")

    def test_every_keyed_self_starting_workflow_checks_pause(self):
        import re
        missing = []
        for f in sorted(glob.glob(os.path.join(self.WF, "*.yml"))):
            w, text = yaml.safe_load(open(f)), open(f).read()
            on = w.get(True) or w.get("on") or {}
            auto = {"schedule", "push", "workflow_run", "pull_request"} & set(on if isinstance(on, (dict, list)) else [on])
            keyed = re.search(r"secrets(\.(?!GITHUB_TOKEN)|\[)|secrets:\s*inherit", text)   # every form (review 2026-11-22)
            checks = re.search(r"-f worker/PAUSE|contents/worker/PAUSE", text) and re.search(r"paused", text)   # a real check, not a comment
            if auto and keyed and not checks:
                missing.append(os.path.basename(f))
        self.assertEqual(missing, [])

    def test_a_paused_worker_run_does_not_start_the_idle_job(self):
        w = yaml.safe_load(open(os.path.join(self.WF, "worker.yml")))
        step = [s for s in w["jobs"]["claim"]["steps"] if "worker/PAUSE" in str(s.get("run", ""))][0]["run"]
        self.assertIn('STOPPED=paused', step)
        idle = w["jobs"]["idle"]["if"]
        self.assertIn("needs.claim.outputs.stopped == ''", idle)   # so a stop reason (now: paused) keeps the idle job off


class ProposerDecisionIsActedOn(unittest.TestCase):
    """propose.yml's record job turns arms.py's verdict into a next run. The real shell is run with a stub gh: on
    2026-12-19..21 a verdict that knew only "go on at once" or "stop" chained 677 dead runs, then stopped for good."""
    ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    def tail(self, decision, gh_exit=0):
        import subprocess, tempfile
        wf = yaml.safe_load(open(os.path.join(self.ROOT, ".github", "workflows", "propose.yml"), encoding="utf-8"))
        run = next(s["run"] for s in wf["jobs"]["record"]["steps"] if "arms.py decides by itself" in s.get("run", ""))
        code = run[run.index("verdict=$("):]
        code = "have=9\n" + re.sub(r"\$\{\{.*?\}\}", "X", code)
        with tempfile.TemporaryDirectory() as d:
            open(os.path.join(d, "decision.txt"), "w").write(decision)
            for name, body in (("gh", f'#!/bin/sh\necho "$@" >> "{d}/calls"\nexit {gh_exit}\n'), ("sleep", "#!/bin/sh\n")):
                open(os.path.join(d, name), "w").write(body)
                os.chmod(os.path.join(d, name), 0o755)
            r = subprocess.run(["bash", "--noprofile", "--norc", "-e", "-o", "pipefail", "-c", code], cwd=d, capture_output=True, text=True,
                               env={"PATH": d + os.pathsep + os.environ["PATH"], "RUNNER_TEMP": d, "PROPOSE_RESULT": "success", "RESCORE": ""})
            calls = open(os.path.join(d, "calls")).read().splitlines() if os.path.exists(os.path.join(d, "calls")) else []
        return r, calls

    def test_continue_wait_and_stop(self):
        import time
        r, calls = self.tail("tasks=text,adult,text\nverdict=CONTINUE\nwhy=x\nwait_minutes=0\n")
        self.assertEqual((r.returncode, len(calls)), (0, 1), r.stderr)
        self.assertIn("workflow run propose.yml", calls[0])
        self.assertIn("tasks=text,adult,text", calls[0])
        r, calls = self.tail("tasks=text,adult,text\nverdict=WAIT\nwhy=the newest 6 proposals got no model reply\nwait_minutes=60\n")
        self.assertEqual((r.returncode, len(calls)), (0, 1), r.stderr)
        self.assertIn("workflow run keeper.yml", calls[0])
        self.assertIn("workflow=propose.yml", calls[0])
        at = int(re.search(r"at=(\d+)", calls[0]).group(1))
        self.assertLess(abs(at - time.time() - 3600), 60)
        r, calls = self.tail("tasks=text\nverdict=WAIT\nwhy=the newest 18 proposals got no model reply (last: status 401: Unauthorized)\nwait_minutes=300\n")
        self.assertEqual((r.returncode, len(calls)), (1, 1), r.stderr)   # red, so notify.yml posts it; the next batch is started all the same
        self.assertIn("workflow run keeper.yml", calls[0])
        sys.path.insert(0, os.path.join(self.ROOT, "worker"))
        import diagnose
        self.assertEqual(diagnose.classify(r.stdout), "auth")   # a key: an item for a person
        self.assertEqual(diagnose.classify(r.stdout.replace("status 401: Unauthorized", "status 400: DEGRADED")), "transient")
        r, calls = self.tail("tasks=\nverdict=STOP\nwhy=every arm\nwait_minutes=0\n")
        self.assertEqual((r.returncode, calls), (0, []), r.stderr)
        self.assertIn("not chaining (every arm)", r.stdout)

    def restart(self, last, paused=False):
        """The idle job's look at the proposer, with a stub gh whose newest propose run is `last` (status, conclusion, sha, age)."""
        import subprocess, tempfile
        wf = yaml.safe_load(open(os.path.join(self.ROOT, ".github", "workflows", "worker.yml"), encoding="utf-8"))
        run = next(s["run"] for s in wf["jobs"]["idle"]["steps"] if "propose.yml chains itself" in s.get("run", ""))
        code = run[run.index("if [ ! -f runner/proposals/PAUSE ]; then"):]
        with tempfile.TemporaryDirectory() as d:
            if paused:
                os.makedirs(os.path.join(d, "runner", "proposals")); open(os.path.join(d, "runner", "proposals", "PAUSE"), "w").close()
            row = "\\t".join(map(str, last))
            open(os.path.join(d, "gh"), "w").write(
                f"#!/bin/sh\ncase \"$*\" in *propose.yml/runs*) printf '{row}\\n' ;; *commits/main*) echo HEADSHA ;; "
                f"*) echo \"$@\" >> {d}/calls ;; esac\n")
            os.chmod(os.path.join(d, "gh"), 0o755)
            r = subprocess.run(["bash", "--noprofile", "--norc", "-e", "-o", "pipefail", "-c", code], cwd=d, capture_output=True,
                               text=True, env={"PATH": d + os.pathsep + os.environ["PATH"], "R": "o/r"})
            self.assertEqual(r.returncode, 0, r.stderr)
            return open(os.path.join(d, "calls")).read().count("workflow run propose.yml") if os.path.exists(os.path.join(d, "calls")) else 0

    def test_a_stopped_proposer_is_judged_again_once_a_day(self):
        day = 86400
        self.assertEqual(self.restart(("completed", "success", "HEADSHA", day)), 1)      # a STOP a day old: one batch
        self.assertEqual(self.restart(("completed", "success", "HEADSHA", day - 60)), 0)
        self.assertEqual(self.restart(("completed", "success", "HEADSHA", day), paused=True), 0)
        self.assertEqual(self.restart(("in_progress", "", "HEADSHA", 2 * day)), 0)
        self.assertEqual(self.restart(("completed", "failure", "HEADSHA", 3600)), 0)     # the older rules still hold
        self.assertEqual(self.restart(("completed", "failure", "OLDSHA", 3600)), 1)

    def test_a_keeper_that_will_not_start_fails_the_run_after_three_tries(self):
        r, calls = self.tail("tasks=text\nverdict=WAIT\nwhy=x\nwait_minutes=30\n", gh_exit=1)
        self.assertEqual((r.returncode, len(calls)), (1, 3))


class PaidAllowanceMatchesReservation(unittest.TestCase):
    """Audit 2026-11-21 (R3 F1): a step that runs a paid caller sets ROUTER_PAID_CALLS equal to the calls it reserves;
    without it every paid request is refused and the job stops quietly (review 2026-11-22)."""
    def test_allowance_equals_reservation(self):
        import re
        wf = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".github", "workflows")
        seen = 0
        for f in ("tier.yml", "make-work.yml", "worker.yml"):
            for job in yaml.safe_load(open(os.path.join(wf, f)))["jobs"].values():
                for st in job.get("steps", []):
                    run = st.get("run", "")
                    if not re.search(r"worker/(tier|split)\.py", run):
                        continue
                    seen += 1
                    allow = dict(x.split(":") for x in str((st.get("env") or {}).get("ROUTER_PAID_CALLS", "")).split(",") if ":" in x)
                    res = re.findall(r'ledger\.py reserve [^\n]*?"anthropic:(\d+):', run)
                    self.assertTrue(res, f"{f}: no anthropic reservation next to {run[:60]!r}")
                    self.assertEqual(allow.get("anthropic"), res[0], f"{f}: allowance {allow} vs reservation {res}")
        self.assertEqual(seen, 3)   # tier, the make-work split, the idle split

if __name__ == "__main__":
    unittest.main()



class PreflightTestsNeedNoPackages(unittest.TestCase):
    """worker.yml, propose.yml and confirm.yml run test files with the system's python3 before their real work. A test that needs
    numpy, or a module some other file happened to import, passes in tests.yml and would stop every claim or every score
    (2026-12-22: two such tests for propose.yml, found before they were merged)."""
    ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    def test_with_the_standard_library_alone(self):
        import subprocess
        cmds = set()
        for f in glob.glob(os.path.join(self.ROOT, ".github", "workflows", "*.yml")):
            if os.path.basename(f) != "tests.yml":
                cmds |= set(re.findall(r"^\s*(?:run: )?python3 -m unittest ((?:[\w/.-]+\.py ?)+)$", open(f, encoding="utf-8").read(), re.M))
                # a test file run as a script under -I (bench6.yml probe, since 2027-01-02): the same check
                cmds |= set(re.findall(r"^\s*(?:run: )?python3 -I ([\w/.-]*test_\w+\.py)\s*(?:#.*)?$", open(f, encoding="utf-8").read(), re.M))
        self.assertLessEqual({"worker/test_worker.py", "runner/proposals/test_proposals.py"}, cmds)
        env = {k: v for k, v in os.environ.items() if k not in ("GH_TOKEN", "GITHUB_TOKEN", "PYTHONPATH")}
        for c in sorted(cmds):
            with self.subTest(c):   # -S: no installed packages
                r = subprocess.run([sys.executable, "-S", "-W", "ignore", "-m", "unittest", *c.split()], cwd=self.ROOT, env=env, capture_output=True, text=True, timeout=600)
                self.assertEqual(r.returncode, 0, r.stderr[-1500:])


class TestIfHasNoComment(unittest.TestCase):
    """2026-11-25: a '# ...' comment inside a folded `if: >-` became part of the expression; GitHub refused opencode.yml
    and every /oc request failed for ~1.5 h (5 failed runs, 0 jobs). No `if` may hold a '#'."""
    def test_no_hash_in_if(self):
        bad = []
        for f in glob.glob(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".github", "workflows", "*.yml")):
            w = yaml.safe_load(open(f)) or {}
            for jn, j in (w.get("jobs") or {}).items():
                for where, cond in [(jn, j.get("if"))] + [(f"{jn}/{s.get('name', i)}", s.get("if")) for i, s in enumerate(j.get("steps") or [])]:
                    if isinstance(cond, str) and "#" in cond:
                        bad.append(f"{os.path.basename(f)}:{where}")
        self.assertEqual(bad, [])


class KaggleFetchFailsSafe(unittest.TestCase):
    """2026-12-09 review of the --fetch change: only fetch=1 skips the push, so a typo (true, yes) with dry=0 would
    re-push and restart a running GPU kernel. The mode step must refuse any fetch value but 0 or 1."""
    def test_mode_step_refuses_other_fetch_values(self):
        w = yaml.safe_load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".github", "workflows", "kaggle.yml")))
        mode = next(s for s in w["jobs"]["run"]["steps"] if s.get("id") == "mode")
        self.assertIn("FETCH", mode.get("env", {}))
        self.assertIn('case "$FETCH" in 0|1) ;; *)', mode["run"])


class BenchUploadsAreScrubbed(unittest.TestCase):
    """Q83 (register Z1-F010): an agent that held a provider key must not have its output uploaded unscrubbed. Each
    attempt job scrubs first and uploads only if the scrub step succeeded (review of PR #448: bench3 and bench5 had
    already removed src/, so the scrub failed and the upload went ahead)."""
    def test_every_bench_upload_waits_for_a_successful_scrub(self):
        root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".github", "workflows")
        for name in ("bench.yml", "bench3.yml", "bench5.yml"):
            steps = yaml.safe_load(open(os.path.join(root, name)))["jobs"]["attempt"]["steps"]
            ids = [i for i, st in enumerate(steps) if st.get("id") == "scrub"]
            ups = [i for i, st in enumerate(steps) if "upload-artifact" in str(st.get("uses", ""))]
            self.assertEqual(len(ids), 1, name)
            for i in ups:
                self.assertGreater(i, ids[0], name)
                self.assertIn("steps.scrub.outcome == 'success'", steps[i].get("if", ""), name)
            if "rm -rf src" in open(os.path.join(root, name)).read():
                self.assertIn("$P/scrub_key.py", steps[ids[0]]["run"], name)   # src/ is gone by then


class TrackedJsonParses(unittest.TestCase):
    """2026-11-27: PR #252 (gpt-oss-120b via forge-agent) merged a 4,333-byte stub at audit/2026-11-17/queue.json on main.
    Its line 49 was '// ... remaining items unchanged': invalid JSON, written in place of edits to the real 1.2 MB queue,
    which lives on pilot/lgn-20261115 (AGENTS.md, 'Closing every session' 2). Found by ERNIE (issue #264, F1).
    Every tracked .json must parse, and the queue's path stays off main until the queue moves there on purpose."""
    ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
    # Captured tool output kept as evidence, byte for byte (ledger plan 1, verifications/z-20261106/README): not ours to fix.
    EVIDENCE = ("verifications/z-20261106/artifacts/",)

    def tracked(self):
        import subprocess
        out = subprocess.run(["git", "ls-files", "-z", "*.json"], cwd=self.ROOT, capture_output=True, check=True).stdout
        return [p for p in out.decode().split("\0") if p]

    def test_every_tracked_json_parses(self):
        import json
        files = self.tracked()
        self.assertGreater(len(files), 100)                  # 167 on 2026-12-02; guards against an empty listing
        bad = []
        for p in files:
            if p.startswith(self.EVIDENCE):
                continue
            try:
                with open(os.path.join(self.ROOT, p), encoding="utf-8") as f:
                    json.load(f)
            except (ValueError, UnicodeDecodeError) as e:
                bad.append(f"{p}: {e}")
        self.assertEqual(bad, [])

    def test_queue_path_not_on_main(self):
        self.assertNotIn("audit/2026-11-17/queue.json", self.tracked())


class TestEveryTestFileRuns(unittest.TestCase):
    """2026-12-08: 8 test files (33 tests) ran in no workflow, because tests.yml names files one by one. A test file
    counts as run only when a workflow's `run:` command line (comments stripped) runs it: by path, or by module name
    after a `cd DIR` on the same line or a step `working-directory: DIR`; or when a run test file imports its test
    classes by name (`from M import A, B`), and then every unittest.TestCase class in it must be imported, since unittest
    collects only names it finds. Independent review of PR #419 showed the first version counted comments, any `cd`,
    and bare imports."""
    ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")

    @classmethod
    def commands(cls):
        """[(working_directory or '', command line without comments)] from every workflow's run steps."""
        out = []
        for f in glob.glob(os.path.join(cls.ROOT, ".github", "workflows", "*.yml")):
            with open(f) as fh:
                w = yaml.load(fh, Loader=UniqueKeyLoader) or {}
            for job in (w.get("jobs") or {}).values():
                for step in job.get("steps") or []:
                    if not isinstance(step.get("run"), str):
                        continue
                    wd = (step.get("working-directory") or "").strip().rstrip("/")
                    for line in step["run"].splitlines():
                        line = line.split(" #", 1)[0].strip()
                        # command lines, and `for x in FILES` lines that feed one (tests.yml runs numpy tests that way)
                        if line and not line.startswith("#") and (re.search(r"python|unittest|pytest|node", line)
                                                                  or line.startswith("for ")):
                            out.append((wd, line))
        return out

    @staticmethod
    def classes(path):
        """Names of classes in a file that subclass unittest.TestCase (directly or through TestCase/IsolatedAsync...)."""
        import ast
        with open(path) as fh:
            tree = ast.parse(fh.read())
        names = set()
        for n in tree.body:
            if isinstance(n, ast.ClassDef) and any(
                    (isinstance(b, ast.Attribute) and b.attr.endswith("TestCase")) or
                    (isinstance(b, ast.Name) and (b.id.endswith("TestCase") or b.id in names)) for b in n.bases):
                names.add(n.name)
        return names

    def runs_directly(self, f, commands):
        d, b = os.path.split(f)
        m = b[:-3]
        for wd, line in commands:
            tokens = set(re.findall(r"[\w./-]+", line))
            if f in tokens or (wd and os.path.join(wd, b) in tokens):
                return True
            if m in tokens and d and (wd == d or re.search(rf"\bcd {re.escape(d)}\s*(&&|;)", line)):
                return True
        return False

    def test_every_tracked_test_file_is_run_by_some_workflow(self):
        import subprocess
        files = subprocess.run(["git", "-C", self.ROOT, "ls-files", "test_*.py", "*/test_*.py"],
                               capture_output=True, text=True, check=True).stdout.split()
        self.assertGreater(len(files), 20)   # the listing itself worked
        cmds = self.commands()
        py = [f for f in files if f.endswith(".py")]
        run = {f for f in py if self.runs_directly(f, cmds)}
        partial = {}
        changed = True
        while changed:   # a file whose test classes are all imported by name into a run test file is run too
            changed = False
            for f in py:
                if f in run:
                    continue
                mod = f[:-3].replace("/", ".")
                short = os.path.basename(f)[:-3]
                got = set()
                for g in run:
                    with open(os.path.join(self.ROOT, g)) as fh:
                        src = fh.read()
                    for m in re.finditer(r"^\s*from\s+([\w.]+)\s+import\s+(\([^)]*\)|[^\n]+)", src, re.M):
                        if m.group(1) in (mod, short) or mod.endswith("." + m.group(1)):
                            names = re.sub(r"#[^\n]*", "", m.group(2)).strip("()")   # drop comments (# noqa ...) and parens
                            got |= {x.strip().split(" as ")[0] for x in re.split(r"[,\n]", names) if x.strip()}
                want = self.classes(os.path.join(self.ROOT, f))
                if got and want <= got:
                    run.add(f); changed = True
                elif got:
                    partial[f] = sorted(want - got)
        self.assertEqual({f: c for f, c in partial.items() if f not in run}, {},
                         "test classes no run file imports (unittest would never collect them)")
        self.assertEqual(sorted(set(py) - run), [], "test files no workflow runs: add them to tests.yml")


class RescoreIsARunNumber(unittest.TestCase):
    """Separate agent on #700 (378241327): the record job keeps proposals/manifests/<run>.jsonl, and the history trial reads a
    manifest named by a non-canonical number as unreadable, so a rescore of "0123" would make the trial invalid. The input
    guard takes only digits with no leading zero."""
    def test_guard(self):
        import subprocess
        text = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".github", "workflows", "propose.yml")).read()
        line = next(x.strip() for x in text.splitlines() if x.strip().startswith('case "$RESCORE" in'))
        for v, ok in (("", True), ("51948531729", True), ("0123", False), ("12a", False), ("-1", False)):
            with self.subTest(v=v):
                p = subprocess.run(["bash", "-c", line + "\nexit 7"], capture_output=True, text=True,
                                   env={"PATH": os.environ["PATH"], "RESCORE": v, "N_IN": "3", "START_IN": "0", "GITHUB_OUTPUT": os.devnull})
                self.assertEqual(p.returncode, 7 if v == "" else (0 if ok else 1), p.stdout)


class RunCiMatchesActions(unittest.TestCase):
    """tests/run_ci.py (PR #1071) runs tests.yml as GitHub does, and refuses what it would not reproduce (checks by gpt
    #412 and a separate agent: unset shell has no pipefail; a step with no if: stops after a failure)."""
    @classmethod
    def setUpClass(cls):
        import importlib.util
        spec = importlib.util.spec_from_file_location("run_ci", os.path.join(os.path.dirname(os.path.abspath(__file__)), "run_ci.py"))
        cls.R = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.R)

    def wf(self, text):
        return yaml.safe_load(text)

    def statuses(self, text, only=None):
        import contextlib, io
        with contextlib.redirect_stdout(io.StringIO()):
            return [s for _, _, s, _ in self.R.run(self.R.steps(self.wf(text), only))]

    def test_tests_yml_is_fully_reproduced(self):
        self.assertEqual(self.R.unsupported(self.R.load()), [])
        self.assertTrue(self.R.steps(self.R.load()))

    def test_unset_shell_has_no_pipefail_and_bash_has_it(self):
        self.assertEqual(self.statuses("jobs:\n  a:\n    runs-on: ubuntu-24.04\n    steps:\n      - run: false | true\n"), ["ok"])
        self.assertEqual(self.statuses("jobs:\n  a:\n    runs-on: ubuntu-24.04\n    steps:\n      - run: false | true\n        shell: bash\n"), ["FAIL"])
        self.assertEqual(self.statuses("jobs:\n  a:\n    runs-on: ubuntu-24.04\n    defaults:\n      run:\n        shell: bash\n"
                                       "    steps:\n      - run: false | true\n"), ["FAIL"])

    def test_a_step_without_if_stops_after_a_failure_and_the_next_job_starts_clean(self):
        w = ("jobs:\n  a:\n    runs-on: ubuntu-24.04\n    steps:\n      - run: 'false'\n      - run: 'true'\n"
             "      - run: 'true'\n        if: ${{ !cancelled() }}\n  b:\n    runs-on: ubuntu-24.04\n    steps:\n      - run: 'true'\n")
        self.assertEqual(self.statuses(w), ["FAIL", "skip", "ok", "ok"])

    def test_each_job_gets_its_own_runner_temp(self):
        w = ("jobs:\n  a:\n    runs-on: ubuntu-24.04\n    steps:\n      - run: touch \"$RUNNER_TEMP/mark\"\n"
             "  b:\n    runs-on: ubuntu-24.04\n    steps:\n      - run: test ! -e \"$RUNNER_TEMP/mark\"\n")
        self.assertEqual(self.statuses(w), ["ok", "ok"])

    def test_what_it_does_not_reproduce_is_refused(self):
        base = "jobs:\n  a:\n    runs-on: ubuntu-24.04\n    steps:\n"
        for extra in ["      - run: echo $S\n        env:\n          S: s\n",
                      "      - uses: actions/setup-python@v5\n",
                      "      - run: 'true'\n        if: github.event_name == 'push'\n",
                      "      - run: 'true'\n        shell: python\n",
                      "      - run: echo ${{ github.sha }}\n"]:
            self.assertTrue(self.R.unsupported(self.wf(base + extra)), extra)
        self.assertTrue(self.R.unsupported(self.wf("env:\n  A: b\n" + base + "      - run: 'true'\n")))
        self.assertTrue(self.R.unsupported(self.wf("jobs:\n  a:\n    runs-on: ubuntu-24.04\n    strategy:\n      matrix: {p: [1]}\n    steps:\n      - run: 'true'\n")))
        self.assertEqual(self.R.unsupported(self.wf(base + "      - uses: actions/checkout@abc\n      - run: 'true'\n")), [])
        for extra in ["      - uses: actions/checkout@abc\n        with:\n          ref: main\n      - run: 'true'\n",
                      "      - run: 'true'\n        with:\n          a: b\n",
                      "      - run: 'true'\n        if: always()\n"]:
            self.assertTrue(self.R.unsupported(self.wf(base + extra)), extra)
        for w in ["jobs:\n  a:\n    runs-on: windows-latest\n    steps:\n      - run: 'true'\n",
                  "jobs:\n  a:\n    runs-on: ubuntu-24.04\n    defaults:\n      run:\n        shell: sh\n    steps:\n      - run: 'true'\n",
                  "jobs:\n  a:\n    runs-on: ubuntu-24.04\n    steps: []\n",
                  "jobs:\n  a:\n    runs-on: ubuntu-24.04-arm\n    steps:\n      - run: 'true'\n",
                  "jobs:\n  a:\n    runs-on: ubuntu-${{ matrix.v }}\n    steps:\n      - run: 'true'\n",
                  "jobs:\n  a:\n    runs-on: ubuntu-24.04\n    steps:\n      - 'true'\n",
                  "jobs:\n  a:\n    runs-on: ubuntu-24.04\n    defaults:\n      run:\n        working-directory: ${{ github.workspace }}\n"
                  "    steps:\n      - run: 'true'\n"]:
            self.assertTrue(self.R.unsupported(self.wf(w)), w)
        for extra in ["      - run: 'true'\n      - name: empty\n",
                      "      - run: 'true'\n        working-directory: ${{ github.workspace }}\n",
                      "      - run: 'true'\n        uses: actions/checkout@abc\n"]:
            self.assertTrue(self.R.unsupported(self.wf(base + extra)), extra)

    def test_main_refuses_before_running_anything(self):
        import contextlib, io, tempfile
        with tempfile.NamedTemporaryFile("w", suffix=".yml", delete=False) as f:
            f.write("jobs:\n  a:\n    runs-on: ubuntu-24.04\n    steps:\n      - run: touch \"$HOME/never\"\n        env:\n          A: b\n")
        try:
            ran = []
            real, self.R.run = self.R.run, lambda *a, **k: ran.append(a) or []   # fails the test if anything runs,
            try:                                                                 # and never recurses into tests.yml
                with self.assertRaises(SystemExit) as e, contextlib.redirect_stdout(io.StringIO()):
                    self.R.main(["--workflow", f.name])
            finally:
                self.R.run = real
            self.assertIn("refuses", str(e.exception.code))
            self.assertEqual(ran, [])
        finally:
            os.unlink(f.name)


class PremergeExecution(unittest.TestCase):
    """Access layout, 2027-01-02 (DESIGN-merge-rule-v4 section 4): no code from a PR, a draft's edits or the working
    directory runs while a job holds a secret or a write token.
    1. No workflow with a pull_request or pull_request_target trigger reads a secret or grants a write permission: a PR
       from a branch of this repo runs its own copy of the workflow (app-probe.yml had the worker App key that way).
    2. In every job that holds a secret or a write permission, each Python interpreter it starts runs with -I, so neither
       the working directory nor the script's folder is on sys.path (a file there named like a standard module would be
       imported in its place) and PYTHON* variables are ignored. A call that needs a repo module inserts its path itself.
    3. worker.yml's land job runs its helpers from a copy of its own commit taken before the draft's edits are applied."""
    ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
    # (workflow, job) -> why it may still start Python without -I. Keep it empty unless a call cannot work under -I.
    ALLOW = {("worker.yml", "claim"): "rewritten in a parallel PR of the same access-layout change; remove this entry with it"}
    SECRET = re.compile(r"secrets\s*(\.|\[)|secrets:\s*inherit")
    # an interpreter as a shell command word: python, python3, python3.12, a path ending in /bin/python*, or "$PY";
    # `docker run --entrypoint python3 IMAGE` runs inside the container and is left out
    INTERP = re.compile(r"""(?:^|(?<=[\s;|&(`]))(?<!--entrypoint )("?(?:[\w$.{}/-]*/)?python3?(?:\.\d+)?"?|"?\$\{?PY\}?"?)(?=[\s)]|$)""")

    @staticmethod
    def _load(f):
        with open(f) as fh:
            w = yaml.safe_load(fh) or {}
        on = w.get(True, w.get("on")) or {}
        return w, set(on if isinstance(on, (dict, list)) else [on])

    @staticmethod
    def _writes(perms):
        return perms is None or perms == "write-all" or (isinstance(perms, dict) and "write" in perms.values())

    def _held(self, root):
        """(workflow, job name, job) for every job that holds a secret (its own text or the workflow's env) or a write
        permission (its own, or the workflow's when it sets none; no setting at all counts as write)."""
        for f in sorted(glob.glob(os.path.join(root, ".github", "workflows", "*.y*ml"))):
            w, _ = self._load(f)
            wenv = yaml.dump(w.get("env") or {})
            for name, job in (w.get("jobs") or {}).items():
                job = job or {}
                if ("secrets" in job or "uses" in job or self.SECRET.search(yaml.dump(job) + wenv)
                        or self._writes(job.get("permissions", w.get("permissions")))):
                    yield os.path.basename(f), name, job

    @classmethod
    def _isolated(cls, rest):
        """Whether the options after an interpreter include -I before the script, -c, -m or - that ends them."""
        toks = rest.split()
        i = 0
        while i < len(toks):
            t = toks[i]
            if not re.fullmatch(r"-[A-Za-z]+", t) or t in ("-c", "-m"):
                return False
            if "I" in t:
                return True
            i += 2 if t in ("-W", "-X") else 1
        return False

    def _unisolated(self, root):
        """['workflow:job: command'] for each interpreter a privileged job starts without -I."""
        out = []
        for wf, name, job in self._held(root):
            if (wf, name) in self.ALLOW:
                continue
            for st in job.get("steps") or []:
                run = (st or {}).get("run")
                if not isinstance(run, str):
                    continue
                for line in run.replace("\\\n", " ").splitlines():
                    line = line.split(" #", 1)[0].strip()
                    if not line or line.startswith("#"):
                        continue
                    for m in self.INTERP.finditer(line):
                        if not self._isolated(line[m.end():]):
                            out.append(f"{wf}:{name}: {line[:160]}")
        return out

    def _pr_held(self, root):
        """Workflows a pull_request(_target) starts that read a secret or grant a write permission anywhere."""
        out = []
        for f in sorted(glob.glob(os.path.join(root, ".github", "workflows", "*.y*ml"))):
            w, on = self._load(f)
            if not on & {"pull_request", "pull_request_target"}:
                continue
            with open(f) as fh:
                keyed = self.SECRET.search(fh.read())
            perms = [(j or {}).get("permissions", w.get("permissions")) for j in (w.get("jobs") or {}).values()]
            if keyed or any(self._writes(p) for p in perms):
                out.append(os.path.basename(f))
        return out

    def test_no_pull_request_workflow_holds_a_secret_or_write_token(self):
        self.assertEqual(self._pr_held(self.ROOT), [])

    def test_privileged_jobs_start_python_isolated(self):
        self.assertEqual(self._unisolated(self.ROOT), [])

    def test_allowlist_names_real_jobs(self):
        held = {(wf, name) for wf, name, _ in self._held(self.ROOT)}
        self.assertLessEqual(set(self.ALLOW), held)

    def test_land_runs_helpers_from_the_copy_taken_before_the_edits(self):
        w, _ = self._load(os.path.join(self.ROOT, ".github", "workflows", "worker.yml"))
        steps = w["jobs"]["land"]["steps"]
        runs = [str((s or {}).get("run", "")) for s in steps]
        copy = [i for i, r in enumerate(runs) if 'git worktree add -q --detach "$RUNNER_TEMP/tools" HEAD' in r]
        apply = [i for i, r in enumerate(runs) if "code_job.py apply" in r]
        downloads = [i for i, s in enumerate(steps) if "download-artifact" in str((s or {}).get("uses", ""))]
        self.assertEqual(len(copy), 1)
        self.assertTrue(apply and copy[0] < min(apply + downloads), "the copy must be taken before any artifact or edit")
        helpers = 0
        for r in runs[copy[0] + 1:]:
            calls = re.findall(r"python3?\s+-I\s+(\S*worker/\w+\.py)", r)
            helpers += len(calls)
            self.assertEqual([c for c in calls if c != '"$TOOLS"/worker/' + c.rsplit("/", 1)[1]], [])
            if calls:
                self.assertIn('TOOLS="$RUNNER_TEMP/tools"', r)
        self.assertGreater(helpers, 10)   # the scan found the helper calls (20 on 2027-01-02)

    def test_controls(self):
        """Known answers for the three scans, so a pattern gone stale fails here rather than passing everything."""
        import tempfile, textwrap
        with tempfile.TemporaryDirectory() as root:
            os.makedirs(os.path.join(root, ".github", "workflows"))
            wf = {
                "pr_key.yml": "on: {pull_request: {paths: [x]}}\npermissions: {contents: read}\njobs:\n  a:\n    runs-on: x\n    steps:\n      - run: echo ${{ secrets.K }}\n",
                "pr_write.yml": "on: [pull_request]\njobs:\n  a:\n    runs-on: x\n    permissions: {contents: write}\n    steps:\n      - run: true\n",
                "pr_default.yml": "on: pull_request_target\njobs:\n  a:\n    runs-on: x\n    steps:\n      - run: true\n",
                "pr_clean.yml": "on: pull_request\npermissions: {contents: read}\njobs:\n  a:\n    runs-on: x\n    steps:\n      - run: python3 -c 'print(1)'\n",
                "keyed.yml": textwrap.dedent("""\
                    on: workflow_dispatch
                    permissions: {contents: read}
                    jobs:
                      a:
                        runs-on: x
                        env: {K: '${{ secrets.K }}'}
                        steps:
                          - run: |
                              python3 -c "import json"   # bare -c
                              x=$(python3 tools/a.py)
                              echo "$p" | python3 - <<'PY'
                              PY
                              "$RUNNER_TEMP/v/bin/python" run.py
                              python3 -u -m venv v
                              "$PY" x.py
                              python3 \\
                                tools/b.py
                              python3 -I -c "import json"
                              python3 -IB x.py
                              "$RUNNER_TEMP/v/bin/python" -I run.py
                              docker run --entrypoint python3 img -c "x"
                              # python3 in a comment
                              echo ok   # python3 in a trailing comment
                    """),
                "writer.yml": "on: workflow_dispatch\npermissions: {contents: write}\njobs:\n  a:\n    runs-on: x\n    steps:\n      - run: v=$(python3 -c 'print(1)')\n",
                "reader.yml": "on: workflow_dispatch\npermissions: {contents: read}\njobs:\n  a:\n    runs-on: x\n    steps:\n      - run: python3 x.py\n",
            }
            for n, t in wf.items():
                open(os.path.join(root, ".github", "workflows", n), "w").write(t)
            self.assertEqual(self._pr_held(root), ["pr_default.yml", "pr_key.yml", "pr_write.yml"])
            bad = self._unisolated(root)
            self.assertEqual(sum(b.startswith("keyed.yml:a:") for b in bad), 7, bad)
            self.assertEqual([b for b in bad if not b.startswith("keyed.yml")], ["writer.yml:a: v=$(python3 -c 'print(1)')"])
            self.assertFalse(any("-I" in b or "entrypoint" in b or "comment" in b for b in bad), bad)
