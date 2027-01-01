"""Run exactly what CI's tests.yml runs, on this checkout, with one command.

    python3 tests/run_ci.py              # every job in tests.yml
    python3 tests/run_ci.py unit         # one job
    python3 tests/run_ci.py --list       # the jobs and steps, without running them

Why: a reviewer who rebuilds CI by hand can miss a file the tests read. On 2027-01-01 two reviews of #1068 ended with no
verdict because a hand-built harness left out .github/merge-policy.json (Forge Mail #402-#403). This reads the
`run:` steps straight from .github/workflows/tests.yml, so there is no second list to keep.

What it reproduces, as GitHub's runner does (docs: workflow syntax, jobs.<id>.steps[*].shell and if):
- a step with `shell: bash` (or a job default of bash) runs as `bash --noprofile --norc -eo pipefail`; a step with no
  shell runs as `bash -e` (no pipefail);
- a step with no `if:` runs only while every earlier step of its job has passed; `if: ${{ !cancelled() }}` runs anyway;
- each job gets its own fresh RUNNER_TEMP; `uses: actions/checkout` is skipped, since this checkout is the code under test.
What differs, and is not hidden: every job and run shares this one working tree (CI gives each job a clean checkout, so
run it on a clean clone); steps see this shell's environment (CI gives them no secrets: unset any keys first); on a
pull_request CI checks out the merge of the PR into its base (refs/pull/N/merge), so run it on that merge, not only the
head, when the base has moved; and CI's checkout is shallow (fetch-depth 1), so a test that reads git history can differ.
Anything else a workflow can say (env, other uses:, other if: or shell values, ${{ }} in run text, matrix, needs,
services, workflow-level defaults, ...) is refused before anything runs, so a later edit to tests.yml cannot make this
silently differ from CI: extend it here first.

The exit code is 1 if any step failed or was skipped after a failure. Needs PyYAML, as tests/test_workflows.py does.
It runs the code under test: use it on a checkout you are willing to execute, as CI does. The host is not CI's image
(ubuntu-24.04), so a test that skips for a missing tool (gcc, valgrind) can pass here and fail there.
"""
import argparse
import os
import re
import subprocess
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WORKFLOW = os.path.join(ROOT, ".github", "workflows", "tests.yml")
CHECKOUT = "actions/checkout@"
ALWAYS = {"${{ !cancelled() }}", "!cancelled()"}
WORKFLOW_KEYS = {"name", "on", True, "permissions", "jobs"}          # PyYAML reads the key `on` as True
JOB_KEYS = {"runs-on", "steps", "defaults", "name", "permissions"}
STEP_KEYS = {"name", "run", "uses", "with", "if", "shell", "working-directory", "id"}
BASH = ["bash", "--noprofile", "--norc", "-eo", "pipefail", "-c"]    # shell: bash
DEFAULT = ["bash", "-e", "-c"]                                       # no shell given, on Linux
RUNS_ON = re.compile(r"ubuntu-(latest|\d+\.\d+)")                    # x64 GitHub-hosted Linux only


def load(path=None):
    path = path or WORKFLOW
    try:
        import yaml
    except ImportError:
        sys.exit("run_ci.py needs PyYAML: python3 -m pip install pyyaml")
    with open(path) as f:
        return yaml.safe_load(f)


def unsupported(wf):
    """Every construct this runner does not reproduce, as readable strings. Empty means it reproduces the workflow."""
    bad = [f"workflow key {k!r}" for k in wf if k not in WORKFLOW_KEYS]
    for job, spec in (wf.get("jobs") or {}).items():
        bad += [f"{job}: job key {k!r}" for k in spec if k not in JOB_KEYS]
        if not RUNS_ON.fullmatch(str(spec.get("runs-on", ""))):
            bad.append(f"{job}: runs-on {spec.get('runs-on')!r} (only x64 ubuntu runners are reproduced)")
        if not all(isinstance(s, dict) for s in spec.get("steps") or []):
            bad.append(f"{job}: a step that is not a mapping")
            continue
        if not any("run" in s for s in spec.get("steps") or []):
            bad.append(f"{job}: no run: steps")
        d = spec.get("defaults") or {}
        bad += [f"{job}: defaults key {k!r}" for k in d if k != "run"]
        bad += [f"{job}: defaults.run key {k!r}" for k in (d.get("run") or {}) if k not in ("shell", "working-directory")]
        if (d.get("run") or {}).get("shell", "bash") != "bash":
            bad.append(f"{job}: default shell {d['run']['shell']!r}")
        if "${{" in str((d.get("run") or {}).get("working-directory", "")):
            bad.append(f"{job}: an expression in defaults.run.working-directory")
        for i, s in enumerate(spec.get("steps") or []):
            where = f"{job} step {i + 1} ({s.get('name', '')})"
            bad += [f"{where}: key {k!r}" for k in s if k not in STEP_KEYS]
            if "uses" in s and not str(s["uses"]).startswith(CHECKOUT):
                bad.append(f"{where}: uses {s['uses']!r}")
            w = s.get("with") or {}
            if w and ("uses" not in s or set(w) - {"persist-credentials"}):
                bad.append(f"{where}: with {sorted(w)}")                # another ref, path or submodules tests other code
            if ("uses" in s) == ("run" in s):
                bad.append(f"{where}: needs exactly one of run and uses")
            if "${{" in str(s.get("working-directory", "")):
                bad.append(f"{where}: an expression in working-directory")
            if "if" in s and str(s["if"]).strip() not in ALWAYS:
                bad.append(f"{where}: if {s['if']!r}")
            if s.get("shell", "bash") != "bash":
                bad.append(f"{where}: shell {s['shell']!r}")
            if "${{" in str(s.get("run", "")):
                bad.append(f"{where}: an expression in run")
    return bad


def steps(wf, only=None):
    """[(job, name, run, workdir, argv, always)] for every run: step, in workflow order."""
    out = []
    for job, spec in (wf.get("jobs") or {}).items():
        if only and job not in only:
            continue
        default = ((spec.get("defaults") or {}).get("run") or {})
        for i, s in enumerate(spec.get("steps") or []):
            if "run" not in s:
                continue
            shell = s.get("shell") or default.get("shell")        # None: no shell given anywhere
            out.append((job, s.get("name") or f"step {i + 1}", s["run"],
                        s.get("working-directory") or default.get("working-directory") or ".",
                        BASH if shell == "bash" else DEFAULT, str(s.get("if", "")).strip() in ALWAYS))
    return out


def run(todo, runner=subprocess.run):
    """Run the steps job by job; returns [(job, name, status, seconds)] with status ok, FAIL or skip."""
    results, failed, tmp, current = [], False, None, None
    try:
        for job, name, text, wd, argv, always in todo:
            if job != current:                                     # a fresh runner per job, as on GitHub
                if tmp:
                    tmp.cleanup()
                tmp, current, failed = tempfile.TemporaryDirectory(prefix=f"run-ci-{job}-"), job, False
            if failed and not always:
                results.append((job, name, "skip", 0.0))
                continue
            print(f"\n=== {job}: {name}", flush=True)
            t = time.time()
            env = dict(os.environ, RUNNER_TEMP=tmp.name, CI="true")
            rc = runner(argv + [text], cwd=os.path.join(ROOT, wd), env=env, stdin=subprocess.DEVNULL).returncode
            failed = failed or rc != 0
            results.append((job, name, "ok" if rc == 0 else "FAIL", time.time() - t))
    finally:
        if tmp:
            tmp.cleanup()
    return results


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("jobs", nargs="*", help="job names in tests.yml (default: all)")
    ap.add_argument("--list", action="store_true", help="show the steps without running them")
    ap.add_argument("--workflow", help=argparse.SUPPRESS)              # for tests: another workflow file
    a = ap.parse_args(argv)
    wf = load(a.workflow)
    bad = unsupported(wf)
    if bad:
        sys.exit("tests.yml uses what run_ci.py does not reproduce, so it refuses rather than differ from CI:\n  "
                 + "\n  ".join(bad))
    known = set(wf.get("jobs") or {})
    miss = [j for j in a.jobs if j not in known]
    if miss:
        sys.exit(f"unknown job(s) {miss}; tests.yml has {sorted(known)}")
    todo = steps(wf, set(a.jobs) or None)
    if not todo:
        sys.exit("no run: steps found in tests.yml")
    if a.list:
        for job, name, _, wd, argv_, always in todo:
            print(f"{job}: {name}" + (f"  (in {wd})" if wd != "." else "") + ("" if always else "  [only after success]"))
        return 0
    results = run(todo)
    print("\n=== summary")
    for job, name, status, secs in results:
        print(f"{status:4s} {job}: {name}" + (f" ({secs:.0f} s)" if status != "skip" else ""))
    return 0 if all(s == "ok" for _, _, s, _ in results) else 1


if __name__ == "__main__":
    sys.exit(main())
