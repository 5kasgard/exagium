"""Run exactly what CI's tests.yml runs, on this checkout, with one command.

    python3 tests/run_ci.py              # every job in tests.yml
    python3 tests/run_ci.py unit         # one job
    python3 tests/run_ci.py --list       # the jobs and steps, without running them

Why: a reviewer who rebuilds CI by hand can miss a file the tests read. On 2027-01-01 two reviews of #1068 ended with no
verdict because a hand-built harness left out .github/merge-policy.json (Forge Mail #402-#403). This reads the
`run:` steps straight from .github/workflows/tests.yml, so it cannot drift from CI: there is no second list to keep.

It runs each step with bash in the repository root (or the step's working-directory), with RUNNER_TEMP set to a fresh
temporary folder, as GitHub's runner does. `uses:` steps are skipped: the only one is actions/checkout, and this checkout
is already the code under test. Every step runs even after a failure, as the workflow's `if: !cancelled()` does, and the
exit code is 1 if any step failed. Needs PyYAML, as tests/test_workflows.py does. It runs candidate code: use it on a
checkout you are willing to execute, as CI does.
"""
import argparse
import os
import subprocess
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WORKFLOW = os.path.join(ROOT, ".github", "workflows", "tests.yml")


def load(path=WORKFLOW):
    try:
        import yaml
    except ImportError:
        sys.exit("run_ci.py needs PyYAML: python3 -m pip install pyyaml")
    with open(path) as f:
        return yaml.safe_load(f)


def steps(wf, only=None):
    """[(job, name, run, workdir, shell)] for every run: step, in workflow order."""
    out = []
    for job, spec in (wf.get("jobs") or {}).items():
        if only and job not in only:
            continue
        default = ((spec.get("defaults") or {}).get("run") or {})
        for i, s in enumerate(spec.get("steps") or []):
            if "run" not in s:
                continue
            out.append((job, s.get("name") or f"step {i + 1}", s["run"],
                        s.get("working-directory") or default.get("working-directory") or ".",
                        s.get("shell") or default.get("shell") or "bash"))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("jobs", nargs="*", help="job names in tests.yml (default: all)")
    ap.add_argument("--list", action="store_true", help="show the steps without running them")
    a = ap.parse_args(argv)
    wf = load()
    known = set((wf.get("jobs") or {}))
    bad = [j for j in a.jobs if j not in known]
    if bad:
        sys.exit(f"unknown job(s) {bad}; tests.yml has {sorted(known)}")
    todo = steps(wf, set(a.jobs) or None)
    if a.list:
        for job, name, _, wd, _ in todo:
            print(f"{job}: {name}" + (f"  (in {wd})" if wd != "." else ""))
        return 0
    results = []
    with tempfile.TemporaryDirectory(prefix="run-ci-") as tmp:
        env = dict(os.environ, RUNNER_TEMP=tmp, CI="true")
        for job, name, run, wd, shell in todo:
            print(f"\n=== {job}: {name}", flush=True)
            t = time.time()
            # bash -e -o pipefail is what GitHub runs for `shell: bash`, and for an unset shell on Linux it runs bash -e
            cmd = ["bash", "--noprofile", "--norc", "-eo", "pipefail", "-c", run] if shell == "bash" else ["bash", "-e", "-c", run]
            rc = subprocess.run(cmd, cwd=os.path.join(ROOT, wd), env=env).returncode
            results.append((job, name, rc, time.time() - t))
    print("\n=== summary")
    for job, name, rc, secs in results:
        print(f"{'ok  ' if rc == 0 else 'FAIL'} {job}: {name} ({secs:.0f} s)")
    return 0 if all(rc == 0 for _, _, rc, _ in results) else 1


if __name__ == "__main__":
    sys.exit(main())
