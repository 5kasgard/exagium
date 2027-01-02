"""Which changed paths only the owner may merge, and which workflow changes the Claude tier may self-merge.

The owner granted the App Workflows:write (2026-12-10), clearing the mechanical 403. The policy reason to keep a human
on most workflow changes remains: a workflow that holds a secret is the same trust boundary as the secret itself — a
model-written edit to it could print a key to a public log (register Z1-F010 / Q83). So a secret-bearing workflow, every
control-plane workflow (the unit gate, the merge logic, the trusted no-secret runner, the reviewer, the counter, the
loop, the work generator), and the code guards stay owner-only. A secret-free, non-control-plane workflow may be merged
by the Claude tier behind the full test suite. test_workflows.py checks this classification against every real workflow,
so a new secret-bearing lane cannot slip into the self-merge path. As of 2026-12-10 every one of the 54
workflows is secret-bearing or control-plane, so the self-mergeable set is empty today; the door stays open,
and tested, for a future genuinely secret-free, non-measurement lane.
"""
import os
import re

# The merge decider and the rules and sandbox that bound it: no agent merges these.
CODE_GUARD = re.compile(
    r"^(AGENTS\.md|CLAUDE\.md"
    r"|worker/(tier|transitions|queue_ops|code_job|doc_job|workflow_guard|guards?)\.py"
    r"|worker/test_workflow_guard\.py"
    r"|runner/jail\.py|counter/count\.py|tests/test_workflows\.py"
    r"|audit/2026-11-17/render\.py"   # the queue checker every queue write runs (queue_ops.RENDER_PATH, 2027-01-02)
    r"|gate/[^\n]+)$")   # the merge gate's reach tool, replay and tests (plan v2 step 3): the rule may not judge changes to itself
# Workflows that stay owner-only even when secret-free: they gate merges, run trusted, review, count, drive the loop,
# or make work. Changing one unattended could weaken the very checks that make self-merge safe.
CONTROL_WORKFLOWS = {"tests.yml", "worker.yml", "experiment.yml", "review.yml", "tier.yml", "gate.yml",
                     "record.yml", "record-e2e.yml", "counter.yml", "loop.yml", "make-work.yml",
                     "runner.yml", "transfer.yml", "confirm.yml",   # scoring/measurement: integrity of the results
                     "merge-gate.yml"}   # computes the merge route (report-only for now); holds no key, so it is listed here
_KEY = re.compile(r"secrets\.|secrets\[|github\.token|GH_TOKEN|GITHUB_TOKEN")


def is_workflow(path):
    return bool(re.match(r"^\.github/workflows/[^/]+\.ya?ml$", str(path or "")))


def exposes_secret(text):
    """True if any job of this one workflow could hold a secret or a write token (the single-file form of
    test_workflows' _privileged_jobs). A job that uses an action, calls another workflow, or has write permissions
    counts, and any unparseable or unexpected shape counts — fail closed."""
    try:
        import yaml
        w = yaml.safe_load(text) or {}
    except Exception:          # no PyYAML in this environment, or unparseable: fail closed (owner)
        return True
    if not isinstance(w, dict):
        return True
    top = w.get("permissions")
    wenv = yaml.dump(w.get("env") or {})          # workflow-level env reaches every job
    jobs = w.get("jobs")
    if not isinstance(jobs, dict) or not jobs:
        return True
    for job in jobs.values():
        job = job or {}
        if not isinstance(job, dict):
            return True
        body = yaml.dump(job) + "\n" + wenv
        perms = job.get("permissions", top)
        write = perms is None or perms == "write-all" or (isinstance(perms, dict) and "write" in perms.values())
        if write or "uses" in job or "secrets" in job or _KEY.search(body):
            return True
    return False


def needs_owner(path, text=None):
    """True if this changed path may be merged only by the owner. `text` is the file at the PR head; it is needed only
    to tell a secret-free workflow (Claude tier may merge) from a secret-bearing one (owner). Without it, any workflow
    is owner — unreadable fails closed."""
    path = str(path or "")
    if CODE_GUARD.match(path):
        return True
    if is_workflow(path):
        return os.path.basename(path) in CONTROL_WORKFLOWS or text is None or exposes_secret(text)
    if path.startswith(".github/"):     # other CI config (composite actions, CODEOWNERS, dependabot): conservative
        return True
    return False


def self_mergeable_workflow(path, text):
    """A secret-free, non-control-plane workflow the Claude tier may merge behind the full suite."""
    return is_workflow(path) and not needs_owner(path, text)
