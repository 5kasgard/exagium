"""The queue item's state machine, explicit (queue Q59/Q60; owner 2026-11-20: a pass and a fail go down different pipelines).

One table, one function. Every writer of an item's status (the worker's release, lease expiry, the scheduled Claude
session, the owner's chat) goes through next_status(); a pair missing from the table is refused, never guessed.

Pipelines, from the 2026-11-19 trace (10 items sat in "waiting on the owner"; only 2 needed the owner):
  pass      merged ............................................ -> done
  check     unchanged (no edit proposed, nothing refused) ..... -> review     (a stronger tier confirms no change was right)
            pr / pr_not_created (a person or Claude must read) -> review
  fail      guard_blocked (a script guard or the reviewer refused every edit) -> escalated
            no_claims (research found nothing that survived both checks)     -> escalated
            failed (a step crashed) ............................ -> open, and escalated after MAX_FAILURES in a row
            lease_expired (the run was killed) ................. -> open, counted as a failure
  wait      budget, retry (target changed under the run) ........ -> open (not a failure)
  generated proposed (worker/generate.py, P27) ................ -> open on accept, parked on reject (a gate with
            known-answer controls decides; the worker never claims a proposed item)
Escalation goes one tier at a time and stops where a check passes: free worker -> scheduled Claude session -> owner.
Research basis: cascades escalate only when a check on the answer fails (FrugalGPT, AutoMix); another model's opinion is a
weak gate, so the gates here are scripts first (guard words, target lines, quote match), and a human is the last tier.

python3 -I worker/transitions.py next STATUS OUTCOME [FAILURES]   -> prints the next status, exit 2 if not allowed
"""
import re

import sys

STATES = ("open", "in progress", "review", "escalated", "done", "waiting on the owner", "parked", "blocked", "scheduled",
          "proposed")
MAX_FAILURES = 2   # same as queue_ops before this module (review M4): a second failure in a row climbs a tier

# (from, outcome) -> to. Outcomes by actor:
#   worker run:      merged, unchanged, pr, pr_not_created, guard_blocked, no_claims, failed, budget, lease_expired, outage
#   claim:           claim
#   review tier:     confirm (no change was right, or the PR is good and merged), redo (back to the free workers with a
#                    note), escalate (beyond this tier)
#   escalated tier:  solved, redo, escalate
#   owner:           decide_done, decide_open, park
#   experiment job:  dispatch (open -> scheduled), verdict (-> done), invalid (-> escalated), lost (-> open, counted as a failure)
WORKER = {"merged": "done", "unchanged": "review", "pr": "review", "pr_not_created": "review",
          "guard_blocked": "escalated", "no_claims": "escalated", "failed": "open", "budget": "open", "lease_expired": "open",
          "retry": "open", "outage": "open"}
TABLE = {("open", "claim"): "in progress"}
TABLE.update({("in progress", o): s for o, s in WORKER.items()})
TABLE.update({("review", "confirm"): "done", ("review", "redo"): "open", ("review", "escalate"): "waiting on the owner",
              ("proposed", "accept"): "open", ("proposed", "reject"): "parked",
              ("escalated", "solved"): "done", ("escalated", "redo"): "open", ("escalated", "escalate"): "waiting on the owner",
              # experiment job (owner 2026-11-21): dispatched -> scheduled; the rule's script decides; a lost run retries
              ("open", "dispatch"): "scheduled", ("scheduled", "verdict"): "done", ("scheduled", "invalid"): "escalated",
              ("scheduled", "lost"): "open",
              # a code item that failed its retry is parked for the splitter to cut smaller, not sent to the owner
              # (2026-11-21: 23 of 31 items waiting on the owner were code items a person could not help from a phone)
              ("escalated", "resplit"): "parked", ("review", "resplit"): "parked",
              # goal completion (2026-12-16): the splitter judged a goal's sub-items to achieve its next step, a decision
              # model of another family agreed with both known-answer controls right, and at least one sub-item was verified
              ("open", "achieved"): "done", ("parked", "achieved"): "done",
              ("review", "defer"): "review",
              ("review", "hold"): "review"})   # an approved PR on a path only Claude or a person merges: left for the Claude tier, not counted   # the tier could not judge a PR this run (no verdict, merge refused): kept, counted
for s in STATES:   # the owner may settle any item, from any state; nothing else is implied
    TABLE.update({(s, "decide_done"): "done", (s, "decide_open"): "open", (s, "park"): "parked",
                  (s, "decide_blocked"): "blocked", (s, "decide_scheduled"): "scheduled", (s, "decide_owner"): "waiting on the owner"})


def call_failure(why):
    """The result of a job whose model calls gave nothing, from its reasons (router/slots.no_answer): quota, outage or failed_call. Pure."""
    kinds = {str(w).split(": ")[0] if str(w).startswith(("quota: ", "outage: ")) else "" for w in why}
    return "failed_call" if "" in kinds or not kinds else "quota" if kinds == {"quota"} else "outage"


def classify(result, staged_empty, landed):
    """A worker run's outcome from the structured fields of its result.json (never from free text the model can steer;
    review of Q60, 3), whether anything was staged, and how it landed (merged | pr | pr_not_created | none). Pure."""
    if landed in ("merged", "pr", "pr_not_created"):
        return landed
    r = result.get("result", "")
    if r == "quota":
        return "budget"          # a provider's allowance is spent (HTTP 429): wait for the reset, not a failure (2026-11-20)
    if r == "outage":
        return "outage"          # no provider answered: nothing was learned about the item, so it is no failure of the item (2026-12-26)
    if r == "failed_call":
        return "failed"          # a model answered and the reply could not be used: counts toward escalation like any failure
    if r == "stale":
        return "retry"           # the target changed under the run: redo, not a failure
    if not staged_empty or r == "merge":
        return "failed"          # a change was ready but did not land, or nothing was staged for an accepted change
    if r == "no_edits":
        return "failed"          # a code job with no usable edit (Gemini review F009: used to park in review as "pr")
    if r == "tests_failed":
        return "failed"          # a code change whose tests failed in the no-secrets test job (worker/code_job.py)
    if r == "duplicate":
        return "unchanged"       # the card exists already: the next tier confirms
    if r == "no claims":
        return "no_claims"
    if r == "rejected":
        return "guard_blocked"   # the reviewer refused every edit
    if r == "pr" and isinstance(result.get("proposed"), int):
        return "unchanged" if result["proposed"] == 0 else "guard_blocked"   # proposed none / proposed some, all refused
    return "failed"              # an unknown shape is not guessed


# Owner 2026-11-25: "nothing is passed to the owner; follow the data". Only these reach 'waiting on the owner', and the
# reason must start with "owner-only: <category>". Everything else is decided by data: a pre-registered rule, a recorded
# null result, a redo, a smaller split, or the Claude tier. Measured before this rule: 16 of the 20 items waiting on the
# owner were research questions with no surviving claims (queue.json, 2026-11-25), which the owner could not act on.
OWNER_ONLY = {
    "credentials": "keys, tokens and accounts only the owner holds",
    "repo-settings": "repository settings the bot token cannot change (branch protection, permissions)",
    "spend": "money beyond the free pools and the subscription",
    "delete": "deleting branches, data or published records",
    "guard-merge": "merging a change to the code guards, the agent instructions, or a workflow that holds a secret or scores results (worker/workflow_guard.py); a secret-free, non-scoring workflow goes to the Claude tier instead",
    "keyed-merge": "merging an approved, tested model-written change to code that jobs holding keys run (worker/tier.py MERGE_REFUSE and everything not merge_allowed): listed once a day in the digest with its evidence (owner 2026-12-12, replacing the hold for the Claude tier; the aim is to shrink this set, S1-F017)",
    "owner-hold": "an item the owner explicitly said to hold until they release it",
}


def owner_only(reason):
    """The category if the reason starts with 'owner-only: <category>', else None."""
    m = re.match(r"\s*owner-only:\s*([a-z-]+)", str(reason or ""))
    return m.group(1) if m and m.group(1) in OWNER_ONLY else None


class NotAllowed(ValueError):
    pass


def next_status(status, outcome, failures=0):
    """The single transition function. failures: consecutive failed runs including this one (queue_ops.failures)."""
    key = (status, outcome)
    if key not in TABLE:
        raise NotAllowed(f"no transition from {status!r} on {outcome!r}")
    to = TABLE[key]
    if outcome in ("failed", "lease_expired", "lost") and failures >= MAX_FAILURES and to == "open":   # GLM F018: a run killed every time too   # guard: a crash loop climbs a tier instead of retrying forever
        to = "escalated"
    return to


def main(a):
    if len(a) == 4 and a[0] == "classify":
        import json
        print(classify(json.load(open(a[1])) if a[1] != "-" else {}, a[2] == "1", a[3]))
        return 0
    if len(a) >= 3 and a[0] == "next":
        try:
            print(next_status(a[1], a[2], int(a[3]) if len(a) > 3 else 0))
            return 0
        except NotAllowed as e:
            print(e, file=sys.stderr)
            return 2
    print(__doc__)
    return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
