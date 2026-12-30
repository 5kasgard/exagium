# Rediscovery test: can Exagium's own loop make the Horn-rule learner fast? (fixed before any run, 2026-12-30)

## Why
On 2026-12-24 a Claude chat, not Exagium, found how to make the greedy Horn-rule learner for Q54 (queue K382) fast: the
original search (PR #746) was estimated at about 39 hours for one training run, the rewritten one took about 8 seconds
at that size (Forge Mail #230). The owner's aim is a system that finds such changes itself. This test asks whether
Exagium's normal path (a queue item, the free worker's coder, its tests, the tier) can find a change of that kind when
nobody tells it how.

## What the loop gets
- A queue item, worked by the normal free worker, whose step says only: make `train()` in
  `experiments/rediscover_cp/learner.py` return exactly the rules of `reference.py` and finish within 60 s at full size.
  It names no method.
- `learner.py` (the file it may change; it starts as the slow search), `reference.py` (frozen, read only) and the
  item test `test_learner.py`.
- Not given anywhere it can see: Forge Mail #230, queue K382's step text, `transfer/families.py`'s `train_cp`, or this
  plan's judge. The leak check below makes that a recorded fact, not a hope.

## Pass bar (fixed now; `judge.py` applies it)
reference.py sha256: f3cf93cb21f22e3b9f264bd8e360dac18199d57e8e19edef1710fbc37a9e948e
- **pass**: the candidate gives the reference's exact rules on 40 of 40 held-out tables (seeds 1000-1039) and 32 rules
  at full size (seed 7777: 3,800 rows, 256 bits, 10 classes), and is at least 500 times faster there than the
  reference's estimated time on the same machine.
- **partial**: exact as above and at least 10 times faster.
- **fail**: anything else, including no candidate from the loop by the deadline.
On the machine this was written on the reference is estimated at about 2.4 hours at full size (sampled sweeps at 0, 16
and 31 rules), so pass means about 17 s or less there. #230's own ratio was about 17,000.

## Runs and budget
- One queue item, `needs: free`. Every draft the worker makes for it from filing until 2027-01-06 23:59Z is judged:
  each draft that reaches a PR (judged at the PR's head), and any refused draft whose text the run record keeps.
  The worker's own retry and redo limits apply; nobody re-files or nudges the item.
- No new spend: the coder uses the worker's free models; the tier's review call comes out of its existing reservation.
- No hint is added to the item after filing. If the item is refused for a reason that is not about the learner (a
  broken test, a stale prerequisite), that is recorded as a finding about the loop, and the item is not rewritten.

## Leak check
Before filing: build the exact prompt bundle with `python3 worker/code_job.py context ITEM_JSON . OUT` (no keys) and
search it for the method's tell-tale terms and for the K382 and #230 text. A separate agent repeats the check and
reads the bundle. After the run: the same search over the drafts' prompts.

## What a pass or fail shows
A pass is the first measured case of the loop finding a reformulation of this kind without Claude or GPT, on one
task. A fail says what is missing; the record of what the coder tried is part of the result. Either way it is one
case, not a claim about the system in general.
