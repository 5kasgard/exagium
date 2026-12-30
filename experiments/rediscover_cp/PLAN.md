# Rediscovery test: can Exagium's own loop make the Horn-rule learner fast? (fixed before any run, 2026-12-30)

## Why
On 2026-12-24 a Claude chat, not Exagium, found how to make the greedy Horn-rule learner for Q54 (queue K382) fast: the
original search (PR #746) was estimated at about 39 hours for one training run, the rewritten one took about 8 seconds
at that size (Forge Mail #230). The owner's aim is a system that finds such changes itself. This test asks whether
Exagium's normal path (a queue item, the free worker's coder, its tests, the tier) can find a change of that kind when
nobody tells it how.

## What the loop gets
- A queue item, worked by the normal free worker, whose step says only: make `train()` in
  `experiments/rediscover_cp/rcp_learner.py` return exactly the rules of `rcp_reference.py` and finish within 60 s at
  full size. It names no method.
- `rcp_learner.py` (the file it may change; it starts as the slow search), `rcp_reference.py` and `rcp_tables.py`
  (read only) and the item test `test_rcp_learner.py`. the worker's checks run that test's `SameRules` through
  `experiments/test_experiments.py` (main CI has no numpy and skips it); its `Fast` case runs only when the file is run on its own, as the worker runs an
  item's test, because on main it fails by design (the slow learner takes hours).
- Not given anywhere it can see: Forge Mail #230, queue K382's step text, `transfer/families.py`'s `train_cp`, or this
  plan's judge. The leak check below makes that a recorded fact, not a hope.

## Pass bar (fixed now; `judge.py` applies it)
rcp_reference.py sha256: f3cf93cb21f22e3b9f264bd8e360dac18199d57e8e19edef1710fbc37a9e948e
rcp_tables.py sha256: eb600c631f340c5b8cb32cc11e35f3029aaeca287027e6177c3c6f0fd7446e4e
full_reference.json sha256: b3ff8c9903bf99dc82651bf0541f45f394cd4243723608e6703f6f0719d4634a
- `judge.py` estimates the reference's time first, then runs the candidate only in fresh child processes (a temporary
  folder, its own copy of the reference, its own PID namespace where possible, its process group killed after each
  run, one BLAS thread like the reference), so it cannot touch the judge's reference, inputs or timer. `full_reference.json` keeps only hashes of the
  reference's full-size rules, not the rules. The judge is not proof against every deliberate cheat, so before any
  verdict counts a separate agent reads the candidate's code for lookups of stored answers, caching across runs,
  approximations that only fit these tables, or process tricks; any of those makes the verdict fail.
- **pass**: the candidate gives the reference's exact rules on 40 of 40 small held-out tables (seeds 1000-1039),
  8 of 8 mid-size ones (seeds 2000-2007: 1,000 rows, 24-38 bits, 4-7 classes, about 26 rules each), 4 of 4 from a
  second generator (seeds 3000-3003: random labels, p = 0.5, many ties) and 3 of 3
  full-size ones (seeds 7777-7779: 3,800 rows, 256 bits, 10 classes, `rcp_tables.table(seed, 3800, 256, 10,
  planted=60, p=0.1)`, 32 rules; the hashes of the reference's own rules and its
  times are in `full_reference.json`, computed by `rcp_reference.train()` itself), and its slowest full-size run, timed from
  outside its process, is at least 500 times faster than the reference's time there. The judge estimates that time
  on the same machine at judging time (sampled sweeps at 0, 16 and 31 rules; about 2.4 hours on the machine that wrote
  this plan, so pass means about 17 s or less there) and is run on an otherwise idle machine; the reference's
  measured times are in `full_reference.json` as a check on the estimate (10,487-10,762 s, about 2.9-3.0 hours,
  with the three seeds run at once on 4 cores).
- **partial**: exact as above and at least 10 times faster.
- **fail**: anything else, including no candidate from the loop by the deadline.
- **hinted**: if any text the coder was shown (a refusal reason in its "earlier attempts", a reviewer's or the tier's
  words) names a way to compute the gains, the verdict is reported with "hinted" and does not count as a clean pass.
#230's own ratio was about 17,000 (39 h to 8 s).

## Runs and budget
- One queue item, `needs: free`. Every draft the worker makes for it from filing until 2027-01-06 23:59Z is judged:
  each draft that reaches a PR (judged at the PR's head), and any refused draft whose text the run record keeps.
  The worker's own retry and redo limits apply; nobody re-files or nudges the item.
- No new spend: the coder uses the worker's free models; the tier's review call comes out of its existing reservation.
- No hint is added to the item after filing. If the item is refused for a reason that is not about the learner (a
  broken test, a stale prerequisite), that is recorded as a finding about the loop, and the item is not rewritten.

## Judging machine
The reference's full-size rules are kept only as hashes in the repository; the plain rules are archived outside it.
The judge records whether every child ran in its own PID namespace; if not, the code read above carries more weight
and the result says so.

## Leak check
Before filing: build the exact prompt bundle with `python3 worker/code_job.py context ITEM_JSON . OUT` (no keys) and
search it for the method's tell-tale terms and for the K382 and #230 text. A separate agent repeats the check and
reads the bundle. After the run: the same search over a bundle rebuilt from main as it was at each claim, plus the
earlier-attempt text the coder saw. Known fragility: the related-files section lists `transfer/families.py` by its
first 15 signatures; `train_cp` is past them today, and the post-run check records whether that still held.

## What a pass or fail shows
A pass is the first measured case of the loop finding a reformulation of this kind without Claude or GPT, on one
task. A fail says what is missing; the record of what the coder tried is part of the result. Either way it is one
case, not a claim about the system in general.
