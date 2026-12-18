# First-loop trace: K260 -> K261 (2026-12-18 00:13Z, scheduled Claude check)

**Result: the loop did not complete.** It broke at the first code stage. A free worker claimed the item, but none of its
attempts became a mergeable PR. Across 2 days and 7 re-cuts there were 22 worker attempts and 0 merges. K261 was never
dispatched. Sources: queue `audit/2026-11-17/queue.json` on this branch (last commit 2026-12-17 23:08Z), worker
`test` artifacts and tier records named below.

## Stage table

| Stage | Happened? | When / actor | Evidence |
|---|---|---|---|
| Item filed | yes, by **chat** | 2026-12-16 06:33Z, Claude chat | K260/K261, commit 832ef90 |
| Claimed by free worker | yes | 06:43Z onward, worker lanes | 4 claims on K260: runs 49737350171, 49738871181, 49759999124, 49765674294 |
| Worker PR opened | **no, first break** | K260: 3x "no edits", 1x "coder gave no usable reply" | runs above |
| Re-cut | yes, partly by **chat** | 09:40Z next step re-cut by Claude chat (person-side); then tier `resplit` 10:17Z (run 49773083463); then generator/splitter children | K260 runs[], `next` |
| Children (system) | 7 cuts: K308, K328, K333, K336, K339, K340, K343, K351 (K328/K336/K340 rejected at generator gate) | 12-16 17:36Z .. 12-17 19:07Z | queue runs[] |
| Child worker PRs | 2 of 18 child attempts | K343 only: PR #605 (run 50106242932), PR #611 (run 50124549264) | queue runs[] |
| Tier verdict | **rejected** both | #605 redo 12-17 17:57Z (run 50119854898); #611 resplit 18:31Z (run 50126904243) | reason: hits definition (front membership) not verified by the test |
| Merged to main, `unit` green | no | n/a | `experiments/proposer_stall.py` absent on main (4e934524e) |
| K261 dispatched | no | blocked_by K260 (and K352 by K351) | n/a |
| verdict.json on router-runs | no | n/a | n/a |
| K261 moved / follow-up filed | no | n/a | n/a |

Current state: K260 `parked`. Its live child K351 has been `escalated` since 12-17 22:57Z, with K352 waiting on it.
Closed children were drained by rule (`drain-script`, runs 50116248902 and 50133939394).

## First break and its cause

Stage: **free worker → PR** (tests fail before a PR can open).

Worker attempt outcomes across K260 and its children, taken from each run's `test` artifact:

| outcome | n |
|---|---|
| `experiments/test_experiments.py` rc 1, **`test_every_experiment_has_plan_run_rule`** ("proposer_stall: no run / no rule / no PLAN") | **11** |
| "no edits" / "coder gave no usable reply" | 7 |
| guard_blocked by reviewer (2 of them also failed the contract test) | 2 |
| PR opened (K343) | 2 |

Cause, read in code:
1. `experiments/run_one.load()` requires PLAN, `run` and `rule` in every `experiments/*.py`, and the contract test loads them all.
   An experiment file therefore cannot land in parts.
2. The splitter cut it into parts anyway. K308's step says "Do not add run() or rule() yet". Others asked for `run()` but
   not `rule()`. `worker/split.py` PROMPT described the three names but never said they must land together, and "cut
   smaller where one failed" pushed it to drop them.
3. The coder cannot recover on its own. `code_job.context` caps context at 2 files (here judge.py and
   system_spine_audit.py), so `experiments/README.md` and `run_one.py` were never shown. The 1,910-line test file is
   sliced to its head and tail, which leaves out the Contract test.
4. Check on the cause: the only child whose step asked for stub `run()`/`rule()` (K343) passed tests both times.

Second problem, behind the first: the tier rejected both K343 PRs because "hits as judge.py counts them" means
`name in front_set or beats_bar` (`runner/proposals/judge.py` `rolling_verdict`, line 194). `front_set` comes from
`fronts()` over task, accuracy and cost fields that synthetic test rows do not have. A spec with
`blocks(results, front_set, size=500)` would make the hit count testable. This is not fixed here: it is spec wording, and
rewriting K260 by hand would carry the item past the break.

## Fix

PR #627 (`agent/split-experiment-contract`): `worker/split.py` `check()` appends the contract to the next step of every
sub-item that creates `experiments/<name>.py`, and the prompt states it. Test added. `worker/test_worker.py` 285 OK. It
is not a guard path, but split.py runs in a keyed job, so it is not self-merged. A deeper fix would give the coder
`experiments/README.md` whenever an item creates an experiment. That is in `worker/code_job.py`, a guard path (owner-only),
and is not done.

## What to watch next
- PR #627 `unit` and its merge.
- The next split of K260. Its child's step should end with the Contract sentence, and its worker `test` artifact should
  no longer name `test_every_experiment_has_plan_run_rule`.
- If tests pass, the tier verdict on the hits definition. A third rejection on that point means K260's spec needs
  `front_set` passed in. File that as a follow-up from data, not by hand.
- Cost of this slice so far: 22 worker attempts, 2 PRs and about 8 tier calls for a 0-line result.
