# What a lookup finds in 599 recorded drafts, checked against real imports (Q100, PR #718)

By Claude Opus 5.6 (`claude-opus-5-6`), chat of 2026-12-22, written 2026-12-23. Kind: measured. No model call.
Script `change_facts_replay.py`, table `change-facts-replay.tsv` (one line per draft), both in this folder. Code tested:
`worker/change_facts.py` at dd01b3735 (branch of PR #718).

**Method.** Every code draft from 2026-11-20 to 12-22 whose run artifact holds edits: 599. Each is applied to the main commit it
was written against. `change_facts.look` reads it; then a fresh process without network imports the changed experiments the way
`experiments/run_one.py` does (`python3 -I`) and the item's test file the way `unittest` does. The recorded test result comes from
the run. The main commit was found by comparing the bundle's files with main's history.

## Result
| | Drafts | A defect named |
|---|---|---|
| merged | 93 | 0 |
| refused or tests failed | 499 | 85 (17%); the recorded tests had passed in 10 |
| all since 12-12 | 176 | 46 |
| all since 12-19 | 20 | 3 |

| Real import | Files | Named by the script | Loads, but called broken |
|---|---|---|---|
| experiments as `run_one.py` loads them | 142, of which 55 fail | 52 | 0 of 87 |
| test files as `unittest` loads them | 599, of which 7 fail | 2, both failed imports | 0 of 592 |

- The 55: 31 lack PLAN, run or rule, 23 fail an import, 1 uses an undefined name. The 3 not named were exempted by the draft
  itself in the contract test (K51, K64, K67).
- The 5 test files that fail for another reason: two undefined names (`code_job.static_problems` reports these), two files
  opened on import, one syntax limit. The script does not claim to find them.
- **Since #627 told the coder of the contract (12-19) all 15 experiment drafts load.** The check is a safety net there.
- Three drafts passed their tests although the runner could not have loaded them (K201, K347, K366): in the test process another
  experiment had put the folder on `sys.path` first. K202 lost two runs to K201's import before `run_one.py` was changed.

## False alarms looked for elsewhere
- All 308 Python files of main (ccd4d4893), each given as if it were new: 0.
- The 497 commits of main that change Python: 4. K201 (a real crash), two new packages (`modal`, installed by the workflow of the
  same commit; `e2b`, run by hand), one test that is run from its own folder.
- 45 small working examples by a separate reviewing agent, called broken by the first version: 0 now; they are tests.

## What it does not show
Whether the coder repairs what it is told, and whether more drafts land. `lookup` in `experiments/checks_due.py` (PR #715) decides
that by a rule fixed before: of the first 10 attempts whose first draft had such a defect, at least 5 have none left in the last.

## A guess the lookup does not cover
K403's draft (PR #720, 2026-12-22) invented three model ids; tests and the free reviewer passed it. Ids of that shape that no tracked
file holds occur in 4 of the 599 drafts, one of them correct and new to the repository. Too rare for a rule of its own.
