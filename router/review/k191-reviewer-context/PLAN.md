# K191: does one prompt line stop the code reviewer rejecting on refuted import predictions?

Fixed 2026-12-09 ~09:30Z, before any probe call. Queue item K191 (pilot/lgn-20261115). Author: Claude shift 2026-12-09 08:40Z.

## Data (frozen, `cases.json`, built by `freeze.py` from worker runs' draft and test artifacts, no model call)
Worker code runs since 2026-12-01 whose queue record carries a reviewer verdict; the REVIEW prompt inputs (item, diff)
rebuilt exactly as `worker/code_job.py` builds them (`check_edits`, `apply_edits`, `doc_job.diff`, 20,000-char cap).
- **a** (8): rejected, the run's own tests passed, reason predicts an import or name failure (regex in `freeze.py`):
  K186, K177, K172, K166, K164, K159, K116, K115. Matches the 8 of 34 found by script on 2026-12-08 (handoff 22:40Z).
- **b** (11): rejected, tests failed. Controls: must stay rejected.
- **c** (10): approved, tests passed, most recent. Controls: must stay approved.
Excluded: 9 runs with no artifact or verdict, 72 in no group (e.g. rejects with passing tests for other reasons).

## Test
Same reviewer slot model as production (`router/slots.py` code_reviewer first filler: groq `openai/gpt-oss-120b`),
each case 3 times with the current REVIEW prompt and 3 times with one line added before DIFF:
"Test files insert their own directory into sys.path, so a sibling module is imported by its bare name."

## Decision rule (`probe.decide`)
Majority verdict per case and arm (cases with fewer than 2 answers in an arm make the run **invalid**).
- **adopt** if rejects in a fall by at least 5 of 8 (scaled if a has another size), b loses at most 1 reject, and
  c gains at most 1 reject. Then: the line goes into `worker/code_job.py` REVIEW by a PR (guard path: owner-only: guard-merge).
- **does_not_help** otherwise. Then (K191's own next step): test instead landing a passed-test draft as a PR for the
  Claude tier when the only reject reason is a predicted test or import failure, by the same frozen cases.

## Limits
Groq free tier for this model: 30 RPM, 1K RPD, 8K TPM, 200K TPD (console.groq.com/docs/rate-limits, read 2026-12-09),
shared with the worker's reviewer. 174 calls, about 435K tokens (hypothesis: ~2.5K a call from the median diff), so
`probe.py` asks at most 40 per dispatch and resumes from `rows.jsonl` committed here.

## Route
decisions-probe.yml `checker=review:k191-reviewer-context`. That workflow passes only OPENROUTER_API_KEY today; it needs
GROQ_API_KEY in the probe step's env (guard path: a separate one-line PR, owner-only: guard-merge).
