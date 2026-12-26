# Handoff: chat of 26 December 2026 (Claude Opus 5.6), continues HANDOFF-chat-2026-12-25-merge-and-q54.md

## Done
- **K407 / Q100: does_not_help.** 108 of 108 free answers (last run 51871757722). Refusals with today's prompt and with the text above the diff:
  a 13 and 6 of 26, b 14 and 8 of 14 (the rule asked for at least 11), c 1 and 0 of 14. PR #818, `a622e94f0`, removed the unused switch.
  A separate reviewer recounted it. The test cannot separate the looked-up lines from the general sentence shown with them.
- #802 (K486) and #803 (K490) merged on 25 December on the owner's standing condition. Nothing on main calls either function yet.
- Run 51700933546 finished: prop-50270333156-2 is valid (0.975 on dev), so 31 of the 49 M_PI programs are rescued.

## Measured, not acted on
- **Coder shortage.** From 2026-12-23 22:10Z to 12-25 13:40Z, 52 of 147 worker runs that asked for a coder got none: Nemotron 3 Ultra gives 404, the
  OpenRouter pools 403, and Haiku was not asked. The night shift added NIM GLM-5.3 Flash (#813). In the 18 runs from 12-25 17:45Z on, 10 still got
  none: GLM answered 8 of 18 calls, the other 10 ended with 504.
- **Unused code.** Of 62 functions that worker code PRs added and that are still on main, nothing but tests uses 25 (static count by name over 105
  such PRs in a shallow clone; some are first steps of longer items).

## Done later the same day
The owner said yes to replaying past code jobs through checks without a model: **too_blunt**, nothing goes live. Plan, scripts and result: `no-model-gate/`.

## Evening of 26 December (owner: "continue on working with the strongest improvements")
- **#837 (`1e83c26aa`): an outage is no failure of the job.** 117 of 228 code attempts since 22 December met no provider; each counted as a failure, 54 sent the
  job a tier up, 14 jobs were closed never having had a model. Now the outcome is `outage`. The digest counts them ("no provider answered").
- **#848 (`a515782e8`):** the digest names models asked at least five times that never answered; the router probe asks a model that exists.
- **#850:** the tier asks once more about a refused change, as a shadow in its run log. Plan: `tier-context/PLAN-second-look.md`.
- **Tier context test:** does_not_help (`tier-context/RESULT.md`).
- **Not started, on purpose:** the live test "after one failed attempt, change something". To see 7% against 15% landed it needs about 235 retries an arm, some
  weeks at today's flow, and the old retry numbers were mixed with outages. First see what the retries do now that outages are out of them.
- **Open:** `research_job.CHECKER` is still the dead Nemotron 3 Ultra; it is asked only when the decision model fails (9 calls in three days). A new one needs a known-answer trial.

## Hypotheses for later
- Run a draft's tests before the review: in Q100 the tests refuse all of group b without a model. Cost and jail safety are not checked.
- `router/probe.py` requires OpenRouter's Nemotron 3 Ultra (404), so the router workflow has been red since 24 December.
- After one failed coding attempt, change something instead of asking again (`no-model-gate/RESULT.md`, last section). Needs its own rule and test.
