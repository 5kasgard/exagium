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

## Open, waiting for the owner's answer (asked in chat 2026-12-25)
Replay past code items through three checks without a model, rule fixed first: does the item name what will use the result; is it a question a query on
the records answers; is it a known kind of fix. Count the model runs saved and the useful changes wrongly blocked.

## Hypotheses for later
- Run a draft's tests before the review: in Q100 the tests refuse all of group b without a model. Cost and jail safety are not checked.
- `router/probe.py` requires OpenRouter's Nemotron 3 Ultra (404), so the router workflow has been red since 24 December.
