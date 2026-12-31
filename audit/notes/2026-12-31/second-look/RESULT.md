# Second look (2026-12-31): does_not_help

Rule: `../../2026-12-26/tier-context/PLAN-second-look.md`. Data: `rows.json`, the SECOND-LOOK lines of 85 tier runs, 26 to 30 December.

- First 30 refusals with a second verdict (reached 2026-12-28 03:56Z): 1 approval, 29 refusals. The rule asked for at least 8 approvals, so no reader was needed.
- All: 102 asked, 101 verdicts, 4 approvals (K550, K638 twice, K645), 97 refusals, 1 without an answer.
- The trial of 26 December had 6 approvals in 10 good changes. It used Haiku agents of a chat with 15 cases in one sitting; the live model judges one case a call. The stand-in did not carry over.
  Its other finding, that 10 of 22 live refusals were of good changes, is neither confirmed nor refuted here: the live checker repeats itself, right or wrong.

## Attempts since #837 (2026-12-26 12:50Z to 12-31 00:45Z, code jobs, by script)
| | |
|---|---|
| attempts | 289 |
| no provider answered (`outage`) | 9 (before the fix, 22 to 26 December: 117 of 228 without a coder) |
| a change was proposed | 129 |
| of these merged | 13 |
| tests failed, refused by the reviewer, reply not usable, other, no edits | 54, 41, 33, 22, 1 |
| first attempts: merged | 7 of 108 |
| later attempts: merged | 6 of 172 |

- 169 recorded refusals by the tier's model in this time; 5 changes were held for a person.
- By coder, merged of proposed: GLM-5.3 Flash 6 of 76, Claude Haiku 3 of 18 (22 to 26 December: Haiku 18 of 54). Both fell; the jobs differ, so this does not say why.

**Next question, not started:** are these refusals right? A separate reader takes a sample of fresh refusals drawn by hash, blind to the reasons. If most are of bad changes, the
coder or the job texts are the cause; if many are of good ones, the checker is.

## Handoff
- #1038 took the shadow out of `worker/tier.py` and added the README row (main 74e6536f28). Separate review by a Haiku agent: code clean, all counts recomputed; it faulted one README sentence ("largest loss"), now plain counts.
- git shows 15 worker code merges in this window; two of them, #815 and #847, were proposed before it, so the table says 13.
- No check-in is scheduled any more for this test.
