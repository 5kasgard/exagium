# Q100: does the reviewer judge better when it is shown what a script has already settled?

Fixed 2026-12-23, before any call. Queue item Q100 (pilot/lgn-20261115). Author: Claude Opus 5.6, chat 2026-12-22.

## Why
Of the reviewer's 166 refusals from 2026-11-20 to 12-22, 27 named a missing name or import or a test that would fail, and
the same run's tests had passed. `worker/change_facts.py` looks these things up; `code_job.judged` puts them above the diff.

## Cases (`cases.json`, frozen by `freeze.py` from recorded runs, facts computed on the commit each draft was written against)
- **a** (26): refused on such a ground, tests passed, and the script finds no defect. Should be approved more often.
- **b** (14 of 83, seed 100): refused, tests failed, no defect found by script. Controls: should stay refused.
- **c** (14 of 85, seed 100): approved, tests passed, merged later. Controls: should stay approved.

## Test
The model that wrote the refusals (groq `openai/gpt-oss-120b`), each case once with today's prompt and once with the facts:
108 calls, about 2,000 tokens each (a hypothesis from the prompts' length). 40 calls a dispatch at most, so three dispatches;
Groq's free allowance for this model is 200,000 tokens a day, shared with the worker.

## Rule (`probe.decide`)
Let x be the refusals with today's prompt and y those with the facts.
- **noise** if x in a is under 4: asked again, today's prompt does not refuse these changes either. Then the facts have nothing
  to mend in the reviewer, and asking three times on a refusal is the cheaper cure. The tier still gets the facts.
- **adopt** if y in a is at most half of x, x - y is at least 4, b loses at most 3 refusals and c gains at most 1.
- **does_not_help** otherwise. Then the facts go to the coder and the tier only (`judged` leaves `code_job.draft`).

## Limits
- One answer per case and arm: the test compares groups, not single cases.
- The cases of a were chosen because they were refused once. Some of their refusals are chance, so x will be below 26. That is
  why the rule compares two fresh answers and not the old refusal with a new answer.
- It says nothing about the tier, whose model is paid.

It replaces the rest of K191's test: K191 adds one general sentence on imports, this gives the import in question. K191 stood at
95 of 174 answers; of its three finished cases of group a, today's prompt refused one again.
