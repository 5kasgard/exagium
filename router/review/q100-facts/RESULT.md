# Q100, results

## The tier, by proxy (2026-12-23): rule not met, so `tier.py` stays as it was
Plan and rule: `PLAN.md`, commit 0207b9a7b, before any answer. Answers: `tier-proxy.jsonl`, one line per case.

| Group | Cases | Approved with today's text | Approved with the facts | The rule asked for |
|---|---|---|---|---|
| a: a ground of the refusal did not hold | 15 | 7 | 10 | 11 or more |
| b: refused for a fault of the change | 16 | 2 | 0 | 4 or fewer |
| c: merged | 14 | 13 | 12 | 12 or more |

Approvals in a rose by 3, the rule asked for 4. `pr_facts`, which built the text for the tier, is in commit 624f9b0a8 of this
PR and not in its result.

**What else the answers show** (seen after the fact, so a hypothesis and not a result):
- The seven a cases that moved: five to approval (four of them refused on 12-17 because "importing the script will crash the
  test", which had passed), two to refusal. Both of these name a real fault: an import that fails outside the test order
  (K347), a table layout the repository does not confirm (K389). Since the review of the script K347's fault is one it names
  itself: run in a fresh process, the experiment cannot be loaded. Such a draft goes back to the coder before any judge sees it.
- Both b cases that today's text approved were refused with the facts, for the fault named in December.
- So counting approvals in a was the wrong measure: some of those changes deserved a refusal for another reason. A better test
  scores each verdict against a reading of the change by someone other than the author, on cases not used here.
- Asked again with today's text, Haiku approved 7 of the 15 it had refused. Single verdicts of this judge are noisy.

## The reviewer
79 of the plan's 108 free calls are in (`rows.jsonl`): 40 from run 51475484810 (2026-12-24 00:42Z, 89,024 tokens) and 39 from run
51694200283 (2026-12-25 00:29Z, 93,309 tokens). One more call met the provider's rate limit (status 429) and is asked again.
`probe.decide` gives no verdict before all are in, and nothing is read from the part. The last dispatch of `decisions-probe.yml`
(`checker=review:q100-facts`, 29 calls) follows a day later, beside the worker, after these rows are on main. Until `probe.decide` says adopt,
`code_job.SHOW_FACTS` is off and the live prompt is unchanged. The tier gets no facts whatever this test says.
