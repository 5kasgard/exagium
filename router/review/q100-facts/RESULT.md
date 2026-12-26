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

## The reviewer (2026-12-26): does_not_help, so the facts stay out of its prompt
All 108 answers are in (`rows.jsonl`): runs 51475484810 (12-24), 51694200283 (12-25) and 51871757722 (12-26), 250,051 free Groq
tokens. One call that met the rate limit was asked again. Nothing was read before the last one was in. `probe.decide`:

| Group | Cases | Refused with today's prompt | Refused with the facts | The rule asked for |
|---|---|---|---|---|
| a: wrongly refused, tests passed | 26 | 13 | 6 | 6 or fewer |
| b: refused, tests failed | 14 | 14 | 8 | 11 or more |
| c: approved, tests passed, merged | 14 | 1 | 0 | 2 or fewer |

Two of three conditions hold and b does not: with the facts the reviewer let six more drafts through whose tests had failed.
So the text above the diff made it milder on good and bad drafts alike. That text is the looked-up lines and one general sentence,
which says that a guess about a failing test is no reason to refuse; the test cannot say which of the two did it. Three of the six had
no looked-up line and saw the sentence alone. What follows from the plan: `judged` and `SHOW_FACTS` leave
`worker/code_job.py` (the wording is kept in `probe.py`). The live prompt never had the facts, so nothing changes for the worker.
What the script finds still goes to the coder before any review.

**Seen after the fact, so a hypothesis and not a result:**
- Asked again with today's prompt, the reviewer approved 13 of the 26 it had refused. Single verdicts of this judge are noisy too.
- The tests refuse all of b without a model, but they run after the review. If they ran first, the reviewer would only be asked
  about drafts that pass, and a guess that a test will fail could be answered by the test. Not tested here: what the order costs
  in runs, and whether unreviewed code may run there at all.
